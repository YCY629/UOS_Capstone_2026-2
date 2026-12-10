"""
TabSyn: a VAE (Model_VAE with an MSE reconstruction for continuous features) followed by
an EDM diffusion model trained on the frozen VAE latents.
PositionalEmbedding, MLPDiffusion, Precond, EDMLoss, edm_sample and sample_step are adapted from TabSyn.

Reference:
[1] Kingma & Welling (2014), Auto-Encoding Variational Bayes
[2] Gorishniy et al. (2021), Revisiting Deep Learning Models for Tabular Data
[3] Karras et al. (2022), Elucidating the Design Space of Diffusion-Based Generative Models
[4] Zhang et al. (2024), Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space
[5] https://github.com/amazon-science/tabsyn
"""
#%%
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from modules.gaussian_vae import Model_VAE
#%%
# EDM sampling settings (TabSyn defaults)
SIGMA_MIN = 0.002
SIGMA_MAX = 80
RHO = 7
S_CHURN = 1
S_MIN = 0
S_MAX = float('inf')
S_NOISE = 1


class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels, max_positions = 10000, endpoint = False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start = 0, end = self.num_channels // 2, dtype = torch.float32, device = x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = torch.outer(x, freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim = 1)
        return x


class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_t = 512):
        super().__init__()
        self.dim_t = dim_t

        self.proj = nn.Linear(d_in, dim_t)

        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )

        self.map_noise = PositionalEmbedding(num_channels = dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t)
        )

    def forward(self, x, noise_labels):
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)    # swap sin/cos
        emb = self.time_embed(emb)

        x = self.proj(x) + emb
        return self.mlp(x)


class Precond(nn.Module):
    def __init__(self, denoise_fn, hid_dim, sigma_min = 0, sigma_max = float('inf'), sigma_data = 0.5):
        super().__init__()
        self.hid_dim = hid_dim
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x, sigma):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1)

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        F_x = self.denoise_fn_F(c_in * x, c_noise.flatten())
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)


class EDMLoss:
    def __init__(self, P_mean = -1.2, P_std = 1.2, sigma_data = 0.5):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, denoise_fn, data):
        rnd_normal = torch.randn(data.shape[0], device = data.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        y = data
        n = torch.randn_like(y) * sigma.unsqueeze(1)
        D_yn = denoise_fn(y + n, sigma)
        loss = weight.unsqueeze(1) * ((D_yn - y) ** 2)
        return loss


class Diffusion(nn.Module):
    def __init__(self, denoise_fn, hid_dim, P_mean = -1.2, P_std = 1.2, sigma_data = 0.5):
        super().__init__()
        self.denoise_fn_D = Precond(denoise_fn, hid_dim, sigma_data = sigma_data)
        self.loss_fn = EDMLoss(P_mean, P_std, sigma_data)

    def forward(self, x):
        loss = self.loss_fn(self.denoise_fn_D, x)
        return loss.mean(-1).mean()


def sample_step(net, num_steps, i, t_cur, t_next, x_next):
    x_cur = x_next
    # Increase noise temporarily
    gamma = min(S_CHURN / num_steps, math.sqrt(2) - 1) if S_MIN <= t_cur <= S_MAX else 0
    t_hat = net.round_sigma(t_cur + gamma * t_cur)
    x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_NOISE * torch.randn_like(x_cur)
    # Euler step
    denoised = net(x_hat, t_hat).to(torch.float32)
    d_cur = (x_hat - denoised) / t_hat
    x_next = x_hat + (t_next - t_hat) * d_cur
    # Apply 2nd order correction
    if i < num_steps - 1:
        denoised = net(x_next, t_next).to(torch.float32)
        d_prime = (x_next - denoised) / t_next
        x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next


@torch.no_grad()
def edm_sample(net, num_samples, dim, num_steps = 50, device = 'cpu'):
    latents = torch.randn([num_samples, dim], device = device)
    step_indices = torch.arange(num_steps, dtype = torch.float32, device = latents.device)

    sigma_min = max(SIGMA_MIN, net.sigma_min)
    sigma_max = min(SIGMA_MAX, net.sigma_max)
    t_steps = (sigma_max ** (1 / RHO) + step_indices / (num_steps - 1) * (
                sigma_min ** (1 / RHO) - sigma_max ** (1 / RHO))) ** RHO
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    x_next = latents.to(torch.float32) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_next = sample_step(net, num_steps, i, t_cur, t_next, x_next)
    return x_next


class Model_TabSyn(Model_VAE):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head = 1, factor = 32, bias = True,
                 dim_t = 1024, num_steps = 50):
        super(Model_TabSyn, self).__init__(num_layers, d_numerical, categories, d_token,
                                           n_head = n_head, factor = factor, bias = bias)

        self.d_z = self.n_latent_tokens * d_token
        self.num_steps = num_steps
        self.diffusion = Diffusion(MLPDiffusion(self.d_z, dim_t), hid_dim = self.d_z)
        self.register_buffer('latent_mean', torch.zeros(self.d_z))
        self.register_buffer('diffusion_fitted', torch.tensor(False))

    def forward(self, x_num, x_cat):
        recon_x_num, recon_x_logvar, recon_x_cat, mu_z, logvar_z = super().forward(x_num, x_cat)
        # MSE for continuous features: fix the decoder log variance to 0
        return recon_x_num, torch.zeros_like(recon_x_logvar), recon_x_cat, mu_z, logvar_z

    @torch.no_grad()
    def encode_latent(self, x_num, x_cat, batch_size = 4096):
        """Flattened encoder means without [CLS]"""
        was_training = self.training
        self.eval()
        device = self.latent_mean.device
        out = []
        for i in range(0, len(x_num), batch_size):
            mu_z, _ = self.encoder(x_num[i:i + batch_size].to(device), x_cat[i:i + batch_size].to(device))
            out.append(mu_z[:, 1:].flatten(1))
        self.train(was_training)
        return torch.cat(out)

    def fit_diffusion(self, train_data, epochs = 10000, batch_size = 4096, lr = 1e-3,
                      patience = 500, lr_factor = 0.9, lr_patience = 20, seed = 42, verbose = 100):
        """Train only the diffusion model on frozen VAE latents and restore the best weights"""
        torch.manual_seed(seed)
        z0 = self.encode_latent(train_data["x_num"], train_data["x_cat"])
        self.latent_mean.copy_(z0.mean(dim = 0))
        z = (z0 - self.latent_mean) / 2

        loader = DataLoader(TensorDataset(z), batch_size = batch_size, shuffle = True)
        optimizer = torch.optim.Adam(self.diffusion.parameters(), lr = lr, weight_decay = 0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor = lr_factor,
                                                               patience = lr_patience)

        self.diffusion.train()
        history, best_loss, best_state, wait = [], float('inf'), None, 0
        for epoch in range(1, epochs + 1):
            total = 0.0
            for (batch,) in loader:
                loss = self.diffusion(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"diffusion epoch {epoch}: loss diverged (try a lower lr)")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            curr_loss = total / len(z)
            history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "loss": curr_loss})
            scheduler.step(curr_loss)

            if curr_loss < best_loss:
                best_loss, wait = curr_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.diffusion.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    print(f"diffusion early stopping: no improvement for {patience} epochs")
                    break
            if verbose and epoch % verbose == 0:
                print(f"[diffusion {epoch:5d}] lr {history[-1]['lr']:.2e} | loss {curr_loss:.4f}", flush = True)

        self.diffusion.load_state_dict(best_state)
        self.diffusion.eval()
        self.diffusion_fitted.fill_(True)
        print(f"diffusion best train loss {best_loss:.4f}")
        return history

    @torch.no_grad()
    def sample_z(self, n):
        if not bool(self.diffusion_fitted):
            raise RuntimeError("Call fit_diffusion(train_data) first")
        z = edm_sample(self.diffusion.denoise_fn_D, n, self.d_z, num_steps = self.num_steps,
                       device = self.latent_mean.device)
        z = z * 2 + self.latent_mean
        return z.view(n, self.n_latent_tokens, self.d_token)

    @torch.no_grad()
    def sample(self, n, batch_size = 2048):
        """Continuous: decoder mean, categorical: argmax excluding code 0 (unknown)"""
        nums, cats = [], []
        for i in range(0, n, batch_size):
            z = self.sample_z(min(batch_size, n - i))
            x_num, _, x_cat = self.decoder(z)
            nums.append(x_num.cpu())
            cats.append(torch.stack([l[:, 1:].argmax(dim = -1) + 1 for l in x_cat], dim = 1).cpu())
        return torch.cat(nums), torch.cat(cats)
