"""
Hybrid LLM: Model_GMVAE_LLM as the stage-1 VAE followed by TabSyn's latent diffusion.
sample() generates through the diffusion model; sample_prior() samples directly from the stage-1 prior.
With numeric_mse, continuous features are reconstructed with MSE as in TabSyn.
"""
#%%
import torch

from modules.gmvae_llm import DEFAULT_PRIOR, Model_GMVAE_LLM
from modules.tabsyn import Diffusion, MLPDiffusion, Model_TabSyn
#%%
class Model_HybridLLM(Model_GMVAE_LLM):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head = 1, factor = 32, bias = True,
                 llm_prior_path = DEFAULT_PRIOR, dim_t = 1024, num_steps = 50, numeric_mse = False):
        super(Model_HybridLLM, self).__init__(num_layers, d_numerical, categories, d_token, n_head = n_head,
                                              factor = factor, bias = bias, llm_prior_path = llm_prior_path)
        self.numeric_mse = bool(numeric_mse)
        self.d_z = self.n_latent_tokens * d_token
        self.num_steps = num_steps
        self.diffusion = Diffusion(MLPDiffusion(self.d_z, dim_t), hid_dim = self.d_z)
        self.register_buffer("latent_mean", torch.zeros(self.d_z))
        self.register_buffer("diffusion_fitted", torch.tensor(False))

    def forward(self, x_num, x_cat):
        recon_x_num, recon_x_logvar, recon_x_cat, mu_z, logvar_z = super().forward(x_num, x_cat)
        if self.numeric_mse:
            # MSE for continuous features: fix the decoder log variance to 0
            recon_x_logvar = torch.zeros_like(recon_x_logvar)
        return recon_x_num, recon_x_logvar, recon_x_cat, mu_z, logvar_z

    encode_latent = Model_TabSyn.encode_latent
    fit_diffusion = Model_TabSyn.fit_diffusion
    sample_z = Model_TabSyn.sample_z
    sample = Model_TabSyn.sample

    def sample_prior_z(self, n, y = None):
        return Model_GMVAE_LLM.sample_z(self, n, y)

    @torch.no_grad()
    def sample_prior(self, n, batch_size = 2048):
        """Sample from the stage-1 prior without diffusion (decoder mean for continuous features if numeric_mse)"""
        nums, cats = [], []
        for i in range(0, n, batch_size):
            z = self.sample_prior_z(min(batch_size, n - i))
            x_num, x_logvar, x_cat = self.decoder(z)
            noise = 0 if self.numeric_mse else torch.exp(0.5 * x_logvar) * torch.randn_like(x_num)
            nums.append((x_num + noise).cpu())
            cats.append(torch.stack([torch.multinomial(torch.softmax(l[:, 1:], dim = -1), 1).squeeze(1) + 1
                                     for l in x_cat], dim = 1).cpu())     # excludes code 0 (unknown)
        return torch.cat(nums), torch.cat(cats)
