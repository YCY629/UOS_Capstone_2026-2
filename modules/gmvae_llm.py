"""
GMVAE with an LLM-embedding prior (semi-supervised GMVAE).
For the LLM variable token, component means are fixed to LLM embedding PCA means and the
standard deviation is fixed to sigma; all other tokens are learned as in GMVAE.
During training, the component y of each row is given by its LLM-variable code;
rows with code 0 (unknown) use q(y|x).

Supported prior files (built from train reviews only):
  rating           python -m modules.llm_prior          code c -> component c-1, pi learned
  product_cluster  python -m datasets prior build-product-prior
                   code c -> code_to_cluster[c], pi fixed to train review fractions
"""#%%
from pathlib import Path

import torch
import torch.nn.functional as F

from modules.gmvae import Model_GMVAE

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PRIOR = "datasets/data/prepared/llm_rating_prior.pt"


def load_llm_prior(path):
    path = Path(path)
    path = path if path.is_absolute() else PROJECT_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"LLM prior file not found: {path}\n"
                                "  build it first with python -m modules.llm_prior --selection-dir ... --embeddings-dir ...")
    return torch.load(path, map_location = "cpu", weights_only = True)
#%%
class Model_GMVAE_LLM(Model_GMVAE):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head = 1, factor = 32, bias = True,
                 llm_prior_path = DEFAULT_PRIOR):
        prior = load_llm_prior(llm_prior_path)
        product = prior.get("prior_type") == "product_cluster"
        if prior["d_token"] != d_token:
            raise ValueError(f"LLM prior d_token ({prior['d_token']}) differs from model d_token ({d_token})")
        if prior["d_numerical"] != d_numerical or list(prior["num_categories"]) != list(categories):
            raise ValueError("LLM prior was built from a different preprocessing configuration")
        means = prior["means"].float()                               # [G, d_token]
        G = len(means)
        column = int(prior["column"])
        # Category code -> component index (-1: unknown, use q(y|x))
        if product:
            code_to_component = prior["code_to_cluster"].long()
            if prior.get("mock_embeddings"):
                print("[warning] product prior built from mock embeddings (smoke test only)")
        else:
            code_to_component = torch.tensor([-1] + list(range(G)), dtype = torch.long)
        if (len(code_to_component) != categories[column] or code_to_component[0] != -1
                or (code_to_component[1:] < 0).any() or (code_to_component >= G).any()
                or len(torch.unique(code_to_component[1:])) != G):
            raise ValueError("Prior code-to-component mapping does not match the preprocessing")
        sigma = float(prior["sigma"] if "sigma" in prior else prior["std"])   # standard deviation
        super(Model_GMVAE_LLM, self).__init__(num_layers, d_numerical, categories, d_token, n_head = n_head,
                                              factor = factor, bias = bias, n_components = G)

        # Token index of the LLM variable (excluding [CLS])
        self.llm_variable, self.llm_column = prior["variable"], column
        self.prior_type = "product_cluster" if product else "category"
        token = d_numerical + self.llm_column
        if product and int(prior["product_token_index"]) != token:
            raise ValueError("Product prior token index differs from the model token index")
        d_z = self.n_latent_tokens * d_token
        mask = torch.zeros(self.n_latent_tokens, d_token, dtype = torch.bool)
        mask[token] = True
        llm_mu = torch.zeros(G, self.n_latent_tokens, d_token)
        llm_mu[:, token] = means
        llm_logvar = torch.zeros(G, self.n_latent_tokens, d_token)
        llm_logvar[:, token] = 2 * torch.log(torch.tensor(sigma))
        self.register_buffer("llm_mask", mask.view(d_z))               # coordinates fixed by the LLM prior
        self.register_buffer("llm_mu", llm_mu.view(G, d_z))
        self.register_buffer("llm_logvar", llm_logvar.view(G, d_z))
        self.register_buffer("code_to_component", code_to_component, persistent = False)
        with torch.no_grad():
            self.py_logits.copy_(prior["frequencies"].float().clamp_min(1e-8).log())
        if prior.get("mixture_weights_fixed", False):
            self.py_logits.requires_grad_(False)
        self._x_cat = None

    def forward(self, x_num, x_cat):
        self._x_cat = x_cat                                          # used as y in kl()
        return super().forward(x_num, x_cat)

    def component_params(self):
        mu = torch.where(self.llm_mask, self.llm_mu, self.mu_y)
        logvar = torch.where(self.llm_mask, self.llm_logvar, self.logvar_y)
        return mu, logvar

    def posterior_y(self, mu_z):
        """One-hot for rows with a known component, q(y|x) for code 0 (unknown)"""
        qy = self.q_y(mu_z)
        x_cat = self._x_cat
        if x_cat is None or len(x_cat) != len(mu_z):
            raise RuntimeError("Call forward(x_num, x_cat) with the same batch before kl()")
        code = x_cat[:, self.llm_column].long().to(self.code_to_component.device)
        component = self.code_to_component[code].to(mu_z.device)
        known = component >= 0
        onehot = F.one_hot(component.clamp_min(0), self.n_components).to(qy.dtype)
        return torch.where(known[:, None], onehot, qy)

    def kl(self, mu_z, logvar_z):
        """sum_y q(y|x) KL(q(z|x) || N(mu_y, sigma_y^2)) + KL(q(y|x) || p(y))"""
        qy = self.posterior_y(mu_z)
        mu, logvar = mu_z[:, 1:].flatten(1), logvar_z[:, 1:].flatten(1)
        mu_y, logvar_y = self.component_params()

        kl_zy = 0.5 * (logvar_y[None] - logvar[:, None] - 1
                       + (logvar.exp()[:, None] + (mu[:, None] - mu_y[None]) ** 2)
                       / logvar_y.exp()[None]).sum(dim = -1)
        log_py = F.log_softmax(self.py_logits, dim = -1)
        kl_y = (qy * (torch.log(qy + 1e-10) - log_py[None])).sum(dim = 1)
        return ((qy * kl_zy).sum(dim = 1) + kl_y).mean()

    def sample_z(self, n, y = None):
        """y ~ p(y), or y given as an LLM-variable category code (>= 1)"""
        mu_y, logvar_y = self.component_params()
        if y is None:
            y = torch.multinomial(F.softmax(self.py_logits, dim = -1), n, replacement = True)
        else:
            code = torch.as_tensor(y, device = self.code_to_component.device).long().view(-1).expand(n)
            if (code <= 0).any() or (code >= len(self.code_to_component)).any():
                raise ValueError("y must be an LLM-variable category code (>= 1)")
            y = self.code_to_component[code].to(mu_y.device)
        z = mu_y[y] + torch.exp(0.5 * logvar_y[y]) * torch.randn_like(mu_y[y])
        return z.view(n, self.n_latent_tokens, self.d_token)
