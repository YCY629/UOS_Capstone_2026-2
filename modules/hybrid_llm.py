"""
모델 ⑥: Hybrid LLM = GMVAE + LLM 사전분포 + TabSyn(잠재공간 Diffusion)
  1단계 VAE        modules/gmvae_llm.py의 Model_GMVAE_LLM 그대로 (준지도 GMVAE, rating 토큰에 LLM 사전분포)
                   → 잠재공간이 별점별로 LLM이 정한 위치에 정렬되도록 학습
  2단계 잠재벡터    VAE를 고정하고 train 행을 인코딩: z₀ = μ_z ([CLS] 제외, 펼침), 정규화 (z₀ − 평균) / 2
  3단계 Diffusion  TabSyn과 같은 EDM (modules/tabsyn.py의 Diffusion · MLPDiffusion · edm_sample 사용)
  생성             노이즈 → Diffusion 역방향 → z → 디코더 (연속은 디코더 평균, 범주는 argmax: TabSyn과 같음)
                   sample_prior()는 Diffusion 없이 1단계 사전분포(y ~ π → z ~ N(μ_y, σ_y²))로 생성 (비교용)

main.py 흐름은 TabSyn과 같다: VAE 학습(train.py) → fit_diffusion(train) → 저장
  python main.py --model hybrid_llm --skip-prepare --llm-prior-path datasets/data/prepared/llm_rating_prior.pt
"""
#%%
import torch

from modules.gmvae_llm import DEFAULT_PRIOR, Model_GMVAE_LLM
from modules.tabsyn import Diffusion, MLPDiffusion, Model_TabSyn
#%%
class Model_HybridLLM(Model_GMVAE_LLM):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head = 1, factor = 32, bias = True,
                 llm_prior_path = DEFAULT_PRIOR, dim_t = 1024, num_steps = 50):
        super(Model_HybridLLM, self).__init__(num_layers, d_numerical, categories, d_token, n_head = n_head,
                                              factor = factor, bias = bias, llm_prior_path = llm_prior_path)
        # 잠재공간 Diffusion (TabSyn과 같은 구성)
        self.d_z = self.n_latent_tokens * d_token
        self.num_steps = num_steps
        self.diffusion = Diffusion(MLPDiffusion(self.d_z, dim_t), hid_dim = self.d_z)
        self.register_buffer("latent_mean", torch.zeros(self.d_z))
        self.register_buffer("diffusion_fitted", torch.tensor(False))

    # 2·3단계와 생성은 TabSyn 구현을 그대로 사용 (필요한 속성 이름이 같음)
    encode_latent = Model_TabSyn.encode_latent
    fit_diffusion = Model_TabSyn.fit_diffusion
    sample_z = Model_TabSyn.sample_z            # Diffusion으로 z 생성
    sample = Model_TabSyn.sample                # z → 디코더 (평균 / argmax)

    def sample_prior_z(self, n, y = None):
        """Diffusion 없이 1단계 사전분포에서 z ~ N(μ_y, σ_y²) (y ~ π 또는 주어진 범주 코드)"""
        return Model_GMVAE_LLM.sample_z(self, n, y)

    @torch.no_grad()
    def sample_prior(self, n, batch_size = 2048):
        """비교용: 1단계 사전분포 z → 디코더 (GMVAE와 같은 방식: 연속은 N(μ, σ²), 범주는 확률분포에서 샘플링)"""
        nums, cats = [], []
        for i in range(0, n, batch_size):
            z = self.sample_prior_z(min(batch_size, n - i))
            x_num, x_logvar, x_cat = self.decoder(z)
            nums.append((x_num + torch.exp(0.5 * x_logvar) * torch.randn_like(x_num)).cpu())
            cats.append(torch.stack([torch.multinomial(torch.softmax(l, dim = -1), 1).squeeze(1)
                                     for l in x_cat], dim = 1).cpu())
        return torch.cat(nums), torch.cat(cats)
