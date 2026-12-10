"""
모델 ⑤ (테스트): GMVAE + LLM 사전분포
  인코더·디코더  GMVAE(modules/gmvae.py)와 같음 (Model_GMVAE 상속)
  혼합 성분      y = 0..G-1 (성분 번호)
  사전분포       p(z | y) = N(μ_y, diag σ_y²)   (z: [CLS]를 뺀 토큰들을 펼친 벡터)
                 · LLM 변수 토큰:  μ_y = LLM 임베딩 PCA 평균 (고정),  σ_y = 0.25 (표준편차, 고정)
                 · 나머지 토큰:     μ_y, σ_y 학습 (GMVAE와 같음)
  성분 y         학습할 때는 그 행의 LLM 변수 코드를 성분으로 바꿔 y로 사용 (준지도 GMVAE)
                 → y와 실제 범주가 연결되어야 LLM 평균 μ_y가 의미를 가짐
                 코드가 0(unknown)인 행만 GMVAE처럼 q(y|x)를 사용
  KL             KL(q(z|x) || N(μ_y, σ_y²)) + KL(q(y|x) || p(y))        (y가 주어지면 q(y|x) = one-hot)
  생성           y ~ π → z ~ N(μ_y, σ_y²) → x ~ p(x|z)

사전분포 파일은 두 종류를 받는다 (모두 train 리뷰만으로 만든다)
  ① 평점(저카디널리티)   python -m modules.llm_prior ...  (datasets/data/prepared/llm_rating_prior.pt)
     성분 = 범주 (G = 범주 수),  코드 c(1..G) → 성분 c-1
     π = train 범주 빈도로 초기화, 학습
  ② 제품명(고카디널리티) python -m datasets.priors ... (product_cluster_prior.pt, prior_type = "product_cluster")
     성분 = 제품 임베딩 군집 (G = 군집 수),  코드 c → 성분 code_to_cluster[c]  (여러 제품이 한 성분을 공유)
     μ = 군집 중심 (PCA 차원 = d_token, 제품 실험은 32),  π = 군집별 train 리뷰 비율 (고정, 학습 안 함)

train.py와의 연결: vae_loss가 model(x_num, x_cat) 직후 model.kl(mu_z, logvar_z)를 부르므로,
  forward에서 이번 배치의 x_cat을 기억해 두었다가 kl에서 y로 쓴다 (train.py 수정 불필요).
"""#%%
from pathlib import Path

import torch
import torch.nn.functional as F

from modules.gmvae import Model_GMVAE

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PRIOR = "datasets/data/prepared/llm_rating_prior.pt"


def load_llm_prior(path):
    """학습용 LLM 사전분포 파일 읽기 (상대 경로는 프로젝트 루트 기준)"""
    path = Path(path)
    path = path if path.is_absolute() else PROJECT_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"LLM 사전분포 파일이 없습니다: {path}\n"
                                "  python -m modules.llm_prior --selection-dir ... --embeddings-dir ... 로 먼저 만드세요")
    return torch.load(path, map_location = "cpu", weights_only = True)
#%%
class Model_GMVAE_LLM(Model_GMVAE):
    def __init__(self, num_layers, d_numerical, categories, d_token, n_head = 1, factor = 32, bias = True,
                 llm_prior_path = DEFAULT_PRIOR):
        prior = load_llm_prior(llm_prior_path)
        product = prior.get("prior_type") == "product_cluster"
        if prior["d_token"] != d_token:
            raise ValueError(f"LLM 사전분포의 d_token({prior['d_token']})과 모델 d_token({d_token})이 다릅니다")
        if prior["d_numerical"] != d_numerical or list(prior["num_categories"]) != list(categories):
            raise ValueError("LLM 사전분포를 만든 전처리 결과와 지금 전처리 결과의 변수 구성이 다릅니다")
        means = prior["means"].float()                               # [G, d_token], 성분 0..G-1 순서
        G = len(means)
        column = int(prior["column"])
        # 범주 코드(0 = unknown) → 성분 번호 (-1 = 성분 모름 → q(y|x) 사용)
        if product:
            code_to_component = prior["code_to_cluster"].long()
            if prior.get("mock_embeddings"):
                print("[경고] mock 임베딩으로 만든 제품 사전분포입니다 (스모크 테스트용, 본 실험에 쓰지 마세요)")
        else:
            code_to_component = torch.tensor([-1] + list(range(G)), dtype = torch.long)
        if (len(code_to_component) != categories[column] or code_to_component[0] != -1
                or (code_to_component[1:] < 0).any() or (code_to_component >= G).any()
                or len(torch.unique(code_to_component[1:])) != G):
            raise ValueError("사전분포의 범주 코드 → 성분 대응이 전처리 결과와 맞지 않습니다")
        sigma = float(prior["sigma"] if "sigma" in prior else prior["std"])   # 표준편차
        super(Model_GMVAE_LLM, self).__init__(num_layers, d_numerical, categories, d_token, n_head = n_head,
                                              factor = factor, bias = bias, n_components = G)

        # LLM 변수 토큰 위치 ([CLS] 제외): 연속 변수 토큰 다음 column번째 범주 토큰
        self.llm_variable, self.llm_column = prior["variable"], column
        self.prior_type = "product_cluster" if product else "category"
        token = d_numerical + self.llm_column
        if product and int(prior["product_token_index"]) != token:
            raise ValueError("제품 사전분포의 토큰 위치가 모델 토큰 위치와 다릅니다")
        d_z = self.n_latent_tokens * d_token
        mask = torch.zeros(self.n_latent_tokens, d_token, dtype = torch.bool)
        mask[token] = True
        llm_mu = torch.zeros(G, self.n_latent_tokens, d_token)
        llm_mu[:, token] = means
        llm_logvar = torch.zeros(G, self.n_latent_tokens, d_token)
        llm_logvar[:, token] = 2 * torch.log(torch.tensor(sigma))
        self.register_buffer("llm_mask", mask.view(d_z))               # LLM으로 고정할 좌표
        self.register_buffer("llm_mu", llm_mu.view(G, d_z))
        self.register_buffer("llm_logvar", llm_logvar.view(G, d_z))
        self.register_buffer("code_to_component", code_to_component, persistent = False)   # 사전분포 파일에서 다시 만듦
        with torch.no_grad():
            self.py_logits.copy_(prior["frequencies"].float().clamp_min(1e-8).log())   # p(y) = train 빈도
        if prior.get("mixture_weights_fixed", False):
            self.py_logits.requires_grad_(False)                       # 제품: π = train 리뷰 비율로 고정
        self._x_cat = None

    def forward(self, x_num, x_cat):
        self._x_cat = x_cat                                          # kl()에서 성분 y로 사용
        return super().forward(x_num, x_cat)

    """ 사전분포 p(z | y): LLM 변수 토큰은 고정, 나머지는 학습 """
    def component_params(self):
        """성분별 (평균, log 분산)  각각 [G, d_z]"""
        mu = torch.where(self.llm_mask, self.llm_mu, self.mu_y)
        logvar = torch.where(self.llm_mask, self.llm_logvar, self.logvar_y)
        return mu, logvar

    def posterior_y(self, mu_z):
        """q(y|x) [B, G]: 성분을 아는 행은 one-hot(코드에 대응하는 성분), unknown(코드 0)인 행만 GMVAE의 q(y|x)"""
        qy = self.q_y(mu_z)
        x_cat = self._x_cat
        if x_cat is None or len(x_cat) != len(mu_z):
            raise RuntimeError("kl() 전에 같은 배치로 forward(x_num, x_cat)를 호출해야 합니다")
        code = x_cat[:, self.llm_column].long().to(self.code_to_component.device)
        component = self.code_to_component[code].to(mu_z.device)     # 평점: 코드-1,  제품: 군집 번호
        known = component >= 0
        onehot = F.one_hot(component.clamp_min(0), self.n_components).to(qy.dtype)
        return torch.where(known[:, None], onehot, qy)

    def kl(self, mu_z, logvar_z):
        """Σ_y q(y|x) KL(q(z|x) || N(μ_y, σ_y²)) + KL(q(y|x) || p(y)). 행별 값의 배치 평균"""
        qy = self.posterior_y(mu_z)
        mu, logvar = mu_z[:, 1:].flatten(1), logvar_z[:, 1:].flatten(1)      # [B, d_z]
        mu_y, logvar_y = self.component_params()

        kl_zy = 0.5 * (logvar_y[None] - logvar[:, None] - 1
                       + (logvar.exp()[:, None] + (mu[:, None] - mu_y[None]) ** 2)
                       / logvar_y.exp()[None]).sum(dim = -1)                 # [B, G]
        log_py = F.log_softmax(self.py_logits, dim = -1)
        kl_y = (qy * (torch.log(qy + 1e-10) - log_py[None])).sum(dim = 1)   # [B]
        return ((qy * kl_zy).sum(dim = 1) + kl_y).mean()

    def sample_z(self, n, y = None):
        """y ~ p(y) (또는 주어진 y: LLM 변수의 범주 코드, 0 제외) → z ~ N(μ_y, σ_y²)  [n, 토큰 수, d_token]
        평점은 코드 c → 성분 c-1 (기존과 같음), 제품은 코드 c → 그 제품의 군집"""
        mu_y, logvar_y = self.component_params()
        if y is None:
            y = torch.multinomial(F.softmax(self.py_logits, dim = -1), n, replacement = True)
        else:
            code = torch.as_tensor(y, device = self.code_to_component.device).long().view(-1).expand(n)
            if (code <= 0).any() or (code >= len(self.code_to_component)).any():
                raise ValueError("y는 LLM 변수의 범주 코드(1 이상)여야 합니다")
            y = self.code_to_component[code].to(mu_y.device)
        z = mu_y[y] + torch.exp(0.5 * logvar_y[y]) * torch.randn_like(mu_y[y])
        return z.view(n, self.n_latent_tokens, self.d_token)
