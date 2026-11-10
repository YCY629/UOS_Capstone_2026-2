"""
Hybrid LLM 사전작업: 범주값 LLM 임베딩 → PCA(SVD) → 표준화 → 범주별 Gaussian 사전분포

  입력      E ∈ R^{K × p}        범주값 하나당 LLM 임베딩 한 행 (K: 모든 범주형 변수의 범주 수 합, p: 임베딩 차원)
  중심화    E_c = E − ē           ē: K개 범주 임베딩의 평균
  PCA(SVD)  E_c = U Σ Vᵀ,  W = V[:, :d] ∈ R^{p × d}     d = d_token (VAE 토큰 하나의 차원)
  투영      M = E_c W ∈ R^{K × d}                        (칠판의 W·E)
  표준화    M ← M / std(M, 열별)   →  열마다 분산 1, (1/d)·tr Cov(M) = 1
  사전분포  변수 j의 값이 범주 k인 행:  z_j ~ N(M_{j,k}, σ² I),  σ = 0.25 (고정)
            연속 변수 토큰, unknown 범주(코드 0):  z ~ N(0, I)
            [CLS] 토큰은 디코더가 쓰지 않으므로 KL에서 제외 (기존 Model_VAE.kl과 같음)

VAE 잠재변수와의 대응 (modules/gaussian_vae.py의 Tokenizer 순서)
  mu_z: [B, 1 + d_numerical + n_categorical, d_token] = [CLS] + 연속 변수 토큰 + 범주 변수 토큰

범주 코드 정렬
  M의 행은 전처리기(preprocessor.joblib)의 범주 코드 순서를 따른다: 변수 j의 코드 k(1..K_j)는
  preprocessor.category_values[j][k-1]. 코드 0(unknown)은 학습에 없던 범주 자리라 N(0, I)를 쓴다.
  범주 목록은 train split에서 정해진 것이므로 validation·test의 정보가 들어가지 않는다.
  범주값 '이름'을 임베딩하므로 행(리뷰) 데이터는 PCA에 쓰이지 않는다.

입력 임베딩 형식 (LLM 추론은 이 모듈에서 하지 않음)
  .npz 파일: embeddings float [K, p], variables str [K], values str [K]
            (values는 범주값을 문자열로 쓴 것: 5 → "5", True → "True", "All Beauty")
  또는 dict: {변수 이름: {범주값: 벡터 [p]}}

사용 예
  raw = load_category_embeddings("datasets/data/category_embeddings.npz")
  prior = CategoryPCAPrior.from_preprocessor(joblib.load(".../preprocessor.joblib"), d_token = 4).fit(raw)
  kl = prior.kl(mu_z, logvar_z, x_cat)          # mu_z, logvar_z: 인코더 출력 그대로 ([CLS] 포함)
  z  = prior.sample_z(x_cat)                    # 주어진 범주 코드에 대한 z ~ p(z | x_cat)  [B, 토큰 수, d_token]

다음 단계 (연구원님 계획): σ를 변수별 분산 σ_j² = (1/d)·tr Cov(M_j)로 바꾼다.
  variable_variances()가 이 값을 미리 계산해 보여준다 (지금은 사전분포에 쓰지 않음).
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SIGMA = 0.25    # 범주 토큰 사전분포의 표준편차 (고정)


def load_category_embeddings(path):
    """.npz (embeddings [K, p], variables [K], values [K]) → {변수: {범주값 문자열: 벡터}}"""
    with np.load(Path(path), allow_pickle = False) as data:
        embeddings, variables, values = data["embeddings"], data["variables"], data["values"]
    if not (len(embeddings) == len(variables) == len(values)):
        raise ValueError("embeddings, variables, values의 행 수가 다릅니다")
    out = {}
    for vector, variable, value in zip(embeddings, variables, values):
        table = out.setdefault(str(variable), {})
        if str(value) in table:
            raise ValueError(f"중복된 범주 임베딩: {variable} = {value}")
        table[str(value)] = vector
    return out


class CategoryPCAPrior(nn.Module):
    """범주값 임베딩의 PCA 투영(표준화)을 평균으로, σ = 0.25를 표준편차로 하는 범주별 사전분포

    PCA 결과는 buffer라 state_dict로 저장·복원되고 학습 중에 바뀌지 않는다 (학습 파라미터 없음)."""

    def __init__(self, categorical_features, category_values, d_numerical, d_token, sigma = SIGMA):
        super().__init__()
        self.categorical_features = list(categorical_features)
        # 범주 코드 k(1..K_j) ↔ 범주값. 코드 0은 unknown
        self.category_values = {col: [str(v) for v in category_values[col]] for col in self.categorical_features}
        self.num_categories = [len(self.category_values[col]) + 1 for col in self.categorical_features]   # 코드 0 포함
        self.d_numerical, self.d_token = d_numerical, d_token
        offsets = torch.tensor([0] + self.num_categories[:-1], dtype = torch.long).cumsum(0)
        self.register_buffer("category_offsets", offsets)               # 변수별 시작 위치 (Tokenizer와 같은 방식)
        self.register_buffer("sigma", torch.tensor(float(sigma)))
        total = sum(self.num_categories)
        self.register_buffer("prior_mu", torch.zeros(total, d_token))   # 코드 0 행은 0 (N(0, I)의 평균)
        self.register_buffer("prior_std", torch.ones(total, d_token))   # 코드 0 행은 1, 나머지는 σ
        self.register_buffer("embedding_mean", torch.empty(0))          # ē  [p]
        self.register_buffer("projection", torch.empty(0))              # W  [p, d]
        self.register_buffer("scale", torch.empty(0))                   # 표준화에 쓴 열별 표준편차 [d]
        self.register_buffer("singular_values", torch.empty(0))
        self.register_buffer("fitted", torch.tensor(False))

    @classmethod
    def from_preprocessor(cls, preprocessor, d_token, sigma = SIGMA):
        """전처리기(train에서 fit)의 범주 목록·코드 순서를 그대로 사용"""
        return cls(preprocessor.categorical, preprocessor.category_values, len(preprocessor.continuous), d_token, sigma)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # 빈 buffer로 만든 객체에 fit된 state_dict를 불러올 수 있도록 모양을 맞춘다
        for name in ("embedding_mean", "projection", "scale", "singular_values"):
            if prefix + name in state_dict:
                setattr(self, name, torch.empty_like(state_dict[prefix + name]))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def align(self, category_embeddings):
        """{변수: {범주값: 벡터}} → 전처리기 코드 순서로 쌓은 E [K, p]와 각 행의 (변수, 코드)"""
        rows, index = [], []
        for col in self.categorical_features:
            if col not in category_embeddings:
                raise ValueError(f"범주형 변수 {col}의 임베딩이 없습니다")
            table = {str(k): v for k, v in category_embeddings[col].items()}
            missing = [v for v in self.category_values[col] if v not in table]
            if missing:
                raise ValueError(f"{col}: 학습 데이터의 범주 {missing}에 대한 임베딩이 없습니다")
            for code, value in enumerate(self.category_values[col], start = 1):
                rows.append(np.asarray(table[value], dtype = np.float64))
                index.append((col, code))
        dims = {len(r) for r in rows}
        if len(dims) != 1:
            raise ValueError(f"임베딩 차원이 범주마다 다릅니다: {sorted(dims)}")
        E = torch.tensor(np.stack(rows))
        if not torch.isfinite(E).all():
            raise ValueError("임베딩에 NaN 또는 inf가 있습니다")
        return E, index

    @torch.no_grad()
    def fit(self, category_embeddings):
        """E [K, p] → 중심화 → SVD → W [p, d] → M = E_c W → 열별 표준화 → 범주별 사전분포 평균"""
        E, index = self.align(category_embeddings)
        K, p = E.shape
        d = self.d_token
        if d > min(K - 1, p):
            raise ValueError(f"d_token({d})은 min(범주 수 − 1 = {K - 1}, 임베딩 차원 {p}) 이하여야 합니다")

        mean = E.mean(dim = 0)
        Ec = E - mean                                                    # 중심화
        _, s, vh = torch.linalg.svd(Ec, full_matrices = False)          # E_c = U Σ Vᵀ
        W = vh[:d].T                                                     # 상위 d개 주성분 축 [p, d]
        # 주성분 부호는 임의적이므로, 각 축에서 절댓값이 가장 큰 성분이 양수가 되도록 고정 (재현성)
        signs = torch.sign(W.gather(0, W.abs().argmax(dim = 0, keepdim = True)))
        W = W * signs
        M = Ec @ W                                                       # 투영 [K, d]
        scale = M.std(dim = 0, unbiased = True)                          # 열별 표준편차
        if (scale <= 0).any():
            raise ValueError("투영 결과의 분산이 0인 축이 있습니다 (범주 임베딩이 서로 같음)")
        M = M / scale                                                    # 표준화: 열마다 분산 1

        dtype = torch.get_default_dtype()
        for row, (col, code) in zip(M.to(dtype), index):
            j = self.categorical_features.index(col)
            self.prior_mu[self.category_offsets[j] + code] = row
            self.prior_std[self.category_offsets[j] + code] = self.sigma
        self.embedding_mean, self.projection = mean.to(dtype), W.to(dtype)
        self.scale, self.singular_values = scale.to(dtype), s.to(dtype)
        self.fitted.fill_(True)
        return self

    def _check_fitted(self):
        if not bool(self.fitted):
            raise RuntimeError("fit(category_embeddings)를 먼저 호출하세요")

    def category_means(self):
        """변수별 M_j  {변수: [K_j, d]} (코드 1..K_j, unknown 제외)"""
        self._check_fitted()
        return {col: self.prior_mu[self.category_offsets[j] + 1: self.category_offsets[j] + self.num_categories[j]]
                for j, col in enumerate(self.categorical_features)}

    def prior_params(self, x_cat):
        """범주 코드 x_cat [B, n_cat] → 사전분포의 (평균, 표준편차), 모양 [B, d_numerical + n_cat, d_token]
        연속 변수 토큰은 (0, 1), 범주 토큰은 코드에 따라 (M_{j,k}, σ) 또는 unknown이면 (0, 1)"""
        self._check_fitted()
        x_cat = x_cat.long()
        if x_cat.ndim != 2 or x_cat.shape[1] != len(self.categorical_features):
            raise ValueError(f"x_cat은 [B, {len(self.categorical_features)}]이어야 합니다 (받은 모양: {tuple(x_cat.shape)})")
        if (x_cat < 0).any() or (x_cat >= torch.tensor(self.num_categories, device = x_cat.device)).any():
            raise ValueError("범주 코드가 범위를 벗어났습니다")
        idx = x_cat + self.category_offsets[None]
        B = len(x_cat)
        mu = torch.cat([self.prior_mu.new_zeros(B, self.d_numerical, self.d_token), self.prior_mu[idx]], dim = 1)
        std = torch.cat([self.prior_std.new_ones(B, self.d_numerical, self.d_token), self.prior_std[idx]], dim = 1)
        return mu, std

    def kl(self, mu_z, logvar_z, x_cat):
        """KL(q(z|x) || p(z|x_cat)). 토큰·차원 합의 배치 평균 (Model_VAE.kl과 같은 형식)
        mu_z, logvar_z: 인코더 출력 [B, 1 + 토큰 수, d_token] ([CLS]는 여기서 제외)"""
        mu, logvar = mu_z[:, 1:], logvar_z[:, 1:]
        mu_p, std_p = self.prior_params(x_cat)
        if mu.shape != mu_p.shape:
            raise ValueError(f"잠재변수 모양 {tuple(mu.shape)}과 사전분포 모양 {tuple(mu_p.shape)}이 다릅니다")
        var_p = std_p.pow(2)
        kl = 0.5 * (torch.log(var_p) - logvar - 1 + (logvar.exp() + (mu - mu_p).pow(2)) / var_p)
        return kl.sum(dim = (1, 2)).mean()

    def log_prob(self, z, x_cat):
        """log p(z | x_cat)  [B]   z: [B, 토큰 수, d_token] ([CLS] 제외)"""
        mu_p, std_p = self.prior_params(x_cat)
        return (-0.5 * ((z - mu_p) / std_p).pow(2) - torch.log(std_p) - 0.5 * math.log(2 * math.pi)).sum(dim = (1, 2))

    @torch.no_grad()
    def sample_z(self, x_cat, generator = None):
        """z ~ p(z | x_cat)  [B, 토큰 수, d_token] ([CLS] 제외, Model_VAE.sample_z와 같은 모양)"""
        mu_p, std_p = self.prior_params(x_cat)
        noise = torch.randn(mu_p.shape, generator = generator, dtype = mu_p.dtype).to(mu_p.device)
        return mu_p + std_p * noise

    def variable_variances(self):
        """다음 단계(B. 변수별 분산)용 참고값: σ_j² = (1/d)·tr Cov(M_j). 지금은 사전분포에 쓰지 않음"""
        out = {}
        for col, Mj in self.category_means().items():
            out[col] = float(torch.var(Mj, dim = 0, unbiased = True).mean()) if len(Mj) > 1 else float("nan")
        return out

    def summary(self):
        self._check_fitted()
        total_var = self.singular_values.pow(2)
        return {"n_categories": int(sum(self.num_categories) - len(self.num_categories)),
                "embedding_dim": int(self.embedding_mean.numel()), "d_token": self.d_token, "sigma": float(self.sigma),
                "explained_variance_ratio": float(total_var[:self.d_token].sum() / total_var.sum()),
                "mean_trace_cov_M": float(torch.cat(list(self.category_means().values())).var(dim = 0).mean()),
                "variable_variances": self.variable_variances()}
