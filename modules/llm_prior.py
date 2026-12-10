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
        scale = M.var(dim = 0, unbiased = True).mean().sqrt().expand(d)   # 대안: 값 하나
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


# ─────────────────────────────────────────────────────────────────────────────
# 학습용 사전분포 파일: rating별 일부 리뷰 임베딩 → 전처리기 코드 순서의 μ, σ, π
# ─────────────────────────────────────────────────────────────────────────────
def _value_key(value):
    """JSON의 5.0과 전처리기의 5를 같은 범주로 비교하기 위한 키"""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):g}"
    return str(value)


def build_variable_prior(selection_dir, embeddings_dir, prepared_dir, variable = "rating", d_token = 4,
                         sigma = SIGMA, kappa = 0.0, train_only = True):
    """선택 리뷰 임베딩 → 범주형 변수 하나(variable)의 학습용 사전분포 정보 (dict, torch.save로 저장)

    selection_dir   python -m datasets prior select 결과 (selected.jsonl, selection.json)
    embeddings_dir  python -m datasets embed 결과 (selected.jsonl을 임베딩한 것)
    prepared_dir    main.py --prepare-only 결과 (train.npz, preprocessor.joblib, metadata.json)
    train_only      True면 train 리뷰만 평균에 사용 (validation·test 누수 방지)"""
    import json
    import joblib
    from datasets.embeddings import iter_embedding_shards
    from datasets.priors import category_means
    from datasets.raw_data import _records

    selection, prepared = Path(selection_dir), Path(prepared_dir)
    selected_path = selection / "selected.jsonl"
    records = list(_records(selected_path))
    report = json.loads((selection / "selection.json").read_text(encoding = "utf-8"))
    metadata = json.loads((prepared / "metadata.json").read_text(encoding = "utf-8"))
    preprocessor = joblib.load(prepared / "preprocessor.joblib")
    train = np.load(prepared / "train.npz")

    # 1. 임베딩 ↔ 선택 리뷰 대응 확인
    manifest = json.loads((Path(embeddings_dir) / "manifest.json").read_text(encoding = "utf-8"))
    if Path(manifest["source"]).resolve() != selected_path.resolve():
        raise ValueError(f"임베딩이 이 선택 파일로 만들어지지 않았습니다: {manifest['source']}")
    shards = list(iter_embedding_shards(embeddings_dir))
    E = np.concatenate([s["embeddings"] for s in shards])
    ids = np.concatenate([s["source_positions"] for s in shards])
    if len(E) != len(records) or not np.array_equal(ids, [r["review_row_id"] for r in records]):
        raise ValueError("임베딩 행과 선택 리뷰의 ID·순서가 다릅니다")

    # 2. 선택 표본과 전처리 표본이 같은 3만 건인지 확인 (seed, 표본 크기)
    config = metadata["config"]
    if (report["sample_size"], report["seed"]) != (config["sample_size"], config["seed"]):
        raise ValueError(f"선택({report['sample_size']}, seed {report['seed']})과 전처리"
                         f"({config['sample_size']}, seed {config['seed']})의 표본 설정이 다릅니다")

    # 3. 전처리기 코드 순서로 범주 코드 부여 (+ train 행은 train.npz의 코드와 일치하는지 검사)
    if variable not in preprocessor.categorical:
        raise ValueError(f"{variable}은 범주형 변수가 아닙니다: {preprocessor.categorical}")
    column = preprocessor.categorical.index(variable)
    values = list(preprocessor.category_values[variable])
    code_of = {_value_key(v): code for code, v in enumerate(values, start = 1)}
    train_row = {int(p): i for i, p in enumerate(train["row_positions"])}
    keep, codes = [], []
    for k, record in enumerate(records):
        position = int(record["sample_position"])
        if train_only and position not in train_row:
            continue
        code = code_of.get(_value_key(record.get(variable)))
        if code is None:
            raise ValueError(f"{variable} = {record.get(variable)}: 전처리기 범주 목록에 없습니다")
        if position in train_row and int(train["x_cat"][train_row[position], column]) != code:
            raise ValueError(f"표본 위치 {position}: 선택 리뷰와 train.npz의 {variable} 코드가 다릅니다")
        keep.append(k)
        codes.append(code)
    keep, codes = np.array(keep), np.array(codes)[:, None]

    # 4. 범주별 평균 → PCA → 표준화 → μ (CategoryPCAPrior와 같은 계산)
    vectors, _, names, counts = category_means(E[keep], codes, np.arange(len(keep)), [variable],
                                               {variable: values}, kappa)
    prior = CategoryPCAPrior([variable], {variable: values}, d_numerical = 0, d_token = d_token, sigma = sigma)
    prior.fit({variable: dict(zip(names, vectors))})
    means = prior.category_means()[variable].float()                  # [K, d_token], 코드 1..K 순서

    # 5. 생성용 범주 빈도 π: train 전체에서 (unknown 코드 0 제외)
    freq = np.bincount(train["x_cat"][:, column], minlength = len(values) + 1)[1:].astype(np.float64)
    return {
        "variable": variable, "column": column, "values": [str(v) for v in values],
        "d_numerical": int(metadata["num_continuous_features"]), "num_categories": list(metadata["num_categories"]),
        "d_token": int(d_token), "sigma": float(sigma), "kappa": float(kappa), "train_only": bool(train_only),
        "means": means, "frequencies": torch.tensor(freq / freq.sum(), dtype = torch.float32),
        "counts": [int(c) for c in counts], "summary": prior.summary(),
        "selection_dir": str(selection.resolve()), "embeddings_dir": str(Path(embeddings_dir).resolve()),
    }


def build_product_cluster_prior(selection_dir, clustering_dir, sigma=SIGMA):
    """Fixed uniform product centroids and Train-frequency mixture weights.

    This is a separate schema from the legacy rating/category prior. All cluster
    assignments (including reassigned noise) are frozen; no embedding/PCA/HDBSCAN
    refit occurs. A single translation/scalar preserves relative center geometry.
    평점 경로(CategoryPCAPrior.fit)와 같은 규칙:
      sigma는 표준편차 (기본 0.25 → 분산 0.0625)
      중심화는 군집마다 같은 비중, 크기 조정은 열별 불편분산 평균의 제곱근 (값 하나)
    """
    import json
    import joblib
    from datasets.priors import digest
    from datasets.raw_data import _records

    if isinstance(sigma, (bool, np.bool_)) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Product prior sigma (standard deviation) must be finite and positive")
    variance = float(sigma) ** 2
    selection, clustering = Path(selection_dir), Path(clustering_dir)
    prepared = selection / "prepared"
    source = json.loads((clustering / "clustering.json").read_text(encoding="utf-8"))
    selection_report = json.loads((selection / "selection.json").read_text(encoding="utf-8"))
    products_path = selection / "products.jsonl"
    if (digest(products_path) != source["products_sha256"] or
            source["products_sha256"] != selection_report["products_sha256"] or
            digest(prepared / "train.npz") != source["train_split_sha256"]):
        raise ValueError("Clustering belongs to a different product selection or Train split")
    products = list(_records(products_path))
    product_ids = [p["parent_asin"] for p in products]
    n, G, d = len(products), int(source["clusters"]), int(source["pca_dim"])
    if n != source["products"] or len(set(product_ids)) != n or G < 2:
        raise ValueError("A product prior requires unique products and at least two clusters")
    with np.load(clustering / "pca_products.npz", allow_pickle=False) as data:
        if data["product_ids"].tolist() != product_ids:
            raise ValueError("PCA products and selected products are not aligned")
        U = data["vectors"].astype(np.float64)
    with np.load(clustering / "cluster_assignments.npz", allow_pickle=False) as data:
        if data["product_ids"].tolist() != product_ids:
            raise ValueError("Cluster products and selected products are not aligned")
        labels = data["labels"].copy()
        saved_mapping = data["code_to_cluster"].copy()
        saved_train_counts = data["train_counts"].copy()
        saved_centers = data["final_unweighted_centers"].copy()
    if (U.shape != (n, d) or not np.isfinite(U).all() or labels.shape != (n,) or
            not np.issubdtype(labels.dtype, np.integer) or
            set(labels.tolist()) != set(range(G))):
        raise ValueError("Invalid PCA vectors or final cluster assignments")
    metadata = json.loads((prepared / "metadata.json").read_text(encoding="utf-8"))
    processor = joblib.load(prepared / "preprocessor.joblib")
    column = processor.categorical.index("parent_asin")
    vocabulary = list(processor.category_values["parent_asin"])
    if (set(vocabulary) != set(product_ids) or len(vocabulary) != n or
            list(metadata["categorical_features"]) != processor.categorical or
            list(metadata["num_categories"]) != processor.num_categories or
            metadata["num_continuous_features"] != len(processor.continuous)):
        raise ValueError("Product prior schema differs from the prepared training schema")
    with np.load(prepared / "train.npz", allow_pickle=False) as train:
        codes = train["x_cat"][:, column]
        if (codes <= 0).any() or (codes > n).any():
            raise ValueError("Invalid product code in Train")
        by_code = np.bincount(codes, minlength=n + 1)[1:]
    count_of = dict(zip(vocabulary, by_code.tolist()))
    counts = np.array([count_of[key] for key in product_ids], dtype=np.int64)
    if ((counts < 1).any() or not np.array_equal(counts, saved_train_counts) or
            counts.tolist() != [p["train_review_count"] for p in products]):
        raise ValueError("Clustering Train review counts no longer match the selected products")
    group_of = dict(zip(product_ids, labels.tolist()))
    mapping = np.array([-1] + [group_of[key] for key in vocabulary], dtype=np.int64)
    if not np.array_equal(mapping, saved_mapping):
        raise ValueError("Product-code-to-cluster mapping differs from the frozen clustering")

    # Products contribute equally WITHIN each centroid, including reassigned ones.
    raw_means = np.stack([U[labels == g].mean(0) for g in range(G)])
    if saved_centers.shape != raw_means.shape or not np.allclose(saved_centers, raw_means, atol=1e-6):
        raise ValueError("Saved cluster centroids differ from the final product assignments")
    product_counts = np.bincount(labels, minlength=G)
    train_counts = np.array([counts[labels == g].sum() for g in range(G)], dtype=np.int64)
    frequencies = train_counts / train_counts.sum()
    # 평점 경로와 같은 정규화: 군집(범주)마다 같은 비중으로 중심화 → 열별 불편분산의 평균이 1이 되게 값 하나로 나눔
    offset = raw_means.mean(0)
    scale2 = float(raw_means.var(0, ddof=1).mean())
    if not math.isfinite(scale2) or scale2 <= 1e-12:
        raise ValueError("Cluster centers have degenerate geometry; common scaling is undefined")
    scale = math.sqrt(scale2)
    means = (raw_means - offset) / scale
    if (not np.isfinite(means).all() or
            not np.allclose(means.mean(0), 0, atol=1e-8) or
            not np.isclose(means.var(0, ddof=1).mean(), 1.)):
        raise RuntimeError("Product prior normalization failed")
    return dict(
        prior_type="product_cluster", schema_version=1, center_weighting="uniform",
        variable="parent_asin", column=column, product_values=[str(v) for v in vocabulary],
        categorical_features=list(processor.categorical),
        num_categories=list(processor.num_categories), d_numerical=len(processor.continuous),
        d_token=d, n_components=G, product_token_index=len(processor.continuous) + column,
        cluster_ids=list(range(G)), means=torch.tensor(means, dtype=torch.float32),
        raw_means=torch.tensor(raw_means, dtype=torch.float32),
        variance=float(variance), std=math.sqrt(variance), log_variance=math.log(variance),
        frequencies=torch.tensor(frequencies, dtype=torch.float32),
        mixture_weighting="train_review_count", centers_fixed=True, variance_fixed=True,
        mixture_weights_fixed=True, code_to_cluster=torch.tensor(mapping, dtype=torch.long),
        cluster_product_counts=torch.tensor(product_counts, dtype=torch.long),
        cluster_train_counts=torch.tensor(train_counts, dtype=torch.long),
        normalization=dict(method="cluster-centered (equal weight per cluster); scalar sqrt of mean unbiased "
                                  "column variance (same as rating CategoryPCAPrior)",
                           offset=torch.tensor(offset, dtype=torch.float32), scale=scale),
        train_only=True, mock_embeddings=bool(source["mock_embeddings"]),
        source_original_noise_products=int(source["original_noise_products"]),
        provenance=dict(products_sha256=source["products_sha256"],
                        train_split_sha256=source["train_split_sha256"],
                        clustering_sha256=digest(clustering / "clustering.json"),
                        assignments_sha256=digest(clustering / "cluster_assignments.npz"),
                        pca_products_sha256=digest(clustering / "pca_products.npz")))


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description = "rating별 선택 리뷰 임베딩 → 학습용 LLM 사전분포 파일")
    parser.add_argument("--selection-dir", required = True)
    parser.add_argument("--embeddings-dir", required = True)
    parser.add_argument("--prepared-dir", default = "datasets/data/prepared")
    parser.add_argument("--variable", default = "rating")
    parser.add_argument("--d-token", type = int, default = 4, help = "VAE의 --d-token과 같아야 함")
    parser.add_argument("--sigma", type = float, default = SIGMA)
    parser.add_argument("--kappa", type = float, default = 0.0, help = "축소 추정 강도 (0 = 사용 안 함)")
    parser.add_argument("--include-non-train", action = "store_true", help = "validation·test 리뷰도 평균에 사용 (탐색용)")
    parser.add_argument("--output", default = None, help = "기본: <prepared-dir>/llm_<variable>_prior.pt")
    args = parser.parse_args()

    info = build_variable_prior(args.selection_dir, args.embeddings_dir, args.prepared_dir, args.variable,
                                args.d_token, args.sigma, args.kappa, train_only = not args.include_non_train)
    output = Path(args.output) if args.output else Path(args.prepared_dir) / f"llm_{args.variable}_prior.pt"
    torch.save(info, output)
    print(f"{args.variable}: 범주 {len(info['values'])}개, 평균에 쓴 리뷰 {sum(info['counts'])}건 "
          f"(train만: {info['train_only']}), σ = {info['sigma']}")
    for value, count, mu, pi in zip(info["values"], info["counts"], info["means"].tolist(), info["frequencies"].tolist()):
        print(f"  코드 {info['values'].index(value) + 1} = {value:>6s}  리뷰 {count:5d}  π {pi:.3f}  μ {[round(x, 3) for x in mu]}")
    print(json.dumps(info["summary"], ensure_ascii = False))
    print(f"저장: {output}")


if __name__ == "__main__":
    main()
