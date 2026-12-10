"""
LLM-embedding priors for categorical tokens.
Category embeddings E [K, p] are centered, projected onto the top d_token principal axes (SVD),
and divided by one common scale so that the mean column variance is 1. Each category token gets
the prior N(M_k, sigma^2 I) with sigma = 0.25; continuous tokens and the unknown code 0 use N(0, I).
Token order follows the Tokenizer: [CLS] + continuous tokens + categorical tokens.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SIGMA = 0.25    # standard deviation of the category token prior


def load_category_embeddings(path):
    """.npz (embeddings [K, p], variables [K], values [K]) -> {variable: {value: vector}}"""
    with np.load(Path(path), allow_pickle = False) as data:
        embeddings, variables, values = data["embeddings"], data["variables"], data["values"]
    if not (len(embeddings) == len(variables) == len(values)):
        raise ValueError("embeddings, variables and values have different lengths")
    out = {}
    for vector, variable, value in zip(embeddings, variables, values):
        table = out.setdefault(str(variable), {})
        if str(value) in table:
            raise ValueError(f"Duplicate category embedding: {variable} = {value}")
        table[str(value)] = vector
    return out


class CategoryPCAPrior(nn.Module):
    """Per-category prior with PCA-projected embedding means and a fixed standard deviation (no trainable parameters)"""

    def __init__(self, categorical_features, category_values, d_numerical, d_token, sigma = SIGMA):
        super().__init__()
        self.categorical_features = list(categorical_features)
        # Codes 1..K_j map to category values; code 0 is unknown
        self.category_values = {col: [str(v) for v in category_values[col]] for col in self.categorical_features}
        self.num_categories = [len(self.category_values[col]) + 1 for col in self.categorical_features]
        self.d_numerical, self.d_token = d_numerical, d_token
        offsets = torch.tensor([0] + self.num_categories[:-1], dtype = torch.long).cumsum(0)
        self.register_buffer("category_offsets", offsets)
        self.register_buffer("sigma", torch.tensor(float(sigma)))
        total = sum(self.num_categories)
        self.register_buffer("prior_mu", torch.zeros(total, d_token))
        self.register_buffer("prior_std", torch.ones(total, d_token))
        self.register_buffer("embedding_mean", torch.empty(0))          # [p]
        self.register_buffer("projection", torch.empty(0))              # [p, d]
        self.register_buffer("scale", torch.empty(0))                   # [d]
        self.register_buffer("singular_values", torch.empty(0))
        self.register_buffer("fitted", torch.tensor(False))

    @classmethod
    def from_preprocessor(cls, preprocessor, d_token, sigma = SIGMA):
        return cls(preprocessor.categorical, preprocessor.category_values, len(preprocessor.continuous), d_token, sigma)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Resize empty buffers so that a fitted state_dict can be loaded
        for name in ("embedding_mean", "projection", "scale", "singular_values"):
            if prefix + name in state_dict:
                setattr(self, name, torch.empty_like(state_dict[prefix + name]))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def align(self, category_embeddings):
        """Stack embeddings in preprocessor code order -> E [K, p] and (variable, code) per row"""
        rows, index = [], []
        for col in self.categorical_features:
            if col not in category_embeddings:
                raise ValueError(f"No embeddings for categorical variable {col}")
            table = {str(k): v for k, v in category_embeddings[col].items()}
            missing = [v for v in self.category_values[col] if v not in table]
            if missing:
                raise ValueError(f"{col}: no embeddings for train categories {missing}")
            for code, value in enumerate(self.category_values[col], start = 1):
                rows.append(np.asarray(table[value], dtype = np.float64))
                index.append((col, code))
        dims = {len(r) for r in rows}
        if len(dims) != 1:
            raise ValueError(f"Embedding dimensions differ across categories: {sorted(dims)}")
        E = torch.tensor(np.stack(rows))
        if not torch.isfinite(E).all():
            raise ValueError("Embeddings contain NaN or inf")
        return E, index

    @torch.no_grad()
    def fit(self, category_embeddings):
        """Center -> SVD -> project onto top d axes -> divide by a common scale"""
        E, index = self.align(category_embeddings)
        K, p = E.shape
        d = self.d_token
        if d > min(K - 1, p):
            raise ValueError(f"d_token ({d}) must be at most min(number of categories - 1 = {K - 1}, embedding dim {p})")

        mean = E.mean(dim = 0)
        Ec = E - mean
        _, s, vh = torch.linalg.svd(Ec, full_matrices = False)
        W = vh[:d].T                                                     # [p, d]
        # Fix the sign of each axis so that its largest-magnitude entry is positive
        signs = torch.sign(W.gather(0, W.abs().argmax(dim = 0, keepdim = True)))
        W = W * signs
        M = Ec @ W                                                       # [K, d]
        scale = M.var(dim = 0, unbiased = True).mean().sqrt().expand(d)   # one common scale
        if (scale <= 0).any():
            raise ValueError("Projected embeddings have zero variance (identical category embeddings)")
        M = M / scale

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
            raise RuntimeError("Call fit(category_embeddings) first")

    def category_means(self):
        """{variable: [K_j, d]} for codes 1..K_j"""
        self._check_fitted()
        return {col: self.prior_mu[self.category_offsets[j] + 1: self.category_offsets[j] + self.num_categories[j]]
                for j, col in enumerate(self.categorical_features)}

    def prior_params(self, x_cat):
        """Prior (mean, std) [B, d_numerical + n_cat, d_token]; (0, 1) for continuous tokens and code 0"""
        self._check_fitted()
        x_cat = x_cat.long()
        if x_cat.ndim != 2 or x_cat.shape[1] != len(self.categorical_features):
            raise ValueError(f"x_cat must have shape [B, {len(self.categorical_features)}] (got {tuple(x_cat.shape)})")
        if (x_cat < 0).any() or (x_cat >= torch.tensor(self.num_categories, device = x_cat.device)).any():
            raise ValueError("Category code out of range")
        idx = x_cat + self.category_offsets[None]
        B = len(x_cat)
        mu = torch.cat([self.prior_mu.new_zeros(B, self.d_numerical, self.d_token), self.prior_mu[idx]], dim = 1)
        std = torch.cat([self.prior_std.new_ones(B, self.d_numerical, self.d_token), self.prior_std[idx]], dim = 1)
        return mu, std

    def kl(self, mu_z, logvar_z, x_cat):
        """KL(q(z|x) || p(z|x_cat)), excluding [CLS]"""
        mu, logvar = mu_z[:, 1:], logvar_z[:, 1:]
        mu_p, std_p = self.prior_params(x_cat)
        if mu.shape != mu_p.shape:
            raise ValueError(f"Latent shape {tuple(mu.shape)} differs from prior shape {tuple(mu_p.shape)}")
        var_p = std_p.pow(2)
        kl = 0.5 * (torch.log(var_p) - logvar - 1 + (logvar.exp() + (mu - mu_p).pow(2)) / var_p)
        return kl.sum(dim = (1, 2)).mean()

    def log_prob(self, z, x_cat):
        """log p(z | x_cat) [B], z excludes [CLS]"""
        mu_p, std_p = self.prior_params(x_cat)
        return (-0.5 * ((z - mu_p) / std_p).pow(2) - torch.log(std_p) - 0.5 * math.log(2 * math.pi)).sum(dim = (1, 2))

    @torch.no_grad()
    def sample_z(self, x_cat, generator = None):
        mu_p, std_p = self.prior_params(x_cat)
        noise = torch.randn(mu_p.shape, generator = generator, dtype = mu_p.dtype).to(mu_p.device)
        return mu_p + std_p * noise

    def variable_variances(self):
        """(1/d) tr Cov(M_j) per variable (reference only)"""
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


#%%
def _value_key(value):
    """Comparison key so that 5.0 (JSON) and 5 (preprocessor) match"""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):g}"
    return str(value)


def build_variable_prior(selection_dir, embeddings_dir, prepared_dir, variable = "rating", d_token = 4,
                         sigma = SIGMA, kappa = 0.0, train_only = True):
    """Selected review embeddings -> training prior for one categorical variable

    selection_dir   output of python -m datasets prior select
    embeddings_dir  output of python -m datasets embed on selected.jsonl
    prepared_dir    output of main.py --prepare-only
    train_only      use train reviews only"""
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

    # 1. Check that embeddings match the selected reviews
    manifest = json.loads((Path(embeddings_dir) / "manifest.json").read_text(encoding = "utf-8"))
    if Path(manifest["source"]).resolve() != selected_path.resolve():
        raise ValueError(f"Embeddings were not built from this selection: {manifest['source']}")
    shards = list(iter_embedding_shards(embeddings_dir))
    E = np.concatenate([s["embeddings"] for s in shards])
    ids = np.concatenate([s["source_positions"] for s in shards])
    if len(E) != len(records) or not np.array_equal(ids, [r["review_row_id"] for r in records]):
        raise ValueError("Embedding rows and selected reviews differ in ID or order")

    # 2. Check that selection and preprocessing use the same sample (size, seed)
    config = metadata["config"]
    if (report["sample_size"], report["seed"]) != (config["sample_size"], config["seed"]):
        raise ValueError(f"Selection ({report['sample_size']}, seed {report['seed']}) and preprocessing"
                         f" ({config['sample_size']}, seed {config['seed']}) use different samples")

    # 3. Assign preprocessor codes and check them against train.npz
    if variable not in preprocessor.categorical:
        raise ValueError(f"{variable} is not categorical: {preprocessor.categorical}")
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
            raise ValueError(f"{variable} = {record.get(variable)}: not in the preprocessor categories")
        if position in train_row and int(train["x_cat"][train_row[position], column]) != code:
            raise ValueError(f"Sample position {position}: {variable} code differs from train.npz")
        keep.append(k)
        codes.append(code)
    keep, codes = np.array(keep), np.array(codes)[:, None]

    # 4. Category means -> PCA -> scaling
    vectors, _, names, counts = category_means(E[keep], codes, np.arange(len(keep)), [variable],
                                               {variable: values}, kappa)
    prior = CategoryPCAPrior([variable], {variable: values}, d_numerical = 0, d_token = d_token, sigma = sigma)
    prior.fit({variable: dict(zip(names, vectors))})
    means = prior.category_means()[variable].float()                  # [K, d_token]

    # 5. Mixture weights from train frequencies (excluding code 0)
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
    refit occurs. A single translation/scalar preserves relative center geometry,
    using the same normalization as CategoryPCAPrior.fit. sigma is a standard deviation.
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
    # Equal-weight centering, then one scalar so that the mean unbiased column variance is 1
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
    parser = argparse.ArgumentParser(description = "Build an LLM prior file from selected review embeddings")
    parser.add_argument("--selection-dir", required = True)
    parser.add_argument("--embeddings-dir", required = True)
    parser.add_argument("--prepared-dir", default = "datasets/data/prepared")
    parser.add_argument("--variable", default = "rating")
    parser.add_argument("--d-token", type = int, default = 4, help = "must match the VAE --d-token")
    parser.add_argument("--sigma", type = float, default = SIGMA)
    parser.add_argument("--kappa", type = float, default = 0.0, help = "shrinkage strength (0 = off)")
    parser.add_argument("--include-non-train", action = "store_true", help = "also use validation/test reviews (exploratory)")
    parser.add_argument("--output", default = None, help = "default: <prepared-dir>/llm_<variable>_prior.pt")
    args = parser.parse_args()

    info = build_variable_prior(args.selection_dir, args.embeddings_dir, args.prepared_dir, args.variable,
                                args.d_token, args.sigma, args.kappa, train_only = not args.include_non_train)
    output = Path(args.output) if args.output else Path(args.prepared_dir) / f"llm_{args.variable}_prior.pt"
    torch.save(info, output)
    print(f"{args.variable}: {len(info['values'])} categories, {sum(info['counts'])} reviews "
          f"(train only: {info['train_only']}), sigma = {info['sigma']}")
    for value, count, mu, pi in zip(info["values"], info["counts"], info["means"].tolist(), info["frequencies"].tolist()):
        print(f"  code {info['values'].index(value) + 1} = {value:>6s}  reviews {count:5d}  pi {pi:.3f}  mu {[round(x, 3) for x in mu]}")
    print(json.dumps(info["summary"], ensure_ascii = False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
