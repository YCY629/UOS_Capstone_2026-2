"""Prior preparation: category aggregation and rating-specific selection.

Commands: python -m datasets categories ... / python -m datasets prior ...
Distribution math and training-time KL/sampling live in modules.llm_prior.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

from datasets.embeddings import build_embeddings, iter_embedding_shards, iter_reviews
from datasets.raw_data import _resolve_path, _records
def reservoir_positions(total, sample_size, seed):
    """load_raw_data / iter_reviews와 같은 reservoir 표본의 원본 위치 (순서 포함)"""
    rng, sample = random.Random(seed), []
    for count in range(1, total + 1):
        if len(sample) < sample_size:
            sample.append(count - 1)
        else:
            index = rng.randrange(count)
            if index < sample_size:
                sample[index] = count - 1
    return np.array(sample, dtype = np.int64)


def category_means(review_embeddings, x_cat, row_positions, categorical_features, category_values, kappa = 0.0):
    """train 리뷰의 범주별 평균 임베딩

    review_embeddings  [N, p]       표본 전체 리뷰 임베딩 (행 = 표본 위치)
    x_cat              [N_train, J] train 범주 코드 (0 = unknown, c = category_values[col][c - 1])
    row_positions      [N_train]    train 행의 표본 위치
    반환 (vectors [K, p], variables [K], values [K], counts [K])  K = Σ_j 범주 수 (unknown 제외)"""
    E, x_cat, row_positions = np.asarray(review_embeddings), np.asarray(x_cat), np.asarray(row_positions)
    if kappa < 0:
        raise ValueError("kappa는 0 이상이어야 합니다")
    if x_cat.ndim != 2 or x_cat.shape != (len(row_positions), len(categorical_features)):
        raise ValueError(f"x_cat 모양 {x_cat.shape}이 (train 행 수 {len(row_positions)}, 범주형 변수 수 "
                         f"{len(categorical_features)})와 다릅니다")
    if row_positions.min() < 0 or row_positions.max() >= len(E) or len(np.unique(row_positions)) != len(row_positions):
        raise ValueError("row_positions가 임베딩 행 범위를 벗어나거나 중복됩니다")
    E_train = E[row_positions].astype(np.float64)
    overall = E_train.mean(0)
    vectors, variables, values, counts = [], [], [], []
    for j, col in enumerate(categorical_features):
        for code, value in enumerate(category_values[col], start = 1):
            mask = x_cat[:, j] == code
            n = int(mask.sum())
            if n == 0:
                raise ValueError(f"{col} = {value}: train에 해당 리뷰가 없습니다")
            mean = E_train[mask].mean(0)
            vectors.append((n * mean + kappa * overall) / (n + kappa))
            variables.append(col)
            values.append(str(value))
            counts.append(n)
    return np.stack(vectors).astype(np.float32), np.array(variables), np.array(values), np.array(counts, dtype = np.int64)


def category_main():
    parser = argparse.ArgumentParser(description="기존 전처리 train 리뷰의 범주별 평균 임베딩 생성")
    parser.add_argument("--embeddings-dir", required = True, help = "embed 출력 폴더 (manifest.json 포함)")
    parser.add_argument("--prepared-dir", default = "datasets/data/prepared")
    parser.add_argument("--kappa", type = float, default = 0.0, help = "축소 추정 강도 κ (0 = 사용 안 함)")
    parser.add_argument("--output", default = None, help = "기본: <prepared-dir>/category_embeddings.npz")
    args = parser.parse_args()

    import joblib                                   # 전처리기(sklearn 포함)를 불러올 때만 필요

    prepared = Path(args.prepared_dir)
    metadata = json.loads((prepared / "metadata.json").read_text(encoding = "utf-8"))
    preprocessor = joblib.load(prepared / "preprocessor.joblib")
    train = np.load(prepared / "train.npz")

    # 1. 임베딩 읽기 (shard 순서 = 표본 순서)
    shards = list(iter_embedding_shards(args.embeddings_dir))
    E = np.concatenate([s["embeddings"] for s in shards])
    source_positions = np.concatenate([s["source_positions"] for s in shards])
    if not np.array_equal(np.concatenate([s["row_positions"] for s in shards]), np.arange(len(E))):
        raise ValueError("임베딩 row_positions가 0..N-1 순서가 아닙니다")

    # 2. 전처리 표와 행 대응 확인: 같은 seed·크기·원본 리뷰 수로 표본 위치를 다시 계산
    config, report = metadata["config"], metadata["raw_data_report"]
    if config["sample_size"] != len(E):
        raise ValueError(f"표본 크기가 다릅니다: 전처리 {config['sample_size']}, 임베딩 {len(E)}")
    expected = reservoir_positions(report["records_scanned"], config["sample_size"], config["seed"])
    if not np.array_equal(expected, source_positions):
        raise ValueError("임베딩 행과 전처리 표의 행이 같은 리뷰가 아닙니다 (seed, 표본 크기, 원본 파일을 확인하세요)")

    # 3. train 리뷰로 범주별 평균
    features = metadata["categorical_features"]
    category_values = {col: preprocessor.category_values[col] for col in features}
    vectors, variables, values, counts = category_means(E, train["x_cat"], train["row_positions"],
                                                        features, category_values, args.kappa)

    output = Path(args.output) if args.output else prepared / "category_embeddings.npz"
    np.savez(output, embeddings = vectors, variables = variables, values = values, counts = counts)
    record = {"embeddings_dir": str(Path(args.embeddings_dir).resolve()), "prepared_dir": str(prepared.resolve()),
              "kappa": args.kappa, "train_rows": int(len(train["row_positions"])), "categories": int(len(values)),
              "dimension": int(vectors.shape[1]), "row_alignment": "verified (reservoir positions == source_positions)",
              "counts": {f"{v}={x}": int(n) for v, x, n in zip(variables, values, counts)}}
    output.with_suffix(".json").write_text(json.dumps(record, ensure_ascii = False, indent = 2), encoding = "utf-8")

    print(f"train 리뷰 {record['train_rows']}건 → 범주 {len(values)}개 × {vectors.shape[1]}차원 (κ = {args.kappa})")
    for col in features:
        m = variables == col
        print(f"  {col:18s} 범주 {int(m.sum()):3d}개, 리뷰 수 최소 {counts[m].min()} / 최대 {counts[m].max()}")
    print(f"저장: {output}")


def select_reviews(path, percentages, sample_size=30000, seed=42):
    if set(percentages) != {str(i) for i in range(1, 6)}:
        raise ValueError("Specify percentages for all ratings 1..5")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) or not 0 < v <= 100 for v in percentages.values()):
        raise ValueError("Each within-rating percentage must be in (0, 100]")
    pool = list(iter_reviews(path, sample_size, seed))
    if len(pool) != sample_size:
        raise ValueError(f"Requested {sample_size} reviews, found {len(pool)}")
    ids = [p for p, _ in pool]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source review IDs")
    groups = {str(i): [] for i in range(1, 6)}
    for position, (_, row) in enumerate(pool):
        rating = row.get("rating")
        if isinstance(rating, bool) or rating not in (1, 2, 3, 4, 5):
            raise ValueError(f"Invalid/missing rating at sample position {position}")
        groups[str(int(rating))].append(position)
    import random
    rng = random.Random(seed)
    chosen, summary = [], {}
    for rating, positions in groups.items():
        if not positions:
            raise ValueError(f"No rating {rating} in the initial sample")
        # Round upward so a nonzero fraction retains at least one review.
        n = math.ceil(len(positions) * percentages[rating] / 100)
        chosen.extend(rng.sample(positions, n))
        summary[rating] = {"available": len(positions), "percent": percentages[rating], "selected": n}
    chosen.sort()
    selected = []
    for position in chosen:
        source_id, record = pool[position]
        selected.append(dict(record, review_row_id=source_id, sample_position=position))
    return selected, summary


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_product_reviews(path, sample_size=30000, n_products=2000, seed=42):
    """Sample reviews first, then uniformly select distinct products inside that pool.

    All retained reviews come from the initial reservoir, never a second scan for
    additional reviews of the chosen products. Products are sampled without a
    review-count threshold or cap. Original review IDs survive both selections.
    n_products=None keeps every eligible product in the pool (no product sampling):
    each distinct parent_asin with a product title is embedded once.
    """
    checks = [("sample_size", sample_size)] + ([] if n_products is None else [("n_products", n_products)])
    for name, value in checks:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    pool = list(iter_reviews(path, sample_size, seed))
    if len(pool) != sample_size:
        raise ValueError(f"Requested {sample_size} reviews, found {len(pool)}")
    if len({source_id for source_id, _ in pool}) != len(pool):
        raise ValueError("Duplicate source review IDs")
    unique, seen, titles = [], set(), {}
    duplicates = 0
    for position, (source_id, record) in enumerate(pool):
        # Source IDs are provenance, not part of review content identity.
        content = {k: v for k, v in record.items() if k not in {"review_row_id", "sample_position"}}
        fingerprint = hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False,
                                                 separators=(",", ":")).encode("utf-8")).digest()
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)
        row = dict(record, review_row_id=source_id, sample_position=position)
        unique.append(row)
        key, title = row.get("parent_asin"), row.get("product_title")
        if isinstance(key, str) and key.strip() and isinstance(title, str) and title.strip():
            title = title.strip()
            if key in titles and titles[key] != title:
                raise ValueError(f"Conflicting product titles for {key}")
            titles[key] = title
    candidates = sorted(titles)
    all_products = n_products is None
    if all_products:
        chosen = candidates                                   # 표본 안의 제품 전부 (무작위 선택 없음)
    else:
        if n_products > len(candidates):
            raise ValueError(f"Requested {n_products} products, found {len(candidates)} eligible products")
        order = np.random.default_rng(seed).permutation(len(candidates))[:n_products]
        chosen = sorted(candidates[i] for i in order)
    chosen_set = set(chosen)
    reviews = [row for row in unique if row.get("parent_asin") in chosen_set]
    counts = {key: 0 for key in chosen}
    for row in reviews:
        counts[row["parent_asin"]] += 1
    products = [dict(product_index=i, parent_asin=key, product_title=titles[key],
                     sampled_review_count=counts[key]) for i, key in enumerate(chosen)]
    report = dict(sampling_design=("review reservoir -> all eligible distinct products -> in-pool reviews"
                                   if all_products else
                                   "review reservoir -> uniform distinct products -> in-pool reviews"),
                  sample_size=sample_size, n_products=len(chosen), all_products=all_products, seed=seed,
                  initial_unique_products=len({row.get("parent_asin") for _, row in pool
                                               if isinstance(row.get("parent_asin"), str)}),
                  eligible_products=len(candidates), exact_duplicate_rows_removed=duplicates,
                  selected_products=len(products), selected_reviews=len(reviews),
                  singleton_products=sum(n == 1 for n in counts.values()),
                  embedding_unit="one product_title per parent_asin",
                  review_scope="selected products' reviews within the initial sample only")
    return reviews, products, report


def prepare_product_selection(path, selection_dir, sample_size=30000, n_products=2000, seed=42):
    """Save a product sample, unique embedding inputs and train-only fitted arrays."""
    import joblib
    import pandas as pd
    from datasets.preprocess import preprocess_data
    from datasets.raw_data import CONTINUOUS, CATEGORICAL, _review_row, _validate_reviews

    path, output = Path(path).resolve(), Path(selection_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new product selection directory: {output}")
    before = path.stat()
    reviews, products, report = select_product_reviews(path, sample_size, n_products, seed)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Input changed during selection")
    frame = _validate_reviews(pd.DataFrame([_review_row(row) for row in reviews]))
    for column in ("review_row_id", "sample_position", "product_title"):
        frame[column] = [row.get(column) for row in reviews]
    config = dict(continuous_features=list(CONTINUOUS),
                  categorical_features=["parent_asin", *CATEGORICAL],
                  integer_features=list(CONTINUOUS), log_features=list(CONTINUOUS),
                  classification_target="rating", split_strategy="product_stratified",
                  group_column="parent_asin", test_size=.2, validation_size=.1, seed=seed,
                  sample_size=sample_size, n_products=report["selected_products"],
                  all_products=report["all_products"], input_path=str(path))
    prepared = preprocess_data(frame, config)
    product_column = prepared.preprocessor.categorical.index("parent_asin")
    if any((getattr(prepared, name)["x_cat"][:, product_column] == 0).any()
           for name in ("train", "validation", "test")):
        raise RuntimeError("Every selected product must be represented in Train")
    train_counts = frame.iloc[prepared.split_indices["train"]].parent_asin.value_counts()
    for product in products:
        product["train_review_count"] = int(train_counts[product["parent_asin"]])

    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("selected_reviews.jsonl", reviews), ("products.jsonl", products)):
        with (output / filename).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    folder = output / "prepared"
    folder.mkdir()
    for name in ("train", "validation", "test"):
        ix = prepared.split_indices[name]
        np.savez_compressed(folder / f"{name}.npz", **getattr(prepared, name),
                            row_positions=ix, source_review_ids=frame.iloc[ix].review_row_id.to_numpy())
    joblib.dump(prepared.preprocessor, folder / "preprocessor.joblib")
    columns = list(dict.fromkeys(CONTINUOUS + ["parent_asin", *CATEGORICAL] +
                                ["user_id", "review_row_id", "sample_position", "product_title"]))
    frame[columns].to_csv(folder / "sample_features.csv", index=False)
    report.update(source=str(path), source_size=before.st_size, source_mtime_ns=before.st_mtime_ns,
                  selected_sha256=digest(output / "selected_reviews.jsonl"),
                  products_sha256=digest(output / "products.jsonl"),
                  split_sizes=prepared.metadata["split_sizes"],
                  prepared_dir=str(folder),
                  embedding_source=str(output / "products.jsonl"), embedding_fields=["product_title"])
    metadata = dict(prepared.metadata, config=config, product_selection=report,
                    array_contract="x_num: float32 [N,D_num]; x_cat: int64 [N,D_cat]",
                    row_alignment="row_positions indexes sample_features.csv; source_review_ids preserves original IDs")
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    # Written last: a completed selection, including all training arrays.
    (output / "selection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def finalize(selection_dir, embeddings_dir, output_dir, mock=False, d_token=4):
    """Use ID alignment, not contiguous sample positions, for the selected subset."""
    from modules.llm_prior import CategoryPCAPrior

    selection = Path(selection_dir)
    report = json.loads((selection / "selection.json").read_text(encoding="utf-8"))
    selected_path = selection / "selected.jsonl"
    if digest(selected_path) != report["selected_sha256"]:
        raise ValueError("Selection changed after planning")
    records = list(_records(selected_path))
    manifest = json.loads((Path(embeddings_dir) / "manifest.json").read_text(encoding="utf-8"))
    if bool(manifest["encoder"].get("mock", False)) != mock:
        raise ValueError("Mock and real embedding modes cannot be mixed")
    if Path(manifest["source"]).resolve() != selected_path.resolve():
        raise ValueError("Embeddings were not built from this selection")
    stat = selected_path.stat()
    if (manifest["source_size"], manifest["source_mtime_ns"]) != (stat.st_size, stat.st_mtime_ns):
        raise ValueError("Embedding source fingerprint differs")
    shards = list(iter_embedding_shards(embeddings_dir))
    E = np.concatenate([s["embeddings"] for s in shards])
    ids = np.concatenate([s["source_positions"] for s in shards])
    rows = np.concatenate([s["row_positions"] for s in shards])
    if not np.array_equal(ids, [r["review_row_id"] for r in records]) or not np.array_equal(rows, np.arange(len(records))):
        raise ValueError("Embedding rows do not match selected review IDs/order")
    x_cat = np.array([[int(r["rating"])] for r in records])
    values = {"rating": [1, 2, 3, 4, 5]}
    vectors, variables, categories, counts = category_means(E, x_cat, rows, ["rating"], values)
    prior = CategoryPCAPrior(["rating"], values, d_numerical=0, d_token=d_token)
    prior.fit({"rating": {str(i): v for i, v in zip(range(1, 6), vectors)}})
    # Verify both KL computation and conditional sampling, without training.
    import torch
    mu, std = prior.prior_params(torch.tensor(x_cat[:5]))
    mu_z = torch.cat([torch.zeros(len(mu), 1, d_token), mu], dim=1)
    lv_z = torch.cat([torch.zeros(len(mu), 1, d_token), 2 * std.log()], dim=1)
    kl = float(prior.kl(mu_z, lv_z, torch.tensor(x_cat[:5])))
    if not math.isfinite(kl) or abs(kl) > 1e-5 or not torch.isfinite(prior.sample_z(torch.tensor(x_cat[:5]))).all():
        raise RuntimeError("Prior smoke check failed")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "category_embeddings.npz", embeddings=vectors, variables=variables, values=categories, counts=counts)
    np.savez(output / "rating_prior.npz", ratings=np.arange(1, 6),
             means=prior.prior_mu[1:].numpy(), std=prior.prior_std[1:].numpy(),
             mock=np.array(mock))
    torch.save(prior.state_dict(), output / "rating_prior.pt")
    result = {"mock": mock, "usable_for_training": not mock, "scope": "rating token only",
              "selection": report, "counts": counts.tolist(), "prior": prior.summary(), "self_kl": kl}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def reassign_cluster_noise(vectors, labels):
    """Assign noise to unweighted ORIGINAL centroids, without iterative updates.

    Product popularity never changes these assignments. Both later prior-mean
    variants must use the same returned labels. Original labels remain intact.
    """
    from scipy.spatial.distance import cdist

    vectors, labels = np.asarray(vectors), np.asarray(labels)
    if (vectors.ndim != 2 or labels.shape != (len(vectors),) or
            not np.isfinite(vectors).all() or not np.issubdtype(labels.dtype, np.integer) or
            (labels < -1).any()):
        raise ValueError("Expected finite vectors and integer cluster labels >= -1")
    groups = sorted(set(labels.tolist()) - {-1})
    if not groups:
        raise ValueError("HDBSCAN found no clusters; nearest-centroid reassignment is undefined")
    initial = np.array([groups.index(int(g)) if g >= 0 else -1 for g in labels], dtype=np.int64)
    centers = np.stack([vectors[initial == g].mean(0) for g in range(len(groups))])
    noise = initial == -1
    final = initial.copy()
    distances = np.zeros(len(vectors), dtype=np.float64)
    if noise.any():
        d = cdist(vectors[noise], centers)
        final[noise] = d.argmin(1)
        distances[noise] = d.min(1)
    return initial, final, centers, distances


def cluster_product_embeddings(selection_dir, embeddings_dir, output_dir,
                               pca_dim=32, min_cluster_size=50, min_samples=10):
    """Train-product PCA/HDBSCAN and fixed noise reassignment; no prior/model fit."""
    import joblib
    import sklearn
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA

    selection, embeddings, output = map(Path, (selection_dir, embeddings_dir, output_dir))
    if output.exists():
        raise FileExistsError(f"Use a new clustering directory: {output}")
    for name, value, minimum in (("pca_dim", pca_dim, 2),
                                 ("min_cluster_size", min_cluster_size, 2),
                                 ("min_samples", min_samples, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    products_path = selection / "products.jsonl"
    report = json.loads((selection / "selection.json").read_text(encoding="utf-8"))
    if digest(products_path) != report["products_sha256"]:
        raise ValueError("Product selection changed after preparation")
    products = list(_records(products_path))
    ids = [p["parent_asin"] for p in products]
    n = len(products)
    expected = np.arange(n)
    if (n != report["selected_products"] or len(set(ids)) != n or
            [p["product_index"] for p in products] != expected.tolist()):
        raise ValueError("Product IDs/indices do not match the selected product list")
    manifest_path = embeddings / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stat = products_path.stat()
    if (Path(manifest["source"]).resolve() != products_path.resolve() or
            (manifest["source_size"], manifest["source_mtime_ns"]) != (stat.st_size, stat.st_mtime_ns) or
            manifest["fields"] != ["product_title"] or manifest["rows"] != n):
        raise ValueError("Embeddings must come from this product-name-only selection")
    shards = list(iter_embedding_shards(embeddings))
    E = np.concatenate([s["embeddings"] for s in shards])
    source_ids = np.concatenate([s["source_positions"] for s in shards])
    positions = np.concatenate([s["row_positions"] for s in shards])
    if (E.shape != (n, manifest["dimension"]) or not np.isfinite(E).all() or
            not np.array_equal(source_ids, expected) or not np.array_equal(positions, expected)):
        raise ValueError("Embedding vectors and product indices are not aligned")
    if pca_dim > min(n - 1, E.shape[1]):
        raise ValueError("PCA dimension exceeds the available product embedding rank")

    prepared = selection / "prepared"
    processor = joblib.load(prepared / "preprocessor.joblib")
    column = processor.categorical.index("parent_asin")
    vocabulary = list(processor.category_values["parent_asin"])
    if set(vocabulary) != set(ids):
        raise ValueError("Selected products differ from the Train product vocabulary")
    with np.load(prepared / "train.npz", allow_pickle=False) as train:
        codes = train["x_cat"][:, column]
        if (codes <= 0).any() or (codes > len(vocabulary)).any():
            raise ValueError("Invalid product code in Train")
        train_counts_by_code = np.bincount(codes, minlength=len(vocabulary) + 1)
    count_of = dict(zip(vocabulary, train_counts_by_code[1:].tolist()))
    counts = np.array([count_of[key] for key in ids], dtype=np.int64)
    if (counts < 1).any() or counts.tolist() != [p["train_review_count"] for p in products]:
        raise ValueError("Product Train counts differ from the prepared training rows")

    # Fit each distinct Train product once, without review-count weights/whitening.
    pca = PCA(n_components=pca_dim, whiten=False, svd_solver="full")
    U = pca.fit_transform(E)
    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                        metric="euclidean", cluster_selection_method="eom",
                        cluster_selection_epsilon=0., allow_single_cluster=False)
    raw_labels = clusterer.fit_predict(U)
    initial, final, initial_centers, distances = reassign_cluster_noise(U, raw_labels)
    noise = initial == -1
    G = len(initial_centers)
    final_centers = np.stack([U[final == g].mean(0) for g in range(G)])
    group_of = dict(zip(ids, final.tolist()))
    code_to_cluster = np.array([-1] + [group_of[key] for key in vocabulary], dtype=np.int64)
    if (code_to_cluster[1:] < 0).any():
        raise RuntimeError("A known product was left without a cluster")
    table = []
    for i, product in enumerate(products):
        table.append(dict(product, initial_cluster=int(initial[i]), cluster=int(final[i]),
                          originally_unassigned=bool(noise[i]),
                          original_membership_strength=float(clusterer.probabilities_[i]),
                          reassignment_distance=float(distances[i]) if noise[i] else None))
    summary = []
    for g in range(G):
        mask = final == g
        ix = np.flatnonzero(mask)
        nearest = ix[np.argsort(np.linalg.norm(U[ix] - final_centers[g], axis=1))[:5]]
        summary.append(dict(cluster=g, original_products=int((initial == g).sum()),
                            reassigned_products=int((mask & noise).sum()), products=int(mask.sum()),
                            sampled_reviews=sum(p["sampled_review_count"] for p in table if p["cluster"] == g),
                            train_reviews=int(counts[mask].sum()),
                            train_review_fraction=float(counts[mask].sum() / counts.sum()),
                            examples=[dict(parent_asin=ids[i], product_title=products[i]["product_title"])
                                      for i in nearest]))
    result = dict(products=n, embedding_dim=E.shape[1], pca_dim=pca_dim,
                  pca_explained_variance=float(pca.explained_variance_ratio_.sum()),
                  first_two_pc_explained_variance=float(pca.explained_variance_ratio_[:2].sum()),
                  pca_fit="unique Train products, unweighted, no whitening, full SVD",
                  hdbscan=dict(implementation="sklearn.cluster.HDBSCAN", version=sklearn.__version__,
                               min_cluster_size=min_cluster_size, min_samples=min_samples,
                               metric="euclidean", cluster_selection_method="eom",
                               cluster_selection_epsilon=0., allow_single_cluster=False),
                  clusters=G, original_assigned_products=int((~noise).sum()),
                  original_noise_products=int(noise.sum()), original_noise_fraction=float(noise.mean()),
                  remaining_unassigned_products=int((final < 0).sum()),
                  reassignment="one-pass nearest original unweighted centroid in PCA space; Euclidean distance",
                  assignment_basis="identical frozen assignments for uniform/weighted future prior means",
                  cluster_indexing="0..G-1; initial -1 means noise; product code 0 remains unknown (-1)",
                  prior_created=False, gmvae_trained=False,
                  mock_embeddings=bool(manifest["encoder"].get("mock", False)),
                  products_sha256=digest(products_path), embeddings_manifest_sha256=digest(manifest_path),
                  train_split_sha256=digest(prepared / "train.npz"),
                  summaries=summary)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "pca_products.npz", product_ids=np.array(ids),
                        product_indices=expected, vectors=U, components=pca.components_,
                        mean=pca.mean_, explained_variance_ratio=pca.explained_variance_ratio_)
    np.savez_compressed(output / "cluster_assignments.npz", product_ids=np.array(ids),
                        initial_labels=initial, labels=final, originally_unassigned=noise,
                        initial_centers=initial_centers, final_unweighted_centers=final_centers,
                        code_to_cluster=code_to_cluster, train_counts=counts)
    joblib.dump(pca, output / "pca.joblib")
    joblib.dump(clusterer, output / "hdbscan.joblib")
    with (output / "product_clusters.jsonl").open("w", encoding="utf-8") as stream:
        for row in table:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "clustering.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def write_product_clustering_report(output_dir):
    """Render descriptive PCA projections and a browsable full product list."""
    import html
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    result = json.loads((output / "clustering.json").read_text(encoding="utf-8"))
    table = pd.DataFrame(list(_records(output / "product_clusters.jsonl")))
    with np.load(output / "pca_products.npz", allow_pickle=False) as data:
        U, ratios = data["vectors"], data["explained_variance_ratio"]
    with np.load(output / "cluster_assignments.npz", allow_pickle=False) as data:
        initial, final = data["initial_labels"], data["labels"]
    G = result["clusters"]
    colors = plt.get_cmap("tab20", G)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    for g in range(G):
        native = initial == g
        axes[0].scatter(U[native, 0], U[native, 1], s=12, color=colors(g), alpha=.65, label=f'Cluster {g}')
        selected = final == g
        axes[1].scatter(U[selected, 0], U[selected, 1], s=12, color=colors(g), alpha=.5, label=f'Cluster {g}')
    noise = initial == -1
    axes[0].scatter(U[noise, 0], U[noise, 1], s=8, color="#999999", alpha=.35, label="Original noise")
    for ax in axes[:2]:
        ax.set(xlabel=f'PC1 ({ratios[0]:.1%})', ylabel=f'PC2 ({ratios[1]:.1%})')
        ax.grid(alpha=.12)
        if G <= 12:ax.legend(fontsize=8, loc="best")
    axes[0].set_title("Original HDBSCAN assignments")
    axes[1].set_title("After nearest-centroid reassignment")
    summary = pd.DataFrame(result["summaries"])
    pos = np.arange(G)
    axes[2].barh(pos, summary.original_products, label="Original members", color="#4C78A8")
    axes[2].barh(pos, summary.reassigned_products, left=summary.original_products,
                 label="Reassigned noise", color="#F2A65A")
    axes[2].set(yticks=pos, yticklabels=[f'Cluster {g}' for g in range(G)], xlabel="Products",
                title="Cluster sizes: original + reassigned")
    axes[2].invert_yaxis();axes[2].legend(fontsize=8)
    fig.suptitle(f'{len(table):,} products | PCA {result["pca_dim"]}: {result["pca_explained_variance"]:.1%} variance | Original noise: {result["original_noise_fraction"]:.1%}')
    fig.savefig(output / "cluster_results.png", dpi=160)
    plt.close(fig)
    view = summary[["cluster", "original_products", "reassigned_products", "products", "train_reviews", "train_review_fraction"]].copy()
    view["train_review_fraction"] = view.train_review_fraction.map(lambda x: f'{x:.2%}')
    view.columns = ["군집", "최초 배정 제품", "재배정 제품", "최종 제품", "Train 리뷰", "Train 리뷰 비율"]
    parts = ['<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>제품명 군집화 결과</title><style>body{font:16px/1.7 Arial,Malgun Gothic,sans-serif;max-width:1400px;margin:30px auto;padding:20px}table{border-collapse:collapse;font-size:13px;width:100%}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left}img{max-width:100%}.products{max-height:550px;overflow:auto}details{margin:20px 0}summary{cursor:pointer;font-weight:bold}</style></head><body><h1>제품명 PCA·HDBSCAN 결과</h1>']
    parts.append(f'<p>제품 {len(table):,}개, 임베딩 {result["embedding_dim"]}차원 → PCA {result["pca_dim"]}차원. 설명 분산 {result["pca_explained_variance"]:.2%}. HDBSCAN min_cluster_size={result["hdbscan"]["min_cluster_size"]}, min_samples={result["hdbscan"]["min_samples"]}, EOM, Euclidean.</p>')
    parts.append(f'<p>발견된 군집 {G}개. 최초 미배정 {result["original_noise_products"]:,}개({result["original_noise_fraction"]:.1%})를 최초 군집의 단순 평균 중심에 대한 거리로 한 번에 배정했습니다. 최종 미배정은 {result["remaining_unassigned_products"]}개입니다.</p>')
    parts.append('<img src="cluster_results.png" alt="Original and reassigned PCA cluster projections">')
    parts.append(f'<p>그림은 첫 두 주성분만 보여주며, 전체 임베딩 분산의 {result["first_two_pc_explained_variance"]:.1%}를 담습니다. 실제 군집화와 재배정은 32차원 전체에서 수행했습니다.</p>' if result["pca_dim"] == 32 else '<p>그림은 첫 두 주성분의 투영입니다. 거리 계산에는 저장된 PCA 차원 전체를 사용했습니다.</p>')
    parts.append(view.to_html(index=False, escape=True))
    parts.append('<h2>최종 중심에 가까운 제품 예시</h2>')
    for row in result["summaries"]:
        parts.append(f'<h3>군집 {row["cluster"]}</h3><ul>')
        for example in row["examples"]:
            parts.append('<li>'+html.escape(example["parent_asin"]+' — '+example["product_title"])+'</li>')
        parts.append('</ul>')
    parts.append('<h2>전체 제품 목록</h2>')
    for g, group in table.groupby("cluster", sort=True):
        columns = ["parent_asin", "product_title", "train_review_count", "initial_cluster", "originally_unassigned", "reassignment_distance"]
        listing = group.sort_values(["originally_unassigned", "train_review_count"], ascending=[True, False])[columns].copy()
        listing.columns = ["제품 ID", "제품명", "Train 리뷰", "최초 군집(-1=미배정)", "재배정 여부", "재배정 거리"]
        parts.append(f'<details><summary>군집 {g}: {len(group)}개 제품 펼치기</summary><div class="products">'+listing.to_html(index=False, escape=True, na_rep="—")+'</div></details>')
    parts.append('<h2>해석 범위</h2><p>가까운 중심으로의 재배정은 모든 제품에 군집을 부여하는 처리입니다. HDBSCAN이 해당 제품의 소속을 확신했다는 뜻은 아닙니다. 특히 미배정 비율이 높으면 최종 군집을 명확한 의미 분류로 단정하지 않습니다. 원래 미배정 표시와 HDBSCAN 소속 강도는 별도로 보존했습니다.</p><p>리뷰 수는 PCA·군집화·미배정 재배정에 가중치로 사용하지 않았습니다. 표의 Train 리뷰 비율은 향후 혼합비를 위한 집계이며, 이 단계에서 사전분포나 GMVAE는 생성·학습하지 않았습니다. 최종 군집 연결표는 이후 단순 평균·리뷰 가중 평균 prior가 함께 사용합니다.</p></body></html>')
    (output / "report.html").write_text("".join(parts), encoding="utf-8")


def finalize_product_prior(selection_dir, clustering_dir, output_dir, sigma=0.25):
    import torch
    from modules.llm_prior import build_product_cluster_prior

    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Use a new product prior directory: {output}")
    prior = build_product_cluster_prior(selection_dir, clustering_dir, sigma)
    means = prior["means"].numpy()
    weights = prior["frequencies"].numpy()
    summary = dict(prior_type=prior["prior_type"], schema_version=prior["schema_version"],
                   center_weighting=prior["center_weighting"], clusters=prior["n_components"],
                   products=len(prior["product_values"]), d_token=prior["d_token"],
                   means_shape=list(means.shape), variance=prior["variance"], std=prior["std"],
                   centers_fixed=True, variance_fixed=True, mixture_weights_fixed=True,
                   mixture_weighting=prior["mixture_weighting"], train_only=True,
                   normalization_method=prior["normalization"]["method"],
                   normalization_scale=prior["normalization"]["scale"],
                   center_mean_norm=float(np.linalg.norm(means.mean(0))),
                   center_mean_column_variance=float(means.var(0, ddof=1).mean()),
                   original_noise_products=prior["source_original_noise_products"],
                   mock_embeddings=prior["mock_embeddings"],
                   usable_for_training=not prior["mock_embeddings"],
                   model_connection="modules.gmvae_llm.Model_GMVAE_LLM (hybrid_llm 포함): "
                                    "product code -> code_to_cluster -> fixed cluster component",
                   compatible_with_legacy_rating_model=False, gmvae_trained=False,
                   clusters_summary=[dict(cluster=g, products=int(prior["cluster_product_counts"][g]),
                                          train_reviews=int(prior["cluster_train_counts"][g]),
                                          frequency=float(weights[g]), center_norm=float(np.linalg.norm(means[g])),
                                          mean=means[g].tolist()) for g in prior["cluster_ids"]],
                   provenance=prior["provenance"])
    output.mkdir(parents=True, exist_ok=False)
    torch.save(prior, output / "product_cluster_prior.pt")
    np.savez_compressed(output / "prior_parameters.npz", means=means, raw_means=prior["raw_means"].numpy(),
                        frequencies=weights, variance=prior["variance"], std=prior["std"],
                        code_to_cluster=prior["code_to_cluster"].numpy(),
                        normalization_offset=prior["normalization"]["offset"].numpy(),
                        normalization_scale=prior["normalization"]["scale"])
    (output / "prior_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def rating_main():
    parser = argparse.ArgumentParser(description="Rating prior pipeline, or review-first uniform product selection.")
    parser.add_argument("mode", choices=["select", "mock", "finalize", "select-products", "cluster-products", "build-product-prior"])
    parser.add_argument("--selection-dir", required=True)
    parser.add_argument("--input-path", default="merged/data.jsonl")
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-products", type=int, default=2000,
                        help="select-products: uniformly select this many products from the review sample")
    parser.add_argument("--all-products", action="store_true",
                        help="select-products: keep every product in the review sample (ignores --n-products)")
    parser.add_argument("--pca-dim", type=int, default=32)
    parser.add_argument("--min-cluster-size", type=int, default=50)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--report", action="store_true", help="cluster-products: also write a PNG and HTML report")
    parser.add_argument("--percentages", type=float, nargs=5, metavar="PERCENT",
                        help="Within-segment percentages in rating order 1 2 3 4 5")
    parser.add_argument("--embeddings-dir")
    parser.add_argument("--clustering-dir", help="build-product-prior: frozen cluster-products output")
    parser.add_argument("--prior-sigma", type=float, default=0.25,
                        help="build-product-prior: common latent standard deviation (rating path와 같은 σ; 분산 = σ²)")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    selection = Path(args.selection_dir).resolve()
    if args.mode == "build-product-prior":
        if not args.clustering_dir or not args.output_dir:
            parser.error("build-product-prior requires --clustering-dir and --output-dir")
        print(json.dumps(finalize_product_prior(selection, args.clustering_dir, args.output_dir,
                                                args.prior_sigma), indent=2, ensure_ascii=False))
        return
    if args.mode == "cluster-products":
        if not args.embeddings_dir or not args.output_dir:
            parser.error("cluster-products requires --embeddings-dir and --output-dir")
        result = cluster_product_embeddings(selection, args.embeddings_dir, args.output_dir,
                                            args.pca_dim, args.min_cluster_size, args.min_samples)
        if args.report:
            write_product_clustering_report(args.output_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.mode == "select-products":
        print(json.dumps(prepare_product_selection(_resolve_path(args.input_path), selection,
                                                   args.sample_size, None if args.all_products else args.n_products,
                                                   args.seed), indent=2))
        return
    if args.mode == "select":
        if not args.percentages:
            parser.error("select requires --percentages (within each rating)")
        path = _resolve_path(args.input_path)
        before = path.stat()
        percentages = {str(i): p for i, p in enumerate(args.percentages, 1)}
        records, summary = select_reviews(path, percentages, args.sample_size, args.seed)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Input changed during selection")
        selection.mkdir(parents=True, exist_ok=False)
        selected = selection / "selected.jsonl"
        with selected.open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        report = {"source": str(path.resolve()), "source_size": before.st_size,
                  "source_mtime_ns": before.st_mtime_ns, "sample_size": args.sample_size,
                  "seed": args.seed, "rounding": "ceil within each segment", "segments": summary,
                  "selected_rows": len(records), "selected_sha256": digest(selected),
                  "scope": "exploratory whole sample; no train/test split"}
        (selection / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    if not args.output_dir:
        parser.error("mock/finalize requires --output-dir")
    if args.mode == "mock":
        embedding_dir = selection / "mock_embeddings"
        # Deterministic dummy vectors test data flow, not semantic quality.
        def encode(texts):
            return np.stack([np.random.default_rng(int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little")).normal(size=16) for t in texts])
        if not (embedding_dir / "manifest.json").exists():
            build_embeddings(selection / "selected.jsonl", embedding_dir, encode,
                             metadata={"mock": True, "model_id": "dummy-sha256"})
    else:
        if not args.embeddings_dir:
            parser.error("finalize requires --embeddings-dir")
        embedding_dir = Path(args.embeddings_dir)
    print(json.dumps(finalize(selection, embedding_dir, args.output_dir, mock=args.mode == "mock"), indent=2))
