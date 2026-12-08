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
    """
    for name, value in (("sample_size", sample_size), ("n_products", n_products)):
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
    report = dict(sampling_design="review reservoir -> uniform distinct products -> in-pool reviews",
                  sample_size=sample_size, n_products=n_products, seed=seed,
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
                  sample_size=sample_size, n_products=n_products, input_path=str(path))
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


def rating_main():
    parser = argparse.ArgumentParser(description="Rating prior pipeline, or review-first uniform product selection.")
    parser.add_argument("mode", choices=["select", "mock", "finalize", "select-products"])
    parser.add_argument("--selection-dir", required=True)
    parser.add_argument("--input-path", default="merged/data.jsonl")
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-products", type=int, default=2000,
                        help="select-products: uniformly select this many products from the review sample")
    parser.add_argument("--percentages", type=float, nargs=5, metavar="PERCENT",
                        help="Within-segment percentages in rating order 1 2 3 4 5")
    parser.add_argument("--embeddings-dir")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    selection = Path(args.selection_dir).resolve()
    if args.mode == "select-products":
        print(json.dumps(prepare_product_selection(_resolve_path(args.input_path), selection,
                                                   args.sample_size, args.n_products, args.seed), indent=2))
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
