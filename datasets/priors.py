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
    parser = argparse.ArgumentParser(description="30,000개(seed=42) → rating별 지정 % → 임베딩 → 사전분포. mock은 가짜 벡터로 예비 검증.")
    parser.add_argument("mode", choices=["select", "mock", "finalize"])
    parser.add_argument("--selection-dir", required=True)
    parser.add_argument("--input-path", default="merged/data.jsonl")
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--percentages", type=float, nargs=5, metavar="PERCENT",
                        help="Within-segment percentages in rating order 1 2 3 4 5")
    parser.add_argument("--embeddings-dir")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    selection = Path(args.selection_dir).resolve()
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
