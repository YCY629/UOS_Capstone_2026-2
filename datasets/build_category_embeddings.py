"""리뷰 단위 LLM 임베딩 → 범주 단위 임베딩 (modules/llm_prior.py의 입력)

  리뷰 임베딩  E ∈ R^{N × p}           build_embeddings 결과. 행 i = 표본의 i번째 리뷰
  train 행만   E_train = E[row_positions]   (prepared/train.npz, validation·test는 쓰지 않음)
  범주 평균    e_{j,c} = mean{ E_train[i] : x_cat[i, j] = c }
  축소 추정    e_{j,c} ← (n_c · e_{j,c} + κ · ē) / (n_c + κ)     ē: train 리뷰 전체 평균, κ = 0이면 사용 안 함
               (리뷰 수 n_c가 적은 범주의 평균은 잡음이 커서 PCA를 왜곡하므로 전체 평균 쪽으로 당김)
  저장         category_embeddings.npz: embeddings [K, p], variables [K], values [K], counts [K]
               → modules.llm_prior.load_category_embeddings로 그대로 읽힘

행 대응 확인
  build_embeddings의 표본 추출과 datasets.raw_data.load_raw_data는 같은 reservoir 방식이라
  임베딩 행 i와 전처리 표의 행 i가 같은 리뷰다. 실행할 때 seed·표본 크기·원본 리뷰 수로
  표본 위치를 다시 계산해 임베딩의 source_positions와 같은지 검사한다 (다르면 중단).

실행 (프로젝트 루트, 전처리 main.py --prepare-only 이후)
  python -m datasets.build_category_embeddings \
      --embeddings-dir datasets/data/embeddings/qwen/sample30000_seed42 --kappa 0
  결과: <prepared-dir>/category_embeddings.npz (+ .json 기록)
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np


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


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings-dir", required = True, help = "build_embeddings 출력 폴더 (manifest.json 포함)")
    parser.add_argument("--prepared-dir", default = "datasets/data/prepared")
    parser.add_argument("--kappa", type = float, default = 0.0, help = "축소 추정 강도 κ (0 = 사용 안 함)")
    parser.add_argument("--output", default = None, help = "기본: <prepared-dir>/category_embeddings.npz")
    args = parser.parse_args()

    import joblib                                   # 전처리기(sklearn 포함)를 불러올 때만 필요
    from datasets.build_embeddings import iter_embedding_shards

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


if __name__ == "__main__":
    main()
