#%%
import numpy as np
import pandas as pd
import torch
import joblib
import argparse
import json
import subprocess
import sys
from pathlib import Path
from modules.train import build_model
from prdc import compute_prdc
from dython.nominal import associations
from evaluation.clipped_coverage import ClippedDensityCoverage

PROJECT_DIR = Path(__file__).resolve().parent
# 경로 기본값 (옵션을 주지 않으면 기존과 같은 위치를 사용)
DEFAULT_PREPARED_DIR = "datasets/data/prepared"
DEFAULT_CHECKPOINT_DIR = "datasets/data/checkpoints"
DEFAULT_RESULTS_DIR = "datasets/data"           # 아래에 synthetic/, synthetic_eval/ 폴더를 만든다


def resolve_path(path):
    # 상대 경로는 프로젝트 루트 기준
    path = Path(path)
    return path if path.is_absolute() else PROJECT_DIR / path


def load_preprocessor(prepared_dir=DEFAULT_PREPARED_DIR):
    return joblib.load(resolve_path(prepared_dir) / "preprocessor.joblib")


def generate_data(model, n_samples):
    # 학습된 모형으로 합성데이터 생성
    model.eval()

    with torch.no_grad():
        x_num, x_cat = model.sample(n_samples)

    return x_num, x_cat

def restore_data(x_num, x_cat, prepared_dir=DEFAULT_PREPARED_DIR):
    # 학습할 때 사용한 전처리기 불러오기
    preprocessor = load_preprocessor(prepared_dir)

    # 전처리된 합성데이터를 원래 형태로 복원
    synthetic_data = preprocessor.inverse_transform(
        x_num.detach().cpu().numpy(),
        x_cat.detach().cpu().numpy()
    )

    return synthetic_data

def save_data(data, model_name, results_dir=DEFAULT_RESULTS_DIR):
    # 합성데이터 저장 폴더
    output_dir = resolve_path(results_dir) / "synthetic"

    # 저장 폴더 생성
    output_dir.mkdir(parents=True, exist_ok=True)

    # CSV 파일 경로
    output_path = output_dir / f"{model_name}_synthetic.csv"

    # 합성데이터 저장
    data.to_csv(output_path, index=False, encoding="utf-8-sig")

    return output_path
#%%
def save_synthetic_eval_inputs(train_data, test_data, synthetic_data, model_name,
                               results_dir=DEFAULT_RESULTS_DIR, prepared_dir=DEFAULT_PREPARED_DIR):
    # 모델별 평가 데이터 저장 경로 설정
    output_dir = resolve_path(results_dir) / "synthetic_eval" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    features = train_data.columns.tolist()
    train_data[features].to_csv(output_dir / "train.csv", index=False, encoding="utf-8-sig")
    test_data[features].to_csv(output_dir / "test.csv", index=False, encoding="utf-8-sig")
    synthetic_data[features].to_csv(output_dir / "synthetic.csv", index=False, encoding="utf-8-sig")

    # synthetic_eval_runner.py가 데이터마다 다른 변수 구성(예: 제품 실험의 parent_asin)을 알 수 있도록 기록
    preprocessor = load_preprocessor(prepared_dir)
    target = "rating" if "rating" in preprocessor.categorical else preprocessor.categorical[0]
    # 문자열 범주의 전체 목록 (--eval-max-rows로 Train을 줄여도 Test·Synthetic의 범주를 모두 인코딩하기 위함)
    category_values = {col: sorted(map(str, preprocessor.category_values[col]))
                       for col in preprocessor.categorical
                       if all(isinstance(v, str) for v in preprocessor.category_values[col])}
    (output_dir / "features.json").write_text(json.dumps(
        {"continuous_features": preprocessor.continuous, "categorical_features": preprocessor.categorical,
         "target": target, "category_values": category_values}, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_dir


def run_synthetic_eval(output_dir, model_name=None):
    # Synthetic Eval 전용 Python 환경 설정
    output_dir = Path(output_dir).resolve()
    project_dir = Path(__file__).resolve().parent
    if sys.platform == "win32":
        eval_python = project_dir / ".venv_eval/Scripts/python.exe"
    else:
        eval_python = project_dir / ".venv_eval/bin/python"

    if not eval_python.is_file():
        raise FileNotFoundError(
            f"Synthetic Eval 실행 환경을 찾을 수 없습니다: {eval_python}\n"
            "프로젝트 경로에 .venv_eval 환경이 구성되어 있는지 확인하세요."
        )

    # Synthetic Eval 전용 스크립트를 별도 Python 환경에서 실행
    eval_script = project_dir / "evaluation" / "synthetic_eval_runner.py"
    if not eval_script.is_file():
        raise FileNotFoundError(f"Synthetic Eval 스크립트를 찾을 수 없습니다: {eval_script}")

    subprocess.run([str(eval_python), str(eval_script)], cwd=output_dir, check=True)
    return output_dir / "synthetic_eval_results.csv"


def load_trained_model(model_name, checkpoint_dir=DEFAULT_CHECKPOINT_DIR):
    # 학습된 모델 파일 경로
    checkpoint_path = resolve_path(checkpoint_dir) / f"{model_name}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"체크포인트가 없습니다: {checkpoint_path} (--checkpoint-dir 확인)")

    # 저장된 모델 정보 불러오기
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    # 모델 구조 생성
    model = build_model(
        checkpoint["model"],
        checkpoint["metadata"],
        checkpoint["config"]
    )

    # 학습된 가중치 복원
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, checkpoint["metadata"], checkpoint["config"]


def get_args(debug=False):
    parser = argparse.ArgumentParser(description="Gaussian VAE / GMVAE / TabSyn inference and evaluation")
    parser.add_argument("--model", choices=["gaussian_vae", "gmvae", "tabsyn", "gmvae_llm", "hybrid_llm"],
                        default="gaussian_vae")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument(
        "--eval-max-rows", type=int, default=None,
        help="평가 데이터 집합별 최대 사용 행 수 (기본값: 전체)",
    )
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR,
                        help="평가할 체크포인트 폴더 (main.py의 --checkpoint-dir과 같은 값)")
    parser.add_argument("--prepared-dir", default=None,
                        help="비교할 전처리 데이터 폴더. 기본: 체크포인트를 학습할 때 쓴 main.py --output-dir")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR,
                        help="생성 데이터(synthetic/)와 평가 결과(synthetic_eval/)를 저장할 폴더")
    return parser.parse_args(args=[] if debug else None)


def load_evaluation_data(prepared_dir=DEFAULT_PREPARED_DIR):
    # 전처리 데이터 폴더
    prepared_dir = resolve_path(prepared_dir)

    # 원본 실험 데이터 불러오기
    real_data = pd.read_csv(
        prepared_dir / "sample_features.csv"
    )

    # 학습 및 테스트 데이터의 행 위치 불러오기
    train_npz = np.load(prepared_dir / "train.npz")
    test_npz = np.load(prepared_dir / "test.npz")

    train_idx = train_npz["row_positions"]
    test_idx = test_npz["row_positions"]

    # 학습에 사용된 전처리기 불러오기
    preprocessor = joblib.load(
        prepared_dir / "preprocessor.joblib"
    )

    # 모델 학습에 사용한 변수 선택
    features = preprocessor.continuous + preprocessor.categorical

    # 학습 및 테스트 데이터에서 해당 변수만 추출
    train_data = real_data.iloc[train_idx][features].reset_index(drop=True)
    test_data = real_data.iloc[test_idx][features].reset_index(drop=True)
   
    return train_data, test_data

#%%
def prepare_evaluation_features(train_data, synthetic_data, prepared_dir=DEFAULT_PREPARED_DIR):
    # 실제 데이터와 합성 데이터에 같은 표준화 및 원-핫 범주 순서를 적용한다.
    preprocessor = load_preprocessor(prepared_dir)
    features = preprocessor.continuous + preprocessor.categorical
    train_data = train_data[features].copy()
    synthetic_data = synthetic_data[features].copy()

    for col in preprocessor.categorical:
        categories = list(preprocessor.category_values[col])
        for label, df in (("Train", train_data), ("Synthetic", synthetic_data)):
            unknown = df[col].notna() & ~df[col].isin(categories)
            if unknown.any():
                raise ValueError(f"{label}의 {col}에 학습 시 없던 범주가 있습니다: {df.loc[unknown, col].unique()[:5]}")

    train_processed = preprocessor.transform(train_data)
    synthetic_processed = preprocessor.transform(synthetic_data)
    real_num = train_processed["x_num"].astype(np.float32)
    fake_num = synthetic_processed["x_num"].astype(np.float32)
    real_cat, fake_cat = [], []
    for col in preprocessor.categorical:
        categories = list(preprocessor.category_values[col])
        real_encoded = pd.Categorical(train_data[col], categories=categories)
        fake_encoded = pd.Categorical(synthetic_data[col], categories=categories)
        real_cat.append(pd.get_dummies(real_encoded).to_numpy(dtype=np.float32))
        fake_cat.append(pd.get_dummies(fake_encoded).to_numpy(dtype=np.float32))

    real_features = np.column_stack([real_num] + real_cat)
    fake_features = np.column_stack([fake_num] + fake_cat)
    if not np.isfinite(real_features).all() or not np.isfinite(fake_features).all():
        raise ValueError("평가 입력에 NaN 또는 무한대가 있습니다.")
    return real_features, fake_features


def evaluate_coverage(real_features, fake_features, k=5):
    # 실제 데이터와 합성 데이터의 분포 포괄 정도 평가
    print("Coverage for Diversity Evaluation ...")

    results = compute_prdc(
        real_features=real_features,
        fake_features=fake_features,
        nearest_k=k
    )

    coverage = results["coverage"]

    print("Coverage:", coverage)

    return coverage

#%%
def evaluate_clipped_coverage(real_features, fake_features, k=5):
    # Clipped Coverage 평가
    print("Clipped Coverage for Diversity Evaluation ...")

    CDC = ClippedDensityCoverage(
        real_features,
        K=k,
        n_jobs=8
    )

    clipped_coverage = CDC.ClippedCoverage(fake_features)

    print("Clipped Coverage:", clipped_coverage)

    return clipped_coverage

#%%
def evaluate_pcd(train_data, synthetic_data, prepared_dir=DEFAULT_PREPARED_DIR):
    # 실제 데이터와 합성 데이터의 변수 순서 일치
    synthetic_data = synthetic_data[train_data.columns].copy()

    # 범주형 변수 목록 불러오기
    preprocessor = load_preprocessor(prepared_dir)

    categorical_features = preprocessor.categorical

    for col in categorical_features:
        train_data[col] = train_data[col].astype(object)
        synthetic_data[col] = synthetic_data[col].astype(object)

    # 실제 데이터의 변수 간 연관성 계산
    true_asso = associations(
        train_data,
        nominal_columns=categorical_features,
        compute_only=True
    )

    # 합성 데이터의 변수 간 연관성 계산
    syn_asso = associations(
        synthetic_data,
        nominal_columns=categorical_features,
        compute_only=True
    )

    # 연관성 행렬 차이 계산
    pcd_corr = np.linalg.norm(
        true_asso["corr"] - syn_asso["corr"]
    )

    print("Pairwise Correlation Difference (PCD):", pcd_corr)

    return pcd_corr
#%%
def main():
    args = get_args(debug=False)
    if args.n_samples <= 0:
        raise ValueError("--n-samples는 1 이상의 정수여야 합니다.")
    if args.eval_max_rows is not None and args.eval_max_rows < 6:
        raise ValueError("--eval-max-rows는 6 이상의 정수여야 합니다 (최근접 이웃 k=5).")

    model, metadata, config = load_trained_model(args.model, args.checkpoint_dir)
    # 비교 데이터: 지정하지 않으면 체크포인트를 학습할 때 쓴 데이터 (제품 체크포인트 → 제품 데이터)
    prepared_dir = args.prepared_dir or config.get("output_dir", DEFAULT_PREPARED_DIR)
    if list(load_preprocessor(prepared_dir).categorical) != list(metadata["categorical_features"]):
        raise ValueError(f"체크포인트와 {prepared_dir}의 변수 구성이 다릅니다 (--prepared-dir 확인)")
    print("체크포인트:", resolve_path(args.checkpoint_dir) / f"{args.model}.pt")
    print("비교 데이터:", resolve_path(prepared_dir))

    x_num, x_cat = generate_data(model, args.n_samples)
    synthetic_data = restore_data(x_num, x_cat, prepared_dir)
    output_path = save_data(synthetic_data, args.model, args.results_dir)

    print("합성데이터 생성 완료!")
    print("모델:", args.model)
    print("데이터 크기:", synthetic_data.shape)
    print("저장 경로:", output_path)

    evaluation_results = evaluate_synthetic_data(
        synthetic_data, args.model, eval_max_rows=args.eval_max_rows,
        prepared_dir=prepared_dir, results_dir=args.results_dir
    )
    print("평가 결과:", evaluation_results)


def evaluate_synthetic_data(synthetic_data, model_name, eval_max_rows=None,
                            prepared_dir=DEFAULT_PREPARED_DIR, results_dir=DEFAULT_RESULTS_DIR):
    train_data, test_data = load_evaluation_data(prepared_dir)
    synthetic_data = synthetic_data[train_data.columns].copy()

    if eval_max_rows is not None:
        # 재현 가능한 평가를 위해 고정된 난수 시드로 표본 추출
        train_data = train_data.sample(n=min(eval_max_rows, len(train_data)), random_state=42).reset_index(drop=True)
        test_data = test_data.sample(n=min(eval_max_rows, len(test_data)), random_state=42).reset_index(drop=True)
        synthetic_data = synthetic_data.sample(n=min(eval_max_rows, len(synthetic_data)), random_state=42).reset_index(drop=True)
        print(f"[표본 평가] Train={len(train_data)}, Test={len(test_data)}, Synthetic={len(synthetic_data)}")
    else:
        print(f"[전체 평가] Train={len(train_data)}, Test={len(test_data)}, Synthetic={len(synthetic_data)}")

    if min(len(train_data), len(synthetic_data)) <= 5:
        raise ValueError("Coverage 평가에는 Train/Synthetic 데이터가 각각 최소 6행 필요합니다.")

    real_features, fake_features = prepare_evaluation_features(train_data, synthetic_data, prepared_dir)
    coverage = evaluate_coverage(real_features, fake_features)
    clipped_coverage = evaluate_clipped_coverage(real_features, fake_features)
    pcd = evaluate_pcd(train_data, synthetic_data, prepared_dir)

    # 모델별 평가 결과 저장
    output_dir = save_synthetic_eval_inputs(train_data, test_data, synthetic_data, model_name,
                                            results_dir, prepared_dir)
    results = {"Coverage": coverage, "Clipped Coverage": clipped_coverage, "PCD": pcd}
    pd.DataFrame([results]).to_csv(output_dir / "distance_pcd_results.csv", index=False, encoding="utf-8-sig")

    print("Synthetic Eval 평가 시작...")
    run_synthetic_eval(output_dir, model_name)
    return results


if __name__ == '__main__':
    main()
#%%    