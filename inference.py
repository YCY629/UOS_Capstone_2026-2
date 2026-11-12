#%%
import numpy as np
import pandas as pd
import torch
import joblib
import argparse
import subprocess
import sys
from pathlib import Path
from modules.train import build_model
from prdc import compute_prdc
from dython.nominal import associations
from evaluation.clipped_coverage import ClippedDensityCoverage


def generate_data(model, n_samples):
    # 학습된 모형으로 합성데이터 생성
    model.eval()

    with torch.no_grad():
        x_num, x_cat = model.sample(n_samples)

    return x_num, x_cat

def restore_data(x_num, x_cat):
    # 저장된 전처리기 경로
    preprocessor_path = (
        Path(__file__).resolve().parent
        / "datasets/data/prepared/preprocessor.joblib"
    )

    # 학습할 때 사용한 전처리기 불러오기
    preprocessor = joblib.load(preprocessor_path)

    # 전처리된 합성데이터를 원래 형태로 복원
    synthetic_data = preprocessor.inverse_transform(
        x_num.detach().cpu().numpy(),
        x_cat.detach().cpu().numpy()
    )

    return synthetic_data

def save_data(data, model_name):
    # 합성데이터 저장 폴더
    output_dir = (
        Path(__file__).resolve().parent
        / "datasets/data/synthetic"
    )

    # 저장 폴더 생성
    output_dir.mkdir(parents=True, exist_ok=True)

    # CSV 파일 경로
    output_path = output_dir / f"{model_name}_synthetic.csv"

    # 합성데이터 저장
    data.to_csv(output_path, index=False, encoding="utf-8-sig")

    return output_path
#%%
def save_synthetic_eval_inputs(train_data, test_data, synthetic_data, model_name):
    # 모델별 입력 폴더를 분리하여 서로 덮어쓰지 않도록 한다.
    output_dir = (
        Path(__file__).resolve().parent
        / "datasets/data/synthetic_eval"
        / model_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    features = train_data.columns.tolist()
    train_data[features].to_csv(output_dir / "train.csv", index=False, encoding="utf-8-sig")
    test_data[features].to_csv(output_dir / "test.csv", index=False, encoding="utf-8-sig")
    synthetic_data[features].to_csv(output_dir / "synthetic.csv", index=False, encoding="utf-8-sig")
    return output_dir


def run_synthetic_eval(output_dir, model_name=None):
    # 교수님의 synthetic-eval 패키지는 기존 모델 환경과 분리해서 실행한다.
    output_dir = Path(output_dir).resolve()
    project_dir = Path(__file__).resolve().parent
    if sys.platform == "win32":
        eval_python = project_dir / ".venv_eval/Scripts/python.exe"
    else:
        eval_python = project_dir / ".venv_eval/bin/python"

    if not eval_python.is_file():
        raise FileNotFoundError(
            f"Synthetic Eval용 Python이 없습니다: {eval_python}\n"
            "학교 서버에서도 별도의 .venv_eval 환경을 준비해야 합니다."
        )

    # 별도 프로세스에는 CSV 파일을 전달한다. 평가 코드는 inference.py 내부에 유지한다.
    eval_code = r"""
import pandas as pd
from pathlib import Path
from synthetic_eval import evaluation

out = Path.cwd()
train = pd.read_csv(out / "train.csv")
test = pd.read_csv(out / "test.csv")
synthetic = pd.read_csv(out / "synthetic.csv")

# AttributeDisclosure가 문자열 범주를 수치로 처리하려 하므로 같은 매핑을 사용한다.
category_mapping = {"All Beauty": 0, "Premium Beauty": 1}
for df in (train, test, synthetic):
    df["product_category"] = df["product_category"].map(category_mapping)
    if df["product_category"].isna().any():
        raise ValueError("product_category에 알 수 없는 값 또는 결측값이 있습니다.")
    df["product_category"] = df["product_category"].astype(int)

continuous_features = ["helpful_vote", "review_length", "title_length", "image_count"]
categorical_features = ["rating", "verified_purchase", "review_year", "review_month", "product_category"]

results = evaluation.evaluate(
    synthetic, train, test,
    target="rating",
    continuous_features=continuous_features,
    categorical_features=categorical_features,
    device="cpu",
)
result_dict = results._asdict()
for name, value in result_dict.items():
    print(f"{name}: {value}")
result_path = out / "synthetic_eval_results.csv"
pd.DataFrame([result_dict]).to_csv(result_path, index=False, encoding="utf-8-sig")
print("Synthetic Eval 결과 저장 완료:", result_path)
"""
    subprocess.run([str(eval_python), "-c", eval_code], cwd=output_dir, check=True)
    return output_dir / "synthetic_eval_results.csv"


def load_trained_model(model_name):
    # 학습된 모델 파일 경로
    checkpoint_path = (
        Path(__file__).resolve().parent
        / "datasets/data/checkpoints"
        / f"{model_name}.pt"
    )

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

    return model, checkpoint["metadata"]
def get_args(debug=False):
    parser = argparse.ArgumentParser(description="Gaussian VAE / GMVAE inference and evaluation")
    parser.add_argument("--model", choices=["gaussian_vae", "gmvae"], default="gaussian_vae")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument(
        "--eval-max-rows", type=int, default=None,
        help="시험 실행 시 평가 데이터의 각 집합에서 사용할 최대 행 수 (기본값: 전체)",
    )
    return parser.parse_args(args=[] if debug else None)


def load_evaluation_data():
    # 전처리 데이터 폴더
    prepared_dir = (
        Path(__file__).resolve().parent
        / "datasets/data/prepared"
    )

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
def prepare_evaluation_features(train_data, synthetic_data):
    # 실제 데이터와 합성 데이터에 같은 표준화 및 원-핫 범주 순서를 적용한다.
    preprocessor_path = Path(__file__).resolve().parent / "datasets/data/prepared/preprocessor.joblib"
    preprocessor = joblib.load(preprocessor_path)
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
def evaluate_pcd(train_data, synthetic_data):
    # 실제 데이터와 합성 데이터의 변수 순서 일치
    synthetic_data = synthetic_data[train_data.columns].copy()

    # 범주형 변수 목록 불러오기
    preprocessor_path = (
        Path(__file__).resolve().parent
        / "datasets/data/prepared/preprocessor.joblib"
    )
    preprocessor = joblib.load(preprocessor_path)

    categorical_features = preprocessor.categorical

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
    args = get_args(debug=False)  # 명령줄 --model / --n-samples를 실제로 반영
    if args.n_samples <= 0:
        raise ValueError("--n-samples는 1 이상의 정수여야 합니다.")
    if args.eval_max_rows is not None and args.eval_max_rows < 6:
        raise ValueError("--eval-max-rows는 6 이상의 정수여야 합니다 (최근접 이웃 k=5).")

    model, metadata = load_trained_model(args.model)
    x_num, x_cat = generate_data(model, args.n_samples)
    synthetic_data = restore_data(x_num, x_cat)
    output_path = save_data(synthetic_data, args.model)

    print("합성데이터 생성 완료!")
    print("모델:", args.model)
    print("데이터 크기:", synthetic_data.shape)
    print("저장 경로:", output_path)

    evaluation_results = evaluate_synthetic_data(
        synthetic_data, args.model, eval_max_rows=args.eval_max_rows
    )
    print("평가 결과:", evaluation_results)


def evaluate_synthetic_data(synthetic_data, model_name, eval_max_rows=None):
    train_data, test_data = load_evaluation_data()
    synthetic_data = synthetic_data[train_data.columns].copy()

    if eval_max_rows is not None:
        # 시험 실행 시에는 세 집합 모두 고정 시드로 표본을 선택한다.
        # 평가 보고서에는 표본 사용 여부와 표본 크기를 반드시 명시한다.
        train_data = train_data.sample(n=min(eval_max_rows, len(train_data)), random_state=42).reset_index(drop=True)
        test_data = test_data.sample(n=min(eval_max_rows, len(test_data)), random_state=42).reset_index(drop=True)
        synthetic_data = synthetic_data.sample(n=min(eval_max_rows, len(synthetic_data)), random_state=42).reset_index(drop=True)
        print(f"[시험 평가] Train={len(train_data)}, Test={len(test_data)}, Synthetic={len(synthetic_data)}")
    else:
        print("[전체 평가] 21,000행의 근접 이웃 계산은 메모리/시간이 많이 필요할 수 있습니다.")

    if min(len(train_data), len(synthetic_data)) <= 5:
        raise ValueError("Coverage 평가에는 Train/Synthetic 데이터가 각각 최소 6행 필요합니다.")

    real_features, fake_features = prepare_evaluation_features(train_data, synthetic_data)
    coverage = evaluate_coverage(real_features, fake_features)
    clipped_coverage = evaluate_clipped_coverage(real_features, fake_features)
    pcd = evaluate_pcd(train_data, synthetic_data)

    # 결과는 두 모델이 덮어쓰지 않도록 모델별 폴더에 보관한다.
    output_dir = save_synthetic_eval_inputs(train_data, test_data, synthetic_data, model_name)
    results = {"Coverage": coverage, "Clipped Coverage": clipped_coverage, "PCD": pcd}
    pd.DataFrame([results]).to_csv(output_dir / "distance_pcd_results.csv", index=False, encoding="utf-8-sig")

    print("Synthetic Eval 평가 시작...")
    run_synthetic_eval(output_dir, model_name)
    return results


if __name__ == '__main__':
    main()
#%%    