#%%
import torch
import joblib
import argparse
from pathlib import Path
from modules.train import build_model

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
def get_args(debug):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["gaussian_vae", "gmvae"],
        # required=True,
        default="gaussian_vae"
    )

    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000
    )

    if debug:
        return parser.parse_args(args=[])
    else:
        return parser.parse_args()
#%%
def main():
    # 1. 실행 옵션 설정
    #%%
    args = get_args(debug=1)

#%%
    if args.n_samples <= 0:
        parser.error("--n-samples는 1 이상의 정수여야 합니다.")

    # 2. 학습된 모델 불러오기
    model, metadata = load_trained_model(args.model)

    # 3. 합성데이터 생성
    x_num, x_cat = generate_data(model, args.n_samples)

    # 4. 원본 데이터 형태로 역변환
    synthetic_data = restore_data(x_num, x_cat)

    # 5. CSV 파일 저장
    output_path = save_data(synthetic_data, args.model)

    print("합성데이터 생성 완료!")
    print("모델:", args.model)
    print("데이터 크기:", synthetic_data.shape)
    print("저장 경로:", output_path)
#%%
if __name__ == "__main__":
    main()
# %%
