import tempfile
from pathlib import Path

import torch

from modules.train import build_model, load_split, train_model


def test_gaussian_llm_training():
    # 기존 전처리 데이터 불러오기
    prepared_dir = Path("datasets/data/prepared")
    train_data = load_split("train", prepared_dir)

    # 실제 학습 데이터의 변수 구성
    d_numerical = 4
    categories = [6, 3, 22, 13, 3]

    print("학습 데이터 크기:", len(train_data["x_cat"]))
    print("범주형 변수 수:", len(categories))

    # 테스트용 Rating Prior (실제 LLM Embedding 아님)
    means = torch.zeros(5, 4)
    frequencies = torch.bincount(
        train_data["x_cat"][:, 0].long(),
        minlength=6
    )[1:].float()
    frequencies = frequencies / frequencies.sum()

    # 실제 Prior 파일과 구분되는 임시 테스트 파일
    with tempfile.TemporaryDirectory() as temp_dir:
        prior_path = Path(temp_dir) / "test_rating_prior.pt"

        prior_info = {
            "means": means,
            "sigma": 0.25,
            "frequencies": frequencies,
            "column": 0,
            "d_token": 4,
            "d_numerical": d_numerical,
            "num_categories": categories,
        }

        torch.save(prior_info, prior_path)
        saved_prior_path = Path("datasets/data/checkpoints/test_llm_prior/test_rating_prior.pt").resolve()
        torch.save(prior_info, saved_prior_path)

        print("임시 LLM Prior 파일 생성 완료!")

        # 임시 LLM Prior를 적용한 Gaussian VAE 생성
        config = {
            "num_layers": 1,
            "d_token": 4,
            "use_llm_prior": True,
            "llm_prior_path": str(saved_prior_path),
        }

        metadata = {
            "num_continuous_features": d_numerical,
            "num_categories": categories,
        }

        model = build_model("gaussian_vae", metadata, config)

        assert model.use_llm_prior is True
        print("실제 데이터 구조의 LLM Prior 모델 생성 통과!")
        
        # 전체 학습 전 소규모 데이터로 동작 확인
        small_train = {
            "x_num": train_data["x_num"][:32],
            "x_cat": train_data["x_cat"][:32],
        }

        print("테스트용 학습 데이터:", len(small_train["x_cat"]))
        
        # 소규모 학습 테스트 설정
        config.update({
            "seed": 42,
            "device": "cpu",
            "epochs": 1,
            "batch_size": 16,
            "lr": 0.001,
            "beta": 0.1,
            "warmup": 1,
            "patience": 2,
            "lr_scheduler": "none",
        })
        
        trained_model, history = train_model(model, small_train, config)
        print("LLM Prior 1 epoch 학습 테스트 통과!")
        
        # 테스트용 체크포인트 저장
        checkpoint_path = (
            Path("datasets/data/checkpoints/test_llm_prior")
            / "gaussian_vae.pt"
        )

        torch.save({
            "model": "gaussian_vae",
            "state_dict": trained_model.state_dict(),
            "config": config,
            "metadata": metadata,
        }, checkpoint_path)

        print("테스트용 체크포인트 저장 완료!")

if __name__ == "__main__":
    test_gaussian_llm_training()