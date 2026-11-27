
import tempfile
from pathlib import Path

import torch

from modules.gaussian_vae import Model_VAE


def test_gaussian_llm_prior():
    # 실제 LLM 임베딩이 아닌 테스트 전용 임시 Prior
    means = torch.tensor([
        [-2.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
    ])

    prior_info = {
        "means": means,
        "sigma": 0.25,
        "frequencies": torch.ones(5) / 5,
        "column": 0,
        "d_token": 4,
        "d_numerical": 4,
        "num_categories": [6, 3],
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        prior_path = Path(temp_dir) / "test_prior.pt"
        torch.save(prior_info, prior_path)

        model = Model_VAE(
            num_layers=1,
            d_numerical=4,
            categories=[6, 3],
            d_token=4,
            use_llm_prior=True,
            llm_prior_path=str(prior_path),
        )

        # 현재 배치의 rating 코드: 1~5
        x_num = torch.zeros(5, 4)
        x_cat = torch.tensor([
            [1, 1],
            [2, 1],
            [3, 1],
            [4, 1],
            [5, 1],
        ])

        # forward()로 rating 정보를 모델에 전달
        model(x_num, x_cat)

        # Posterior를 Prior와 동일하게 설정하면 KL은 0
        mu_z = torch.zeros(5, 7, 4)
        logvar_z = torch.zeros_like(mu_z)

        mu_z[:, 5, :] = means
        logvar_z[:, 5, :] = 2 * torch.log(torch.tensor(0.25))

        kl = model.kl(mu_z, logvar_z)
        assert torch.allclose(kl, torch.tensor(0.0), atol=1e-5)

        # 새로운 Prior에서 잠재변수 생성
        z = model.sample_z(100)
        assert z.shape == (100, 6, 4)
        assert torch.isfinite(z).all()
        assert torch.isclose(model.llm_prior_sigma, torch.tensor(0.25))
        z_large = model.sample_z(10000)
        assert abs(z_large[:, 4, 0].mean().item()) < 0.1
        assert abs(z_large[:, 4, 0].std().item() - (2.0625 ** 0.5)) < 0.1
        x_num_fake, x_cat_fake = model.sample(20)

        assert x_num_fake.shape == (20, 4)
        assert x_cat_fake.shape == (20, 2)
        assert torch.isfinite(x_num_fake).all()

        print("합성 데이터 생성 테스트 통과!")
        checkpoint_path = Path(temp_dir) / "gaussian_llm_checkpoint.pt"
        torch.save(model.state_dict(), checkpoint_path)
        loaded_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(loaded_state)
        restored_model = Model_VAE(
            num_layers=1,
            d_numerical=4,
            categories=[6, 3],
            d_token=4,
            use_llm_prior=True,
            llm_prior_path=str(prior_path)
        )
        restored_model.load_state_dict(loaded_state)
        for key, value in model.state_dict().items():
            assert torch.equal(value, restored_model.state_dict()[key])

        print("체크포인트 복원 검증 통과!")

        from modules.train import build_model

        built_model = build_model(
            "gaussian_vae",
            {"num_continuous_features": 4, "num_categories": [6, 3]},
            {
                "num_layers": 1,
                "d_token": 4,
                "use_llm_prior": True,
                "llm_prior_path": str(prior_path),
            },
        )

        assert built_model.use_llm_prior is True
        assert torch.equal(built_model.llm_prior_means, means)

        print("build_model LLM Prior 연결 테스트 통과!")
        from modules.train import vae_loss

        loss, nll_num, ce_cat, kl = vae_loss(
            built_model, x_num, x_cat, beta=0.1
        )

        assert torch.isfinite(loss)
        assert torch.isfinite(kl)

        print("LLM Prior 학습 손실 계산 테스트 통과!")
        optimizer = torch.optim.Adam(built_model.parameters(), lr=0.001)
        before = built_model.encoder.Tokenizer.weight.detach().clone()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        after = built_model.encoder.Tokenizer.weight.detach().clone()
        assert not torch.equal(before, after)
        print("LLM Prior 가중치 업데이트 테스트 통과!")

        print("LLM Prior KL 테스트 통과!")
        print("학습 손실 테스트 KL 값:", kl.item())
        print("sample_z 크기:", tuple(z.shape))


if __name__ == "__main__":
    test_gaussian_llm_prior()
