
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

        print("LLM Prior KL 테스트 통과!")
        print("KL 값:", kl.item())
        print("sample_z 크기:", tuple(z.shape))


if __name__ == "__main__":
    test_gaussian_llm_prior()
