# %% 1. 공통 VAE 모듈 불러오기

import torch
import torch.nn as nn

from vae_common import (
    CategoricalEmbedding,
    VAEEncoder,
    VAEDecoder,
    reparameterize
)

print("공통 VAE 모듈 불러오기 성공!")
# %% 2. Gaussian VAE 모델 정의

class GaussianVAE(nn.Module):
    def __init__(
        self,
        cardinalities=(300, 5, 2),
        embedding_dims=(16, 4, 2),
        hidden_dim=128,
        latent_dim=8,
        num_features=1
    ):
        super().__init__()

        self.latent_dim = latent_dim

        # Embedding Layer
        self.embedding = CategoricalEmbedding(
            cardinalities, embedding_dims
        )

        # Encoder
        input_dim = sum(embedding_dims) + num_features

        self.encoder = VAEEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim
        )

        # Decoder
        self.decoder = VAEDecoder(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            cardinalities=cardinalities,
            num_features=num_features
        )

    def forward(self, x_cat, x_num):
        embedded = self.embedding(x_cat)
        x = torch.cat([embedded, x_num], dim=1)

        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)

        cat_logits, num_output = self.decoder(z)

        return cat_logits, num_output, mu, logvar
    # %% 3. Gaussian VAE 연결 테스트

model = GaussianVAE()

x_cat = torch.tensor([
    [10, 4, 1],
    [25, 3, 0],
    [50, 2, 1]
], dtype=torch.long)

x_num = torch.tensor([
    [0.0],
    [1.0],
    [2.0]
], dtype=torch.float32)

cat_logits, num_output, mu, logvar = model(x_cat, x_num)

print("Gaussian VAE 연결 성공!")
print("범주형 출력:", [x.shape for x in cat_logits])
print("수치형 출력:", num_output.shape)
print("잠재평균:", mu.shape)
print("잠재 로그분산:", logvar.shape)
# %% 4. Gaussian VAE 손실함수

import torch.nn.functional as F

def gaussian_vae_loss(
    cat_logits, num_output,
    x_cat, x_num, mu, logvar,
    beta=0.15
):
    # 범주형 재구성 손실
    cat_loss = sum(
        F.cross_entropy(logits, x_cat[:, i])
        for i, logits in enumerate(cat_logits)
    )

    # 수치형 재구성 손실
    num_loss = F.mse_loss(num_output, x_num)

    # 표준정규 Prior에 대한 KL Divergence
    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1
    ).mean()

    # 전체 손실
    recon_loss = cat_loss + num_loss
    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss


# 손실함수 검증
total_loss, recon_loss, kl_loss = gaussian_vae_loss(
    cat_logits, num_output,
    x_cat, x_num, mu, logvar
)

print("전체 손실:", total_loss.item())
print("재구성 손실:", recon_loss.item())
print("KL Divergence:", kl_loss.item())
# %% 5. Gaussian VAE 학습 함수

from torch.utils.data import DataLoader, TensorDataset

def train_gaussian_vae(
    model,
    dataloader,
    epochs=10,
    learning_rate=0.001,
    beta=0.15,
    device="cpu"
):
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = []

    for epoch in range(epochs):
        model.train()

        total_loss_sum = 0.0
        recon_loss_sum = 0.0
        kl_loss_sum = 0.0
        total_samples = 0

        for batch_cat, batch_num in dataloader:
            batch_cat = batch_cat.to(device)
            batch_num = batch_num.to(device)

            optimizer.zero_grad()

            # Forward Pass
            cat_logits, num_output, mu, logvar = model(
                batch_cat, batch_num
            )

            # 손실 계산
            loss, recon, kl = gaussian_vae_loss(
                cat_logits, num_output,
                batch_cat, batch_num,
                mu, logvar,
                beta=beta
            )

            # 역전파 및 업데이트
            loss.backward()
            optimizer.step()

            batch_size = batch_cat.size(0)

            total_loss_sum += loss.item() * batch_size
            recon_loss_sum += recon.item() * batch_size
            kl_loss_sum += kl.item() * batch_size
            total_samples += batch_size

        avg_loss = total_loss_sum / total_samples
        avg_recon = recon_loss_sum / total_samples
        avg_kl = kl_loss_sum / total_samples

        history.append({
            "epoch": epoch + 1,
            "loss": avg_loss,
            "recon_loss": avg_recon,
            "kl_loss": avg_kl
        })

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {avg_loss:.4f}, "
            f"Recon: {avg_recon:.4f}, "
            f"KL: {avg_kl:.4f}"
        )

    return model, history
# %% 6. Gaussian VAE 학습 테스트

torch.manual_seed(42)

# 테스트용 데이터
test_dataset = TensorDataset(x_cat, x_num)

test_loader = DataLoader(
    test_dataset,
    batch_size=3,
    shuffle=True
)

# 새 모델 생성
test_model = GaussianVAE()

# 10 Epoch 학습
trained_model, history = train_gaussian_vae(
    model=test_model,
    dataloader=test_loader,
    epochs=10,
    learning_rate=0.001,
    beta=0.15,
    device="cpu"
)

print("Gaussian VAE 학습 테스트 완료!")
# %% 7. Gaussian VAE 합성 데이터 생성

def generate_synthetic_data(model, n_samples=5, device="cpu"):
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        # Gaussian Prior에서 잠재변수 샘플링
        z = torch.randn(
            n_samples,
            model.latent_dim,
            device=device
        )

        # Decoder 실행
        cat_logits, num_output = model.decoder(z)

        # 범주형 데이터 샘플링
        synthetic_cat = torch.stack([
            torch.distributions.Categorical(logits=logits).sample()
            for logits in cat_logits
        ], dim=1)

        synthetic_num = num_output

    return synthetic_cat.cpu(), synthetic_num.cpu()


# 학습한 모델로 합성 데이터 생성
synthetic_cat, synthetic_num = generate_synthetic_data(
    trained_model,
    n_samples=5
)

print("합성 범주형 데이터 크기:", synthetic_cat.shape)
print("합성 수치형 데이터 크기:", synthetic_num.shape)
print("합성 범주형 데이터:")
print(synthetic_cat)
print("합성 수치형 데이터:")
print(synthetic_num)
# %% 8. Gaussian VAE 모델 저장

from pathlib import Path

# 현재 작업 위치 확인
print("현재 작업 위치:", Path.cwd())

# checkpoints 폴더 위치 설정
current_dir = Path.cwd()

if current_dir.name == "KNK":
    save_dir = current_dir / "checkpoints"
else:
    save_dir = current_dir / "notebooks" / "KNK" / "checkpoints"

save_dir.mkdir(parents=True, exist_ok=True)

save_path = save_dir / "gaussian_vae_model_test.pt"

# 모델과 학습 설정 저장
torch.save({
    "model_state_dict": trained_model.state_dict(),
    "cardinalities": [300, 5, 2],
    "embedding_dims": [16, 4, 2],
    "hidden_dim": 128,
    "latent_dim": 8,
    "num_features": 1,
    "history": history
}, save_path)

print("Gaussian VAE 저장 완료!")
print("저장 경로:", save_path.resolve())
# %% 9. Gaussian VAE 모델 불러오기 및 검증

# 저장된 모델 정보 불러오기
checkpoint = torch.load(
    save_path,
    map_location="cpu",
    weights_only=True
)

# 저장된 설정으로 새로운 모델 생성
loaded_model = GaussianVAE(
    cardinalities=checkpoint["cardinalities"],
    embedding_dims=checkpoint["embedding_dims"],
    hidden_dim=checkpoint["hidden_dim"],
    latent_dim=checkpoint["latent_dim"],
    num_features=checkpoint["num_features"]
)

# 학습된 가중치 적용
loaded_model.load_state_dict(
    checkpoint["model_state_dict"]
)

loaded_model.eval()

print("Gaussian VAE 모델 불러오기 성공!")

# 불러온 모델로 합성 데이터 생성
loaded_cat, loaded_num = generate_synthetic_data(
    loaded_model,
    n_samples=5
)

print("합성 범주형 데이터 크기:", loaded_cat.shape)
print("합성 수치형 데이터 크기:", loaded_num.shape)