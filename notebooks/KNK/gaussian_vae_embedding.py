# %% 1. 라이브러리 및 Embedding Layer 정의

import torch
import torch.nn as nn

class CategoricalEmbedding(nn.Module):
    def __init__(self, cardinalities, embedding_dims):
        super().__init__()

        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=k, embedding_dim=p)
            for k, p in zip(cardinalities, embedding_dims)
        ])

    def forward(self, x_cat):
        embedded = [
            emb(x_cat[:, i])
            for i, emb in enumerate(self.embeddings)
        ]

        return torch.cat(embedded, dim=1)

# %% 2. Embedding Layer 작동 확인

# 범주형 변수별 Cardinality
cardinalities = [300, 5, 2]

# 범주형 변수별 Embedding Dimension
embedding_dims = [16, 4, 2]

# Embedding Layer 생성
embedding_layer = CategoricalEmbedding(
    cardinalities=cardinalities,
    embedding_dims=embedding_dims
)

# 테스트용 범주형 데이터 (3개 리뷰)
x_cat = torch.tensor([
    [10, 4, 1],
    [25, 3, 0],
    [50, 2, 1]
], dtype=torch.long)

# Embedding 실행
embedded_x = embedding_layer(x_cat)

print("입력 데이터 크기:", x_cat.shape)
print("Embedding 결과 크기:", embedded_x.shape)
print("Embedding 결과:")
print(embedded_x)
# %% 3. Gaussian VAE Encoder 정의

class VAEEncoder(nn.Module):
    def __init__(self, input_dim=23, hidden_dim=128, latent_dim=8):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.network(x)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

# 테스트용 수치형 변수
x_num = torch.tensor([
    [0.0],
    [1.0],
    [2.0]
], dtype=torch.float32)

# 범주형 임베딩과 수치형 변수 결합
encoder_input = torch.cat([embedded_x, x_num], dim=1)

# Encoder 생성
encoder = VAEEncoder(
    input_dim=encoder_input.shape[1],
    hidden_dim=128,
    latent_dim=8
)

# Encoder 실행
mu, logvar = encoder(encoder_input)

print("Encoder 입력 크기:", encoder_input.shape)
print("잠재평균 크기:", mu.shape)
print("잠재 로그분산 크기:", logvar.shape)
# %% 4. Reparameterization Trick

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    z = mu + eps * std
    return z

# 잠재변수 샘플링
z = reparameterize(mu, logvar)

print("잠재변수 z 크기:", z.shape)
print("잠재변수 z:")
print(z)
# %% 5. Gaussian VAE Decoder 정의

class VAEDecoder(nn.Module):
    def __init__(self, latent_dim=8, hidden_dim=128,
                 cardinalities=(300, 5, 2)):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.cat_heads = nn.ModuleList([
            nn.Linear(hidden_dim, k)
            for k in cardinalities
        ])

        self.num_head = nn.Linear(hidden_dim, 1)

    def forward(self, z):
        h = self.network(z)

        cat_logits = [
            head(h) for head in self.cat_heads
        ]

        num_output = self.num_head(h)

        return cat_logits, num_output


# Decoder 생성
decoder = VAEDecoder(
    latent_dim=8,
    hidden_dim=128,
    cardinalities=(300, 5, 2)
)

# Decoder 실행
cat_logits, num_output = decoder(z)

print("asin 출력 크기:", cat_logits[0].shape)
print("rating 출력 크기:", cat_logits[1].shape)
print("verified_purchase 출력 크기:", cat_logits[2].shape)
print("helpful_vote 출력 크기:", num_output.shape)
# %% 6. Gaussian VAE 손실함수 정의

import torch.nn.functional as F

def vae_loss(cat_logits, num_output, x_cat, x_num,
             mu, logvar, beta=0.15):

    # 1. 범주형 변수 재구성 손실
    cat_loss = sum(
        F.cross_entropy(logits, x_cat[:, i])
        for i, logits in enumerate(cat_logits)
    )

    # 2. 수치형 변수 재구성 손실
    num_loss = F.mse_loss(num_output, x_num)

    # 3. Gaussian Prior와의 KL Divergence
    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1
    ).mean()

    # 4. 전체 손실
    recon_loss = cat_loss + num_loss
    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss


# 손실함수 실행
total_loss, recon_loss, kl_loss = vae_loss(
    cat_logits, num_output, x_cat, x_num,
    mu, logvar
)

print("전체 손실:", total_loss.item())
print("재구성 손실:", recon_loss.item())
print("KL Divergence:", kl_loss.item())
# %% 7. Gaussian VAE 전체 모델 정의

class GaussianVAE(nn.Module):
    def __init__(
        self,        cardinalities=(300, 5, 2),
        embedding_dims=(16, 4, 2),
        hidden_dim=128,
        latent_dim=8
    ):
        super().__init__()

        # 1. Embedding Layer
        self.embedding = CategoricalEmbedding(
            cardinalities, embedding_dims
        )

        # 2. Encoder
        input_dim = sum(embedding_dims) + 1

        self.encoder = VAEEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim
        )

        # 3. Decoder
        self.decoder = VAEDecoder(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            cardinalities=cardinalities
        )

    def forward(self, x_cat, x_num):

        # 범주형 데이터 임베딩
        embedded = self.embedding(x_cat)

        # 수치형 데이터 결합
        x = torch.cat([embedded, x_num], dim=1)

        # Encoder
        mu, logvar = self.encoder(x)

        # Reparameterization
        z = reparameterize(mu, logvar)

        # Decoder
        cat_logits, num_output = self.decoder(z)

        return cat_logits, num_output, mu, logvar


# 모델 생성
model = GaussianVAE()

# 테스트 데이터로 전체 모델 실행
cat_logits, num_output, mu, logvar = model(x_cat, x_num)

print("Gaussian VAE 전체 모델 연결 완료!")
print("asin 출력:", cat_logits[0].shape)
print("rating 출력:", cat_logits[1].shape)
print("verified_purchase 출력:", cat_logits[2].shape)
print("helpful_vote 출력:", num_output.shape)
print("잠재평균:", mu.shape)
print("잠재 로그분산:", logvar.shape)
# %% 8. Gaussian VAE 학습 스텝 검증

# Optimizer 설정
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# 학습 모드 설정
model.train()

# 기존 기울기 초기화
optimizer.zero_grad()

# Forward Pass
cat_logits, num_output, mu, logvar = model(x_cat, x_num)

# Loss 계산
total_loss, recon_loss, kl_loss = vae_loss(
    cat_logits, num_output,
    x_cat, x_num,
    mu, logvar,
    beta=0.15
)

# Backpropagation
total_loss.backward()

# Embedding Layer의 기울기 확인
embedding_grad = model.embedding.embeddings[0].weight.grad

print("학습 전 손실:", total_loss.item())
print("Embedding gradient 존재:", embedding_grad is not None)

# 파라미터 업데이트
optimizer.step()

print("Optimizer 업데이트 완료!")
# %% 9. Gaussian VAE 학습 루프 정의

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

            # Loss 계산
            loss, recon, kl = vae_loss(
                cat_logits,
                num_output,
                batch_cat,
                batch_num,
                mu,
                logvar,
                beta=beta
            )

            # Backpropagation
            loss.backward()
            optimizer.step()

            # Epoch 평균 손실 계산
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
# %% 10. 테스트 데이터로 학습 루프 검증

# 재현성을 위한 난수 고정
torch.manual_seed(42)

# 기존 테스트 데이터 사용
test_dataset = TensorDataset(x_cat, x_num)

test_loader = DataLoader(
    test_dataset,
    batch_size=3,
    shuffle=True
)

# 새로운 Gaussian VAE 모델 생성
test_model = GaussianVAE()

# 학습 실행
trained_model, history = train_gaussian_vae(
    model=test_model,
    dataloader=test_loader,
    epochs=10,
    learning_rate=0.001,
    beta=0.15,
    device="cpu"
)

print("Gaussian VAE 학습 루프 검증 완료!")
# %% 11. Gaussian VAE 합성 데이터 생성

def generate_synthetic_data(model, n_samples=5, device="cpu"):
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        # 표준정규 Prior에서 잠재변수 샘플링
        z = torch.randn(n_samples, model.encoder.fc_mu.out_features,
                        device=device)

        # Decoder 실행
        cat_logits, num_output = model.decoder(z)

        # 범주형 변수 샘플링
        synthetic_cat = torch.stack([
            torch.distributions.Categorical(logits=logits).sample()
            for logits in cat_logits
        ], dim=1)

        # 수치형 변수 출력
        synthetic_num = num_output

    return synthetic_cat.cpu(), synthetic_num.cpu()


# 합성 데이터 생성 테스트
synthetic_cat, synthetic_num = generate_synthetic_data(
    trained_model,
    n_samples=5
)

print("합성 범주형 데이터 크기:", synthetic_cat.shape)
print("합성 수치형 데이터 크기:", synthetic_num.shape)

print("\n합성 범주형 데이터:")
print(synthetic_cat)

print("\n합성 수치형 데이터:")
print(synthetic_num)
# %% 12. Gaussian VAE 모델 저장

from pathlib import Path

# 저장 폴더 생성
save_dir = Path("notebooks/KNK/checkpoints")
save_dir.mkdir(parents=True, exist_ok=True)

# 모델 저장 경로
save_path = save_dir / "gaussian_vae_test.pt"

# 학습된 모델 파라미터와 설정 저장
torch.save({
    "model_state_dict": trained_model.state_dict(),
    "cardinalities": [300, 5, 2],
    "embedding_dims": [16, 4, 2],
    "hidden_dim": 128,
    "latent_dim": 8,
    "history": history
}, save_path)

print("모델 저장 완료!")
print("저장 경로:", save_path.resolve())
# %% 13. 저장된 Gaussian VAE 모델 불러오기

from pathlib import Path

# 모델 저장 경로
load_path = Path(
    r"C:\uos_capstone\UOS_Capstone_2026-2"
) / "notebooks" / "KNK" / "checkpoints" / "gaussian_vae_test.pt"

# 저장된 모델 정보 불러오기
checkpoint = torch.load(
    load_path,
    map_location="cpu",
    weights_only=True
)

# 저장된 설정으로 모델 생성
loaded_model = GaussianVAE(
    cardinalities=checkpoint["cardinalities"],
    embedding_dims=checkpoint["embedding_dims"],
    hidden_dim=checkpoint["hidden_dim"],
    latent_dim=checkpoint["latent_dim"]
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