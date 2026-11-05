# %% 1. 공통 라이브러리

import torch
import torch.nn as nn


# %% 2. Categorical Embedding

class CategoricalEmbedding(nn.Module):
    def __init__(self, cardinalities, embedding_dims):
        super().__init__()

        if len(cardinalities) != len(embedding_dims):
            raise ValueError("범주형 변수 개수와 임베딩 차원 개수가 다릅니다.")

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


# %% 3. VAE Encoder

class VAEEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=8):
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


# %% 4. Reparameterization Trick

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)

    return mu + eps * std


# %% 5. VAE Decoder

class VAEDecoder(nn.Module):
    def __init__(
        self,
        latent_dim=8,
        hidden_dim=128,
        cardinalities=(300, 5, 2),
        num_features=1
    ):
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

        self.num_head = nn.Linear(hidden_dim, num_features)

    def forward(self, z):
        h = self.network(z)

        cat_logits = [
            head(h) for head in self.cat_heads
        ]

        num_output = self.num_head(h)

        return cat_logits, num_output
# %% 6. 공통 VAE 모듈 작동 확인

# Embedding Layer 생성
embedding = CategoricalEmbedding(
    cardinalities=[300, 5, 2],
    embedding_dims=[16, 4, 2]
)

# 테스트용 범주형 데이터
x_cat = torch.tensor([
    [10, 4, 1],
    [25, 3, 0],
    [50, 2, 1]
], dtype=torch.long)

# Embedding 실행
embedded = embedding(x_cat)

# Encoder 실행
encoder = VAEEncoder(input_dim=23, latent_dim=8)
x_num = torch.tensor([[0.0], [1.0], [2.0]])
encoder_input = torch.cat([embedded, x_num], dim=1)

mu, logvar = encoder(encoder_input)

# 잠재변수 샘플링
z = reparameterize(mu, logvar)

# Decoder 실행
decoder = VAEDecoder(
    latent_dim=8,
    cardinalities=[300, 5, 2]
)

cat_logits, num_output = decoder(z)

print("Embedding:", embedded.shape)
print("잠재변수:", z.shape)
print("Decoder 범주형 출력:", [x.shape for x in cat_logits])
print("Decoder 수치형 출력:", num_output.shape)
