"""
모형 생성·학습 (main.py에서 호출)

  손실  -ELBO = 연속 변수 Gaussian NLL + 범주 변수 Cross-Entropy + β · KL
  KL 항은 각 모형의 kl()을 사용 (Gaussian VAE: N(0, I), GMVAE: 혼합정규 사전분포)

모형이 지켜야 할 형태 (MODELS에 등록하는 모든 모형 공통)
  __init__(d_numerical, categories, ...)       나머지 인자는 config에서 같은 이름의 값을 찾아 넣음
  forward(x_num, x_cat) → (recon_x_num, recon_x_logvar, recon_x_cat, mu_z, logvar_z)
  kl(mu_z, logvar_z)    → 배치 평균 KL
  sample(n)             → (x_num, x_cat)
"""
import inspect
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from modules.gaussian_vae import Model_VAE
from modules.gmvae import Model_GMVAE
from modules.tabsyn import Model_TabSyn
from modules.gmvae_llm import Model_GMVAE_LLM
from modules.hybrid_llm import Model_HybridLLM

# 새 모형은 여기에 한 줄 추가하면 main.py의 --model 선택지에 나타남
MODELS = {
    "gaussian_vae": Model_VAE,
    "gmvae": Model_GMVAE,
    "tabsyn": Model_TabSyn,         # VAE 학습 뒤 main.py에서 fit_diffusion()으로 잠재공간 Diffusion 학습
    "gmvae_llm": Model_GMVAE_LLM,   # (테스트) GMVAE + LLM 사전분포. --llm-prior-path 파일 필요
    "hybrid_llm": Model_HybridLLM,  # GMVAE + LLM 사전분포 + 잠재공간 Diffusion. --llm-prior-path 파일 필요
}


def load_split(name, prepared_dir):
    """전처리 결과(train/validation/test.npz) → {'x_num': float32 Tensor, 'x_cat': int64 Tensor}"""
    data = np.load(Path(prepared_dir) / f"{name}.npz")
    return {"x_num": torch.from_numpy(data["x_num"]), "x_cat": torch.from_numpy(data["x_cat"])}


def build_model(name, metadata, config):
    """metadata.json의 변수 구성 + config의 하이퍼파라미터로 모형 생성
    생성자가 받는 인자만 config에서 골라 넣으므로 모형마다 다른 인자(n_components 등)도 그대로 동작"""
    model_class = MODELS[name]
    params = inspect.signature(model_class.__init__).parameters
    kwargs = {key: config[key] for key in params if key in config and key not in ("self", "d_numerical", "categories")}
    return model_class(d_numerical = metadata["num_continuous_features"],
                       categories = metadata["num_categories"], **kwargs)


def vae_loss(model, x_num, x_cat, beta):
    """배치 평균 -ELBO와 구성 요소 (연속 NLL, 범주 CE, KL)"""
    recon_num, recon_logvar, recon_cat, mu_z, logvar_z = model(x_num, x_cat)
    nll_num = 0.5 * (recon_logvar + (x_num - recon_num).pow(2) / recon_logvar.exp() + math.log(2 * math.pi))
    nll_num = nll_num.sum(dim = 1).mean()
    ce_cat = sum(F.cross_entropy(logits, x_cat[:, i]) for i, logits in enumerate(recon_cat))
    kl = model.kl(mu_z, logvar_z)
    return nll_num + ce_cat + beta * kl, nll_num, ce_cat, kl


SCHEDULERS = ("none", "exponential", "plateau", "cosine", "step")

# β(KL 가중치) 스케줄
#   warmup  β를 0에서 beta까지 warmup epoch 동안 키운 뒤 고정 (기존 동작). 감시 값 = 검증 손실
#   tabsyn  TabSyn 원본(tabsyn/vae/main.py) 방식: beta에서 시작, 검증 범주 CE가 beta_patience epoch 동안
#           개선되지 않으면 β × beta_decay, min_beta에서 멈춤. 감시 값 = 검증 범주 CE (β가 바뀌어도 비교 가능)
BETA_SCHEDULES = ("warmup", "tabsyn")


def build_scheduler(optimizer, config):
    """학습률 스케줄러. β warmup이 끝난 뒤(epoch > warmup)부터 epoch마다 한 번씩 갱신

      none         학습률 고정 (기존 동작)
      exponential  매 epoch lr × lr_gamma (지수 감소): lr_t = lr · lr_gamma^t,  t = warmup 이후 지난 epoch 수
                   예) lr 0.001, lr_gamma 0.95 → 10 epoch 뒤 0.001 · 0.95^10 ≈ 5.99e-4
      plateau      감시 손실(검증 손실, 없으면 학습 손실)이 lr_patience epoch를 넘게 줄지 않으면 lr × lr_factor
      cosine       warmup 이후 남은 epoch 동안 lr에서 min_lr까지 코사인 곡선으로 감소
      step         warmup 이후 lr_step_size epoch마다 lr × lr_factor (계단식)
    모든 경우 학습률은 min_lr 아래로 내려가지 않는다 (exponential·step은 계산 후 하한 적용)"""
    name = config.get("lr_scheduler", "none")
    factor, min_lr = config.get("lr_factor", 0.5), config.get("min_lr", 1e-5)
    if name not in SCHEDULERS:
        raise ValueError(f"lr_scheduler must be one of {SCHEDULERS}")
    if name == "none":
        return None
    if name == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma = config.get("lr_gamma", 0.95))
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode = "min", factor = factor, patience = config.get("lr_patience", 5), min_lr = min_lr)
    if name == "cosine":
        warmup = config["warmup"] if config.get("beta_schedule", "warmup") == "warmup" else 0
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max = max(config["epochs"] - warmup, 1), eta_min = min_lr)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size = config.get("lr_step_size", 20), gamma = factor)


def step_scheduler(scheduler, optimizer, monitored, min_lr):
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(monitored)
    else:
        scheduler.step()
        for group in optimizer.param_groups:                     # ExponentialLR·StepLR에는 하한이 없으므로 직접 적용
            group["lr"] = max(group["lr"], min_lr)


def train_model(model, train_data, config):
    """모형 학습. 검증 손실이 가장 낮았던 가중치를 모형에 되돌려 놓고 (model, history)를 반환

    config 키: epochs, batch_size, lr, beta, warmup, patience, device, seed, validation_data(없으면 학습 손실로 판단)
               lr_scheduler(기본 none), lr_factor, lr_patience, lr_step_size, min_lr  — build_scheduler 참고
               beta_schedule(기본 warmup), min_beta, beta_decay, beta_patience  — BETA_SCHEDULES 참고"""
    torch.manual_seed(config["seed"])
    device = torch.device(config["device"])
    model.to(device)

    loader = DataLoader(TensorDataset(train_data["x_num"], train_data["x_cat"]),
                        batch_size = config["batch_size"], shuffle = True)
    val = config.get("validation_data")
    optimizer = torch.optim.Adam(model.parameters(), lr = config["lr"])
    scheduler = build_scheduler(optimizer, config)

    schedule = config.get("beta_schedule", "warmup")
    if schedule not in BETA_SCHEDULES:
        raise ValueError(f"beta_schedule must be one of {BETA_SCHEDULES}")
    warmup = config["warmup"] if schedule == "warmup" else 0
    beta = config["beta"]
    history, best_loss, best_state, wait = [], float("inf"), None, 0
    for epoch in range(1, config["epochs"] + 1):
        if schedule == "warmup":
            beta = config["beta"] * min(1.0, epoch / max(warmup, 1))     # KL 가중치를 서서히 키움
        model.train()
        train_loss = 0.0
        for x_num, x_cat in loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            loss, *_ = vae_loss(model, x_num, x_cat, beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"epoch {epoch}: 손실이 발산했습니다 (lr이나 beta를 낮춰 보세요)")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(x_num)
        record = {"epoch": epoch, "beta": beta, "lr": optimizer.param_groups[0]["lr"],   # 이 epoch에 쓴 학습률
                  "train_loss": train_loss / len(loader.dataset)}

        # warmup: 검증 손실은 β를 최종값으로 고정해 계산해야 epoch 간 비교가 가능
        # tabsyn: 이번 epoch의 β로 기록만 하고, 감시는 β와 무관한 범주 CE로 함
        if val is not None:
            model.eval()
            with torch.no_grad():
                loss, nll_num, ce_cat, kl = vae_loss(model, val["x_num"].to(device), val["x_cat"].to(device),
                                                     config["beta"] if schedule == "warmup" else beta)
            record.update(val_loss = loss.item(), val_num = nll_num.item(), val_cat = ce_cat.item(), val_kl = kl.item())
        history.append(record)
        print(f"[{epoch:4d}] β {beta:.2e} lr {record['lr']:.2e} | train {record['train_loss']:.3f}"
              + (f" | val {record['val_loss']:.3f} (num {record['val_num']:.3f}, cat {record['val_cat']:.3f},"
                 f" kl {record['val_kl']:.2f})" if val is not None else ""), flush = True)

        if schedule == "tabsyn":
            monitored = record.get("val_cat", record["train_loss"])
        else:
            monitored = record.get("val_loss", record["train_loss"])
        if epoch > warmup:                         # β warmup 동안은 손실 함수가 바뀌는 중이므로 학습률 고정
            step_scheduler(scheduler, optimizer, monitored, config.get("min_lr", 1e-5))
        if monitored < best_loss:
            best_loss, wait = monitored, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch > warmup:
            wait += 1
            # TabSyn 원본과 같이 개선 없는 구간마다 한 번 줄임 (wait는 개선될 때만 0으로 돌아감)
            # 원본은 min_beta 아래로 한 번 더 내려가지만 여기서는 min_beta에서 정확히 멈춤
            min_beta = config.get("min_beta", 1e-5)
            if schedule == "tabsyn" and wait == config.get("beta_patience", 10) and beta > min_beta:
                beta = max(beta * config.get("beta_decay", 0.7), min_beta)
            if wait >= config["patience"]:
                print(f"조기 종료: {config['patience']} epoch 동안 개선 없음")
                break

    model.load_state_dict(best_state)
    print(f"최적 {'검증 범주 CE' if schedule == 'tabsyn' else '검증 손실'} {best_loss:.4f}")
    return model, history