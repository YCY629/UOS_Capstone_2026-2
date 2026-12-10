"""
Model construction and training.
Loss: -ELBO = Gaussian NLL (continuous) + cross-entropy (categorical) + beta * model.kl().
Every model in MODELS implements forward, kl and sample with the same signatures.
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

MODELS = {
    "gaussian_vae": Model_VAE,
    "gmvae": Model_GMVAE,
    "tabsyn": Model_TabSyn,
    "gmvae_llm": Model_GMVAE_LLM,
    "hybrid_llm": Model_HybridLLM,
}


def load_split(name, prepared_dir):
    data = np.load(Path(prepared_dir) / f"{name}.npz")
    return {"x_num": torch.from_numpy(data["x_num"]), "x_cat": torch.from_numpy(data["x_cat"])}


def build_model(name, metadata, config):
    """Pass only the constructor arguments found in config"""
    model_class = MODELS[name]
    params = inspect.signature(model_class.__init__).parameters
    kwargs = {key: config[key] for key in params if key in config and key not in ("self", "d_numerical", "categories")}
    return model_class(d_numerical = metadata["num_continuous_features"],
                       categories = metadata["num_categories"], **kwargs)


def vae_loss(model, x_num, x_cat, beta):
    recon_num, recon_logvar, recon_cat, mu_z, logvar_z = model(x_num, x_cat)
    nll_num = 0.5 * (recon_logvar + (x_num - recon_num).pow(2) / recon_logvar.exp() + math.log(2 * math.pi))
    nll_num = nll_num.sum(dim = 1).mean()
    ce_cat = sum(F.cross_entropy(logits, x_cat[:, i]) for i, logits in enumerate(recon_cat))
    kl = model.kl(mu_z, logvar_z)
    return nll_num + ce_cat + beta * kl, nll_num, ce_cat, kl


SCHEDULERS = ("none", "exponential", "plateau", "cosine", "step")

# warmup: increase beta from 0 to beta, then keep it fixed (monitor: validation loss)
# tabsyn: start at beta and multiply by beta_decay when the validation categorical CE stalls (monitor: validation CE)
BETA_SCHEDULES = ("warmup", "tabsyn")


def build_scheduler(optimizer, config):
    """Learning rate scheduler stepped once per epoch after the beta warmup. The lr never goes below min_lr."""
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
        for group in optimizer.param_groups:                     # lower bound for ExponentialLR and StepLR
            group["lr"] = max(group["lr"], min_lr)


def train_model(model, train_data, config):
    """Train the model and restore the weights with the best monitored loss"""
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
            beta = config["beta"] * min(1.0, epoch / max(warmup, 1))
        model.train()
        train_loss = 0.0
        for x_num, x_cat in loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            loss, *_ = vae_loss(model, x_num, x_cat, beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"epoch {epoch}: loss diverged (try a lower lr or beta)")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(x_num)
        record = {"epoch": epoch, "beta": beta, "lr": optimizer.param_groups[0]["lr"],
                  "train_loss": train_loss / len(loader.dataset)}

        # warmup: validation loss uses the final beta so epochs are comparable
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
        if epoch > warmup:
            step_scheduler(scheduler, optimizer, monitored, config.get("min_lr", 1e-5))
        if monitored < best_loss:
            best_loss, wait = monitored, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch > warmup:
            wait += 1
            min_beta = config.get("min_beta", 1e-5)
            if schedule == "tabsyn" and wait == config.get("beta_patience", 10) and beta > min_beta:
                beta = max(beta * config.get("beta_decay", 0.7), min_beta)
            if wait >= config["patience"]:
                print(f"early stopping: no improvement for {config['patience']} epochs")
                break

    model.load_state_dict(best_state)
    print(f"best {'validation CE' if schedule == 'tabsyn' else 'validation loss'} {best_loss:.4f}")
    return model, history