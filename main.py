"""Prepare shared experiment inputs, then train a synthetic data model.

Run from the project root:
  python main.py --model gaussian_vae              # prepare -> train
  python main.py --model gmvae --skip-prepare      # train on saved prepared inputs
  python main.py --model tabsyn --skip-prepare     # VAE -> latent diffusion
  python main.py --prepare-only                    # prepare only
"""
#%%
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from datasets.raw_data import load_raw_data
from datasets.preprocess import preprocess_data
from modules.train import BETA_SCHEDULES, MODELS, SCHEDULERS, build_model, load_split, train_model

PROJECT_DIR = Path(__file__).resolve().parent

# Default (initial beta, minimum beta) when --beta / --min-beta are not given.
# Prior-sampling models stop at 0.1; diffusion models use the TabSyn defaults.
BETA_DEFAULTS = {"diffusion": (0.01, 1e-5), "prior": (0.5, 0.1)}

# Preprocessing settings recorded in metadata.json
DATA_KEYS = ["review_path", "product_path", "without_products", "sample_size", "seed", "test_size",
             "validation_size", "split_strategy", "include_price", "output_dir"]


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    data = parser.add_argument_group("data")
    data.add_argument("--review-path", default="All_Beauty.jsonl")
    data.add_argument("--product-path", default="meta_All_Beauty.jsonl")
    data.add_argument("--without-products", action="store_true")
    data.add_argument("--sample-size", type=int, default=30000)
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--test-size", type=float, default=0.2)
    data.add_argument("--validation-size", type=float, default=0.1)
    data.add_argument("--split-strategy", choices=["random", "group"], default="random")
    data.add_argument("--include-price", action="store_true",
                      help="Include price despite its high missingness")
    data.add_argument("--output-dir", default="datasets/data/prepared")
    data.add_argument("--skip-prepare", action="store_true", help="use saved prepared inputs")
    data.add_argument("--prepare-only", action="store_true", help="prepare inputs without training")

    model = parser.add_argument_group("model")
    model.add_argument("--model", choices=sorted(MODELS), default="gaussian_vae")
    model.add_argument("--num-layers", type=int, default=2)
    model.add_argument("--d-token", type=int, default=4)
    model.add_argument("--n-head", type=int, default=1)
    model.add_argument("--factor", type=int, default=32)
    model.add_argument("--n-components", type=int, default=50, help="number of GMVAE mixture components")
    model.add_argument("--dim-t", type=int, default=1024, help="diffusion MLP width")
    model.add_argument("--num-steps", type=int, default=50, help="number of denoising steps for sampling")
    model.add_argument("--llm-prior-path", default="datasets/data/prepared/llm_rating_prior.pt",
                       help="prior file for gmvae_llm / hybrid_llm (rating: modules.llm_prior, product: product_cluster_prior.pt; --d-token must match its PCA dimension)")
    model.add_argument("--numeric-mse", action="store_true",
                       help="hybrid_llm: reconstruct continuous features with MSE as in TabSyn")

    train = parser.add_argument_group("train")
    train.add_argument("--epochs", type=int, default=4000)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--beta-schedule", choices=BETA_SCHEDULES, default="tabsyn",
                       help="tabsyn: decay beta when the validation CE stalls / warmup: increase 0 -> beta, then fix")
    train.add_argument("--beta", type=float, default=None,
                       help="KL weight (tabsyn: initial, warmup: final). default: BETA_DEFAULTS")
    train.add_argument("--min-beta", type=float, default=None, help="tabsyn: minimum beta. default: BETA_DEFAULTS")
    train.add_argument("--beta-decay", type=float, default=0.7, help="tabsyn: beta decay factor")
    train.add_argument("--beta-patience", type=int, default=10,
                       help="tabsyn: epochs without CE improvement before decaying beta")
    train.add_argument("--warmup", type=int, default=10, help="warmup: epochs to increase beta from 0")
    train.add_argument("--patience", type=int, default=200, help="early stopping patience")
    train.add_argument("--lr-scheduler", choices=SCHEDULERS, default="plateau",
                       help="learning rate scheduler")
    train.add_argument("--lr-gamma", type=float, default=0.95,
                       help="exponential: decay per epoch")
    train.add_argument("--lr-factor", type=float, default=0.95, help="plateau/step: decay factor")
    train.add_argument("--lr-patience", type=int, default=10,
                       help="plateau: patience")
    train.add_argument("--lr-step-size", type=int, default=20, help="step: step size in epochs")
    train.add_argument("--min-lr", type=float, default=1e-5, help="minimum learning rate")
    train.add_argument("--diffusion-epochs", type=int, default=10000, help="maximum diffusion epochs")
    train.add_argument("--diffusion-batch-size", type=int, default=4096)
    train.add_argument("--diffusion-lr", type=float, default=1e-3)
    train.add_argument("--diffusion-patience", type=int, default=500,
                       help="diffusion early stopping patience")
    train.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    train.add_argument("--checkpoint-dir", default="datasets/data/checkpoints")
    args = parser.parse_args()

    # Fill model-specific defaults (also saved in the checkpoint config)
    kind = "diffusion" if hasattr(MODELS[args.model], "fit_diffusion") else "prior"
    default_beta, default_min_beta = BETA_DEFAULTS[kind]
    if args.beta is None:
        args.beta = default_beta if args.beta_schedule == "tabsyn" else 0.1
    if args.min_beta is None:
        args.min_beta = default_min_beta
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_DIR / path


def prepare_data(config, output):
    config = {key: config[key] for key in DATA_KEYS}
    if config["without_products"]:
        config.pop("product_path")
    data, continuous, categorical, integers, target = load_raw_data(config)
    if not config["include_price"] and "price" in continuous:
        continuous.remove("price")
    config.update(
        continuous_features=continuous, categorical_features=categorical,
        integer_features=integers, classification_target=target,
        log_features=[col for col in [*integers, "price"] if col in continuous],
    )
    prepared = preprocess_data(data, config)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        np.savez_compressed(output / f"{name}.npz", **getattr(prepared, name),
                            row_positions=prepared.split_indices[name])
    joblib.dump(prepared.preprocessor, output / "preprocessor.joblib")
    columns = list(dict.fromkeys(continuous + categorical + ["parent_asin", "user_id"]))
    data[columns].to_csv(output / "sample_features.csv", index=False)
    report = {
        **prepared.metadata, "config": config,
        "raw_data_report": data.attrs["raw_data_report"],
        "array_contract": "x_num: float32 [N,D_num]; x_cat: int64 [N,D_cat]",
    }
    (output / "metadata.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(prepared.metadata, ensure_ascii=False, indent=2))
    print(f"Prepared inputs saved to {output}")


def main():
    args = get_args()
    config = vars(args).copy()
    output = resolve(args.output_dir)

    # 1. Prepare data
    if args.skip_prepare:
        if not (output / "metadata.json").exists():
            raise FileNotFoundError(f"No prepared inputs in {output}. Run without --skip-prepare.")
        print(f"Using prepared inputs in {output}")
    else:
        prepare_data(config, output)
    if args.prepare_only:
        return

    # 2. Build model
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    torch.manual_seed(args.seed)
    model = build_model(args.model, metadata, config)
    print(f"Model {args.model}: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"device {args.device} | epochs {args.epochs} (patience {args.patience}) | batch {args.batch_size} | "
          f"β {args.beta_schedule}: " + (f"{args.beta} → {args.min_beta}" if args.beta_schedule == "tabsyn"
                                         else f"0 → {args.beta} ({args.warmup} epoch)"))

    # 3. Train
    config["validation_data"] = load_split("validation", output)
    model, history = train_model(model, load_split("train", output), config)
    diffusion_history = None
    if hasattr(model, "fit_diffusion"):
        diffusion_history = model.fit_diffusion(
            load_split("train", output), epochs=args.diffusion_epochs, batch_size=args.diffusion_batch_size,
            lr=args.diffusion_lr, patience=args.diffusion_patience, seed=args.seed)

    # 4. Save the checkpoint with config and metadata
    checkpoint_dir = resolve(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    saved_config = {key: value for key, value in config.items() if key != "validation_data"}
    torch.save({"model": args.model, "state_dict": model.state_dict(), "config": saved_config,
                "metadata": metadata}, checkpoint_dir / f"{args.model}.pt")
    (checkpoint_dir / f"{args.model}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if diffusion_history is not None:
        (checkpoint_dir / f"{args.model}_diffusion_history.json").write_text(
            json.dumps(diffusion_history, indent=2), encoding="utf-8")
    print(f"Model saved to {checkpoint_dir / f'{args.model}.pt'}")

    # 5. Quick sample check against train data
    model.eval()
    syn_num, syn_cat = model.sample(2000)
    real = load_split("train", output)
    print("numeric mean  real", real["x_num"].mean(0).numpy().round(2), " synthetic", syn_num.mean(0).numpy().round(2))
    print("numeric std   real", real["x_num"].std(0).numpy().round(2), " synthetic", syn_num.std(0).numpy().round(2))
    for i, (name, k) in enumerate(zip(metadata["categorical_features"], metadata["num_categories"])):
        p = np.bincount(real["x_cat"][:, i].numpy(), minlength=k) / len(real["x_cat"])
        q = np.bincount(syn_cat[:, i].numpy(), minlength=k) / len(syn_cat)
        print(f"{name:18s} category TV distance {0.5 * np.abs(p - q).sum():.3f}")


if __name__ == "__main__":
    main()
#%%