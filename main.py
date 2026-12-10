"""Prepare shared experiment inputs, then train a synthetic data model.

프로젝트 루트에서:
  python3.14 main.py --model gaussian_vae              # 전처리 → 학습
  python3.14 main.py --model gmvae --skip-prepare      # 저장된 전처리 결과로 학습만
  python3.14 main.py --model tabsyn --skip-prepare     # VAE 학습 → 잠재공간 Diffusion 학습
  python3.14 main.py --prepare-only                    # 전처리만 (기존 main.py와 동일)

기본 학습 설정 (옵션 없이 실행하면 적용, 명령줄에서 바꾸면 그 값이 우선)
  4,000 epoch · 조기 종료 200 · 배치 512 · lr 1e-3 · ReduceLROnPlateau(0.95, 10) · 장치 자동(cuda 있으면 cuda)
  β 스케줄 tabsyn (BETA_DEFAULTS):
    사전분포에서 생성하는 모형 (gaussian_vae, gmvae, gmvae_llm)  β 0.5에서 시작 → 0.1에서 멈춤
    Diffusion으로 생성하는 모형 (tabsyn, hybrid_llm)            β 0.01에서 시작 → 1e-5에서 멈춤 (TabSyn 원본)
  기존 방식(β warmup 후 고정): --beta-schedule warmup --beta 0.1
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

# --beta / --min-beta를 주지 않았을 때 쓰는 (시작 β, 최소 β)
# 사전분포에서 z를 뽑는 모형은 β가 너무 작으면 z가 사전분포에서 멀어져 생성이 나빠지므로 0.1에서 멈춤
# Diffusion이 z 분포를 따로 학습하는 모형은 TabSyn 원본 값 사용
BETA_DEFAULTS = {"diffusion": (0.01, 1e-5), "prior": (0.5, 0.1)}

# 전처리에 쓰는 설정. metadata.json에는 이 값들만 기록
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
    data.add_argument("--skip-prepare", action="store_true", help="저장된 전처리 결과를 그대로 사용")
    data.add_argument("--prepare-only", action="store_true", help="전처리만 하고 학습하지 않음")

    model = parser.add_argument_group("model")
    model.add_argument("--model", choices=sorted(MODELS), default="gaussian_vae")
    model.add_argument("--num-layers", type=int, default=2)
    model.add_argument("--d-token", type=int, default=4)
    model.add_argument("--n-head", type=int, default=1)
    model.add_argument("--factor", type=int, default=32)
    model.add_argument("--n-components", type=int, default=50, help="GMVAE 혼합 성분 수")
    model.add_argument("--dim-t", type=int, default=1024, help="TabSyn: Diffusion MLP 폭")
    model.add_argument("--num-steps", type=int, default=50, help="TabSyn: 생성 시 노이즈 제거 단계 수")
    model.add_argument("--llm-prior-path", default="datasets/data/prepared/llm_rating_prior.pt",
                       help="gmvae_llm / hybrid_llm 사전분포 파일. 평점: python -m modules.llm_prior 결과, 제품명: python -m datasets.priors의 product_cluster_prior.pt (--d-token은 그 PCA 차원과 같아야 함)")
    model.add_argument("--numeric-mse", action="store_true",
                       help="hybrid_llm: 연속 변수 복원을 TabSyn과 같은 MSE로 학습 (디코더 σ = 1 고정)")

    train = parser.add_argument_group("train")
    train.add_argument("--epochs", type=int, default=4000)
    train.add_argument("--batch-size", type=int, default=512) #256, 512, 1024등으로 조절
    train.add_argument("--lr", type=float, default=1e-3) #1e-3, 2e-3등으로 조절
    train.add_argument("--beta-schedule", choices=BETA_SCHEDULES, default="tabsyn",
                       help="tabsyn: beta에서 시작해 검증 범주 CE가 정체되면 줄임 / warmup: 0→beta로 키운 뒤 고정")
    train.add_argument("--beta", type=float, default=None,
                       help="KL 가중치 (tabsyn: 시작값, warmup: 최종값). 기본: 모형별 BETA_DEFAULTS")
    train.add_argument("--min-beta", type=float, default=None, help="tabsyn: β 하한. 기본: 모형별 BETA_DEFAULTS")
    train.add_argument("--beta-decay", type=float, default=0.7, help="tabsyn: β를 줄일 때 곱하는 비율")
    train.add_argument("--beta-patience", type=int, default=10,
                       help="tabsyn: 검증 범주 CE가 이 epoch 수 동안 개선 없으면 β 감소 (--patience보다 작게)")
    train.add_argument("--warmup", type=int, default=10, help="warmup: β를 0에서 beta까지 키우는 epoch 수")
    train.add_argument("--patience", type=int, default=200, help="조기 종료: 이 epoch 수 동안 개선 없으면 종료")
    train.add_argument("--lr-scheduler", choices=SCHEDULERS, default="plateau",
                       help="학습률 스케줄러 (warmup이면 warmup 이후 적용). none이면 학습률 고정")
    train.add_argument("--lr-gamma", type=float, default=0.95,
                       help="exponential: 매 epoch 곱하는 비율 (lr · gamma^t)")
    train.add_argument("--lr-factor", type=float, default=0.95, help="plateau/step: 줄일 때 곱하는 비율")
    train.add_argument("--lr-patience", type=int, default=10,
                       help="plateau: 이 epoch 수 동안 개선 없으면 학습률 감소 (--patience보다 작게)")
    train.add_argument("--lr-step-size", type=int, default=20, help="step: 학습률을 줄이는 간격(epoch)")
    train.add_argument("--min-lr", type=float, default=1e-5, help="학습률 하한")
    train.add_argument("--diffusion-epochs", type=int, default=10000, help="TabSyn: Diffusion 최대 epoch")
    train.add_argument("--diffusion-batch-size", type=int, default=4096)
    train.add_argument("--diffusion-lr", type=float, default=1e-3)
    train.add_argument("--diffusion-patience", type=int, default=500,
                       help="TabSyn: 이 epoch 수 동안 개선 없으면 Diffusion 학습 종료")
    train.add_argument("--device", default="auto", help="auto: cuda가 있으면 cuda, 없으면 cpu (cpu, cuda, mps 지정 가능)")
    train.add_argument("--checkpoint-dir", default="datasets/data/checkpoints")
    args = parser.parse_args()

    # 모형에 맞는 기본값 채우기 (명령줄에서 준 값은 그대로 둠). 채운 값은 체크포인트 config에도 기록됨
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
    """원본 표본 추출·상품 결합 → 전처리 → output에 npz/joblib/csv/json 저장"""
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

    # 1. 데이터 준비
    if args.skip_prepare:
        if not (output / "metadata.json").exists():
            raise FileNotFoundError(f"{output}에 전처리 결과가 없습니다. --skip-prepare 없이 실행하세요.")
        print(f"Using prepared inputs in {output}")
    else:
        prepare_data(config, output)
    if args.prepare_only:
        return

    # 2. 모형 생성
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    torch.manual_seed(args.seed)
    model = build_model(args.model, metadata, config)
    print(f"Model {args.model}: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"device {args.device} | epochs {args.epochs} (patience {args.patience}) | batch {args.batch_size} | "
          f"β {args.beta_schedule}: " + (f"{args.beta} → {args.min_beta}" if args.beta_schedule == "tabsyn"
                                         else f"0 → {args.beta} ({args.warmup} epoch)"))

    # 3. 학습
    config["validation_data"] = load_split("validation", output)
    model, history = train_model(model, load_split("train", output), config)
    diffusion_history = None
    if hasattr(model, "fit_diffusion"):                 # TabSyn: VAE 학습 뒤 잠재공간 Diffusion 학습 (train만 사용)
        diffusion_history = model.fit_diffusion(
            load_split("train", output), epochs=args.diffusion_epochs, batch_size=args.diffusion_batch_size,
            lr=args.diffusion_lr, patience=args.diffusion_patience, seed=args.seed)

    # 4. 저장: inference.py가 같은 모형을 다시 만들 수 있도록 설정과 변수 구성을 함께 저장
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

    # 5. 생성 확인 (전처리된 척도에서 학습 데이터와 비교)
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