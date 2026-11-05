"""Prepare shared experiment inputs independently of model modules."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from datasets.raw_data import load_raw_data
from datasets.preprocess import preprocess_data

PROJECT_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-path", default="All_Beauty.jsonl")
    parser.add_argument("--product-path", default="meta_All_Beauty.jsonl")
    parser.add_argument("--without-products", action="store_true")
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--split-strategy", choices=["random", "group"], default="random")
    parser.add_argument("--include-price", action="store_true",
                        help="Include price despite its high missingness")
    parser.add_argument("--output-dir", default="datasets/data/prepared")
    args = parser.parse_args()
    config = vars(args).copy()
    if args.without_products:
        config.pop("product_path")
    data, continuous, categorical, integers, target = load_raw_data(config)
    if not args.include_price and "price" in continuous:
        continuous.remove("price")
    config.update(
        continuous_features=continuous, categorical_features=categorical,
        integer_features=integers, classification_target=target,
        log_features=[col for col in [*integers, "price"] if col in continuous],
    )
    prepared = preprocess_data(data, config)
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = PROJECT_DIR / output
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
        "note": "Data preparation only; training is implemented separately in modules.",
    }
    (output / "metadata.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(prepared.metadata, ensure_ascii=False, indent=2))
    print(f"Prepared inputs saved to {output}")


if __name__ == "__main__":
    main()
