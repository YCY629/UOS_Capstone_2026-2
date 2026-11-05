"""Download all All_Beauty reviews, then save a reproducible experiment sample.

Run from the project root: python datasets/download_data.py
"""

import argparse
import hashlib
import json
import urllib.request

from raw_data import DATA_DIR, load_raw_data


URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/All_Beauty.jsonl?download=true"
)
PRODUCT_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/meta_All_Beauty.jsonl?download=true"
)


def download(destination, url=URL):
    """Publish only a complete response; retain a partial file on failure."""
    if destination.exists():
        print(f"Using existing file: {destination}", flush=True)
        return
    partial = destination.with_suffix(".jsonl.part")
    request = urllib.request.Request(url, headers={"User-Agent": "UOS-Capstone/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        expected = response.headers.get("Content-Length")
        received = 0
        next_report = 50 * 1024 * 1024
        with partial.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                received += len(chunk)
                if received >= next_report:
                    print(f"Downloaded {received / 1024**2:.1f} MiB", flush=True)
                    next_report += 50 * 1024 * 1024
        if expected is not None and received != int(expected):
            raise IOError(f"Incomplete download: {received}/{expected} bytes")
    if not received:
        raise IOError("Empty download")
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-products", action="store_true",
                        help="Download product metadata and save a separate joined sample")
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    source = DATA_DIR / "All_Beauty.jsonl"
    download(source)
    product_source = DATA_DIR / "meta_All_Beauty.jsonl"
    if args.with_products:
        download(product_source, PRODUCT_URL)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    print("Sampling the complete review file...", flush=True)
    data, continuous, categorical, integers, target = load_raw_data({
        "review_path": source, "sample_size": args.sample_size, "seed": args.seed,
        **({"product_path": product_source} if args.with_products else {}),
    })
    if len(data) != args.sample_size:
        raise ValueError(f"Requested {args.sample_size} reviews, found only {len(data)}")
    stem = f"All_Beauty_sample_{args.sample_size}_seed{args.seed}"
    if args.with_products:
        stem += "_with_products"
    output = DATA_DIR / f"{stem}.csv"
    partial = output.with_suffix(".csv.part")
    data.to_csv(partial, index=False, encoding="utf-8")
    partial.replace(output)
    report = {
        **data.attrs["raw_data_report"],
        "source_url": URL, "source_sha256": digest.hexdigest(),
        "source_bytes": source.stat().st_size,
        "sampling_method": "uniform reservoir sampling without replacement over rows",
        "sample_path": str(output),
        "continuous_features": continuous, "categorical_features": categorical,
        "integer_features": integers, "classification_target": target,
        "rating_counts": {
            str(int(rating)): int(count)
            for rating, count in data["rating"].value_counts().sort_index().items()
        },
    }
    manifest = DATA_DIR / f"{stem}.json"
    if args.with_products:
        product_digest = hashlib.sha256()
        with product_source.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                product_digest.update(chunk)
        report["product_source"] = {
            "path": str(product_source), "url": PRODUCT_URL,
            "sha256": product_digest.hexdigest(),
            "bytes": product_source.stat().st_size,
        }
        report["product_matches"] = int((~data["product_metadata_missing"]).sum())
        report["product_nonmatches"] = int(data["product_metadata_missing"].sum())
    manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
