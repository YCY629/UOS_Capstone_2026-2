"""Download full All_Beauty source files without sampling.

Next run python -m datasets.build_merged_data, then sample merged/data.jsonl
with python -m datasets.build_embeddings --sample-size 30000 --seed 42.

Run from the project root: python datasets/download_data.py
"""

import argparse
from pathlib import Path
import urllib.request

DATA_DIR = Path(__file__).resolve().parent / "data"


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
    parser.add_argument("--with-products", action="store_true",
                        help="Also download the full product metadata")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    source = DATA_DIR / "All_Beauty.jsonl"
    download(source)
    product_source = DATA_DIR / "meta_All_Beauty.jsonl"
    if args.with_products:
        download(product_source, PRODUCT_URL)
    print("Source downloads complete. No sample files were created.", flush=True)
    if args.with_products:
        print("Next: python -m datasets.build_merged_data", flush=True)


if __name__ == "__main__":
    main()
