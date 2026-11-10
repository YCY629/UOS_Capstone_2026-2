"""Create full review/product dataset without changing existing VAE inputs."""
import argparse
import json

from datasets.raw_data import build_merged_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-path", default="All_Beauty.jsonl")
    parser.add_argument("--product-path", default="meta_All_Beauty.jsonl")
    parser.add_argument("--output-dir", default="datasets/data/merged")
    args = parser.parse_args()
    print(json.dumps(build_merged_dataset(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
