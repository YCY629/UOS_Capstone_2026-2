"""Single command entry point for dataset preparation and prior experiments."""
import argparse
import json
import sys


def download_main():
    from datasets.raw_data import DATA_DIR, URL, PRODUCT_URL, download

    parser = argparse.ArgumentParser(description="Download the original review/product JSONL files")
    parser.add_argument("--with-products", action="store_true")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download(DATA_DIR / "All_Beauty.jsonl", URL)
    if args.with_products:
        download(DATA_DIR / "meta_All_Beauty.jsonl", PRODUCT_URL)


def merge_main():
    from datasets.raw_data import build_merged_dataset

    parser = argparse.ArgumentParser(description="Join all reviews with product metadata")
    parser.add_argument("--review-path", default="All_Beauty.jsonl")
    parser.add_argument("--product-path", default="meta_All_Beauty.jsonl")
    parser.add_argument("--output-dir", default="datasets/data/merged")
    args = parser.parse_args()
    print(json.dumps(build_merged_dataset(**vars(args)), indent=2))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="download: 원본 다운로드 | merge: 리뷰·제품 결합 | embed: 리뷰 임베딩 | "
               "prior: rating별 사전분포 또는 리뷰 표본 내 제품 선택 | categories: 기존 train 범주 평균",
    )
    parser.add_argument("command", choices=["download", "merge", "embed", "categories", "prior"],
                        help="Source download/join, embeddings, category means, or rating/product selection")
    # Subcommands keep their own arguments and help. Heavy model dependencies
    # are imported only by the command that actually needs them.
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        parser.parse_args()
        return
    args = parser.parse_args(sys.argv[1:2])
    sys.argv = [f"{sys.argv[0]} {args.command}", *sys.argv[2:]]
    if args.command == "download":
        download_main()
    elif args.command == "merge":
        merge_main()
    elif args.command == "embed":
        from datasets.embeddings import main as embed_main
        embed_main()
    elif args.command == "categories":
        from datasets.priors import category_main
        category_main()
    else:
        from datasets.priors import rating_main
        rating_main()


if __name__ == "__main__":
    main()
