"""Build an unencoded Amazon Reviews experiment table from local JSONL files.

Example::

    data, continuous, categorical, integers, target = load_raw_data({
        "review_path": "All_Beauty.jsonl",
        "sample_size": 30000,
        "seed": 42,
    })

Relative paths resolve against datasets/data, independently of the working
directory; an explicit datasets/data prefix is also accepted. JSONL and
gzip-compressed JSONL are supported. Train/test
splits, imputation, encoding, scaling and top-product grouping belong elsewhere.
"""

import gzip
import urllib.request
import json
import random
import sqlite3
import tempfile
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"


def build_merged_dataset(review_path="All_Beauty.jsonl",
                         product_path="meta_All_Beauty.jsonl",
                         output_dir=None):
    """Create a separate full, lossless JSONL left join; legacy loader unchanged.

    Product records are indexed on disk to bound memory. Nested JSON values and
    original review text are retained. A manifest is written only on completion.
    review_row_id is the zero-based nonblank source review record position.
    """
    reviews, products = _resolve_path(review_path), _resolve_path(product_path)
    output = Path(output_dir) if output_dir is not None else DATA_DIR / "merged"
    output.mkdir(parents=True, exist_ok=False)
    sources = {"reviews": reviews, "products": products}
    fingerprints = {key: {"path": str(path.resolve()), "size": path.stat().st_size,
                          "mtime_ns": path.stat().st_mtime_ns} for key, path in sources.items()}
    config = {"sources": fingerprints, "join": "many-to-one left on parent_asin",
              "id_basis": "zero-based nonblank source review record position",
              "format": "jsonl", "schema_version": 1}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    count = matched = product_count = 0
    with tempfile.TemporaryDirectory(prefix="product-index-", dir=output) as temp:
        connection = sqlite3.connect(str(Path(temp) / "products.sqlite"))
        try:
            connection.execute("CREATE TABLE products (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            for record in _records(products):
                key = record.get("parent_asin")
                if not isinstance(key, str) or not key:
                    raise ValueError("Product parent_asin must be a nonempty string")
                try:
                    connection.execute("INSERT INTO products VALUES (?, ?)",
                                       (key, json.dumps(record, ensure_ascii=False)))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"Duplicate product parent_asin: {key}") from exc
                product_count += 1
            connection.commit()
            with (output / "data.jsonl").open("w", encoding="utf-8") as stream:
                for position, record in enumerate(_records(reviews)):
                    row = dict(record)
                    row.update(_review_row(record))
                    row["review_row_id"] = position
                    timestamp = row.get("timestamp")
                    date = datetime.fromtimestamp(timestamp / 1000, timezone.utc) if timestamp is not None else None
                    row["review_year"] = date.year if date else None
                    row["review_month"] = date.month if date else None
                    key = row.get("parent_asin")
                    item = connection.execute("SELECT payload FROM products WHERE id = ?", (key,)).fetchone()
                    product = json.loads(item[0]) if item else {}
                    row.update({f"product_{k}": v for k, v in product.items() if k != "parent_asin"})
                    row["product_metadata_missing"] = item is None
                    row["product_category"] = product.get("main_category")
                    try:
                        price = float(product.get("price"))
                        row["price"] = price if math.isfinite(price) and price >= 0 else None
                    except (ValueError, TypeError):
                        row["price"] = None
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    count += 1
                    matched += item is not None
                    if count % 100000 == 0:
                        print(f"Merged {count} reviews", flush=True)
        finally:
            connection.close()
    if not count:
        raise ValueError("No review records found")
    for key, path in sources.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (fingerprints[key]["size"], fingerprints[key]["mtime_ns"]):
            raise RuntimeError(f"Source changed during merge: {path}")
    manifest = dict(config, data_file="data.jsonl", rows=count, products=product_count,
                    matched_reviews=matched, unmatched_reviews=count - matched)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
REVIEW_FIELDS = (
    "rating", "verified_purchase", "helpful_vote", "timestamp", "title",
    "text", "images", "asin", "parent_asin", "user_id",
)
CONTINUOUS = ["helpful_vote", "review_length", "title_length", "image_count"]
CATEGORICAL = ["rating", "verified_purchase", "review_year", "review_month"]


def _resolve_path(value):
    path = Path(value)
    if not path.is_absolute():
        # CLI examples also use project-relative datasets/data/... paths.
        # Strip that explicit prefix rather than adding datasets/data twice.
        parts = path.parts
        if parts[:2] == ("datasets", "data"):
            path = DATA_DIR.joinpath(*parts[2:])
        else:
            path = DATA_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"Place the Amazon JSONL file at: {path}")
    return path


def _records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield record


def _review_row(record):
    # Accommodate names appearing in some official raw-file examples.
    record = dict(record)
    if "timestamp" not in record:
        record["timestamp"] = record.get("sort_timestamp")
    if "helpful_vote" not in record:
        record["helpful_vote"] = record.get("helpful_votes")
    row = {field: record.get(field) for field in REVIEW_FIELDS}
    for field in ("title", "text"):
        value = row[field]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} must be a string or null")
        row[f"{field}_missing"] = value is None
    images = row["images"]
    if images is not None and not isinstance(images, list):
        raise ValueError("images must be a list or null")
    row["review_length"] = len(row["text"]) if row["text"] is not None else None
    row["title_length"] = len(row["title"]) if row["title"] is not None else None
    row["image_count"] = len(images) if images is not None else None
    # Keep only compact features and identifiers in the sampling reservoir.
    for field in ("title", "text", "images"):
        del row[field]
    return row


def _validate_reviews(data):
    for field in ("rating", "helpful_vote", "timestamp"):
        original = data[field]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        if invalid.any():
            raise ValueError(f"{field}: {int(invalid.sum())} nonnumeric values")
        data[field] = converted
    rating = data["rating"]
    if (~rating.isin([1, 2, 3, 4, 5]) & rating.notna()).any():
        raise ValueError("rating must be an integer from 1 to 5")
    votes = data["helpful_vote"]
    if ((votes < 0) | (votes.mod(1) != 0) & votes.notna()).any():
        raise ValueError("helpful_vote must be a nonnegative integer")
    verified = data["verified_purchase"]
    if verified.map(lambda value: value is not None and not isinstance(value, bool)).any():
        raise ValueError("verified_purchase must be a JSON boolean or null")
    data["verified_purchase"] = verified.astype("boolean")
    # Amazon Reviews 2023 uses milliseconds since the Unix epoch, in UTC.
    dates = pd.to_datetime(data["timestamp"], unit="ms", utc=True, errors="coerce")
    if (data["timestamp"].notna() & dates.isna()).any():
        raise ValueError("timestamp contains out-of-range millisecond timestamps")
    data["review_year"] = dates.dt.year.astype("Int64")
    data["review_month"] = dates.dt.month.astype("Int64")
    for field in CONTINUOUS:
        data[field] = data[field].astype("Int64")
    data["rating"] = data["rating"].astype("Int64")
    return data


def _merge_products(data, path):
    """Keep every matched product field; serialize nested values for CSV.

    Product fields receive a product_ prefix, except the shared parent_asin key.
    price and product_category remain model-ready aliases for compatibility.
    """
    keys = set(data["parent_asin"].dropna())
    products = []
    seen = set()
    for record in _records(path):
        key = record.get("parent_asin")
        if key not in keys:
            continue
        if key in seen:
            raise ValueError(f"Duplicate product parent_asin: {key}")
        seen.add(key)
        product = {"parent_asin": key}
        for field, value in record.items():
            if field == "parent_asin":
                continue
            product[f"product_{field}"] = (
                # Escape Unicode line/paragraph separators inside JSON strings;
                # json.loads still restores the exact original nested values.
                json.dumps(value, ensure_ascii=False)
                .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
                if isinstance(value, (list, dict)) else value
            )
            if isinstance(value, str):
                # Plain text uses ordinary newlines instead of editor-sensitive
                # Unicode separators. The downloaded source remains untouched.
                product[f"product_{field}"] = value.replace("\u2028", "\n").replace("\u2029", "\n\n")
        products.append(product)
    metadata = pd.DataFrame(products)
    # Also support a sample with no matching product records.
    for field in ("parent_asin", "product_price", "product_main_category"):
        if field not in metadata:
            metadata[field] = pd.Series(index=metadata.index, dtype="object")
    metadata["price"] = pd.to_numeric(metadata["product_price"], errors="coerce")
    metadata.loc[metadata["price"] < 0, "price"] = float("nan")
    metadata["product_category"] = metadata["product_main_category"]
    result = data.merge(metadata, on="parent_asin", how="left",
                        validate="many_to_one", indicator="_product_merge", sort=False)
    result["product_metadata_missing"] = result.pop("_product_merge").eq("left_only")
    return result


def load_raw_data(config):
    """Return (table, continuous, categorical, integers, classification_target).

    Config keys:
      dataset: "amazon" (default) or "amazon_reviews_2023".
      review_path: local file; default "All_Beauty.jsonl".
      sample_size: positive reservoir size (default 30000); None keeps all rows.
      seed: sampling seed (default 42).
      product_path: optional product JSONL; preserves every matched product field
        under a product_ prefix plus price/product_category model aliases.

    Sampling is uniform over all nonblank review records, before cleaning.
    Missing values are preserved for training-only preprocessing. Invalid review
    values raise errors rather than silently clipping or dropping observations.
    Identifier columns are retained for grouping but excluded from feature lists.
    Lengths count Unicode characters. Review text and review image URLs are not
    returned. Product text and image/video information are retained when joined.
    The table's attrs["raw_data_report"] records sampling and missingness.
    """
    if config.get("dataset", "amazon") not in {"amazon", "amazon_reviews_2023"}:
        raise ValueError("Only Amazon Reviews 2023 is supported")
    size = config.get("sample_size", 30000)
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
        raise ValueError("sample_size must be a positive integer or None")
    path = _resolve_path(config.get("review_path", "All_Beauty.jsonl"))
    rng = random.Random(config.get("seed", 42))
    sample = []
    total = 0
    for total, record in enumerate(_records(path), 1):
        if size is None or len(sample) < size:
            sample.append(_review_row(record))
        else:
            index = rng.randrange(total)
            if index < size:
                sample[index] = _review_row(record)
    if not sample:
        raise ValueError(f"No review records found in {path}")
    data = _validate_reviews(pd.DataFrame(sample))
    continuous = list(CONTINUOUS)
    categorical = list(CATEGORICAL)
    if config.get("product_path") is not None:
        data = _merge_products(data, _resolve_path(config["product_path"]))
        continuous.append("price")
        categorical.append("product_category")
    data.attrs["raw_data_report"] = {
        "review_path": str(path), "records_scanned": total,
        "records_sampled": len(data), "seed": config.get("seed", 42),
        "missing_by_column": data.isna().sum().to_dict(),
    }
    return data, continuous, categorical, list(CONTINUOUS), "rating"


# Source download helpers, shared by the unified CLI.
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
