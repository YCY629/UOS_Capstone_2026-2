import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from datasets.raw_data import build_merged_dataset, load_raw_data, _resolve_path
from datasets.embeddings import build_embeddings, iter_embedding_shards


class MergeTests(unittest.TestCase):
    def test_input_paths_accept_data_relative_and_project_prefixed_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory) / "datasets" / "data"
            source = data_dir / "products_sample" / "products.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text('{"product_title":"example"}', encoding="utf-8")
            with patch("datasets.raw_data.DATA_DIR", data_dir):
                for value in (source, "products_sample/products.jsonl",
                              "datasets/data/products_sample/products.jsonl"):
                    with self.subTest(value=str(value)):
                        self.assertEqual(_resolve_path(value), source)
                with self.assertRaises(FileNotFoundError) as caught:
                    _resolve_path("datasets/data/products_sample/missing.jsonl")
                self.assertIn(str(data_dir / "products_sample/missing.jsonl"), str(caught.exception))
                self.assertNotIn(str(data_dir / "datasets/data"), str(caught.exception))

    def test_merge_and_embedding_and_legacy_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reviews, products = root / "reviews.jsonl", root / "products.jsonl"
            records = [dict(rating=5, title=f"review {i}", text="body", images=[],
                            parent_asin=key, asin=key, user_id="u", timestamp=1609459200000,
                            helpful_vote=0, verified_purchase=True)
                       for i, key in enumerate(["a", "a", "missing"])]
            reviews.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
            product = dict(parent_asin="a", title="product", main_category="Beauty",
                           features=["feature"], details={"Brand": "X"}, price="2.5")
            products.write_text(json.dumps(product), encoding="utf-8")
            legacy_before = load_raw_data(dict(review_path=reviews, product_path=products, sample_size=2))[0]
            manifest = build_merged_dataset(reviews, products, root / "merged")
            self.assertEqual((manifest["rows"], manifest["matched_reviews"]), (3, 2))
            rows = [json.loads(line) for line in (root / "merged/data.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["review_row_id"] for r in rows], [0, 1, 2])
            self.assertEqual(rows[0]["title"], "review 0")
            self.assertEqual(rows[0]["text"], "body")
            self.assertEqual(rows[0]["product_features"], ["feature"])
            self.assertEqual(rows[0]["product_details"], {"Brand": "X"})
            self.assertEqual(rows[0]["price"], 2.5)
            self.assertEqual(rows[0]["review_year"], 2021)
            self.assertTrue(rows[2]["product_metadata_missing"])
            self.assertIsNone(rows[2]["product_category"])
            result = build_embeddings(root / "merged/data.jsonl", root / "embeddings",
                                      lambda texts: np.ones((len(texts), 2)),
                                      fields=["title", "product_title", "product_features"],
                                      sample_size=2, batch_size=1)
            self.assertEqual(result["rows"], 2)
            self.assertEqual(len(list(iter_embedding_shards(root / "embeddings"))), 1)
            legacy_after = load_raw_data(dict(review_path=reviews, product_path=products, sample_size=2))[0]
            self.assertTrue(legacy_before.equals(legacy_after))
            self.assertNotIn("text", legacy_after.columns)

    def test_duplicate_product_fails_without_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "r.jsonl").write_text('{}', encoding="utf-8")
            (root / "p.jsonl").write_text('{"parent_asin":"a"}\n{"parent_asin":"a"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                build_merged_dataset(root / "r.jsonl", root / "p.jsonl", root / "out")
            self.assertFalse((root / "out/manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
