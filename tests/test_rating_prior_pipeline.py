import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.embeddings import build_embeddings
from datasets.priors import select_reviews, select_product_reviews, prepare_product_selection, finalize, digest
from datasets.embeddings import iter_reviews, iter_embedding_shards


class RatingPipelineTests(unittest.TestCase):
    def test_percentages_are_within_segments_and_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.jsonl"
            path.write_text("\n".join(json.dumps({"rating": i % 5 + 1, "review_row_id": i})
                                       for i in range(100)), encoding="utf-8")
            percentages = {str(i): i * 10 for i in range(1, 6)}
            rows, summary = select_reviews(path, percentages, 100, 42)
            self.assertEqual([summary[str(i)]["selected"] for i in range(1, 6)], [2, 4, 6, 8, 10])
            self.assertEqual(rows, select_reviews(path, percentages, 100, 42)[0])
            self.assertEqual(len({r["review_row_id"] for r in rows}), 30)
            with self.assertRaises(ValueError):
                select_reviews(path, {"1": 10})
            with self.assertRaises(ValueError):
                select_reviews(path, percentages, 101)

    def test_prior_and_alignment_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "selected.jsonl"
            source.write_text("\n".join(json.dumps({"rating": i % 5 + 1, "review_row_id": 100 + i,
                                                    "title": str(i)}) for i in range(20)), encoding="utf-8")
            (root / "selection.json").write_text(json.dumps({"selected_sha256": digest(source)}), encoding="utf-8")
            # JSON strings can contain Unicode line separators, not JSONL boundaries.
            source.write_text(source.read_text(encoding="utf-8").replace('"rating"', '"text": "a\u2028b", "rating"'), encoding="utf-8")
            (root / "selection.json").write_text(json.dumps({"selected_sha256": digest(source)}), encoding="utf-8")
            rng = np.random.default_rng(42)
            build_embeddings(source, root / "embeddings", lambda texts: rng.normal(size=(len(texts), 16)),
                             metadata={"mock": True})
            report = finalize(root, root / "embeddings", root / "prior", mock=True)
            self.assertTrue(report["mock"])
            self.assertEqual(report["counts"], [4] * 5)
            with np.load(root / "prior" / "rating_prior.npz") as saved:
                self.assertEqual(saved["means"].shape, (5, 4))
                self.assertTrue(np.isfinite(saved["means"]).all())
            with self.assertRaises(ValueError):
                finalize(root, root / "embeddings", root / "real", mock=False)
            source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                finalize(root, root / "embeddings", root / "changed", mock=True)


class ProductSelectionTests(unittest.TestCase):
    def write_reviews(self, root):
        records = []
        # Same title on different IDs is allowed; no popularity filter or cap.
        for product, count in enumerate([1, 2, 3, 4, 8, 20]):
            for i in range(count):
                records.append(dict(parent_asin=f"p{product}", product_title="shared name" if product < 2 else f"item {product}",
                                    rating=i % 5 + 1, title=f"review {i}", text="body", images=[],
                                    helpful_vote=i, verified_purchase=True, timestamp=1609459200000,
                                    user_id=f"u{product}-{i}", review_row_id=100+len(records)))
        records.append(dict(records[-1], review_row_id=999))  # exact content duplicate
        records.append(dict(records[0], parent_asin="empty", product_title=" ", review_row_id=1000))
        path = root / "merged.jsonl"
        path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        return path, records

    def test_review_first_selection_is_reproducible_and_retains_in_pool_reviews(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self.write_reviews(Path(directory))
            reviews, products, report = select_product_reviews(path, len(records), 3)
            self.assertEqual((reviews, products, report), select_product_reviews(path, len(records), 3))
            self.assertEqual(report["exact_duplicate_rows_removed"], 1)
            self.assertEqual(report["eligible_products"], 6)
            self.assertEqual(len(products), 3)
            self.assertNotIn("empty", [p["parent_asin"] for p in products])
            for product in products:
                expected = [r for r in records if r["parent_asin"] == product["parent_asin"] and r["review_row_id"] != 999]
                actual = [r for r in reviews if r["parent_asin"] == product["parent_asin"]]
                self.assertEqual([r["review_row_id"] for r in actual], [r["review_row_id"] for r in expected])
            # A smaller reservoir may not be expanded with other reviews of its products.
            small, _, _ = select_product_reviews(path, 25, 2)
            pool = {row_id for row_id, _ in iter_reviews(path, 25, 42)}
            self.assertTrue({r["review_row_id"] for r in small}.issubset(pool))
            with self.assertRaises(ValueError):
                select_product_reviews(path, len(records), 7)

    def test_prepared_split_and_unique_product_embedding_alignment(self):
        import joblib
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, records = self.write_reviews(root)
            output = root / "selection"
            report = prepare_product_selection(path, output, len(records), 6)
            products = [json.loads(line) for line in (output / "products.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(products), 6)
            self.assertEqual(len({p["parent_asin"] for p in products}), 6)
            frame = pd.read_csv(output / "prepared/sample_features.csv")
            processor = joblib.load(output / "prepared/preprocessor.joblib")
            self.assertEqual(processor.categorical[0], "parent_asin")
            sets = {}
            for name in ("train", "validation", "test"):
                with np.load(output / f"prepared/{name}.npz") as a:
                    sets[name] = set(a["row_positions"].tolist())
                    self.assertTrue((a["x_cat"][:, 0] > 0).all())
                    np.testing.assert_array_equal(a["source_review_ids"], frame.iloc[a["row_positions"]].review_row_id)
                    for key in frame.parent_asin.unique():
                        count = (frame.parent_asin == key).sum()
                        actual = (frame.iloc[a["row_positions"]].parent_asin == key).sum()
                        if count == 1:self.assertEqual(actual, int(name == "train"))
                        if count == 2:self.assertEqual(actual, int(name in {"train", "test"}))
            self.assertFalse(sets["train"] & sets["test"] or sets["train"] & sets["validation"] or sets["test"] & sets["validation"])
            self.assertEqual(set.union(*sets.values()), set(range(len(frame))))
            for product in products:
                self.assertEqual(product["train_review_count"], (frame.iloc[sorted(sets["train"])].parent_asin == product["parent_asin"]).sum())
            seen = []
            def encode(texts):
                seen.extend(texts)
                return np.ones((len(texts), 4), dtype=np.float32)
            build_embeddings(output / "products.jsonl", output / "embeddings", encode,
                             fields=["product_title"], batch_size=2, metadata={"mock": True})
            shard, = iter_embedding_shards(output / "embeddings")
            np.testing.assert_array_equal(shard["source_positions"], [p["product_index"] for p in products])
            self.assertEqual(seen, ["product_title: " + p["product_title"] for p in products])
            self.assertEqual(sum(report["split_sizes"].values()), len(frame))
            with self.assertRaises(FileExistsError):
                prepare_product_selection(path, output, len(records), 6)


if __name__ == "__main__":
    unittest.main()
