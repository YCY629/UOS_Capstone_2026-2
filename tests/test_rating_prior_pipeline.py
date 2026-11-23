import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.embeddings import build_embeddings
from datasets.priors import select_reviews, finalize, digest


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


if __name__ == "__main__":
    unittest.main()
