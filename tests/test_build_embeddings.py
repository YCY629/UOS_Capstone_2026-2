import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.build_embeddings import build_embeddings, iter_reviews


class EmbeddingTests(unittest.TestCase):
    def test_full_sample_and_shard_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "reviews.jsonl"
            source.write_text("\n" + "\n\n".join(
                json.dumps({"title": str(i), "text": None}) for i in range(11)), encoding="utf-8")
            calls = []

            def encode(texts):
                calls.append(len(texts))
                return [[float(text.splitlines()[0].split(": ")[1]), 1] for text in texts]

            full = build_embeddings(source, root / "full", encode, batch_size=4)
            self.assertEqual(full["rows"], 11)
            self.assertEqual(calls, [4, 4, 3])
            vectors, positions = [], []
            for shard in full["shards"]:
                with np.load(root / "full" / shard["file"]) as data:
                    vectors.extend(data["embeddings"][:, 0].tolist())
                    positions.extend(data["source_positions"].tolist())
            self.assertEqual(vectors, list(range(11)))
            self.assertEqual(positions, list(range(11)))
            expected, rng = list(range(4)), random.Random(42)
            for i in range(4, 11):
                index = rng.randrange(i + 1)
                if index < 4:
                    expected[index] = i
            self.assertEqual([p for p, _ in iter_reviews(source, 4)], expected)
            sample = build_embeddings(source, root / "sample", encode, sample_size=4, batch_size=3)
            actual = []
            for shard in sample["shards"]:
                with np.load(root / "sample" / shard["file"]) as data:
                    actual.extend(data["source_positions"].tolist())
                    np.testing.assert_array_equal(data["embeddings"][:, 0], data["source_positions"])
            self.assertEqual(actual, expected)
            with self.assertRaises(FileExistsError):
                build_embeddings(source, root / "full", encode)

    def test_failed_encoder_has_no_completion_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "reviews.jsonl"
            source.write_text('{"text": "hello"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                build_embeddings(source, root / "bad", lambda texts: [[float("nan")]])
            self.assertFalse((root / "bad" / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
