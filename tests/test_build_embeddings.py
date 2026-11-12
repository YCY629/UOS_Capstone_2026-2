import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.build_embeddings import (
    build_embeddings, iter_reviews, iter_embedding_shards, merge_embedding_shards,
)


class EmbeddingTests(unittest.TestCase):
    def test_storage_size_independent_of_inference_and_lossless_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "reviews.jsonl"
            source.write_text("\n".join(json.dumps({"title": str(i), "review_row_id": 100 + i})
                                        for i in range(11)), encoding="utf-8")
            calls = []

            def encode(texts):
                calls.append(len(texts))
                return [[float(text.splitlines()[0].split(": ")[1]), 1] for text in texts]

            split = root / "split"
            manifest = build_embeddings(source, split, encode, batch_size=4, shard_size=3,
                                        metadata={"model_id": "test"})
            self.assertEqual(calls, [4, 4, 3])
            self.assertEqual([s["rows"] for s in manifest["shards"]], [3, 3, 3, 2])
            before = {p.name: p.read_bytes() for p in split.iterdir()}
            result = merge_embedding_shards(split, root / "combined")
            combined, = iter_embedding_shards(root / "combined")
            np.testing.assert_array_equal(combined["embeddings"][:, 0], np.arange(11))
            np.testing.assert_array_equal(combined["source_positions"], np.arange(100, 111))
            np.testing.assert_array_equal(combined["row_positions"], np.arange(11))
            self.assertEqual(result["encoder"], manifest["encoder"])
            self.assertEqual(before, {p.name: p.read_bytes() for p in split.iterdir()})
            with self.assertRaises(FileExistsError):
                merge_embedding_shards(split, root / "combined")
            default = build_embeddings(source, root / "default", encode, batch_size=4)
            self.assertEqual(len(default["shards"]), 1)
            first = split / manifest["shards"][0]["file"]
            with np.load(first) as data:
                arrays = {key: data[key] for key in data.files}
            arrays["row_positions"] = arrays["row_positions"][::-1]
            np.savez(first, **arrays)
            with self.assertRaises(ValueError):
                merge_embedding_shards(split, root / "invalid")
            self.assertFalse((root / "invalid" / "manifest.json").exists())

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
