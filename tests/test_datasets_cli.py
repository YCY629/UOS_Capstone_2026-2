"""Exercise the public CLI with tiny local data; no model or network access."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class DatasetCLITests(unittest.TestCase):
    def run_cli(self, *args):
        result = subprocess.run([sys.executable, "-m", "datasets", *map(str, args)],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_help_routes(self):
        for command in [[], ["download"], ["merge"], ["embed"], ["categories"], ["prior"],
                        ["prior", "select"], ["prior", "mock"], ["prior", "finalize"],
                        ["prior", "select-products"], ["prior", "cluster-products"],
                        ["prior", "build-product-prior"]]:
            with self.subTest(command=command):
                self.assertIn("usage:", self.run_cli(*command, "--help"))

    def test_merge_selection_and_mock_through_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reviews, products = root / "reviews.jsonl", root / "products.jsonl"
            reviews.write_text("\n".join(json.dumps({"rating": i % 5 + 1, "parent_asin": "p",
                                                     "title": str(i), "text": "review"})
                                            for i in range(50)), encoding="utf-8")
            products.write_text(json.dumps({"parent_asin": "p", "title": "product"}), encoding="utf-8")
            self.run_cli("merge", "--review-path", reviews, "--product-path", products,
                         "--output-dir", root / "merged")
            self.run_cli("prior", "select", "--input-path", root / "merged/data.jsonl",
                         "--selection-dir", root / "selection", "--sample-size", "50",
                         "--percentages", "10", "20", "30", "40", "50")
            self.run_cli("prior", "mock", "--selection-dir", root / "selection",
                         "--output-dir", root / "mock_prior")
            result = json.loads((root / "mock_prior/report.json").read_text(encoding="utf-8"))
            self.assertEqual(result["counts"], [1, 2, 3, 4, 5])
            self.assertTrue(result["mock"])
            self.assertFalse(result["usable_for_training"])
