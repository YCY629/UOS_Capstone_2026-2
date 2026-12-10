import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.embeddings import build_embeddings
from datasets.priors import (select_reviews, select_product_reviews, prepare_product_selection,
                             cluster_product_embeddings, reassign_cluster_noise,
                             finalize_product_prior, finalize, digest)
from datasets.embeddings import iter_reviews, iter_embedding_shards


class RatingPipelineTests(unittest.TestCase):
    def test_legacy_rating_model_preserves_four_dimensions_and_std025(self):
        import torch
        from modules.gmvae_llm import Model_GMVAE_LLM
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rating.pt"
            means = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 20
            torch.save(dict(d_token=4, d_numerical=1, num_categories=[6],
                            variable="rating", column=0, means=means, sigma=.25,
                            frequencies=torch.ones(5) / 5), path)
            model = Model_GMVAE_LLM(1, 1, [6], 4, factor=2, llm_prior_path=path)
            self.assertEqual(model.n_components, 5)
            self.assertTrue(model.py_logits.requires_grad)
            mu, logvar = model.component_params()
            torch.testing.assert_close(mu[:, model.llm_mask], means)
            torch.testing.assert_close(logvar[:, model.llm_mask].exp(), torch.full((5, 4), .25**2))
            with torch.no_grad():
                *_, m, lv = model(torch.zeros(2, 1), torch.tensor([[1], [5]]))
                self.assertTrue(torch.isfinite(model.kl(m, lv)))
                # 평점: 코드 c → 성분 c-1 (기존 동작 그대로), 코드 0은 q(y|x)
                torch.testing.assert_close(model.code_to_component, torch.tensor([-1, 0, 1, 2, 3, 4]))
                torch.testing.assert_close(model.posterior_y(m), torch.eye(5)[[0, 4]])
                *_, m0, _ = model(torch.zeros(1, 1), torch.tensor([[0]]))
                torch.testing.assert_close(model.posterior_y(m0), model.q_y(m0))
                torch.manual_seed(0)
                z = model.sample_z(3, y=5)
                torch.manual_seed(0)
                expected = mu[4] + torch.exp(0.5 * logvar[4]) * torch.randn(3, mu.shape[1])
                torch.testing.assert_close(z.flatten(1), expected)
            self.assertNotIn("code_to_component", model.state_dict())   # 기존 체크포인트도 그대로 읽힘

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
    def test_noise_reassignment_uses_original_centers_and_preserves_labels(self):
        vectors = np.array([[0., 0.], [0., 2.], [10., 0.], [10., 2.], [1., 1.], [8., 1.]])
        labels = np.array([5, 5, 9, 9, -1, -1])
        original = labels.copy()
        initial, final, centers, distances = reassign_cluster_noise(vectors, labels)
        np.testing.assert_array_equal(labels, original)
        np.testing.assert_array_equal(initial, [0, 0, 1, 1, -1, -1])
        np.testing.assert_array_equal(final, [0, 0, 1, 1, 0, 1])
        np.testing.assert_allclose(centers, [[0., 1.], [10., 1.]])
        np.testing.assert_allclose(distances[-2:], [1., 2.])
        with self.assertRaises(ValueError):
            reassign_cluster_noise(vectors, np.full(len(vectors), -1))

    def test_product_clustering_and_uniform_prior_alignment(self):
        import joblib
        import torch
        from modules.gmvae_llm import Model_GMVAE_LLM
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, records = self.write_reviews(root)
            selection = root / "selection"
            prepare_product_selection(path, selection, len(records), 6)
            lookup = {"shared name": [-10., 0., 0., 0.], "item 2": [-10., .02, .005, 0.],
                      "item 3": [10., 0., 0., 0.], "item 4": [10., .02, .005, 0.],
                      "item 5": [10., -.02, .005, 0.]}
            def encode(texts):
                return np.array([lookup[t.removeprefix("product_title: ")] for t in texts])
            embeddings = selection / "embeddings"
            build_embeddings(selection / "products.jsonl", embeddings, encode,
                             fields=["product_title"], metadata={"mock": True})
            output = root / "clusters"
            result = cluster_product_embeddings(selection, embeddings, output, 2, 2, 1)
            self.assertEqual(result["clusters"], 2)
            self.assertEqual(result["remaining_unassigned_products"], 0)
            self.assertTrue(result["mock_embeddings"])
            self.assertFalse(result["prior_created"] or result["gmvae_trained"])
            processor = joblib.load(selection / "prepared/preprocessor.joblib")
            with np.load(output / "pca_products.npz") as pca:
                self.assertEqual(pca["vectors"].shape, (6, 2))
                U = pca["vectors"].copy()
            with np.load(output / "cluster_assignments.npz") as a:
                mapping = dict(zip(a["product_ids"], a["labels"]))
                self.assertEqual(a["code_to_cluster"][0], -1)
                for code, product in enumerate(processor.category_values["parent_asin"], 1):
                    self.assertEqual(a["code_to_cluster"][code], mapping[product])
                for g in range(result["clusters"]):
                    np.testing.assert_allclose(a["final_unweighted_centers"][g], U[a["labels"] == g].mean(0))
            self.assertEqual(sum(g["train_reviews"] for g in result["summaries"]),
                             sum(p["train_review_count"] for p in list(map(json.loads, (selection / "products.jsonl").read_text().splitlines()))))
            prior_dir = root / "prior"
            summary = finalize_product_prior(selection, output, prior_dir)
            prior = torch.load(prior_dir / "product_cluster_prior.pt", weights_only=True)
            self.assertFalse(summary["usable_for_training"])
            self.assertEqual(prior["means"].shape, (2, 2))
            self.assertEqual(prior["std"], .25)          # 평점 경로와 같은 σ (표준편차)
            self.assertEqual(prior["variance"], .0625)
            self.assertTrue(prior["mixture_weights_fixed"])
            with np.load(output / "cluster_assignments.npz") as a:
                labels, counts = a["labels"], a["train_counts"]
                raw = np.stack([U[labels == g].mean(0) for g in range(2)])
                np.testing.assert_allclose(prior["raw_means"].numpy(), raw, atol=1e-6)
                weighted = np.stack([np.average(U[labels == g], axis=0, weights=counts[labels == g]) for g in range(2)])
                self.assertFalse(np.allclose(prior["raw_means"].numpy(), weighted))
                cluster_counts = np.array([counts[labels == g].sum() for g in range(2)])
                np.testing.assert_allclose(prior["frequencies"].numpy(), cluster_counts / cluster_counts.sum())
                np.testing.assert_array_equal(prior["code_to_cluster"].numpy(), a["code_to_cluster"])
            # 평점 경로와 같은 정규화: 군집마다 같은 비중으로 중심화, 열별 불편분산 평균 = 1
            means = prior["means"].numpy()
            np.testing.assert_allclose(means.mean(0), 0, atol=1e-6)
            self.assertAlmostEqual(float(means.var(0, ddof=1).mean()), 1., places=5)
            np.testing.assert_allclose(means, (raw - raw.mean(0)) / np.sqrt(raw.var(0, ddof=1).mean()), atol=1e-5)
            # gmvae_llm이 제품 군집 사전분포를 그대로 받는다: 코드 → 군집, π 고정, σ = 0.25
            torch.manual_seed(0)
            model = Model_GMVAE_LLM(1, prior["d_numerical"], prior["num_categories"], 2,
                                    llm_prior_path=prior_dir / "product_cluster_prior.pt")
            self.assertEqual(model.n_components, 2)
            self.assertEqual(model.prior_type, "product_cluster")
            np.testing.assert_array_equal(model.code_to_component.numpy(), prior["code_to_cluster"].numpy())
            self.assertFalse(model.py_logits.requires_grad)
            self.assertNotIn("code_to_component", model.state_dict())
            np.testing.assert_allclose(model.py_logits.softmax(-1).detach().numpy(),
                                       prior["frequencies"].numpy(), atol=1e-6)
            mu_y, logvar_y = model.component_params()
            token = prior["product_token_index"]
            d = prior["d_token"]
            np.testing.assert_allclose(mu_y.view(2, -1, d)[:, token].detach().numpy(), prior["means"].numpy())
            np.testing.assert_allclose(logvar_y.view(2, -1, d)[:, token].exp().sqrt().detach().numpy(), .25, atol=1e-6)
            with np.load(selection / "prepared/train.npz") as train:
                x_num = torch.tensor(train["x_num"], dtype=torch.float32)
                x_cat = torch.tensor(train["x_cat"], dtype=torch.long)
            _, _, _, mu_z, logvar_z = model(x_num, x_cat)
            qy = model.posterior_y(mu_z)
            expected = prior["code_to_cluster"][x_cat[:, prior["column"]]]
            np.testing.assert_array_equal(qy.argmax(1).numpy(), expected.numpy())
            np.testing.assert_allclose(qy.sum(1).detach().numpy(), 1.)
            model.kl(mu_z, logvar_z).backward()
            self.assertIsNone(model.py_logits.grad)
            first_code = int(x_cat[0, prior["column"]])
            z = model.sample_z(4, y=first_code)
            self.assertEqual(tuple(z.shape), (4, model.n_latent_tokens, d))
            with self.assertRaises(ValueError):
                model.sample_z(1, y=0)
            with self.assertRaises(FileExistsError):
                finalize_product_prior(selection, output, prior_dir)
            for bad in [0., -1., float('nan'), float('inf')]:
                with self.assertRaises(ValueError):
                    finalize_product_prior(selection, output, root / "invalid_prior", bad)
                self.assertFalse((root / "invalid_prior").exists())
            # Same-length embeddings with the wrong product order must fail before output is written.
            shard = embeddings / "part-000000.npz"
            with np.load(shard) as data:arrays = {k: data[k] for k in data.files}
            arrays["source_positions"] = arrays["source_positions"][::-1]
            np.savez(shard, **arrays)
            with self.assertRaises(ValueError):
                cluster_product_embeddings(selection, embeddings, root / "bad", 2, 2, 1)
            self.assertFalse((root / "bad").exists())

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

    def test_all_products_keeps_every_eligible_product_and_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path, records = self.write_reviews(Path(directory))
            reviews, products, report = select_product_reviews(path, len(records), None)
            self.assertTrue(report["all_products"])
            self.assertEqual(report["n_products"], report["eligible_products"])
            self.assertEqual(len(products), 6)
            self.assertNotIn("empty", [p["parent_asin"] for p in products])
            # 중복 1건과 제품명이 빈 1건만 빠지고 나머지 리뷰는 모두 남음
            self.assertEqual(len(reviews), len(records) - 2)
            self.assertEqual([p["product_index"] for p in products], list(range(6)))
            # 정수 개수를 고르는 기존 방식은 그대로
            _, few, _ = select_product_reviews(path, len(records), 3)
            self.assertEqual(len(few), 3)
            prepared = Path(directory) / "selection"
            result = prepare_product_selection(path, prepared, len(records), None)
            self.assertTrue(result["all_products"])
            meta = json.loads((prepared / "prepared/metadata.json").read_text())
            self.assertTrue(meta["config"]["all_products"])
            self.assertEqual(meta["config"]["n_products"], 6)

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
