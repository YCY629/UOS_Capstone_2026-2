"""Offline integration with real Transformer architectures and tiny random weights.

These tests verify inference wiring, not pretrained embedding quality. No downloads.
"""
import importlib.util
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from datasets.build_embeddings import create_encoder


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires embedding environment")
class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import (BertConfig, BertModel, Qwen3Config, Qwen3Model,
                                  LlamaConfig, LlamaModel, PreTrainedTokenizerFast)

        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        vocabulary = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2,
                      "a": 3, "good": 4, "review": 5, "long": 6}
        tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        for family in ("bert", "qwen", "llama"):
            folder = cls.root / family
            folder.mkdir()
            # Llama exercises EOS-as-padding fallback.
            fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer,
                                          unk_token="[UNK]", eos_token="[EOS]",
                                          pad_token=None if family == "llama" else "[PAD]",
                                          model_max_length=64)
            fast.save_pretrained(folder)
            torch.manual_seed(42)
            if family == "bert":
                model = BertModel(BertConfig(vocab_size=7, hidden_size=16,
                                            num_hidden_layers=1, num_attention_heads=2,
                                            intermediate_size=32, max_position_embeddings=64))
            else:
                config_class, model_class = ((Qwen3Config, Qwen3Model) if family == "qwen"
                                             else (LlamaConfig, LlamaModel))
                model = model_class(config_class(vocab_size=7, hidden_size=16,
                                    num_hidden_layers=1, num_attention_heads=2,
                                    num_key_value_heads=2, head_dim=8,
                                    intermediate_size=32, max_position_embeddings=64))
            model.save_pretrained(folder)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_each_family_real_forward_and_padding_invariance(self):
        for family in ("qwen", "bert", "llama"):
            with self.subTest(family=family):
                encoder = create_encoder(family, model_id=str(self.root / family),
                                         max_length=32, local_files_only=True)
                texts = ["a review", "a good long review"]
                batch = encoder(texts)
                self.assertEqual(batch.shape, (2, 16))
                self.assertEqual(batch.dtype, np.float32)
                self.assertTrue(np.isfinite(batch).all())
                np.testing.assert_allclose(np.linalg.norm(batch, axis=1), [1, 1], atol=1e-6)
                for i, text in enumerate(texts):
                    np.testing.assert_allclose(batch[i], encoder([text])[0], atol=1e-5)
                self.assertEqual(encoder.metadata["family"], family)
                self.assertFalse(encoder.model.training)
                self.assertFalse(any(p.requires_grad for p in encoder.model.parameters()))

    def test_qwen_instruction_and_llama_alias(self):
        encoder = create_encoder("qwen", model_id=str(self.root / "qwen"),
                                 instruction="Represent the review.", max_length=32,
                                 local_files_only=True)
        self.assertEqual(encoder.prepare_texts(["review"]),
                         ["Instruct: Represent the review.\nQuery:review"])
        self.assertEqual(encoder(["review"]).shape, (1, 16))
        llama = create_encoder("lama", model_id=str(self.root / "llama"),
                               max_length=32, local_files_only=True)
        self.assertEqual(llama.tokenizer.pad_token_id, llama.tokenizer.eos_token_id)

    def test_reject_wrong_architecture_and_context_length(self):
        with self.assertRaisesRegex(ValueError, "Expected qwen3"):
            create_encoder("qwen", model_id=str(self.root / "bert"), max_length=32,
                           local_files_only=True)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            create_encoder("bert", model_id=str(self.root / "bert"), max_length=128,
                           local_files_only=True)

    def test_cached_hub_checkpoint_does_not_request_network(self):
        with patch("huggingface_hub.snapshot_download", return_value=str(self.root / "qwen")), \
                patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network")):
            encoder = create_encoder("qwen", local_files_only=True, max_length=32)
            self.assertEqual(encoder(["a review"]).shape, (1, 16))
