#%%
print('h')
#%%
"""Streaming review embeddings; full corpus by default, optional reservoir sample.

Run from project root: python -m datasets.build_embeddings --help
Custom encoders implement encode(list[str]) -> float array [N, D].
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from datasets.raw_data import DATA_DIR, _records, _resolve_path


MODEL_PRESETS = {
    "qwen": {"model_id": "Qwen/Qwen3-Embedding-0.6B", "pooling": "last",
             "padding_side": "left", "model_type": "qwen3", "dimension": 1024},
    "bert": {"model_id": "google-bert/bert-base-uncased", "pooling": "mean",
             "padding_side": "right", "model_type": "bert", "dimension": 768},
    "llama": {"model_id": "meta-llama/Llama-3.2-1B", "pooling": "last",
              "padding_side": "left", "model_type": "llama", "dimension": 2048},
}


def iter_embedding_shards(output_dir):
    """Load one completed dataset shard at a time for downstream PCA/training."""
    root = Path(output_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for shard in manifest["shards"]:
        with np.load(root / shard["file"], allow_pickle=False) as data:
            yield {key: data[key] for key in data.files}


def iter_reviews(path, sample_size=None, seed=42):
    """Yield (source record position, record); match raw_data reservoir order.

    Positions count nonblank JSON records, starting at zero. In sample mode,
    output order matches load_raw_data with the same source, size and seed.
    """
    if sample_size is None:
        for position, record in enumerate(_records(path)):
            yield record.get("review_row_id", position), record
        return
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
        raise ValueError("sample_size must be positive or None")
    reservoir, rng = [], random.Random(seed)
    for position, record in enumerate(_records(path)):
        item = (record.get("review_row_id", position), record)
        if len(reservoir) < sample_size:
            reservoir.append(item)
        else:
            index = rng.randrange(position + 1)
            if index < sample_size:
                reservoir[index] = item
    yield from reservoir


def review_text(record, fields):
    parts = []
    for field in fields:
        value = record.get(field)
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)
        parts.append(f"{field}: {value if value is not None else 'unknown'}")
    return "\n".join(parts)


def build_embeddings(review_path, output_dir, encode, *, sample_size=None,
                     seed=42, batch_size=32, fields=("title", "text"), metadata=None):
    """Write bounded-size shards. Only a final manifest marks a complete run.

    Output directory must be new: interrupted runs remain identifiable and are
    never silently mixed with another run. No PCA or data-dependent fit here.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not fields:
        raise ValueError("fields must not be empty")
    path = _resolve_path(review_path)
    merged_manifest = None
    if path.name == "data.jsonl" and (path.parent / "config.json").exists():
        # Refuse partial merged datasets produced by interrupted runs.
        merged_manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    # Validate sampling before creating any output.
    if sample_size is not None and (isinstance(sample_size, bool) or
            not isinstance(sample_size, int) or sample_size <= 0):
        raise ValueError("sample_size must be positive or None")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    stat = path.stat()
    config = dict(source=str(path.resolve()), source_size=stat.st_size,
                  source_mtime_ns=stat.st_mtime_ns, sample_size=sample_size,
                  seed=seed, batch_size=batch_size, fields=list(fields),
                  encoder=metadata or {}, merged_dataset=merged_manifest,
                  position_basis="review_row_id or nonblank JSON record, zero-based")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    count, dimension, shards, batch = 0, None, [], []

    def flush():
        nonlocal count, dimension
        texts = [review_text(record, fields) for _, record in batch]
        vectors = np.asarray(encode(texts), dtype=np.float32)
        if (vectors.ndim != 2 or vectors.shape[0] != len(batch) or
                vectors.shape[1] == 0 or not np.isfinite(vectors).all()):
            raise ValueError("Encoder must return finite [batch, dimension] vectors")
        if dimension is not None and dimension != vectors.shape[1]:
            raise ValueError("Embedding dimension changed between batches")
        dimension = vectors.shape[1]
        name = f"part-{len(shards):06d}.npz"
        np.savez(output / name, embeddings=vectors,
                 source_positions=np.array([p for p, _ in batch], dtype=np.int64),
                 row_positions=np.arange(count, count + len(batch), dtype=np.int64))
        shards.append({"file": name, "rows": len(batch)})
        count += len(batch)
        print(f"Embedded {count} reviews", flush=True)
        batch.clear()

    for item in iter_reviews(path, sample_size, seed):
        batch.append(item)
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    if count == 0:
        raise ValueError("No review records found")
    final_stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise RuntimeError("Source changed during embedding")
    manifest = dict(config, rows=count, dimension=dimension, dtype="float32", shards=shards)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class TransformerEncoder:
    """Frozen Hugging Face backbone, explicit masked mean or last-token pooling.

    Model-specific official embedding recipes may need a custom encode callable.
    Remote model code is disabled. Revision can pin an exact checkpoint commit.
    """

    def __init__(self, model_id, *, pooling, device="cpu", max_length=512,
                 normalize=False, revision=None, padding_side="right",
                 dtype="float32", cache_dir=None, local_files_only=False,
                 expected_model_type=None):
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        if pooling not in {"mean", "last"} or max_length <= 0:
            raise ValueError("Invalid pooling or max_length")
        if dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Unsupported dtype")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu or install CUDA PyTorch")
        self.torch = torch
        load_options = dict(revision=revision, cache_dir=str(cache_dir or DATA_DIR / "model_cache"),
                            local_files_only=local_files_only, trust_remote_code=False)
        load_path = model_id
        if local_files_only and not Path(model_id).is_dir():
            # Transformers 4.57's fast-tokenizer patch can query Hub metadata
            # even with local_files_only. Resolve a cached snapshot first so
            # both tokenizer and model truly load from a local directory.
            from huggingface_hub import snapshot_download
            load_path = snapshot_download(model_id, revision=revision,
                                          cache_dir=load_options["cache_dir"], local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(load_path, padding_side=padding_side, **load_options)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer needs a padding or EOS token")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            load_path, dtype=getattr(torch, dtype), **load_options).to(device).eval()
        if expected_model_type and self.model.config.model_type != expected_model_type:
            raise ValueError(f"Expected {expected_model_type}, got {self.model.config.model_type}")
        limit = getattr(self.model.config, "max_position_embeddings", None)
        tokenizer_limit = self.tokenizer.model_max_length
        if (limit is not None and max_length > limit) or max_length > tokenizer_limit:
            raise ValueError(f"max_length={max_length} exceeds the model/tokenizer limit")
        self.model.requires_grad_(False)
        self.pooling, self.device = pooling, device
        self.max_length, self.normalize = max_length, normalize
        self.metadata = dict(model_id=model_id, pooling=pooling, padding_side=padding_side,
                             max_length=max_length, normalize=normalize, device=device, dtype=dtype,
                             revision=revision, resolved_revision=getattr(self.model.config, "_commit_hash", None),
                             model_type=self.model.config.model_type,
                             dimension=self.model.config.hidden_size,
                             transformers_version=transformers.__version__, torch_version=torch.__version__)
        if load_path != model_id and self.metadata["resolved_revision"] is None:
            self.metadata["resolved_revision"] = Path(load_path).name

    def prepare_texts(self, texts):
        return texts

    def __call__(self, texts):
        torch = self.torch
        if not texts or any(not isinstance(text, str) for text in texts):
            raise ValueError("texts must be a nonempty list of strings")
        inputs = self.tokenizer(self.prepare_texts(texts), padding=True, truncation=True,
                                max_length=self.max_length, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            options = {"use_cache": False} if self.model.config.model_type in {"qwen3", "llama"} else {}
            hidden = self.model(**inputs, **options).last_hidden_state
            mask = inputs["attention_mask"]
            if self.pooling == "mean":
                weights = mask.unsqueeze(-1).to(torch.float32)
                vectors = (hidden.float() * weights).sum(1) / weights.sum(1).clamp_min(1)
            elif self.pooling == "last":
                positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
                last = positions.masked_fill(mask == 0, -1).max(1).values
                vectors = hidden[torch.arange(len(texts), device=hidden.device), last].float()
            else:
                raise ValueError("pooling must be mean or last")
            if self.normalize:
                vectors = torch.nn.functional.normalize(vectors, dim=1)
        return vectors.cpu().numpy()


class QwenEncoder(TransformerEncoder):
    """Qwen3 embedding: left padding, last valid token, L2 normalization.

    Dataset rows are documents (no retrieval-query instruction by default).
    Optional instruction uses the official Instruct/Query template.
    """
    def __init__(self, model_id=None, *, instruction=None, **kwargs):
        profile = MODEL_PRESETS["qwen"]
        super().__init__(model_id or profile["model_id"], pooling="last", padding_side="left",
                         normalize=kwargs.pop("normalize", True), expected_model_type="qwen3", **kwargs)
        self.instruction = instruction
        self.metadata.update(family="qwen", instruction=instruction, representation="embedding_model")

    def prepare_texts(self, texts):
        if self.instruction:
            return [f"Instruct: {self.instruction}\nQuery:{text}" for text in texts]
        return texts


class BertEncoder(TransformerEncoder):
    """BERT baseline: masked mean of final hidden states, including CLS/SEP."""
    def __init__(self, model_id=None, **kwargs):
        super().__init__(model_id or MODEL_PRESETS["bert"]["model_id"], pooling="mean",
                         padding_side="right", normalize=kwargs.pop("normalize", True),
                         expected_model_type="bert", **kwargs)
        self.metadata.update(family="bert", representation="backbone_hidden_state",
                             include_special_tokens=True)


class LlamaEncoder(TransformerEncoder):
    """Llama baseline: left padding (EOS fallback), last valid hidden state.

    This is feature extraction from the base model, not an embedding-finetuned
    checkpoint. No chat template or generated text is used.
    """
    def __init__(self, model_id=None, **kwargs):
        super().__init__(model_id or MODEL_PRESETS["llama"]["model_id"], pooling="last",
                         padding_side="left", normalize=kwargs.pop("normalize", True),
                         expected_model_type="llama", **kwargs)
        self.metadata.update(family="llama", representation="backbone_hidden_state")


def create_encoder(family, **kwargs):
    family = "llama" if family == "lama" else family
    encoders = {"qwen": QwenEncoder, "bert": BertEncoder, "llama": LlamaEncoder}
    if family not in encoders:
        raise ValueError(f"Unknown model family: {family}")
    return encoders[family](**kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", "--review-path", dest="review_path", default="merged/data.jsonl")
    parser.add_argument("--model", choices=["qwen", "bert", "llama", "lama"])
    parser.add_argument("--model-id", help="Override preset checkpoint or use a local model directory")
    parser.add_argument("--pooling", choices=["mean", "last"], help="Only for custom --model-id without --model")
    parser.add_argument("--output-dir")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Load pretrained checkpoint and embed two short texts; no dataset output")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--revision")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--cache-dir", default=str(DATA_DIR / "model_cache"))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--instruction", help="Optional Qwen instruction; default is document mode")
    parser.add_argument("--fields", nargs="+", default=["title", "text"])
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_length <= 0 or (args.sample_size is not None and args.sample_size <= 0):
        parser.error("batch-size, max-length and sample-size must be positive")
    if not args.model and (not args.model_id or not args.pooling):
        parser.error("Use --model qwen|bert|llama, or supply --model-id and --pooling")
    if args.model and args.pooling:
        parser.error("--model uses its own pooling; omit --pooling")
    if args.instruction and args.model != "qwen":
        parser.error("--instruction is supported only for --model qwen")
    if not args.smoke_test:
        if not args.output_dir:
            parser.error("--output-dir is required unless --smoke-test is set")
        input_path = _resolve_path(args.review_path)
        if input_path.name == "data.jsonl" and (input_path.parent / "config.json").exists():
            if not (input_path.parent / "manifest.json").is_file():
                parser.error("Merged dataset is incomplete (manifest.json missing)")
        if Path(args.output_dir).exists():
            parser.error("Output directory already exists; choose a new directory")
    encoder_config = {key: getattr(args, key) for key in
                      ("model_id", "device", "max_length", "revision", "dtype", "cache_dir", "local_files_only")}
    if args.normalize is not None:
        encoder_config["normalize"] = args.normalize
    try:
        if args.model:
            if args.model == "qwen":
                encoder_config["instruction"] = args.instruction
            encoder = create_encoder(args.model, **encoder_config)
        else:
            encoder = TransformerEncoder(pooling=args.pooling, **encoder_config)
    except ImportError as exc:
        parser.exit(1, f"Missing embedding dependency: {exc}\nInstall requirements-embeddings.txt in the active Python environment.\n")
    except OSError as exc:
        parser.exit(1, f"Model/tokenizer loading failed: {exc}\nLlama requires approved Hugging Face access and HF_TOKEN, or an authorized local checkpoint.\n")
    if args.smoke_test:
        vectors = encoder(["title: Good\ntext: This cream feels gentle.",
                           "title: Disappointed\ntext: The bottle leaked during delivery."])
        if vectors.shape[0] != 2 or not np.isfinite(vectors).all():
            raise ValueError("Pretrained inference smoke test failed")
        print(json.dumps(dict(encoder.metadata, shape=list(vectors.shape),
                              finite=True, vector_norms=np.linalg.norm(vectors, axis=1).tolist()), indent=2))
        return
    build_embeddings(args.review_path, args.output_dir, encoder,
                     sample_size=args.sample_size, seed=args.seed,
                     batch_size=args.batch_size, fields=args.fields, metadata=encoder.metadata)


if __name__ == "__main__":
    main()
