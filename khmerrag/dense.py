"""CPU E5 embeddings and exact cosine search over normalized float32 rows."""

import os
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .experiments import file_sha256
from .lexical import rank_scores
from .normalize import (
    PREFIX, TOKEN_CAP, TOKENIZER_MODEL, TOKENIZER_REVISION, TOKENIZER_SHA256, load_tokenizer,
)

MODEL_CONFIG_SHA256 = "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959"
WEIGHTS_SHA256 = "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
DIMENSIONS = 384
BATCH_SIZE = 4
QUERY_PREFIX = "query: "
QUERY_CAP = 512


def model_identity() -> dict[str, str | int]:
    return {
        "model_id": TOKENIZER_MODEL,
        "revision": TOKENIZER_REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "dtype": "float32",
        "dimensions": DIMENSIONS,
        "batch_size": BATCH_SIZE,
        "device": "cpu",
    }


def check_unit_vectors(matrix: NDArray[np.float32], shape: tuple[int, ...]) -> None:
    if matrix.shape != shape or matrix.dtype != np.float32:
        raise ValueError(f"Expected float32 vectors with shape {shape}.")
    norms = np.linalg.norm(matrix, axis=-1)
    if not np.allclose(norms, 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("Expected finite L2-normalized vectors.")


def exact_search(
    ids: Sequence[str], matrix: NDArray[np.float32], query: NDArray[np.float32], top_k: int,
) -> list[tuple[str, float]]:
    if matrix.ndim != 2:
        raise ValueError("Expected a rank-two passage matrix.")
    check_unit_vectors(matrix, (len(ids), matrix.shape[1]))
    check_unit_vectors(query, (matrix.shape[1],))
    return rank_scores(ids, matrix @ query, top_k)


class E5Encoder:
    def __init__(self, model_cache: Path, seed: int) -> None:
        self.snapshot = model_cache / TOKENIZER_REVISION
        for path, expected in (
            (self.snapshot / "config.json", MODEL_CONFIG_SHA256),
            (self.snapshot / "model.safetensors", WEIGHTS_SHA256),
        ):
            if not path.is_file():
                raise ValueError(f"Missing pinned model file {path}. See E5 setup in README.md.")
            if file_sha256(path) != expected:
                raise ValueError(f"{path}: SHA-256 differs from the pinned E5 snapshot.")
        tokenizer_file = model_cache / "tokenizer.json"
        if not tokenizer_file.is_file():
            raise ValueError(f"Missing tokenizer {tokenizer_file}. See E5 setup in README.md.")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.tokenizer = load_tokenizer(tokenizer_file)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

        import torch
        from transformers import AutoModel

        self.torch = torch
        torch.set_num_threads(2)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.manual_seed(seed)
        self.model = AutoModel.from_pretrained(
            self.snapshot, local_files_only=True, use_safetensors=True, attn_implementation="eager",
        ).to(device="cpu", dtype=torch.float32).eval()
        if self.model.config.hidden_size != DIMENSIONS or self.tokenizer.token_to_id("<pad>") != 1:
            raise ValueError("Loaded E5 configuration disagrees with the expected dimensions or pad token.")

    def _encode(self, texts: Sequence[str], prefix: str, cap: int) -> NDArray[np.float32]:
        torch = self.torch
        vectors = np.empty((len(texts), DIMENSIONS), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                batch = texts[start:start + BATCH_SIZE]
                inputs = [prefix + unicodedata.normalize("NFC", text).strip() for text in batch]
                encoded = self.tokenizer.encode_batch(inputs, add_special_tokens=True)
                if any(sum(item.attention_mask) > cap for item in encoded):
                    raise ValueError(f"E5 input exceeds {cap} tokens with prefix and special tokens. Shorten the input.")
                ids = torch.tensor([item.ids for item in encoded], dtype=torch.long, device="cpu")
                mask = torch.tensor([item.attention_mask for item in encoded], dtype=torch.long, device="cpu")
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                masked = hidden.masked_fill(~mask[:, :, None].bool(), 0.0)
                pooled = masked.sum(dim=1) / mask.sum(dim=1, keepdim=True)
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors[start:start + len(batch)] = normalized.numpy()
        check_unit_vectors(vectors, (len(texts), DIMENSIONS))
        return vectors

    def passages(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return self._encode(texts, PREFIX, TOKEN_CAP)

    def query(self, text: str) -> NDArray[np.float32]:
        return self._encode([text], QUERY_PREFIX, QUERY_CAP)[0]
