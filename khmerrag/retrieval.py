"""Build and load verified indexes for retrieval and pooling."""

import errno
import json
import platform
import resource
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .config import Config
from .dataset import RetrievalCorpus, load_retrieval_corpus
from .dense import DIMENSIONS, E5Encoder, check_unit_vectors, exact_search, model_identity
from .experiments import file_sha256
from .hybrid import COMPONENT_DEPTH, COMPONENTS, Ranking, fuse
from .lexical import B, K1, BM25, TOKENIZERS
from .wikimedia import save_json

INDEX_SYSTEMS = (*TOKENIZERS, "dense")
SEARCH_SYSTEMS = (*INDEX_SYSTEMS, "hybrid")
INDEX_FORMAT = 1


@dataclass(frozen=True)
class Searcher:
    rank: Callable[[str, int], Ranking]
    artifact_hashes: dict[str, dict[str, str]]


def _key(config: Config, corpus: RetrievalCorpus, system: str) -> dict:
    settings = (
        {
            **model_identity(),
            **{name: version(name) for name in ("numpy", "torch", "tokenizers", "transformers", "safetensors")},
            "intra_op_threads": 2,
            "inter_op_threads": 1,
        }
        if system == "dense"
        else {
            "k1": K1, "b": B, "regex": version("regex"),
            "idf": "log1p-rsj", "query_term_frequency": "binary",
        }
    )
    return {
        "format_version": INDEX_FORMAT,
        "dataset_kind": config.kind,
        "dataset_version": config.version,
        "corpus_sha256": corpus.corpus_sha256,
        "manifest_sha256": corpus.manifest_sha256,
        "config_sha256": config.sha256,
        "seed": config.seed,
        "system": system,
        "settings": settings,
    }


def _spec(config: Config, corpus: RetrievalCorpus, system: str) -> tuple[Path, dict, str]:
    key = _key(config, corpus, system)
    fingerprint = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    output = config.output_root / "indexes" / system / fingerprint
    payload = "embeddings.npy" if system == "dense" else "postings.json"
    return output, key, payload


def _verified_metadata(directory: Path, key: dict, payload: str, corpus: RetrievalCorpus) -> dict:
    try:
        metadata = json.loads((directory / "index.json").read_bytes())
        if metadata["key"] != key:
            raise ValueError("Index settings do not match the frozen inputs.")
        for filename in ("ids.json", payload):
            path = directory / filename
            if metadata["files"][filename] != file_sha256(path):
                raise ValueError(f"Hash mismatch for {filename}.")
        if json.loads((directory / "ids.json").read_bytes()) != list(corpus.ids):
            raise ValueError("Index ID ordering differs from the verified corpus ordering.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid index at {directory}. Move it aside and rerun build. {exc}") from exc
    return metadata


def _matrix(path: Path, corpus: RetrievalCorpus) -> np.ndarray:
    values = np.load(path, allow_pickle=False)
    check_unit_vectors(values, (len(corpus.ids), DIMENSIONS))
    return values


def _model_cache(config: Config) -> Path:
    return config.path.parent.parent / "data" / "raw" / "e5"


def _peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if platform.system() == "Darwin" else rss * 1024)


def _build(
    config: Config, corpus: RetrievalCorpus, system: str,
) -> dict:
    directory, key, payload = _spec(config, corpus, system)
    if directory.exists():
        metadata = _verified_metadata(directory, key, payload, corpus)
        if system == "dense":
            _matrix(directory / payload, corpus)
        return {"cache_hit": True, "index_path": str(directory), **metadata}
    directory.parent.mkdir(parents=True, exist_ok=True)
    model_load_seconds = None
    encode_seconds = None
    start = perf_counter()
    rss_before = _peak_rss_bytes()
    with TemporaryDirectory(prefix=".build-", dir=directory.parent) as temp:
        staged = Path(temp) / "index"
        staged.mkdir()
        if system == "dense":
            encoder = E5Encoder(_model_cache(config), config.seed)
            encode_start = perf_counter()
            model_load_seconds = encode_start - start
            matrix = encoder.passages(corpus.texts)
            encode_seconds = perf_counter() - encode_start
            np.save(staged / payload, matrix, allow_pickle=False)
        else:
            index = BM25.build(corpus.texts, TOKENIZERS[system])
            save_json(staged / payload, {"lengths": index.lengths, "postings": index.postings}, indent=None)
        save_json(staged / "ids.json", corpus.ids, indent=None)
        files = {name: file_sha256(staged / name) for name in (payload, "ids.json")}
        metadata = {
            "key": key,
            "files": files,
            "passages": len(corpus.ids),
            "resources": {
                "build_seconds": perf_counter() - start,
                "model_load_seconds": model_load_seconds,
                "passage_encode_seconds": encode_seconds,
                "index_data_bytes": sum((staged / name).stat().st_size for name in files),
                "process_rss_high_water_before_bytes": rss_before,
                "process_peak_rss_bytes": _peak_rss_bytes(),
                "machine": platform.machine(),
                "platform": platform.platform(),
                "python": platform.python_version(),
            },
        }
        save_json(staged / "index.json", metadata)
        try:
            staged.rename(directory)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            metadata = _verified_metadata(directory, key, payload, corpus)
            return {"cache_hit": True, "index_path": str(directory), **metadata}
    return {"cache_hit": False, "index_path": str(directory), **metadata}


def build(config: Config, system: str) -> list[dict]:
    if system == "all":
        systems = INDEX_SYSTEMS
    elif system == "hybrid":
        systems = COMPONENTS
    else:
        systems = (system,)
    if any(name not in INDEX_SYSTEMS for name in systems):
        raise ValueError("Choose a retrieval system or all.")
    corpus = load_retrieval_corpus(config)
    return [_build(config, corpus, name) for name in systems]


def load_searcher(config: Config, corpus: RetrievalCorpus, system: str) -> Searcher:
    if system == "hybrid":
        lexical, dense = (load_searcher(config, corpus, name) for name in COMPONENTS)

        def rank(text: str, top_k: int) -> Ranking:
            return fuse(lexical.rank(text, COMPONENT_DEPTH), dense.rank(text, COMPONENT_DEPTH), top_k)

        return Searcher(rank, lexical.artifact_hashes | dense.artifact_hashes)
    if system not in INDEX_SYSTEMS:
        raise ValueError("Choose a supported retrieval system.")
    directory, key, payload = _spec(config, corpus, system)
    if not directory.exists():
        raise ValueError(f"Index missing. Run build --system {system} with the same config.")
    metadata = _verified_metadata(directory, key, payload, corpus)
    if system == "dense":
        matrix = _matrix(directory / payload, corpus)
        encoder = E5Encoder(_model_cache(config), config.seed)

        def rank_dense(text: str, top_k: int) -> Ranking:
            if not text.strip():
                return []
            return exact_search(corpus.ids, matrix, encoder.query(text), top_k)

        return Searcher(rank_dense, {system: metadata["files"]})
    index = BM25(**json.loads((directory / payload).read_bytes()))

    def rank_lexical(text: str, top_k: int) -> Ranking:
        return index.search(corpus.ids, TOKENIZERS[system](text), top_k)

    return Searcher(rank_lexical, {system: metadata["files"]})


def search(config: Config, system: str, text: str, top_k: int) -> Ranking:
    if system not in SEARCH_SYSTEMS:
        raise ValueError("Choose a supported retrieval system.")
    if top_k < 1:
        raise ValueError("top-k must be a positive integer.")
    if not text.strip():
        return []
    corpus = load_retrieval_corpus(config)
    return load_searcher(config, corpus, system).rank(text, top_k)
