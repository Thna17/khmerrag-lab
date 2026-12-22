"""Load the synthetic Phase 1 dataset and verify its integrity."""

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from .config import Config
from .experiments import file_sha256

FROZEN_MANIFESTS = {
    "0.1.0": "99429e11f04dc97283c85189aa50b83fcdd9f7d0a27b7afab984a38d1525c0a5",
}


class Passage(TypedDict):
    passage_id: str
    text: str


class Query(TypedDict):
    query_id: str
    text: str
    split: str


@dataclass(frozen=True)
class Fixture:
    passages: dict[str, Passage]
    queries: dict[str, Query]
    qrels: dict[tuple[str, str], int]
    manifest_sha256: str


@dataclass(frozen=True)
class RetrievalCorpus:
    ids: tuple[str, ...]
    texts: tuple[str, ...]
    corpus_sha256: str
    manifest_sha256: str


def load_retrieval_corpus(config: Config) -> RetrievalCorpus:
    """Read the frozen benchmark or explicit fixture, with no queries or judgments."""
    manifest_bytes = config.manifest.read_bytes()
    manifest_hash = sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("kind") != config.kind:
        raise ValueError("Retrieval dataset kind differs from the manifest.")
    if config.kind == "benchmark":
        if (
            manifest_hash != FROZEN_MANIFESTS.get(config.version)
            or manifest.get("dataset_version") != config.version
            or manifest.get("status") != "frozen" or manifest.get("frozen") is not True
        ):
            raise ValueError("Retrieval requires the approved frozen corpus manifest in experiments/CHANGELOG.md.")
        corpus_hash = manifest["corpus_sha256"]
        count = manifest["counts"]["distinct_passages"]
    else:
        if manifest.get("version") != config.version or manifest.get("release_eligible") is not False:
            raise ValueError("Retrieval smoke runs require a matching synthetic-only manifest.")
        corpus_hash = manifest["files"][config.corpus.name]
        count = manifest["counts"]["passages"]
    contents = config.corpus.read_bytes()
    if sha256(contents).hexdigest() != corpus_hash:
        raise ValueError(f"{config.corpus}: SHA-256 differs from the corpus manifest.")
    passages: dict[str, str] = {}
    for number, line in enumerate(contents.splitlines(), start=1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{config.corpus}:{number}: Expected a passage object.")
        passage_id = _field(row, "passage_id", config.corpus)
        passage_text = _field(row, "text", config.corpus)
        if passage_id in passages or sha256(passage_text.encode()).hexdigest() != row.get("text_sha256"):
            raise ValueError(f"{config.corpus}:{number}: Duplicate ID or incorrect text digest.")
        passages[passage_id] = passage_text
    if len(passages) != count or not passages:
        raise ValueError(f"{config.corpus}: Passage count differs from the manifest.")
    ids = tuple(sorted(passages))
    return RetrievalCorpus(ids, tuple(passages[pid] for pid in ids), corpus_hash, manifest_hash)


def _jsonl(path: Path) -> Iterator[dict[str, object]]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: Expected a JSON object.")
            yield row


def _field(row: dict[str, object], name: str, path: Path) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: {name} must be a nonempty string.")
    return value


def load_fixture(config: Config) -> Fixture:
    if config.kind != "fixture":
        raise ValueError("Use configs/fixture.yaml to validate synthetic data.")
    manifest_bytes = config.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        not isinstance(manifest, dict) or manifest.get("kind") != "fixture"
        or manifest.get("release_eligible") is not False
        or manifest.get("version") != config.version
    ):
        raise ValueError(f"{config.manifest}: Expected a matching synthetic-only manifest.")
    paths = (config.corpus, config.queries, config.qrels)
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {path.name for path in paths}:
        raise ValueError(f"{config.manifest}: Expected SHA-256 entries for all fixture inputs.")
    for path in paths:
        if files[path.name] != file_sha256(path):
            raise ValueError(f"{path}: SHA-256 differs from the fixture manifest.")

    passages: dict[str, Passage] = {}
    for row in _jsonl(config.corpus):
        passage_id = _field(row, "passage_id", config.corpus)
        text = _field(row, "text", config.corpus)
        if passage_id in passages:
            raise ValueError(f"{config.corpus}: Duplicate passage ID {passage_id}.")
        if row.get("text_sha256") != sha256(text.encode()).hexdigest():
            raise ValueError(f"{config.corpus}: Text hash mismatch for {passage_id}.")
        passages[passage_id] = {"passage_id": passage_id, "text": text}

    queries: dict[str, Query] = {}
    for row in _jsonl(config.queries):
        query_id = _field(row, "query_id", config.queries)
        text = _field(row, "text", config.queries)
        split = _field(row, "split", config.queries)
        seeds = row.get("seed_passages")
        if query_id in queries or split not in ("dev", "test"):
            raise ValueError(f"{config.queries}: Duplicate query ID or invalid split for {query_id}.")
        if not isinstance(seeds, list) or any(
            not isinstance(seed, str) or seed not in passages for seed in seeds
        ):
            raise ValueError(f"{config.queries}: Invalid seed passages for {query_id}.")
        queries[query_id] = {"query_id": query_id, "text": text, "split": split}

    qrels: dict[tuple[str, str], int] = {}
    with config.qrels.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if next(rows, None) != ["query_id", "passage_id", "relevance"]:
            raise ValueError(f"{config.qrels}: Expected query_id, passage_id, relevance header.")
        for row in rows:
            if len(row) != 3:
                raise ValueError(f"{config.qrels}:{rows.line_num}: Expected three TSV fields.")
            query, passage, grade = row
            if query not in queries or passage not in passages or (query, passage) in qrels:
                raise ValueError(f"{config.qrels}:{rows.line_num}: Unknown ID or duplicate pair.")
            if grade not in ("0", "1", "2"):
                raise ValueError(f"{config.qrels}:{rows.line_num}: Relevance must be 0, 1 or 2.")
            qrels[query, passage] = int(grade)

    counts = {"passages": len(passages), "queries": len(queries), "qrels": len(qrels)}
    if not all(counts.values()) or manifest.get("counts") != counts:
        raise ValueError(f"{config.manifest}: Fixture counts must match the nonempty inputs.")
    return Fixture(passages, queries, qrels, sha256(manifest_bytes).hexdigest())
