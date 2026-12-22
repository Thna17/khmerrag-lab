"""Validation and exact-byte identity for human-written benchmark queries."""

import json
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from .config import Config
from .dataset import RetrievalCorpus

Split = Literal["dev", "test"]
SPLITS = ("dev", "test")
CATEGORIES = ("fact", "paraphrase", "variation")


@dataclass(frozen=True)
class BenchmarkQuery:
    query_id: str
    text: str
    split: Split
    category: str
    group_id: str
    seed_passages: tuple[str, ...]


@dataclass(frozen=True)
class QuerySet:
    queries: tuple[BenchmarkQuery, ...]
    sha256: str


def _value(row: dict, key: str, location: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{location}: {key} must be a nonempty string without NUL characters.")
    if key in ("query_id", "group_id") and any(char.isspace() for char in value):
        raise ValueError(f"{location}: {key} must contain no whitespace.")
    return value


def parse_queries(
    data: bytes, path: Path, corpus: RetrievalCorpus, *, enforce_disjoint_groups: bool,
) -> QuerySet:
    documents = set(corpus.ids)
    query_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    groups: dict[str, str] = {}
    queries = []
    for line_number, line in enumerate(data.decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        location = f"{path}:{line_number}"
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{location}: expected a query object.")
        query_id = _value(row, "query_id", location)
        text = _value(row, "text", location)
        split = _value(row, "split", location)
        if split not in SPLITS:
            raise ValueError(f"{location}: split must be dev or test.")
        category = _value(row, "category", location)
        if category not in CATEGORIES:
            raise ValueError(f"{location}: category must be one of {', '.join(CATEGORIES)}.")
        group = _value(row, "group_id", location)
        seeds = row.get("seed_passages", [])
        if not isinstance(seeds, list):
            raise ValueError(f"{location}: seed_passages must be an array of passage IDs.")
        if any(not isinstance(seed, str) or seed not in documents for seed in seeds):
            raise ValueError(f"{location}: seed_passages contains an unknown passage ID.")
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"{location}: seed_passages contains a duplicate passage ID.")
        if query_id in query_ids:
            raise ValueError(f"{location}: duplicate query ID {query_id}.")
        normalized = " ".join(unicodedata.normalize("NFC", text.casefold()).split())
        if normalized in seen_texts:
            raise ValueError(f"{location}: duplicate query text also used by {seen_texts[normalized]}.")
        if enforce_disjoint_groups and group in groups and groups[group] != split:
            raise ValueError(f"{location}: group {group} appears in both dev and test.")
        query_ids.add(query_id)
        seen_texts[normalized] = query_id
        groups[group] = split
        queries.append(BenchmarkQuery(query_id, text, split, category, group, tuple(seeds)))
    if not queries:
        raise ValueError(f"{path}: write at least one human-authored query before pooling.")
    return QuerySet(tuple(sorted(queries, key=lambda query: query.query_id)), sha256(data).hexdigest())


def load_queries(config: Config, corpus: RetrievalCorpus) -> QuerySet:
    if not config.queries.is_file():
        raise ValueError(f"{config.queries}: missing query file. See the Phase 4 guide in README.md.")
    data = config.queries.read_bytes()
    if config.kind == "fixture":
        manifest = config.manifest.read_bytes()
        if (
            sha256(manifest).hexdigest() != corpus.manifest_sha256
            or json.loads(manifest)["files"].get(config.queries.name) != sha256(data).hexdigest()
        ):
            raise ValueError(f"{config.queries}: synthetic query hash differs from the fixture manifest.")
    return parse_queries(data, config.queries, corpus, enforce_disjoint_groups=config.enforce_disjoint_groups)
