"""Deterministic evidence selection for human query authors."""

import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

from .config import Config
from .dataset import RetrievalCorpus, load_retrieval_corpus

# (development articles, test articles)
TOPIC_QUOTAS = {
    "Cambodian history and culture": (4, 9),
    "Education and general knowledge": (4, 9),
    "Geography and environment": (4, 8),
    "Science and technology": (3, 9),
}
PILOT_QUOTAS = {
    "Cambodian history and culture": (4, 5),
    "Education and general knowledge": (2, 5),
    "Geography and environment": (2, 5),
    "Science and technology": (2, 5),
}
MIN_EVIDENCE_TOKENS = 100


@dataclass(frozen=True)
class Evidence:
    topic: str
    article_title: str
    article_id: str
    passage_id: str
    source_url: str
    revision_url: str
    khmer_text: str
    token_count: int
    has_aliases: bool


@dataclass(frozen=True)
class Reservation:
    query_id: str
    split: str
    evidence: Evidence

    @property
    def group_id(self) -> str:
        return f"g_{self.evidence.article_id}"


def _sample_key(seed: int, domain: str, identifier: str) -> bytes:
    return sha256(f"query-worksheet-v1:{seed}:{domain}:{identifier}".encode()).digest()


def sample_evidence(passages: list[Evidence], seed: int) -> tuple[Reservation, ...]:
    """Stratify by topic, then sample articles uniformly by deterministic hash order."""
    groups: dict[str, dict[str, list[Evidence]]] = defaultdict(lambda: defaultdict(list))
    for passage in passages:
        if passage.token_count >= MIN_EVIDENCE_TOKENS and not passage.has_aliases:
            groups[passage.topic][passage.article_id].append(passage)

    by_split: dict[str, list[Evidence]] = {"dev": [], "test": []}
    for topic, (dev, test) in TOPIC_QUOTAS.items():
        articles = groups[topic]
        if len(articles) < dev + test:
            raise ValueError(f"{topic}: need {dev + test} eligible articles, found {len(articles)}.")
        selected = sorted(articles, key=lambda doc: _sample_key(seed, "article", doc))[:dev + test]
        for index, doc in enumerate(selected):
            passage = min(
                articles[doc], key=lambda item: _sample_key(seed, "passage", item.passage_id),
            )
            by_split["dev" if index < dev else "test"].append(passage)
    return tuple(
        Reservation(f"q_{split}_{index:03d}", split, passage)
        for split, items in by_split.items()
        for index, passage in enumerate(items, start=1)
    )


def pilot_reservations(reservations: tuple[Reservation, ...]) -> tuple[Reservation, ...]:
    """Retain the first reserved rows in each topic and split, with their original IDs."""
    remaining = {
        (topic, split): quota
        for topic, quotas in PILOT_QUOTAS.items()
        for split, quota in zip(("dev", "test"), quotas)
    }
    selected = []
    for row in reservations:
        key = (row.evidence.topic, row.split)
        if remaining[key]:
            selected.append(row)
            remaining[key] -= 1
    if any(remaining.values()):
        raise ValueError("The original reservations cannot fill the 30-query pilot quotas.")
    return tuple(selected)


def load_reservations(
    config: Config, *, original: bool = False,
) -> tuple[RetrievalCorpus, tuple[Reservation, ...]]:
    if config.kind != "benchmark":
        raise ValueError("Use the benchmark config to generate a frozen-corpus worksheet.")
    corpus = load_retrieval_corpus(config)
    content = config.corpus.read_bytes()
    if sha256(content).hexdigest() != corpus.corpus_sha256:
        raise ValueError("The corpus changed while reading worksheet evidence.")
    passages = [
        Evidence(
            topic=row["category"], article_title=row["title"], article_id=row["doc_id"],
            passage_id=row["passage_id"], source_url=row["source_url"],
            revision_url=row["revision_url"], khmer_text=row["text"],
            token_count=row["token_count_with_prefix"], has_aliases=bool(row["source_aliases"]),
        )
        for row in map(json.loads, content.splitlines())
    ]
    reservations = sample_evidence(passages, config.seed)
    return corpus, reservations if original else pilot_reservations(reservations)
