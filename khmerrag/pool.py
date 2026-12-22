"""Prepare a randomized annotation view and a separate, private audit mapping."""

import csv
import errno
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from .config import Config
from .dataset import load_retrieval_corpus
from .experiments import file_sha256, seeded_random
from .hybrid import COMPONENT_DEPTH, COMPONENTS, RRF_K, Ranking, fuse
from .queries import SPLITS, BenchmarkQuery, Split, load_queries
from .retrieval import INDEX_SYSTEMS, load_searcher
from .wikimedia import save_json

POOL_DEPTH = 10
POOL_FORMAT = 1
ANNOTATION_FIELDS = ("candidate_id", "query_text", "passage_text", "relevance")


class Candidate(TypedDict):
    passage_id: str
    seed_evidence: bool
    ranks: dict[str, int]


def union_candidates(query: BenchmarkQuery, rankings: dict[str, Ranking]) -> dict[str, Candidate]:
    candidates: dict[str, Candidate] = {
        pid: {"passage_id": pid, "seed_evidence": True, "ranks": {}}
        for pid in query.seed_passages
    }
    for system, ranking in rankings.items():
        for rank, (pid, _) in enumerate(ranking[:POOL_DEPTH], start=1):
            candidate = candidates.setdefault(
                pid, {"passage_id": pid, "seed_evidence": False, "ranks": {}},
            )
            candidate["ranks"][system] = rank
    return candidates


def create_pool(config: Config, split: Split) -> dict:
    if split not in SPLITS:
        raise ValueError("Pool split must be dev or test.")
    corpus = load_retrieval_corpus(config)
    query_set = load_queries(config, corpus)
    queries = tuple(query for query in query_set.queries if query.split == split)
    if not queries:
        raise ValueError(f"{config.queries}: no queries in the {split} split.")
    searchers = {system: load_searcher(config, corpus, system) for system in INDEX_SYSTEMS}
    key = {
        "pool_format": POOL_FORMAT,
        "dataset_kind": config.kind,
        "dataset_version": config.version,
        "corpus_sha256": corpus.corpus_sha256,
        "manifest_sha256": corpus.manifest_sha256,
        "query_sha256": query_set.sha256,
        "config_sha256": config.sha256,
        "seed": config.seed,
        "split": split,
        "depth_per_system": POOL_DEPTH,
        "rrf_k": RRF_K,
        "rrf_component_depth": COMPONENT_DEPTH,
        "index_artifacts": {
            name: searcher.artifact_hashes[name] for name, searcher in searchers.items()
        },
    }
    fingerprint = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    root = config.output_root if config.kind == "fixture" else config.queries.parent
    output = root / "pools" / split / fingerprint
    if output.exists():
        raise ValueError(f"Pool already exists at {output}. Use the existing worksheet.")
    rng = seeded_random(config)
    passages = dict(zip(corpus.ids, corpus.texts))
    worksheet = []
    audit = []
    for query in queries:
        rankings = {
            name: searcher.rank(query.text, COMPONENT_DEPTH if name in COMPONENTS else POOL_DEPTH)
            for name, searcher in searchers.items()
        }
        lexical, dense = (rankings[name] for name in COMPONENTS)
        rankings["hybrid"] = fuse(lexical, dense, POOL_DEPTH)
        candidates = union_candidates(query, rankings)
        ordered = sorted(candidates)
        rng.shuffle(ordered)
        for pid in ordered:
            candidate_id = f"c{len(worksheet) + 1:06d}"
            worksheet.append((candidate_id, query.text, passages[pid], ""))
            audit.append({"candidate_id": candidate_id, "query_id": query.query_id, **candidates[pid]})
    if not worksheet:
        raise ValueError("The selected queries produced no pool candidates.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pool-", dir=output.parent) as temporary:
        staged = Path(temporary) / "pool"
        staged.mkdir(mode=0o700)
        annotation = staged / "pools.tsv"
        with annotation.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(ANNOTATION_FIELDS)
            writer.writerows(worksheet)
        save_json(staged / "pool_audit.json", {
            "inputs": key,
            "blank_worksheet_sha256": file_sha256(annotation),
            "candidate_count": len(worksheet),
            "entries": audit,
        })
        try:
            staged.rename(output)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise ValueError(f"Pool already exists at {output}. Use the existing worksheet.") from exc
            raise
    return {
        "dataset_kind": config.kind, "split": split, "queries": len(queries),
        "candidates": len(worksheet), "worksheet": str(output / "pools.tsv"),
        "private_audit": str(output / "pool_audit.json"),
    }
