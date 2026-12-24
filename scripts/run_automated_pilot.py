"""Run a source-recovery pilot with automatically derived queries and targets."""

import argparse
import json
import math
import os
import platform
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from statistics import mean
from time import perf_counter

import regex

from khmerrag.config import load_config
from khmerrag.experiments import create_run_directory
from khmerrag.hybrid import COMPONENT_DEPTH, COMPONENTS, fuse
from khmerrag.worksheet import Reservation, load_reservations
from khmerrag.wikimedia import save_json

PROTOCOL_VERSION = "automated-known-item-v1"
EXCERPT_GRAPHEMES = 32


def query_text(row: Reservation) -> str:
    """Build a known-item lookup from title and a verbatim excerpt."""
    words = " ".join(row.evidence.khmer_text.split())
    excerpt = "".join(regex.findall(r"\X", words)[:EXCERPT_GRAPHEMES]).strip()
    return f"{row.evidence.article_title} {excerpt}"


def known_item_metrics(ids: Sequence[str], target: str) -> dict[str, float]:
    rank = next((i for i, pid in enumerate(ids[:10], start=1) if pid == target), 0)
    return {
        "source_recall_at_5": float(0 < rank <= 5),
        "source_mrr_at_10": 1 / rank if rank else 0.0,
        "source_ndcg_at_10": 1 / math.log2(rank + 1) if rank else 0.0,
    }


def run(config_path: Path) -> Path:
    for setting in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[setting] = "2"
    from khmerrag.dense import model_identity
    from khmerrag.retrieval import INDEX_SYSTEMS, load_searcher

    config = load_config(config_path)
    corpus, reservations = load_reservations(config)
    selected = [row for row in reservations if row.split == "test"]
    if len(selected) != 20:
        raise ValueError(f"Expected 20 reserved test passages; got {len(selected)}.")
    start = perf_counter()
    searchers = {name: load_searcher(config, corpus, name) for name in INDEX_SYSTEMS}
    records = []
    for row in selected:
        text = query_text(row)
        rankings = {
            name: searcher.rank(text, COMPONENT_DEPTH if name in COMPONENTS else 10)
            for name, searcher in searchers.items()
        }
        lexical, dense = (rankings[name] for name in COMPONENTS)
        rankings["hybrid"] = fuse(lexical, dense, 10)
        target = row.evidence.passage_id
        runs = {}
        for name, ranking in rankings.items():
            ids = [passage_id for passage_id, _ in ranking[:10]]
            runs[name] = {"ranked_passage_ids": ids, "metrics": known_item_metrics(ids, target)}
        records.append({
            "query_id": "auto_" + row.query_id, "text": text, "topic": row.evidence.topic,
            "known_source_passage_id": target, "systems": runs,
        })
    elapsed = perf_counter() - start
    summary = {}
    for name in (*INDEX_SYSTEMS, "hybrid"):
        scores = [item["systems"][name]["metrics"] for item in records]
        summary[name] = {metric: mean(score[metric] for score in scores) for metric in scores[0]}
    output = create_run_directory(replace(config, output_root=config.output_root / "automated-known-item"))
    path = output / "run.json"
    save_json(path, {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_kind": "automated_known_item",
        "human_validated": False,
        "query_rule": f"article title + first {EXCERPT_GRAPHEMES} graphemes of whitespace-normalized source text",
        "target_rule": "Only the passage used to generate the lookup counts as a hit.",
        "config_sha256": config.sha256, "corpus_sha256": corpus.corpus_sha256,
        "manifest_sha256": corpus.manifest_sha256, "seed": config.seed,
        "index_artifacts": {name: searcher.artifact_hashes[name] for name, searcher in searchers.items()},
        "model": model_identity(), "platform": platform.platform(),
        "query_count": len(records), "load_and_run_seconds": elapsed,
        "summary": summary, "queries": records,
    })
    print(json.dumps({"artifact": str(path), "queries": len(records), "summary": summary}, indent=2))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    args = parser.parse_args()
    try:
        run(args.config)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
