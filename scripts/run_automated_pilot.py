"""Run a source-recovery pilot with automatically derived queries and targets."""

import argparse
import json
import math
import os
import platform
import unicodedata
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from statistics import mean
from time import perf_counter

import regex

from khmerrag.config import load_config
from khmerrag.experiments import create_run_directory, file_sha256
from khmerrag.hybrid import COMPONENT_DEPTH, COMPONENTS, fuse
from khmerrag.worksheet import Reservation, load_reservations
from khmerrag.wikimedia import save_json

PROTOCOL_VERSION = "automated-known-item-v1"
NATURAL_PROTOCOL_VERSION = "ai-natural-khmer-v1"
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


def load_natural_queries(path: Path, selected: Sequence[Reservation]) -> dict[str, str]:
    def unique_keys(pairs: list[tuple[str, str]]) -> dict[str, str]:
        output: dict[str, str] = {}
        for key, value in pairs:
            if key in output:
                raise ValueError(f"{path}: duplicate query ID {key}.")
            output[key] = value
        return output

    questions = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
    if not isinstance(questions, dict) or questions.keys() != {row.query_id for row in selected}:
        raise ValueError(f"{path}: expected one question for each reserved test ID.")
    seen = set()
    for row in selected:
        question = questions[row.query_id]
        if not isinstance(question, str) or not question.strip().endswith("?") or not regex.search(r"\p{Script=Khmer}", question):
            raise ValueError(f"{path}: expected a Khmer question ending in '?' for {row.query_id}.")
        normalized = regex.sub(r"[\s\p{Cf}\p{P}]+", "", unicodedata.normalize("NFC", question).casefold())
        if normalized in seen:
            raise ValueError(f"{path}: duplicate question text for {row.query_id}.")
        seen.add(normalized)
    return questions


def run(config_path: Path, natural_queries: Path | None = None) -> Path:
    for setting in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[setting] = "2"
    from khmerrag.dense import model_identity
    from khmerrag.retrieval import INDEX_SYSTEMS, load_searcher

    config = load_config(config_path)
    corpus, reservations = load_reservations(config)
    selected = [row for row in reservations if row.split == "test"]
    if len(selected) != 20:
        raise ValueError(f"Expected 20 reserved test passages; got {len(selected)}.")
    if natural_queries is None:
        questions = {row.query_id: query_text(row) for row in selected}
        protocol = PROTOCOL_VERSION
        query_rule = f"article title + first {EXCERPT_GRAPHEMES} graphemes of whitespace-normalized source text"
        directory = "automated-known-item"
    else:
        questions = load_natural_queries(natural_queries, selected)
        protocol = NATURAL_PROTOCOL_VERSION
        query_rule = "AI-authored natural Khmer questions based on the source facts"
        directory = "ai-natural-khmer"
    start = perf_counter()
    searchers = {name: load_searcher(config, corpus, name) for name in INDEX_SYSTEMS}
    records = []
    for row in selected:
        text = questions[row.query_id]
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
    output = create_run_directory(replace(config, output_root=config.output_root / directory))
    path = output / "run.json"
    save_json(path, {
        "protocol_version": protocol,
        "dataset_kind": "automated_known_item",
        "human_validated": False,
        "query_rule": query_rule,
        "question_file_sha256": file_sha256(natural_queries) if natural_queries is not None else None,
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
    parser.add_argument("--natural-queries", type=Path, help="JSON mapping from reserved test ID to Khmer question.")
    args = parser.parse_args()
    try:
        run(args.config, args.natural_queries)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
