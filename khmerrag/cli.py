"""Command contracts for running KhmerRAG Lab."""

import argparse
import csv
import json
import os
from pathlib import Path

from .config import load_config
from .dataset import load_fixture
from .wikimedia import DEFAULT_USER_AGENT

SYSTEMS = ("bm25-whitespace", "bm25-grapheme", "dense", "hybrid")
COMMANDS = {
    "ingest": ("Acquire documented public sources and prepare the corpus.", 2),
    "validate": ("Validate a public corpus or the synthetic fixture.", 2),
    "build": ("Build indexes for the selected retrieval systems.", 3),
    "search": ("Return ranked passage IDs from one retrieval system.", 3),
    "pool": ("Create a blind judgment pool for the selected split.", 4),
    "evaluate": ("Score retrieval against frozen human judgments.", 6),
    "profile": ("Measure CPU retrieval latency and resource costs.", 6),
    "report": ("Generate the report from measured run artifacts.", 7),
}


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (description, _) in COMMANDS.items():
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument("--config", type=Path, required=True, help="Path to a YAML configuration.")
        if name == "ingest":
            command.add_argument("--offline", action="store_true", help="Use cached revisions only.")
            command.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="Wikimedia client name and contact.")
        if name == "validate":
            command.add_argument("--queries", action="store_true", help="Validate query IDs, splits, groups, and seeds.")
        if name in ("build", "evaluate", "profile"):
            command.add_argument("--system", choices=(*SYSTEMS, "all"), default="all")
        if name in ("pool", "evaluate", "profile"):
            command.add_argument("--split", choices=("dev", "test"), required=True)
        if name == "search":
            command.add_argument("--system", choices=SYSTEMS, required=True)
            command.add_argument("--query", required=True)
            command.add_argument("--top-k", type=_positive_int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "validate" and args.queries:
            from .dataset import load_retrieval_corpus
            from .queries import SPLITS, load_queries

            query_set = load_queries(config, load_retrieval_corpus(config))
            counts = {
                split: sum(query.split == split for query in query_set.queries)
                for split in SPLITS
            }
            print(json.dumps({"query_sha256": query_set.sha256, "counts": counts}, indent=2))
            return 0
        if args.command == "validate" and config.kind == "fixture":
            fixture = load_fixture(config)
            print(
                f"Synthetic fixture: {len(fixture.passages)} passages, "
                f"{len(fixture.queries)} queries, {len(fixture.qrels)} test-only judgments."
            )
            print(f"Fixture manifest SHA-256: {fixture.manifest_sha256}")
            return 0
        if args.command == "validate":
            from .ingest import validate_corpus

            print("Validated corpus. " + json.dumps(validate_corpus(config), ensure_ascii=False))
            return 0
        if args.command == "ingest":
            from .ingest import ingest

            counts = ingest(config, offline=args.offline, user_agent=args.user_agent)
            print("Draft pending passage review. " + json.dumps(counts, ensure_ascii=False))
            return 0
        if args.command in ("build", "search", "pool"):
            for setting in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[setting] = "2"
            if args.command == "pool":
                from .pool import create_pool

                print(json.dumps(create_pool(config, args.split), indent=2))
                return 0
            from .retrieval import build, search

            if args.command == "build":
                print(json.dumps(build(config, args.system), ensure_ascii=False, indent=2))
            else:
                hits = search(config, args.system, args.query, args.top_k)
                print(json.dumps(
                    [{"passage_id": pid, "score": score} for pid, score in hits],
                    ensure_ascii=False, indent=2,
                ))
            return 0
        phase = COMMANDS[args.command][1]
        parser.error(f"{args.command} is unavailable in Phase 4. See Phase {phase} in SPEC.md.")
    except (OSError, ValueError, RuntimeError, csv.Error, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
