"""Profile one natural Khmer pilot system per process and record source misses."""

import argparse
import os
import platform
import random
from pathlib import Path
from statistics import median, quantiles
from subprocess import check_output
from threading import Event, Thread
from time import perf_counter_ns

import psutil

from khmerrag.config import load_config
from khmerrag.experiments import create_run_directory, file_sha256
from khmerrag.worksheet import load_reservations
from khmerrag.wikimedia import save_json
from scripts.run_automated_pilot import load_natural_queries

SYSTEMS = ("bm25-whitespace", "bm25-grapheme", "dense", "hybrid")
WARMUPS = (
    "តើផ្កាពណ៌ខៀវនៅឯណា?",
    "តើហេតុអ្វីបានជាស្លឹករុក្ខជាតិភាគច្រើនមានពណ៌បៃតង?",
    "តើវាត្រូវការឧបករណ៍អ្វីខ្លះសម្រាប់វាស់សីតុណ្ហភាព?",
    "តើកុមាររៀនអាននៅសាលាដោយរបៀបណា?",
    "តើទឹកភ្លៀងហូរចូលបឹងតាមផ្លូវណា?",
)
REPEATS = 5
SAMPLE_SECONDS = 0.05
RSS_LIMIT_BYTES = 5 * 1024**3


def process_tree_rss(root: psutil.Process) -> int:
    processes = {p.pid: p for p in [root, *root.children(recursive=True)]}
    total = 0
    for process in processes.values():
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total


def vm_swap_pages() -> dict[str, int]:
    if platform.system() != "Darwin":
        return {}
    lines = check_output(["vm_stat"], text=True).splitlines()
    return {
        name: int(value.strip().rstrip("."))
        for name, _, value in (line.partition(":") for line in lines)
        if name in ("Swapins", "Swapouts")
    }


def profile(system: str, config_path: Path, question_path: Path) -> Path:
    for setting in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[setting] = "2"

    config = load_config(config_path)
    process = psutil.Process()
    baseline = process_tree_rss(process)
    swap_before = vm_swap_pages()
    started = perf_counter_ns()
    samples = []
    stop = Event()
    over_limit = Event()

    def sample_rss() -> None:
        while True:
            rss = process_tree_rss(process)
            samples.append({"elapsed_ns": perf_counter_ns() - started, "rss_bytes": rss})
            if rss >= RSS_LIMIT_BYTES:
                over_limit.set()
            if stop.wait(SAMPLE_SECONDS):
                return

    def check_memory() -> None:
        if over_limit.is_set():
            raise RuntimeError("Stopped after sampled process-tree RSS reached 5 GiB.")

    sampler = Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        from khmerrag.retrieval import load_searcher

        corpus, reservations = load_reservations(config)
        selected = [row for row in reservations if row.split == "test"]
        questions = load_natural_queries(question_path, selected)
        if len(questions) != 20 or set(questions.values()).intersection(WARMUPS):
            raise ValueError("Expected 20 test questions disjoint from the warmup strings.")
        searcher = load_searcher(config, corpus, system)
        startup_ns = perf_counter_ns() - started
        check_memory()
        for text in WARMUPS:
            searcher.rank(text, 10)
            check_memory()
        rng = random.Random(config.seed)
        samples_ns = []
        rankings = {}
        for repeat in range(1, REPEATS + 1):
            ids = sorted(questions)
            rng.shuffle(ids)
            for query_id in ids:
                text = questions[query_id]
                start = perf_counter_ns()
                hits = [pid for pid, _ in searcher.rank(text, 10)]
                elapsed_ns = perf_counter_ns() - start
                check_memory()
                samples_ns.append({"repeat": repeat, "query_id": query_id, "elapsed_ns": elapsed_ns})
                if rankings.setdefault(query_id, hits) != hits:
                    raise RuntimeError(f"Ranking changed between repeats for {query_id}.")
    finally:
        stop.set()
        sampler.join()

    swap_after = vm_swap_pages()
    # Run exhaustive diagnostics separately from latency and RSS sampling.
    diagnostics = []
    for row in selected:
        qid = row.query_id
        source = row.evidence.passage_id
        ranking = searcher.rank(questions[qid], len(corpus.ids))
        if [pid for pid, _ in ranking[:10]] != rankings[qid]:
            raise RuntimeError(f"Diagnostic ranking differs from the timed ranking for {qid}.")
        source_hit = next(((i, score) for i, (pid, score) in enumerate(ranking, 1) if pid == source), None)
        diagnostics.append({
            "query_id": qid, "source_passage_id": source, "diagnostic_candidates": len(ranking),
            "source_rank": source_hit[0] if source_hit else None,
            "source_score": source_hit[1] if source_hit else None,
            "positive_score_candidates": sum(score > 0 for _, score in ranking),
            "top_10_ids": rankings[qid],
        })
    durations = [row["elapsed_ns"] for row in samples_ns]
    output = create_run_directory(config) / f"natural-profile-{system}.json"
    save_json(output, {
        "protocol": "ai-natural-khmer-profile-v1",
        "system": system, "config_sha256": config.sha256, "corpus_sha256": corpus.corpus_sha256,
        "manifest_sha256": corpus.manifest_sha256, "question_file_sha256": file_sha256(question_path),
        "platform": platform.platform(), "seed": config.seed, "index_artifacts": searcher.artifact_hashes,
        "warmups": WARMUPS, "repeats": REPEATS, "startup_ns": startup_ns,
        "latency_p50_ns": median(durations),
        "latency_p95_ns": quantiles(durations, n=100, method="inclusive")[94],
        "rss_baseline_bytes": baseline,
        "rss_peak_bytes": max([baseline, *(s["rss_bytes"] for s in samples)]),
        "rss_interval_seconds": SAMPLE_SECONDS, "rss_samples": samples,
        "system_swap_delta_pages": {key: swap_after[key] - value for key, value in swap_before.items()},
        "request_samples": samples_ns, "sources": diagnostics,
    })
    print(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--questions", type=Path, required=True)
    args = parser.parse_args()
    try:
        profile(args.system, args.config, args.questions)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
