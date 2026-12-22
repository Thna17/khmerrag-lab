"""Interactively author questions in the existing Khmer query worksheet."""

import argparse
import csv
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from khmerrag.config import load_config
from khmerrag.dataset import RetrievalCorpus
from khmerrag.queries import CATEGORIES
from khmerrag.worksheet import Reservation, load_reservations
from scripts.query_worksheet import (
    DEFAULT_SHEET, convert_worksheet, encode_worksheet, read_worksheet, write_checked,
)

CATEGORY_CHOICES = dict(zip(("1", "2", "3"), CATEGORIES))


def _complete(row: dict[str, str]) -> bool:
    return bool(row["question"].strip()) and row["question_category"].strip() in CATEGORIES


def _first_unfinished(rows: list[dict[str, str]]) -> int:
    return next((i for i, row in enumerate(rows) if not _complete(row)), 0)


def _category(read: Callable[[str], str], emit: Callable[[str], None], current: str) -> str:
    default = f" [Enter keeps {current}]" if current in CATEGORIES else ""
    while True:
        choice = read(f"Category 1=fact, 2=paraphrase, 3=variation{default} (/cancel or /quit): ").strip()
        if choice in ("/cancel", "/quit"):
            return choice
        if not choice and current in CATEGORIES:
            return current
        if choice in CATEGORY_CHOICES:
            return CATEGORY_CHOICES[choice]
        emit("Enter 1, 2, or 3.")


def _validate(
    sheet: Path, reservations: tuple[Reservation, ...], corpus: RetrievalCorpus,
    emit: Callable[[str], None],
) -> None:
    try:
        _, result = convert_worksheet(sheet, reservations, corpus)
    except (OSError, ValueError, csv.Error) as exc:
        emit(f"Validation failed: {exc}")
        return
    counts = Counter(query.split for query in result.queries)
    emit(f"Validation passed: {counts['dev']} dev, {counts['test']} test.")
    emit(f"Query SHA-256 if converted: {result.sha256}")


def _show(row: dict[str, str], position: int, total: int, completed: int, emit: Callable[[str], None]) -> None:
    emit(f"\nProgress: {completed}/{total} complete · Row {position + 1}/{total}")
    emit(f"{row['query_id']} ({row['split']}) · {row['topic']}")
    emit(f"{row['article_title']} · {row['passage_id']}")
    emit(f"\n{row['khmer_text']}\n")
    if row["question"]:
        emit(f"Saved question: {row['question']}")
        emit(f"Saved category: {row['question_category'].strip() or '(blank)'}")
        emit("Enter keeps the saved question and lets you review its category.")


def run_editor(
    sheet: Path, reservations: tuple[Reservation, ...], corpus: RetrievalCorpus, *,
    read: Callable[[str], str] = input, emit: Callable[[str], None] = print,
) -> None:
    snapshot = sheet.read_bytes()
    rows = [row for _, row in read_worksheet(sheet, snapshot, reservations)]
    ids = {row["query_id"]: index for index, row in enumerate(rows)}
    position = _first_unfinished(rows)
    emit(f"Editing {sheet}")
    emit("/skip next · /back previous · /edit QUERY_ID jump · /validate check · /quit exit")
    try:
        while True:
            row = rows[position]
            _show(row, position, len(rows), sum(map(_complete, rows)), emit)
            response = read("Your Khmer question: ")
            command = response.strip()
            if command == "/quit":
                break
            if command == "/skip":
                position = (position + 1) % len(rows)
                continue
            if command == "/back":
                position = (position - 1) % len(rows)
                continue
            if command == "/edit" or command.startswith("/edit "):
                target = command.removeprefix("/edit").strip()
                if target in ids:
                    position = ids[target]
                else:
                    emit("Enter /edit followed by a worksheet query ID.")
                continue
            if command == "/validate":
                _validate(sheet, reservations, corpus, emit)
                continue
            if command.startswith("/"):
                emit("Unknown command. Use /skip, /back, /edit QUERY_ID, /validate, or /quit.")
                continue
            question = response if command else row["question"]
            if not question.strip() or "\x00" in question:
                emit("Enter a nonempty question without NUL characters, or use /skip.")
                continue
            category = _category(read, emit, row["question_category"].strip())
            if category == "/quit":
                break
            if category == "/cancel":
                continue

            rows[position] = {**row, "question": question, "question_category": category}
            saved = encode_worksheet(rows)
            write_checked(sheet, saved, snapshot)
            snapshot = saved
            completed = sum(map(_complete, rows))
            emit(f"Saved {row['query_id']} · {completed}/{len(rows)} complete.")
            if completed == len(rows):
                _validate(sheet, reservations, corpus, emit)
                emit("Worksheet complete. Use /edit QUERY_ID to review or /quit to exit.")
            else:
                position = position + 1 if position + 1 < len(rows) else _first_unfinished(rows)
    except (EOFError, KeyboardInterrupt):
        emit("")
    emit(f"Exiting · {sum(map(_complete, rows))}/{len(rows)} complete. Completed edits are saved.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--worksheet", type=Path, default=DEFAULT_SHEET)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        sheet = args.worksheet.resolve()
        if sheet in (config.corpus, config.manifest, config.queries, config.qrels):
            raise ValueError("Choose the authoring worksheet CSV, separate from corpus and query files.")
        corpus, reservations = load_reservations(config)
        run_editor(sheet, reservations, corpus)
    except (OSError, ValueError, csv.Error, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
