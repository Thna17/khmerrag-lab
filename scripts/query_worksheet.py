"""Create the frozen-corpus authoring CSV and convert completed rows to JSONL."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from khmerrag.config import load_config
from khmerrag.dataset import RetrievalCorpus
from khmerrag.queries import QuerySet, parse_queries
from khmerrag.worksheet import Reservation, load_reservations, pilot_reservations

DEFAULT_SHEET = Path("data/benchmark/query_worksheet.csv")
FIXED_FIELDS = (
    "query_id", "split", "group_id", "topic", "article_title", "passage_id",
    "source_url", "revision_url", "khmer_text",
)
COLUMNS = (*FIXED_FIELDS[:3], "question", "question_category", *FIXED_FIELDS[3:])


def fixed_fields(row: Reservation) -> dict[str, str]:
    passage = row.evidence
    return {
        "query_id": row.query_id,
        "split": row.split,
        "group_id": row.group_id,
        "topic": passage.topic,
        "article_title": passage.article_title,
        "passage_id": passage.passage_id,
        "source_url": passage.source_url,
        "revision_url": passage.revision_url,
        "khmer_text": passage.khmer_text,
    }


def worksheet_bytes(rows: tuple[Reservation, ...]) -> bytes:
    return encode_worksheet([
        {**fixed_fields(row), "question": "", "question_category": ""} for row in rows
    ])


def encode_worksheet(rows: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _linefeeds(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_worksheet(
    sheet: Path, contents: bytes, reservations: tuple[Reservation, ...],
) -> list[tuple[int, dict[str, str]]]:
    expected = {row.query_id: fixed_fields(row) for row in reservations}
    seen: set[str] = set()
    rows = []
    with io.StringIO(contents.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"{sheet}: preserve the original worksheet columns and order.")
        for row in reader:
            location = f"{sheet}:{reader.line_num}"
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{location}: row has missing or extra columns.")
            query_id = row["query_id"]
            if query_id not in expected:
                raise ValueError(f"{location}: unknown worksheet query ID {query_id!r}.")
            if query_id in seen:
                raise ValueError(f"{location}: duplicate worksheet query ID {query_id}.")
            for field in FIXED_FIELDS:
                if _linefeeds(row[field]) != _linefeeds(expected[query_id][field]):
                    raise ValueError(f"{location}: {query_id} has a changed {field}; restore the reserved value.")
            seen.add(query_id)
            rows.append((reader.line_num, row))
    missing = [query_id for query_id in expected if query_id not in seen]
    if missing:
        raise ValueError(f"{sheet}: {len(missing)} missing worksheet rows, starting with {missing[0]}.")
    return rows


def convert_worksheet(
    sheet: Path, reservations: tuple[Reservation, ...], corpus: RetrievalCorpus,
) -> tuple[bytes, QuerySet]:
    submitted = {}
    for line_number, row in read_worksheet(sheet, sheet.read_bytes(), reservations):
        query_id = row["query_id"]
        for field in ("question", "question_category"):
            if not row[field].strip():
                raise ValueError(f"{sheet}:{line_number}: {query_id} is missing {field}.")
        submitted[query_id] = {
            "query_id": query_id,
            "text": row["question"],
            "split": row["split"],
            "category": row["question_category"].strip(),
            "group_id": row["group_id"],
            "seed_passages": [row["passage_id"]],
        }
    data = "".join(json.dumps(submitted[row.query_id], ensure_ascii=False) + "\n"
                   for row in reservations).encode("utf-8")
    return data, parse_queries(data, sheet, corpus, enforce_disjoint_groups=True)


def write_output(path: Path, data: bytes, *, allow_empty: bool = False) -> None:
    old = path.read_bytes() if path.exists() else None
    if old == data:
        return
    if old is not None and not (allow_empty and not old):
        raise ValueError(f"{path}: refusing to overwrite an existing nonempty or edited file.")
    write_checked(path, data, old)


def write_checked(path: Path, data: bytes, original: bytes | None) -> None:
    """Save complete bytes atomically and reject a stale editing snapshot."""
    with NamedTemporaryFile(dir=path.parent, prefix=".worksheet-", delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            if original is None:
                path.hardlink_to(staged)
            else:
                if path.read_bytes() != original:
                    raise ValueError(f"{path}: file changed on disk. Reopen it before editing.")
                staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def shrink_worksheet(sheet: Path, original: tuple[Reservation, ...]) -> tuple[int, Path]:
    snapshot = sheet.read_bytes()
    rows = {row["query_id"]: row for _, row in read_worksheet(sheet, snapshot, original)}
    pilot = pilot_reservations(original)
    kept_ids = {row.query_id for row in pilot}
    dropped_answers = [
        query_id for query_id, row in rows.items()
        if query_id not in kept_ids and (row["question"].strip() or row["question_category"].strip())
    ]
    if dropped_answers:
        raise ValueError(f"Pilot would drop saved entries: {', '.join(dropped_answers)}.")
    backup = sheet.with_name(f"{sheet.stem}.original-50{sheet.suffix}")
    write_output(backup, snapshot)
    retained = [rows[row.query_id] for row in pilot]
    write_checked(sheet, encode_worksheet(retained), snapshot)
    saved = sum(bool(row["question"].strip() and row["question_category"].strip()) for row in retained)
    return saved, backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "convert", "shrink"))
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--worksheet", type=Path, default=DEFAULT_SHEET)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.action in ("create", "shrink"):
            if args.worksheet.resolve() in (config.corpus, config.manifest, config.queries, config.qrels):
                raise ValueError("Choose a worksheet path separate from corpus and query files.")
        corpus, reservations = load_reservations(config, original=args.action == "shrink")
        if args.action == "shrink":
            saved, backup = shrink_worksheet(args.worksheet, reservations)
            print(f"{args.worksheet}: 10 dev, 20 test; {saved} saved entries preserved. Backup: {backup}")
        elif args.action == "create":
            write_output(args.worksheet, worksheet_bytes(reservations))
            counts = Counter(row.split for row in reservations)
            print(f"{args.worksheet}: {counts['dev']} dev, {counts['test']} test; question fields blank.")
        else:
            data, queries = convert_worksheet(args.worksheet, reservations, corpus)
            write_output(config.queries, data, allow_empty=True)
            counts = Counter(query.split for query in queries.queries)
            print(f"{config.queries}: {counts['dev']} dev, {counts['test']} test.")
            print(f"Query SHA-256: {queries.sha256}")
    except (OSError, ValueError, csv.Error, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
