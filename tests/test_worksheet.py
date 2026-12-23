from collections import Counter
from dataclasses import replace

import pytest

from khmerrag.worksheet import TOPIC_QUOTAS, Evidence, sample_evidence


@pytest.fixture
def sources():
    return [
        Evidence(topic, f"title {i}", f"doc_{t}_{i}", f"p_{t}_{i}_{n}",
                 "https://example.test/article", "https://example.test/revision",
                 "អត្ថបទសាកល្បង។", 150, False)
        for t, topic in enumerate(TOPIC_QUOTAS)
        for i in range(18)
        for n in range(2)
    ]


def test_sampling_is_deterministic_balanced_and_disjoint(sources):
    sampled = sample_evidence(sources, 42)
    assert sampled == sample_evidence(list(reversed(sources)), 42)
    assert Counter(row.split for row in sampled) == {"dev": 15, "test": 35}
    assert len({row.group_id for row in sampled}) == len(sampled) == 50
    assert Counter((row.evidence.topic, row.split) for row in sampled) == {
        (topic, split): count
        for topic, quota in TOPIC_QUOTAS.items()
        for split, count in zip(("dev", "test"), quota)
    }


def test_sampling_excludes_short_passages_and_source_aliases(sources):
    row = sample_evidence(sources, 42)[0].evidence
    eligible = [item for item in sources if item.article_id != row.article_id]
    eligible.extend([replace(row, token_count=99), replace(row, has_aliases=True)])
    assert all(item.evidence.article_id != row.article_id for item in sample_evidence(eligible, 42))


def test_sampling_fails_when_topic_cannot_fill_quota(sources):
    with pytest.raises(ValueError, match="need 13 eligible articles"):
        sample_evidence(sources[:4], 42)


@pytest.fixture
def completed_sheet(tmp_path, sources):
    import csv
    import io

    from khmerrag.dataset import RetrievalCorpus
    from scripts.query_worksheet import COLUMNS, worksheet_bytes

    reservations = sample_evidence(sources, 42)
    corpus = RetrievalCorpus(
        tuple(item.passage_id for item in sources),
        tuple(item.khmer_text for item in sources), "", "",
    )
    rows = list(csv.DictReader(io.StringIO(worksheet_bytes(reservations).decode("utf-8-sig"))))
    assert all(row["question"] == row["question_category"] == "" for row in rows)
    for row in rows:
        row["question"] = f"Synthetic test question {row['query_id']}"
        row["question_category"] = "fact"
    sheet = tmp_path / "completed.csv"

    def save():
        with sheet.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return sheet, reservations, corpus

    return rows, save


def test_completed_worksheet_converts_and_keeps_evidence(completed_sheet):
    from scripts.query_worksheet import convert_worksheet

    rows, save = completed_sheet
    rows.reverse()
    sheet, reservations, corpus = save()
    data, query_set = convert_worksheet(sheet, reservations, corpus)
    assert Counter(query.split for query in query_set.queries) == {"dev": 15, "test": 35}
    first = query_set.queries[0]
    assert first.seed_passages == (reservations[0].evidence.passage_id,)
    assert data.splitlines()[0].startswith(b'{"query_id": "q_dev_001"')


@pytest.mark.parametrize(("field", "value", "message"), [
    ("question", " ", "missing question"),
    ("question_category", "", "missing question_category"),
    ("question_category", "unknown", "category must be"),
    ("split", "test", "changed split"),
    ("group_id", "g_other", "changed group_id"),
    ("passage_id", "p_unknown", "changed passage_id"),
    ("question", "  Synthetic test question q_test_001  ", "duplicate query text"),
])
def test_conversion_rejects_invalid_queries(completed_sheet, field, value, message):
    from scripts.query_worksheet import convert_worksheet

    rows, save = completed_sheet
    rows[0][field] = value
    with pytest.raises(ValueError, match=message):
        convert_worksheet(*save())


def test_conversion_rejects_missing_reserved_rows(completed_sheet):
    from scripts.query_worksheet import convert_worksheet

    rows, save = completed_sheet
    rows.pop()
    with pytest.raises(ValueError, match="1 missing worksheet rows"):
        convert_worksheet(*save())


def test_output_will_not_replace_existing_questions(tmp_path):
    from scripts.query_worksheet import write_output

    path = tmp_path / "queries.jsonl"
    path.touch()
    write_output(path, b"example", allow_empty=True)
    write_output(path, b"example", allow_empty=True)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        write_output(path, b"other", allow_empty=True)
    assert path.read_bytes() == b"example"


def test_shrink_preserves_answers_and_split_assignments(tmp_path, sources):
    from khmerrag.dataset import RetrievalCorpus
    from khmerrag.worksheet import pilot_reservations
    from scripts.query_worksheet import (
        convert_worksheet, encode_worksheet, read_worksheet, shrink_worksheet, worksheet_bytes,
    )

    original = sample_evidence(sources, 42)
    pilot = pilot_reservations(original)
    sheet = tmp_path / "worksheet.csv"
    saved_ids = {row.query_id for row in original[:6]}
    rows = [row for _, row in read_worksheet(sheet, worksheet_bytes(original), original)]
    for row in rows:
        if row["query_id"] in saved_ids:
            row.update(question=f"Synthetic question {row['query_id']}", question_category="fact")
    original_bytes = encode_worksheet(rows)
    sheet.write_bytes(original_bytes)

    saved, backup = shrink_worksheet(sheet, original)
    assert saved == 6 and backup.read_bytes() == original_bytes
    reduced = [row for _, row in read_worksheet(sheet, sheet.read_bytes(), pilot)]
    assert Counter(row["split"] for row in reduced) == {"dev": 10, "test": 20}
    assert reduced == [row for row in rows if row["query_id"] in {r.query_id for r in pilot}]
    for row in reduced:
        if not row["question"]:
            row.update(question=f"Synthetic question {row['query_id']}", question_category="fact")
    sheet.write_bytes(encode_worksheet(reduced))
    corpus = RetrievalCorpus(
        tuple(row.passage_id for row in sources), tuple(row.khmer_text for row in sources), "", "",
    )
    _, converted = convert_worksheet(sheet, pilot, corpus)
    assert len(converted.queries) == 30


def test_shrink_refuses_to_drop_an_answer(tmp_path, sources):
    from khmerrag.worksheet import pilot_reservations
    from scripts.query_worksheet import encode_worksheet, read_worksheet, shrink_worksheet, worksheet_bytes

    original = sample_evidence(sources, 42)
    pilot_ids = {row.query_id for row in pilot_reservations(original)}
    sheet = tmp_path / "worksheet.csv"
    rows = [row for _, row in read_worksheet(sheet, worksheet_bytes(original), original)]
    omitted = next(row for row in rows if row["query_id"] not in pilot_ids)
    omitted["question"] = "Synthetic saved answer"
    data = encode_worksheet(rows)
    sheet.write_bytes(data)
    with pytest.raises(ValueError, match="would drop saved entries"):
        shrink_worksheet(sheet, original)
    assert sheet.read_bytes() == data
