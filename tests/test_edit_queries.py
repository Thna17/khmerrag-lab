from pathlib import Path

import pytest

from khmerrag.dataset import RetrievalCorpus
from khmerrag.worksheet import Evidence, Reservation
from scripts.edit_queries import run_editor
from scripts.query_worksheet import (
    FIXED_FIELDS, convert_worksheet, read_worksheet, worksheet_bytes,
)


@pytest.fixture
def worksheet(tmp_path):
    reservations = tuple(
        Reservation(
            f"q_{split}_{number:03d}", split,
            Evidence(
                "Synthetic topic", f"Synthetic title {number}", f"d_{number}", f"p_{number}",
                "https://example.test/article", "https://example.test/revision",
                "អត្ថបទសាកល្បង។", 150, False,
            ),
        )
        for number, split in enumerate(("dev", "dev", "test"), 1)
    )
    corpus = RetrievalCorpus(
        tuple(row.evidence.passage_id for row in reservations),
        tuple(row.evidence.khmer_text for row in reservations), "", "",
    )
    sheet = tmp_path / "worksheet.csv"
    sheet.write_bytes(worksheet_bytes(reservations))
    return sheet, reservations, corpus


def run(worksheet, inputs):
    answers = iter(inputs)
    output = []

    def read(_):
        try:
            return next(answers)
        except StopIteration as exc:
            raise EOFError from exc

    run_editor(*worksheet, read=read, emit=output.append)
    return "\n".join(output)


def rows_for(worksheet):
    sheet, reservations, _ = worksheet
    return [row for _, row in read_worksheet(sheet, sheet.read_bytes(), reservations)]


def test_editor_saves_each_answer_and_resumes_at_first_unfinished(worksheet):
    initial = rows_for(worksheet)
    output = run(worksheet, ["/skip", "Synthetic second question", "2", "/quit"])
    assert "Synthetic title 1" in output and "អត្ថបទសាកល្បង។" in output
    assert "Saved q_dev_002 · 1/3 complete." in output
    saved = rows_for(worksheet)
    assert saved[0]["question"] == ""
    assert saved[1]["question"] == "Synthetic second question"
    assert saved[1]["question_category"] == "paraphrase"
    assert [{k: r[k] for k in FIXED_FIELDS} for r in initial] == [
        {k: r[k] for k in FIXED_FIELDS} for r in saved
    ]

    resumed = run(worksheet, ["/quit"])
    assert "Progress: 1/3 complete · Row 1/3" in resumed
    assert "q_dev_001" in resumed


def test_back_and_jump_edit_previous_answers_and_validate(worksheet):
    output = run(worksheet, [
        "Synthetic first", "1",
        "/back", "", "3",
        "Synthetic second", "2",
        "/edit q_dev_001", "Synthetic revised first", "",
        "/edit q_test_003", "Synthetic third", "1",
        "/validate", "/quit",
    ])
    assert "Saved q_test_003 · 3/3 complete." in output
    assert "Validation passed: 2 dev, 1 test." in output
    data, result = convert_worksheet(*worksheet)
    assert result.queries[0].text == "Synthetic revised first"
    assert result.queries[0].category == "variation"
    assert result.queries[0].seed_passages == ("p_1",)
    assert f"Query SHA-256 if converted: {result.sha256}" in output
    assert data and not (worksheet[0].parent / "queries.jsonl").exists()


@pytest.mark.parametrize("command", ["/quit", "/cancel", None])
def test_abandoned_category_prompt_does_not_save_partial_edits(worksheet, command):
    sheet = worksheet[0]
    before = sheet.read_bytes()
    inputs = ["Synthetic unfinished"]
    if command is not None:
        inputs += [command, "/quit"]
    output = run(worksheet, inputs)
    assert "0/3 complete" in output
    assert sheet.read_bytes() == before


def test_editor_reports_converter_errors_without_writing_jsonl(worksheet):
    output = run(worksheet, [
        "Synthetic duplicate", "1",
        "Synthetic second", "1",
        "  SYNTHETIC duplicate  ", "3",
        "/quit",
    ])
    assert "Validation failed" in output
    assert "duplicate query text" in output
    assert not (worksheet[0].parent / "queries.jsonl").exists()


def test_editor_rejects_changes_made_by_another_writer(worksheet):
    sheet = worksheet[0]
    original = sheet.read_bytes()
    external = original + b"\r\n"
    answers = iter(["Synthetic new question", "1"])

    def read(prompt):
        if prompt.startswith("Category"):
            sheet.write_bytes(external)
        return next(answers)

    with pytest.raises(ValueError, match="file changed on disk"):
        run_editor(*worksheet, read=read, emit=lambda _: None)
    assert sheet.read_bytes() == external
