"""Phase 2 tests use independently constructed synthetic HTML and a toy tokenizer."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split

from khmerrag.config import load_config
from khmerrag.ingest import _guard_draft, build_draft, digest
from khmerrag.normalize import (
    TARGET_MAX, chunk_prose, count_tokens, extract_prose, normalize,
)
from khmerrag.wikimedia import acquire, read_snapshot, save_json, snapshot_path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tokenizer() -> Tokenizer:
    toy = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    toy.pre_tokenizer = Split("", behavior="isolated")
    return toy


def _html(body: str) -> str:
    return f'<div lang="km" class="mw-parser-output">{body}</div>'


def test_normalization_keeps_khmer_marks_and_punctuation():
    text = "\t ក្ខុំ  សួស្តី។\n e\u0301\u200b "
    expected = "ក្ខុំ សួស្តី។ é\u200b"
    assert normalize(text) == expected
    assert normalize(expected) == expected


def test_prose_excludes_boilerplate_and_preserves_inline_word_boundaries():
    extracted = extract_prose(_html(
        '<div class="hatnote">ចំណាំ</div><table><tr><td><p>តារាង</p></td></tr></table>'
        '<p>ប្រទេ<b>ស</b>កម្ពុជា<sup class="reference">[1]</sup>។</p>'
        '<h2>ភូមិសាស្ត្រ</h2><p>ទន្លេមេគង្គ។</p>'
        '<p>ទំនាក់ទំនង example@example.test</p>'
        '<h2>ឯកសារយោង</h2><h3>បញ្ជី</h3><p>ប្រភពខាងក្រៅ។</p>'
    ))
    assert extracted.normalized == "ប្រទេសកម្ពុជា។\n\nទន្លេមេគង្គ។"
    first, second = extracted.paragraphs
    assert first.section == "" and second.section == "ភូមិសាស្ត្រ"
    assert extracted.normalized[second.start:second.end] == "ទន្លេមេគង្គ។"


def test_document_with_copyright_banner_is_held():
    data = extract_prose(_html('<div class="ambox">Copyright violation</div><p>អត្ថបទ។</p>'))
    assert data.hold_reason
    assert not data.paragraphs


def test_chunks_preserve_long_unspaced_khmer_without_cutting_clusters(tokenizer):
    text = "ក្ខុំ" * 160
    data = extract_prose(_html(f"<p>{text}</p>"))
    chunks = list(chunk_prose(data, tokenizer))
    pieces = [text[c.start:c.end] for c in chunks]
    assert len(pieces) > 1 and "".join(pieces) == text
    assert all(piece.startswith("ក") for piece in pieces)
    assert all(c.token_count == count_tokens(tokenizer, piece) <= TARGET_MAX for c, piece in zip(chunks, pieces))


def _snapshot(root: Path, number: int, html: str) -> tuple[dict[str, str], Path]:
    source = {
        "page_id": str(number), "revision_id": str(number * 10), "title": "សាកល្បង",
        "category": "synthetic", "article_url": "https://example.test/article",
        "revision_url": "https://example.test/revision", "attribution_url": "https://example.test/history",
        "site_text_license": "CC0-1.0", "site_text_license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    }
    path = snapshot_path(root, source)
    save_json(path, {
        "source": source,
        "render": {"title": source["title"], "pageid": number, "revid": number * 10, "text": html},
        "render_sha256": digest(html), "retrieved_at_utc": "2000-01-01T00:00:00+00:00",
    })
    return source, path


def test_draft_deduplicates_with_stable_offsets_and_source_alias(tmp_path, tokenizer):
    html = _html("<p>អត្ថបទសាកល្បង។</p>")
    first, _ = _snapshot(tmp_path, 1, html)
    second, _ = _snapshot(tmp_path, 2, html)
    draft = build_draft([second, first], tmp_path, tokenizer)
    passage, = draft.passages
    assert passage["passage_id"] == f"p_kmwiki_1_10_0_{len(passage['text'])}"
    assert passage["text_sha256"] == digest("អត្ថបទសាកល្បង។")
    assert passage["source_aliases"][0]["revision_id"] == "20"
    assert draft.documents[1]["duplicate_passages"] == 1
    assert draft == build_draft([first, second], tmp_path, tokenizer)


def test_offline_acquisition_rejects_missing_or_invalid_snapshot(tmp_path):
    source, path = _snapshot(tmp_path, 1, _html("<p>អត្ថបទ។</p>"))
    acquire([source], tmp_path, offline=True, user_agent="")
    modified = json.loads(path.read_text())
    modified["render"]["text"] += "changed"
    save_json(path, modified)
    with pytest.raises(ValueError, match="changed revision snapshot"):
        read_snapshot(path, source)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        acquire([source], tmp_path, offline=True, user_agent="")


def test_ingest_rejects_freeze_overwrite(tmp_path):
    config = replace(load_config(ROOT / "configs/benchmark.yaml"), manifest=tmp_path / "manifest.json")
    save_json(config.manifest, {"frozen": True})
    with pytest.raises(ValueError, match="refusing to overwrite"):
        _guard_draft(config)
