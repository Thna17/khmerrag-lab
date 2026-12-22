import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from khmerrag.config import load_config
from khmerrag.dataset import load_retrieval_corpus
from khmerrag.hybrid import fuse
from khmerrag.pool import ANNOTATION_FIELDS, create_pool, union_candidates
from khmerrag.queries import BenchmarkQuery, parse_queries
from khmerrag.retrieval import Searcher

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    return replace(load_config(ROOT / "configs/fixture.yaml"), output_root=tmp_path)


def test_rrf_uses_only_rank_and_handles_absence_and_id_ties():
    left = [("z", -100.0), ("both", -101.0)]
    right = [("a", 900.0), ("both", 89.0)]
    assert fuse(left, right, 10) == [
        ("both", 2 / 62), ("a", 1 / 61), ("z", 1 / 61),
    ]
    assert fuse(left, [], 1) == [("z", 1 / 61)]
    assert fuse([], [], 5) == []


def test_rrf_caps_components_at_fifty():
    component = [(str(i), 0.0) for i in range(51)]
    hits = fuse(component, [("50", 1.0)], 100)
    assert len(hits) == 51
    assert dict(hits)["50"] == 1 / 61


@pytest.mark.parametrize(("patch", "message"), [
    ({"query_id": "q1"}, "duplicate query ID"),
    ({"text": "  É    ខ្មែរ  "}, "duplicate query text"),
    ({"split": "invalid"}, "split must be dev or test"),
    ({"category": "unknown"}, "category must be"),
    ({"group_id": "g1"}, "appears in both dev and test"),
    ({"seed_passages": ["missing"]}, "unknown passage ID"),
    ({"seed_passages": ["p_fixture_1", "p_fixture_1"]}, "duplicate passage ID"),
])
def test_query_validation_rejects_invalid_rows(config, patch, message):
    corpus = load_retrieval_corpus(config)
    first = dict(query_id="q1", text="e\u0301 ខ្មែរ", split="dev", category="fact", group_id="g1")
    second = dict(query_id="q2", text="ទីពីរ", split="test", category="variation", group_id="g2")
    second.update(patch)
    data = "\n".join(json.dumps(query) for query in (first, second)).encode()
    with pytest.raises(ValueError, match=message):
        parse_queries(data, config.queries, corpus, enforce_disjoint_groups=True)


def test_query_group_policy_can_allow_cross_split_groups(config):
    corpus = load_retrieval_corpus(config)
    dev = dict(query_id="d", text="ទីមួយ", split="dev", category="fact", group_id="shared")
    test = dict(query_id="t", text="ទីពីរ", split="test", category="paraphrase", group_id="shared")
    data = "\n".join(json.dumps(query) for query in (test, dev)).encode()
    result = parse_queries(data, config.queries, corpus, enforce_disjoint_groups=False)
    assert [query.query_id for query in result.queries] == ["d", "t"]
    assert result.queries[0].text == dev["text"]


def test_pool_union_includes_seed_only_candidates_and_top_ten_from_each_system():
    query = BenchmarkQuery("q", "test", "dev", "fact", "group", ("seed-only", "bm25-whitespace-0"))
    systems = ("bm25-whitespace", "bm25-grapheme", "dense", "hybrid")
    rankings = {name: [(f"{name}-{i}", 0.0) for i in range(11)] for name in systems}
    candidates = union_candidates(query, rankings)
    assert len(candidates) == 41
    assert all(f"{name}-10" not in candidates for name in systems)
    assert candidates["seed-only"]["ranks"] == {}
    assert candidates["bm25-whitespace-0"]["seed_evidence"]
    assert candidates["bm25-whitespace-0"]["ranks"] == {"bm25-whitespace": 1}


def test_blind_worksheet_is_reproducible_and_never_overwritten(config, monkeypatch, tmp_path):
    called = []

    def fake_loader(config, corpus, system):
        def rank(text, top_k):
            called.append((system, text, top_k))
            return [(pid, 1.0) for pid in corpus.ids]

        return Searcher(rank, {system: {"ids.json": system}})

    monkeypatch.setattr("khmerrag.pool.load_searcher", fake_loader)
    result = create_pool(config, "dev")
    worksheet = Path(result["worksheet"])
    with worksheet.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        assert tuple(reader.fieldnames) == ANNOTATION_FIELDS
        rows = list(reader)
    assert len(rows) == 3
    assert all(row["relevance"] == "" and row["passage_text"] for row in rows)
    assert {text for _, text, _ in called} == {rows[0]["query_text"]}
    assert sorted(depth for _, _, depth in called) == [10, 50, 50]
    audit_file = Path(result["private_audit"])
    audit = json.loads(audit_file.read_bytes())
    assert all(row["query_id"] == "q_fixture_1" for row in audit["entries"])
    assert set(audit["entries"][0]["ranks"]) == {"bm25-whitespace", "bm25-grapheme", "dense", "hybrid"}
    again = create_pool(replace(config, output_root=tmp_path / "second"), "dev")
    assert Path(again["worksheet"]).read_bytes() == worksheet.read_bytes()
    assert Path(again["private_audit"]).read_bytes() == audit_file.read_bytes()
    edited = worksheet.read_bytes().replace(b"\t\n", b"\t2\n")
    worksheet.write_bytes(edited)
    with pytest.raises(ValueError, match="Pool already exists"):
        create_pool(config, "dev")
    assert worksheet.read_bytes() == edited
