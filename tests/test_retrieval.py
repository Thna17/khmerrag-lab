import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from khmerrag.cli import main
from khmerrag.config import load_config
from khmerrag.dataset import load_retrieval_corpus
from khmerrag.dense import check_unit_vectors, exact_search
from khmerrag.lexical import BM25, grapheme_tokens, whitespace_tokens
from khmerrag.retrieval import build, search

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    return replace(load_config(ROOT / "configs/fixture.yaml"), output_root=tmp_path)


def test_unicode_tokens_keep_punctuation_and_combining_marks():
    assert whitespace_tokens("  កិ។\t e\u0301 \n") == ["កិ។", "é"]
    assert grapheme_tokens("កិ។ ក") == ["2:កិ។"]
    assert grapheme_tokens("e\u0301bc d") == ["2:éb", "2:bc", "3:ébc"]
    assert grapheme_tokens("ក ខ") == []


def test_bm25_scores_and_ties():
    texts = ["rare rare", "rare", "other"]
    ids = ["z", "y", "a"]
    index = BM25.build(texts, whitespace_tokens)
    scores = index.search(ids, ["rare", "rare"], 10)
    assert [pid for pid, _ in scores] == ["z", "y", "a"]
    expected = math.log1p(1.5 / 2.5) * 5 / (2 + 1.5 * (0.25 + 0.75 * 2 / (4 / 3)))
    assert scores[0][1] == pytest.approx(expected)
    assert index.search(ids, [], 3) == []
    assert index.search(ids, ["miss"], 2) == [("a", 0.0), ("y", 0.0)]


def test_exact_known_cosines_and_id_ties():
    ids = ["b", "a", "c", "d"]
    matrix = np.asarray([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    query = np.asarray([1, 0], dtype=np.float32)
    assert exact_search(ids, matrix, query, 10) == [
        ("a", 1.0), ("b", 1.0), ("c", 0.0), ("d", -1.0),
    ]
    assert exact_search(ids, matrix, query, 1) == [("a", 1.0)]
    with pytest.raises(ValueError, match="L2-normalized"):
        exact_search(ids, matrix, query * 2, 1)
    with pytest.raises(ValueError, match="float32"):
        check_unit_vectors(matrix.astype(np.float64), (4, 2))


def test_fixture_build_uses_stable_order_and_validates_cache(config):
    corpus = load_retrieval_corpus(config)
    assert corpus.ids == ("p_fixture_1", "p_fixture_2", "p_fixture_3")
    report, = build(config, "bm25-grapheme")
    base = Path(report["index_path"])
    assert not report["cache_hit"]
    assert json.loads((base / "ids.json").read_bytes()) == list(corpus.ids)
    assert build(config, "bm25-grapheme")[0]["cache_hit"]
    assert search(config, "bm25-grapheme", "  ", 2) == []
    assert search(config, "bm25-grapheme", "ផ្កាពណ៌ខៀវ", 10)[0][0] == "p_fixture_1"
    meta_path = base / "index.json"
    metadata = json.loads(meta_path.read_bytes())
    metadata["key"]["config_sha256"] = "changed"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid index"):
        build(config, "bm25-grapheme")


def test_tampered_corpus_hash_fails_before_build(config, tmp_path):
    tampered = tmp_path / config.corpus.name
    tampered.write_bytes(config.corpus.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        build(replace(config, corpus=tampered), "bm25-whitespace")


def test_dense_cache_checks_matrix_integrity_before_loading_model(config, monkeypatch):
    import khmerrag.retrieval as retrieval

    class ToyEncoder:
        def __init__(self, model_cache, seed):
            pass

        def passages(self, texts):
            return np.eye(len(texts), 384, dtype=np.float32)

    monkeypatch.setattr(retrieval, "E5Encoder", ToyEncoder)
    report, = build(config, "dense")
    assert build(config, "dense")[0]["cache_hit"]
    matrix = Path(report["index_path"]) / "embeddings.npy"
    matrix.write_bytes(matrix.read_bytes() + b"invalid")
    with pytest.raises(ValueError, match="Hash mismatch"):
        search(config, "dense", "test", 3)


def test_search_cli_handles_empty_query(capsys):
    assert main(["search", "--config", str(ROOT / "configs/fixture.yaml"),
                 "--system", "dense", "--query", "\n"]) == 0
    assert json.loads(capsys.readouterr().out) == []
