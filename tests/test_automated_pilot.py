import pytest

from khmerrag.worksheet import Evidence, Reservation
from scripts.run_automated_pilot import known_item_metrics, query_text


@pytest.mark.parametrize(("rank", "recall", "mrr"), [(1, 1, 1), (5, 1, 0.2), (6, 0, 1 / 6), (11, 0, 0)])
def test_known_item_cutoffs(rank, recall, mrr):
    ids = [str(i) for i in range(1, 12)]
    scores = known_item_metrics(ids, str(rank))
    assert scores["source_recall_at_5"] == recall
    assert scores["source_mrr_at_10"] == mrr
    assert 0 <= scores["source_ndcg_at_10"] <= 1
    assert (scores["source_ndcg_at_10"] > 0) == (rank <= 10)


def test_query_text_preserves_khmer_graphemes():
    source = Evidence("topic", "ចំណងជើង", "article", "p1", "", "", "កិ" * 40, 100, False)
    assert query_text(Reservation("q1", "test", source)) == "ចំណងជើង " + "កិ" * 32


def test_natural_query_loader_accepts_exact_ids_and_rejects_duplicates(tmp_path):
    from scripts.run_automated_pilot import load_natural_queries

    source = Evidence("topic", "title", "article", "p1", "", "", "កិ", 100, False)
    selected = [Reservation(f"q{i}", "test", source) for i in (1, 2)]
    path = tmp_path / "questions.json"
    path.write_text('{"q1":"កិ?", "q2":"ខា?"}', encoding="utf-8")
    assert load_natural_queries(path, selected) == {"q1": "កិ?", "q2": "ខា?"}
    path.write_text('{"q1":"កិ?", "q2":"កិ ?"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate question text"):
        load_natural_queries(path, selected)
    path.write_text('{"q1":"កិ?"}', encoding="utf-8")
    with pytest.raises(ValueError, match="each reserved test ID"):
        load_natural_queries(path, selected)
