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
