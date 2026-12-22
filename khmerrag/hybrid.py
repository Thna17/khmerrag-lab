"""Equal-weight reciprocal rank fusion for the Phase 4 hybrid baseline."""

from collections.abc import Sequence

from .lexical import rank_scores

RRF_K = 60
COMPONENT_DEPTH = 50
COMPONENTS = ("bm25-grapheme", "dense")
Ranking = list[tuple[str, float]]


def fuse(lexical: Sequence[tuple[str, float]], dense: Sequence[tuple[str, float]], top_k: int) -> Ranking:
    scores: dict[str, float] = {}
    for ranking in (lexical, dense):
        for rank, (passage_id, _) in enumerate(ranking[:COMPONENT_DEPTH], start=1):
            scores[passage_id] = scores.get(passage_id, 0.0) + 1.0 / (RRF_K + rank)
    return rank_scores(list(scores), list(scores.values()), top_k)
