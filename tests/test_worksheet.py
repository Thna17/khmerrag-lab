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
