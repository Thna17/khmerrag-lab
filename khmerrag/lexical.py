"""Two deterministic BM25 baselines sharing one ordered passage-ID map."""

import math
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import regex

K1 = 1.5
B = 0.75
GRAPHEMES = regex.compile(r"\X")


def whitespace_tokens(text: str) -> list[str]:
    return unicodedata.normalize("NFC", text).split()


def grapheme_tokens(text: str) -> list[str]:
    tokens = []
    for span in whitespace_tokens(text):
        clusters = GRAPHEMES.findall(span)
        for size in (2, 3):
            tokens.extend(
                f"{size}:" + "".join(clusters[i:i + size])
                for i in range(len(clusters) - size + 1)
            )
    return tokens


TOKENIZERS = {
    "bm25-whitespace": whitespace_tokens,
    "bm25-grapheme": grapheme_tokens,
}


def rank_scores(ids: Sequence[str], scores: Sequence[float], top_k: int) -> list[tuple[str, float]]:
    if top_k < 1:
        raise ValueError("top-k must be a positive integer.")
    if len(ids) != len(scores):
        raise ValueError("Expected one score per passage ID.")
    ranked = sorted(zip(ids, scores), key=lambda row: (-row[1], row[0]))
    return [(pid, float(score)) for pid, score in ranked[:top_k]]


@dataclass(frozen=True)
class BM25:
    lengths: list[int]
    postings: dict[str, list[tuple[int, int]]]

    @classmethod
    def build(cls, texts: Sequence[str], tokenize: Callable[[str], list[str]]) -> "BM25":
        lengths = []
        postings: dict[str, list[tuple[int, int]]] = {}
        for index, text in enumerate(texts):
            tokens = tokenize(text)
            lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                postings.setdefault(term, []).append((index, freq))
        return cls(lengths, postings)

    def search(
        self, ids: Sequence[str], tokens: Sequence[str], top_k: int,
    ) -> list[tuple[str, float]]:
        if top_k < 1:
            raise ValueError("top-k must be a positive integer.")
        if not tokens:
            return []
        n = len(self.lengths)
        lengths_sum = sum(self.lengths)
        scores = [0.0] * n
        if not lengths_sum:
            return rank_scores(ids, scores, top_k)
        avg_length = lengths_sum / n
        # Each query term contributes once. Index and query use the same tokenizer.
        for term in dict.fromkeys(tokens):
            postings = self.postings.get(term, ())
            df = len(postings)
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            for index, freq in postings:
                norm = K1 * (1 - B + B * self.lengths[index] / avg_length)
                scores[index] += idf * freq * (K1 + 1) / (freq + norm)
        return rank_scores(ids, scores, top_k)
