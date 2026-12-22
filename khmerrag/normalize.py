"""Deterministic prose extraction, NFC normalization and E5 token-aware chunking."""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path

import regex
from bs4 import BeautifulSoup
from tokenizers import Tokenizer

from .experiments import file_sha256

TOKENIZER_MODEL = "intfloat/multilingual-e5-small"
TOKENIZER_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
TOKENIZER_SHA256 = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
PREFIX = "passage: "
TARGET_MIN = 160
TARGET_MAX = 220
TOKEN_CAP = 256

EXCLUDE_TAGS = (
    "table, figure, figcaption, nav, aside, script, style, noscript, ul, ol, dl, "
    "blockquote, .mw-editsection, .reference, .reflist, .hatnote, .noprint, "
    ".infobox, .navbox, .metadata, .ambox, .ombox, .messagebox, .thumb, .toc, "
    ".mw-empty-elt, .mw-hidden-catlinks, [hidden]"
)
EXCLUDE_HEADINGS = {
    "references", "citations", "notes", "sources", "footnotes", "bibliography",
    "further reading", "external links", "see also", "gallery",
    "ឯកសារយោង", "កំណត់សម្គាល់", "តំណភ្ជាប់ក្រៅ", "តំណភ្ជាប់ខាងក្រៅ",
    "តំណភ្ជាប់​ខាងក្រៅ", "តំណក្រៅ", "មើលផងដែរ", "សូមមើលផងដែរ", "ប្រភព",
    "ឯកសារពិគ្រោះ", "អានបន្ថែម", "ឯកសារពាក់ព័ន្ធ", "គន្ថនិទ្ទេស", "វិចិត្រសាល",
}
RIGHTS_NOTICE = re.compile(
    r"©|all rights reserved|copyright violation|copyright infringement|copyright problem|"
    r"close paraphrasing|ការរំលោភសិទ្ធិអ្នកនិពន្ធ",
    flags=re.IGNORECASE,
)
PERSONAL_CONTACT = re.compile(
    r"[\w.+%-]+@[\w.-]+\.[a-z]{2,}|(?:\+855|\b0[1-9]\d)[ .-]\d[\d .-]{4,}\d",
    flags=re.IGNORECASE,
)
SENTENCE_END = re.compile(r"[។៕]|[.!?](?=\s|$)")
GRAPHEME = regex.compile(r"\X")


@dataclass(frozen=True)
class Paragraph:
    start: int
    end: int
    section: str


@dataclass(frozen=True)
class Extracted:
    original: str
    normalized: str
    paragraphs: tuple[Paragraph, ...]
    omitted_blocks: int
    hold_reason: str | None


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    section: str
    token_count: int


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def extract_prose(html: str) -> Extracted:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".mw-parser-output")
    if root is None or root.get("lang") != "km":
        raise ValueError("Expected a rendered Khmer article body (lang=km).")
    removed = 0
    for tag in root.select(".ambox, .ombox, .messagebox, .hatnote"):
        if RIGHTS_NOTICE.search(tag.get_text(" ", strip=True)):
            return Extracted("", "", (), 0, "possible copyright notice in rendering")
    for tag in root.select(EXCLUDE_TAGS):
        if tag.parent is not None:
            tag.decompose()
            removed += 1
    original: list[str] = []
    normalized: list[str] = []
    paragraphs: list[Paragraph] = []
    headings: list[tuple[int, str]] = []
    position = 0
    for tag in root.find_all(["p", "h2", "h3", "h4", "h5", "h6"]):
        if tag.name != "p":
            level = int(tag.name[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, normalize(tag.get_text())))
            continue
        raw = tag.get_text()
        text = normalize(raw)
        if not text:
            continue
        if (
            any(name.casefold().strip(" :៖") in EXCLUDE_HEADINGS for _, name in headings)
            or RIGHTS_NOTICE.search(text) or PERSONAL_CONTACT.search(text)
            or not regex.search(r"\p{Script=Khmer}", text)
            or text.startswith(("ទំព័រគំរូ:", "Template:"))
        ):
            removed += 1
            continue
        original.append(raw)
        normalized.append(text)
        paragraphs.append(Paragraph(position, position + len(text), " / ".join(name for _, name in headings)))
        position += len(text) + 2
    return Extracted("\n\n".join(original), "\n\n".join(normalized), tuple(paragraphs), removed, None)


def load_tokenizer(path: Path) -> Tokenizer:
    if file_sha256(path) != TOKENIZER_SHA256:
        raise ValueError(f"{path}: E5 tokenizer SHA-256 mismatch. Use the pinned artifact.")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def count_tokens(tokenizer: Tokenizer, text: str) -> int:
    return len(tokenizer.encode(PREFIX + text, add_special_tokens=True).ids)


def _long_spans(
    text: str, start: int, end: int, tokenizer: Tokenizer,
) -> Iterator[tuple[int, int]]:
    """Split an oversized sentence at token offsets aligned to grapheme boundaries."""
    while start < end:
        encoding = tokenizer.encode(PREFIX + text[start:end], add_special_tokens=True)
        if len(encoding.ids) <= TARGET_MAX:
            yield start, end
            return
        offset = max(stop for _, stop in encoding.offsets[:TARGET_MAX - 2]) - len(PREFIX)
        matches = takewhile(
            lambda match: match.end() <= start + offset, GRAPHEME.finditer(text, start, end)
        )
        candidates = [
            match.end() for match in matches
            if not match.group().rstrip("\u200c\u200d").endswith("\u17d2")
        ]
        for stop in reversed(candidates):
            while stop > start and text[stop - 1].isspace():
                stop -= 1
            if stop > start and count_tokens(tokenizer, text[start:stop]) <= TARGET_MAX:
                break
        else:
            raise ValueError(f"No grapheme-safe E5 split at normalized offset {start}.")
        yield start, stop
        start = stop
        while start < end and text[start].isspace():
            start += 1


def _paragraph_spans(
    text: str, paragraph: Paragraph, tokenizer: Tokenizer,
) -> Iterator[tuple[int, int, str]]:
    if count_tokens(tokenizer, text[paragraph.start:paragraph.end]) <= TARGET_MAX:
        yield paragraph.start, paragraph.end, paragraph.section
        return
    start = paragraph.start
    boundaries = [m.end() for m in SENTENCE_END.finditer(text, start, paragraph.end)]
    for boundary in (*boundaries, paragraph.end):
        while start < boundary and text[start].isspace():
            start += 1
        end = boundary
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            for left, right in _long_spans(text, start, end, tokenizer):
                yield left, right, paragraph.section
        start = boundary


def chunk_prose(extracted: Extracted, tokenizer: Tokenizer) -> Iterator[Chunk]:
    text = extracted.normalized
    pending: Chunk | None = None
    for paragraph in extracted.paragraphs:
        for start, end, section in _paragraph_spans(text, paragraph, tokenizer):
            if pending is not None:
                if section == pending.section and pending.token_count < TARGET_MIN:
                    combined = count_tokens(tokenizer, text[pending.start:end])
                    if combined <= TARGET_MAX:
                        pending = Chunk(pending.start, end, section, combined)
                        continue
                yield pending
            pending = Chunk(start, end, section, count_tokens(tokenizer, text[start:end]))
    if pending is not None:
        yield pending
