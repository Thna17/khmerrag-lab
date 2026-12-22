"""Prepare a Khmer Wikipedia draft and verify draft or frozen artifacts."""

import json
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from .config import Config
from .experiments import file_sha256, seeded_random
from .normalize import (
    TARGET_MAX, TARGET_MIN, TOKEN_CAP, TOKENIZER_MODEL, TOKENIZER_REVISION,
    TOKENIZER_SHA256, chunk_prose, extract_prose, load_tokenizer,
)
from .wikimedia import ALLOWLIST_SHA256, acquire, load_sources, read_snapshot, save_json, snapshot_path

DRAFT_STATUS = "draft_pending_passage_review"
FROZEN_STATUS = "frozen"


@dataclass
class Draft:
    passages: list[dict]
    documents: list[dict]


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def build_draft(sources: list[dict[str, str]], root: Path, tokenizer: Tokenizer) -> Draft:
    by_hash: dict[str, dict] = {}
    documents = []
    for source in sorted(sources, key=lambda item: int(item["page_id"])):
        path = snapshot_path(root, source)
        snapshot = read_snapshot(path, source)
        extracted = extract_prose(snapshot["render"]["text"])
        doc_id = f"kmwiki_{source['page_id']}"
        document = {
            **source, "doc_id": doc_id,
            "snapshot": path.name, "snapshot_sha256": file_sha256(path),
            "render_sha256": snapshot["render_sha256"],
            "retrieved_at_utc": snapshot["retrieved_at_utc"],
            "extracted_text_sha256": digest(extracted.original),
            "normalized_text_sha256": digest(extracted.normalized),
            "normalized_characters": len(extracted.normalized),
            "prose_paragraphs": len(extracted.paragraphs),
            "omitted_html_blocks": extracted.omitted_blocks,
            "unique_passages": 0, "duplicate_passages": 0,
            "exclusion_reason": extracted.hold_reason,
        }
        for chunk in chunk_prose(extracted, tokenizer):
            text = extracted.normalized[chunk.start:chunk.end]
            if not text or not unicodedata.is_normalized("NFC", text) or chunk.token_count > TOKEN_CAP:
                raise ValueError(f"{path}: invalid normalized passage at offset {chunk.start}.")
            text_hash = digest(text)
            provenance = {
                "doc_id": doc_id,
                "page_id": source["page_id"],
                "revision_id": source["revision_id"],
                "title": source["title"],
                "category": source["category"],
                "source_url": source["article_url"],
                "revision_url": source["revision_url"],
                "attribution_url": source["attribution_url"],
                "license": source["site_text_license"],
                "license_url": source["site_text_license_url"],
                "start": chunk.start,
                "end": chunk.end,
                "section": chunk.section,
            }
            if text_hash in by_hash:
                if by_hash[text_hash]["text"] != text:
                    raise ValueError("A passage digest matched distinct text.")
                by_hash[text_hash]["source_aliases"].append(provenance)
                document["duplicate_passages"] += 1
                continue
            passage_id = f"p_{doc_id}_{source['revision_id']}_{chunk.start}_{chunk.end}"
            by_hash[text_hash] = {
                **provenance, "passage_id": passage_id, "text": text,
                "text_sha256": text_hash, "token_count_with_prefix": chunk.token_count,
                "modified_excerpt": True, "source_aliases": [],
            }
            document["unique_passages"] += 1
        if not document["unique_passages"] and not document["duplicate_passages"]:
            document["exclusion_reason"] = extracted.hold_reason or "no eligible Khmer prose"
        documents.append(document)
    return Draft(list(by_hash.values()), documents)


def _paths(config: Config) -> tuple[Path, Path, Path]:
    project = config.path.parent.parent
    return (
        project / "docs" / "phase2-article-allowlist.tsv",
        project / "data" / "raw" / "kmwiki",
        project / "data" / "raw" / "e5" / "tokenizer.json",
    )


def _corpus_bytes(draft: Draft) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in draft.passages
    ).encode("utf-8")


def _counts(draft: Draft) -> dict:
    return {
        "approved_articles": len(draft.documents),
        "acquired_articles": len(draft.documents),
        "articles_with_passages": sum(d["exclusion_reason"] is None for d in draft.documents),
        "excluded_articles": sum(d["exclusion_reason"] is not None for d in draft.documents),
        "distinct_passages": len(draft.passages),
        "removed_exact_duplicates": sum(d["duplicate_passages"] for d in draft.documents),
        "passages_by_primary_category": dict(sorted(Counter(p["category"] for p in draft.passages).items())),
    }


def _provenance_report(draft: Draft, config: Config, corpus_hash: str) -> str:
    counts = _counts(draft)
    lengths = [p["token_count_with_prefix"] for p in draft.passages]
    in_target = sum(TARGET_MIN <= length <= TARGET_MAX for length in lengths)
    lines = [
        "# Phase 2 dataset quality and provenance report", "",
        "Draft pending manual passage and provenance review. Corpus freeze approval is pending.", "",
        f"Dataset version {config.version}. Corpus SHA-256 `{corpus_hash}`.", "",
        "| Measure | Observed |", "| --- | ---: |",
        f"| Approved sources | {counts['approved_articles']} |",
        f"| Cached revision renderings | {counts['acquired_articles']} |",
        f"| Articles contributing prose, including duplicate aliases | {counts['articles_with_passages']} |",
        f"| Excluded articles | {counts['excluded_articles']} |",
        f"| Unique passages | {counts['distinct_passages']} |",
        f"| Exact duplicates with retained aliases | {counts['removed_exact_duplicates']} |",
        f"| Passages between {TARGET_MIN} and {TARGET_MAX} tokens | {in_target} |",
        f"| Minimum / median / maximum tokens | {min(lengths)} / {statistics.median(lengths):g} / {max(lengths)} |",
        f"| Passages above {TOKEN_CAP} tokens | {sum(n > TOKEN_CAP for n in lengths)} |",
        f"| Parsed HTML blocks omitted across sources | {sum(d['omitted_html_blocks'] for d in draft.documents)} |", "",
        "| Category | Acquired sources | Sources contributing prose | Unique passages |",
        "| --- | ---: | ---: | ---: |",
    ]
    for category, count in sorted(Counter(d["category"] for d in draft.documents).items()):
        contributing = sum(d["category"] == category and d["exclusion_reason"] is None for d in draft.documents)
        lines.append(f"| {category} | {count} | {contributing} | {counts['passages_by_primary_category'].get(category, 0)} |")
    lines.extend(["", "## Exclusions", ""])
    excluded = [d for d in draft.documents if d["exclusion_reason"]]
    lines.extend(
        f"- {d['title']} ([revision]({d['revision_url']})) · {d['exclusion_reason']}."
        for d in excluded
    )
    if not excluded:
        lines.append("All acquired articles contributed eligible prose.")
    largest_category, largest_count = max(
        counts["passages_by_primary_category"].items(), key=lambda pair: pair[1]
    )
    lines.extend([
        "", "## Review priorities", "",
        f"The draft has {len(lengths)} passages against the planning estimate of about 300–600.",
        f"{largest_category} contributes {largest_count / len(lengths):.1%} of unique passages.",
        "The 25-source allocation per category yields different passage counts because article",
        "length and prose structure vary. The draft retains eligible prose throughout each article.",
        f"{sum(n < TARGET_MIN for n in lengths)} passages fall below the {TARGET_MIN}-token target.",
        "Review short section tails and the category imbalance when assessing coverage.",
        "", "## Extraction and provenance", "",
        "The approved allowlist pins 100 revisions. The Action API verified canonical titles,",
        "IDs, timestamps and source slot hashes. Exact-revision HTML responses are cached",
        "and hashed. Rendered transclusions can change on Wikimedia, so byte-reproducible",
        "offline regeneration requires those saved snapshots. The manifest carries per-source",
        "revision, snapshot, extracted-text and normalized-text hashes and contributor links.", "",
        "Extraction keeps article prose paragraphs and uses headings as section metadata.",
        "It omits navigation, tables, lists, figures, blockquotes, references, detected",
        "contact details, and detected rights notices. English or Khmer boilerplate section",
        "headings and their subsections are omitted. Some inline language changes,",
        "unrecognized boilerplate, and article-level attribution requirements may need",
        "manual review. The rules exclude media and use paragraphs containing Khmer script.", "",
        "Indexing normalizes NFC and ordinary whitespace and retains Khmer marks and",
        "punctuation. Offsets are half-open Unicode code-point positions into each normalized",
        "article's paragraphs joined by two linefeeds. Chunking prefers paragraph and sentence",
        "boundaries. Oversized sentences split at tokenizer offsets aligned to grapheme",
        "boundaries, keeping Khmer coeng with the following consonant. There is zero overlap.",
        "Counts include the E5 passage prefix and special",
        "tokens. No text is truncated to satisfy the token cap.", "",
        f"Tokenizer revision `{TOKENIZER_REVISION}` and SHA-256 `{TOKENIZER_SHA256}`.", "",
        "Passage text is a modified excerpt. Khmer Wikipedia advertises",
        "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.km).",
        "Review the pinned article, history, and talk page for imported text or additional",
        "attribution before redistribution. See the",
        "[Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content).",
        "", "Review the [15-passage sample](passage-review.md) before approving a freeze.", "",
    ])
    return "\n".join(lines)


def _sample(draft: Draft, config: Config) -> list[tuple[str, dict]]:
    shuffled = draft.passages.copy()
    seeded_random(config).shuffle(shuffled)
    chosen: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for category in sorted({p["category"] for p in shuffled}):
        category_rows = [p for p in shuffled if p["category"] == category]
        longest = sorted(category_rows, key=lambda p: -p["token_count_with_prefix"])
        headed = [p for p in category_rows if p["section"]]
        marked = [p for p in category_rows if any(
            "\u1780" <= char <= "\u17ff" and unicodedata.category(char).startswith("M")
            for char in p["text"]
        )]
        for reason, rows in (("Long passage", longest), ("Section heading", headed), ("Khmer combining marks", marked)):
            passage = next((p for p in rows if p["doc_id"] not in seen), None)
            if passage is not None:
                chosen.append((reason, passage))
                seen.add(passage["doc_id"])
    remaining = [p for p in shuffled if p["doc_id"] not in seen]
    if remaining:
        short = min(remaining, key=lambda p: p["token_count_with_prefix"])
        chosen.append(("Short passage", short))
        seen.add(short["doc_id"])
    for passage in shuffled:
        if len(chosen) == 15:
            break
        if passage["doc_id"] not in seen:
            chosen.append(("Seeded additional source", passage))
            seen.add(passage["doc_id"])
    if len(chosen) < 15:
        raise ValueError("Need 15 distinct contributing sources for the passage review sample.")
    return chosen


def _review(draft: Draft, config: Config, corpus_hash: str) -> str:
    lines = [
        "# Phase 2 manual passage review", "",
        f"Draft corpus SHA-256 `{corpus_hash}`. Seed {config.seed}.",
        "The sample includes long and short passages, section headings, Khmer combining marks,",
        "and seeded additional sources. Review each passage against the pinned version.",
        "", "- [ ] Khmer text and combining characters are intact.",
        "- [ ] Passage boundaries preserve readable context.",
        "- [ ] Heading metadata and source attribution match the pinned revision.",
        "- [ ] The text has usable Khmer prose and excludes navigation and sensitive contact details.",
        "- [ ] Any rights or additional attribution notices have been addressed.", "",
    ]
    for i, (reason, p) in enumerate(_sample(draft, config), start=1):
        lines.extend([
            f"## {i}. {p['title']}", "",
            f"{p['category']} · {reason} · {p['token_count_with_prefix']} E5 tokens",
            f"\n`{p['passage_id']}` · [Pinned revision]({p['revision_url']}) · [Contributor history]({p['attribution_url']})",
            f"\nSection — {p['section'] or 'Lead'}", "",
            *["> " + line for line in p["text"].splitlines()], "",
            "- [ ] Reviewed", "",
        ])
    return "\n".join(lines)


def _guard_draft(config: Config) -> None:
    if not config.manifest.exists():
        return
    manifest = json.loads(config.manifest.read_bytes())
    if (
        not isinstance(manifest, dict)
        or manifest.get("status") != DRAFT_STATUS or manifest.get("frozen") is not False
        or manifest.get("allowlist_sha256") != ALLOWLIST_SHA256
        or manifest.get("config_sha256") != config.sha256
    ):
        raise ValueError(f"{config.manifest}: refusing to overwrite a frozen or different dataset.")


def ingest(config: Config, *, offline: bool, user_agent: str) -> dict:
    if config.kind != "benchmark":
        raise ValueError("Use the benchmark config with the approved public article allowlist.")
    _guard_draft(config)
    allowlist, snapshots, tokenizer_path = _paths(config)
    sources = load_sources(allowlist)
    tokenizer = load_tokenizer(tokenizer_path)
    acquire(sources, snapshots, offline=offline, user_agent=user_agent)
    draft = build_draft(sources, snapshots, tokenizer)
    if not draft.passages:
        raise ValueError("No eligible corpus passages.")
    corpus = _corpus_bytes(draft)
    corpus_hash = sha256(corpus).hexdigest()
    report = _provenance_report(draft, config, corpus_hash)
    review = _review(draft, config, corpus_hash)
    manifest = {
        "status": DRAFT_STATUS, "frozen": False, "dataset_version": config.version,
        "kind": "benchmark", "config_sha256": config.sha256,
        "allowlist_sha256": ALLOWLIST_SHA256, "review_seed": config.seed,
        "offset_unit": "Unicode code points in normalized article",
        "counts": _counts(draft), "corpus_sha256": corpus_hash,
        "report_sha256": digest(report), "review_sha256": digest(review),
        "tokenizer": {
            "model": TOKENIZER_MODEL, "revision": TOKENIZER_REVISION, "sha256": TOKENIZER_SHA256,
            "max_tokens_with_prefix": TOKEN_CAP, "license": "MIT",
        },
        "runtime": {
            "unicode_version": unicodedata.unidata_version,
            **{package: version(package) for package in ("beautifulsoup4", "regex", "tokenizers")},
        },
        "documents": draft.documents,
    }

    output = config.corpus.parent
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".draft-", dir=output) as staging:
        pending = Path(staging)
        (pending / "corpus.jsonl").write_bytes(corpus)
        (pending / "provenance-report.md").write_text(report, encoding="utf-8")
        (pending / "passage-review.md").write_text(review, encoding="utf-8")
        save_json(pending / "manifest.json", manifest)
        (pending / "corpus.jsonl").replace(config.corpus)
        (pending / "provenance-report.md").replace(output / "provenance-report.md")
        (pending / "passage-review.md").replace(output / "passage-review.md")
        (pending / "manifest.json").replace(config.manifest)
    return manifest["counts"]


def validate_corpus(config: Config) -> dict:
    manifest = json.loads(config.manifest.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("Expected a corpus manifest object.")
    frozen = manifest.get("frozen")
    status = manifest.get("status")
    if not (
        (status == DRAFT_STATUS and frozen is False)
        or (status == FROZEN_STATUS and frozen is True)
    ):
        raise ValueError("Corpus manifest status and freeze flag disagree.")
    if (
        manifest.get("dataset_version") != config.version
        or manifest.get("kind") != "benchmark"
        or manifest.get("review_seed") != config.seed
        or manifest.get("allowlist_sha256") != ALLOWLIST_SHA256
        or manifest.get("config_sha256") != config.sha256
    ):
        raise ValueError("Corpus manifest identity differs from the config or approved allowlist.")
    allowlist, snapshots, tokenizer_path = _paths(config)
    sources = load_sources(allowlist)
    tokenizer = load_tokenizer(tokenizer_path)
    draft = build_draft(sources, snapshots, tokenizer)
    corpus_sha256 = file_sha256(config.corpus)
    if manifest["corpus_sha256"] != corpus_sha256 or sha256(_corpus_bytes(draft)).hexdigest() != corpus_sha256:
        raise ValueError("Corpus hash mismatch with the manifest or cached source reconstruction.")
    if manifest["documents"] != draft.documents or manifest["counts"] != _counts(draft):
        raise ValueError("Manifest provenance, exclusions or counts differ from cached source reconstruction.")
    for name, key, expected in (
        ("provenance-report.md", "report_sha256", _provenance_report(draft, config, corpus_sha256)),
        ("passage-review.md", "review_sha256", _review(draft, config, corpus_sha256)),
    ):
        if file_sha256(config.corpus.parent / name) != manifest[key] or digest(expected) != manifest[key]:
            raise ValueError(f"{name}: report hash mismatch.")
    expected_tokenizer = {
        "model": TOKENIZER_MODEL, "revision": TOKENIZER_REVISION, "sha256": TOKENIZER_SHA256,
        "max_tokens_with_prefix": TOKEN_CAP, "license": "MIT",
    }
    if manifest["tokenizer"] != expected_tokenizer:
        raise ValueError("Corpus tokenizer provenance differs from the pinned tokenizer.")
    return manifest["counts"]
