"""Acquire and verify cached Khmer Wikipedia revision renderings."""

import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .experiments import file_sha256

API = "https://km.wikipedia.org/w/api.php"
ALLOWLIST_SHA256 = "0d6421bc595bf60074eacc98c8537e00b84759ce72398e225f32edd92e138340"
DEFAULT_USER_AGENT = "KhmerRAG-Lab/0.2 (Khmer Wikipedia research; https://openai.com/contact/)"


def load_sources(path: Path) -> list[dict[str, str]]:
    if file_sha256(path) != ALLOWLIST_SHA256:
        raise ValueError(f"{path}: expected the approved Phase 2 allowlist SHA-256.")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _request(user_agent: str, **params: str | int) -> dict:
    url = API + "?" + urlencode({"format": "json", "formatversion": 2, "maxlag": 5, **params})
    for attempt in range(3):
        time.sleep(1.2)
        try:
            with urlopen(Request(url, headers={"User-Agent": user_agent}), timeout=30) as reply:
                if urlsplit(reply.url).hostname != "km.wikipedia.org":
                    raise ValueError("Unexpected Wikimedia response host.")
                body = reply.read(8 * 1024 * 1024 + 1)
            if len(body) > 8 * 1024 * 1024:
                raise ValueError("Wikimedia response exceeds 8 MiB.")
            data = json.loads(body)
            if "error" not in data:
                return data
            error = data["error"]
            if error.get("code") not in ("maxlag", "ratelimited"):
                raise ValueError(f"Wikimedia API: {error}")
            failure = RuntimeError(str(error))
            retry_after = 0
        except (URLError, TimeoutError) as exc:
            failure = exc
            retry_after = 0
            if isinstance(exc, HTTPError):
                if exc.code not in (429, 500, 502, 503, 504):
                    raise
                header = exc.headers.get("Retry-After", "")
                retry_after = int(header) if header.isdecimal() else 0
        if attempt == 2 or retry_after > 30:
            raise RuntimeError(f"Wikimedia request failed: {failure}") from failure
        time.sleep(max(retry_after, 5 * (attempt + 1)))
    raise AssertionError("unreachable")


def save_json(path: Path, payload: object, *, indent: int | None = 2) -> None:
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=path.parent, prefix=".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            separators = (",", ":") if indent is None else None
            serialized = json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=indent, separators=separators,
            )
            stream.write((serialized + "\n").encode())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _verify_metadata(sources: list[dict[str, str]], user_agent: str) -> None:
    data = _request(
        user_agent, action="query", revids="|".join(s["revision_id"] for s in sources),
        prop="revisions", rvprop="ids|timestamp|slotsha1", rvslots="main",
    )
    pages = {str(p["pageid"]): p for p in data["query"]["pages"]}
    for source in sources:
        page = pages.get(source["page_id"], {})
        revisions = page.get("revisions", [])
        if (
            len(revisions) != 1 or page.get("ns") != 0 or page.get("title") != source["title"]
            or str(revisions[0]["revid"]) != source["revision_id"]
            or revisions[0]["timestamp"] != source["revision_timestamp_utc"]
            or revisions[0]["slots"]["main"]["sha1"] != source["revision_slot_sha1"]
        ):
            raise ValueError(f"Revision metadata mismatch for {source['revision_url']}.")


def snapshot_path(root: Path, source: dict[str, str]) -> Path:
    return root / f"kmwiki-{source['page_id']}-{source['revision_id']}.json"


def read_snapshot(path: Path, source: dict[str, str]) -> dict:
    from hashlib import sha256

    data = json.loads(path.read_bytes())
    page = data["render"]
    html = page.get("text")
    if (
        data.get("source") != source
        or page.get("title") != source["title"]
        or str(page.get("pageid")) != source["page_id"]
        or str(page.get("revid")) != source["revision_id"]
        or not isinstance(html, str) or not html.strip()
        or sha256(html.encode()).hexdigest() != data.get("render_sha256")
    ):
        raise ValueError(f"{path}: invalid or changed revision snapshot.")
    return data


def acquire(sources: list[dict[str, str]], root: Path, *, offline: bool, user_agent: str) -> None:
    from hashlib import sha256

    if offline:
        for source in sources:
            read_snapshot(snapshot_path(root, source), source)
        return
    if not re.search(r"@|https://|User:", user_agent):
        raise ValueError("Supply an identifiable Wikimedia User-Agent with contact information.")
    root.mkdir(parents=True, exist_ok=True)
    missing = []
    for source in sources:
        path = snapshot_path(root, source)
        if path.exists():
            read_snapshot(path, source)
        else:
            missing.append(source)
    failures = []
    for start in range(0, len(missing), 20):
        batch = missing[start:start + 20]
        try:
            _verify_metadata(batch, user_agent)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            failures.extend({"revision_id": s["revision_id"], "error": str(exc)} for s in batch)
            continue
        for source in batch:
            target = snapshot_path(root, source)
            try:
                data = _request(
                    user_agent, action="parse", oldid=source["revision_id"], prop="text|revid",
                    disableeditsection=1, disabletoc=1,
                )
                page = data["parse"]
                if (
                    page.get("title") != source["title"]
                    or str(page.get("pageid")) != source["page_id"]
                    or str(page.get("revid")) != source["revision_id"]
                    or not page.get("text", "").strip()
                ):
                    raise ValueError("Expected the approved revision with nonempty rendered HTML.")
                save_json(target, {
                    "source": source, "render": page,
                    "render_sha256": sha256(page["text"].encode()).hexdigest(),
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                failures.append({"revision_id": source["revision_id"], "error": str(exc)})
        print(f"Revision requests complete: {min(start + 20, len(missing))}/{len(missing)}", flush=True)
    save_json(root / "fetch-failures.json", failures)
    if failures:
        raise ValueError(f"{len(failures)} revision fetch failures. See {root / 'fetch-failures.json'} and rerun.")
