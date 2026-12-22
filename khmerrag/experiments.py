"""Artifact identity and deterministic local randomization."""

import random
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .config import Config


def file_sha256(path: Path) -> str:
    """Hash the exact file bytes without loading the whole file into memory."""
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(64 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seeded_random(config: Config) -> random.Random:
    return random.Random(config.seed)


def create_run_directory(config: Config) -> Path:
    """Reserve a new directory without reusing or overwriting prior artifacts."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = config.output_root / f"{timestamp}-{config.sha256[:12]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
