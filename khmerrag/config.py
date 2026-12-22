"""Load and validate experiment YAML."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

import yaml


class ConfigError(ValueError):
    """An invalid or unreadable configuration."""


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[object, object]:
        keys = [key.value for key, _ in node.value]
        if any(not isinstance(key, str) for key in keys) or len(set(keys)) != len(keys):
            raise ConfigError(f"Use unique mapping keys (line {node.start_mark.line + 1}).")
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class Config:
    path: Path
    sha256: str
    kind: Literal["benchmark", "fixture"]
    version: str
    corpus: Path
    manifest: Path
    queries: Path
    qrels: Path
    output_root: Path
    seed: int
    enforce_disjoint_groups: bool = True


def _section(value: object, name: str, keys: set[str]) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ConfigError(f"{name} must be a mapping with string keys.")
    missing = keys - value.keys()
    extra = value.keys() - keys
    if missing or extra:
        raise ConfigError(f"{name}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}.")
    return value


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be an integer from {minimum} through {maximum}.")
    return value


def _path(value: object, name: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ConfigError(f"{name} must be a nonempty file or directory path.")
    return (base / value).resolve()


def _validate_protocol(root: dict[str, object]) -> bool:
    sections = {
        "chunking": {
            "target_min_tokens": 160, "target_max_tokens": 220,
            "max_tokens_with_prefix": 256, "overlap_tokens": 0,
        },
        "lexical": {"k1": 1.5, "b": 0.75, "grapheme_ngrams": [2, 3]},
        "dense": {
            "model_id": "intfloat/multilingual-e5-small", "model_revision": None,
            "device": "cpu", "dimensions": 384, "dtype": "float32", "batch_size": 4,
        },
        "hybrid": {"candidates_per_system": 50, "rrf_k": 60},
        "pool": {"depth_per_system": 10, "enforce_disjoint_groups": True},
        "profile": {
            "warmups": 5, "repeats": 5, "intra_op_threads": 2,
            "inter_op_threads": 1, "rss_sample_ms": 50,
        },
    }
    enforce_disjoint_groups = True
    for name, defaults in sections.items():
        section = _section(root[name], name, set(defaults))
        for key, expected in defaults.items():
            value = section[key]
            if name == "pool" and key == "enforce_disjoint_groups":
                if type(value) is not bool:
                    raise ConfigError("pool.enforce_disjoint_groups must be a boolean.")
                enforce_disjoint_groups = value
                continue
            if type(value) is not type(expected) or value != expected:
                raise ConfigError(f"{name}.{key} must match the Phase 1 protocol value {expected!r}.")
            if isinstance(value, list) and any(type(item) is not int for item in value):
                raise ConfigError(f"{name}.{key} must contain integers.")
    return enforce_disjoint_groups


def load_config(path: Path) -> Config:
    path = path.resolve()
    try:
        content = path.read_bytes()
        document = yaml.load(content, Loader=UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read configuration {path}: {exc}") from exc
    root = _section(document, "config", {
        "dataset", "output_root", "seed", "chunking", "lexical", "dense",
        "hybrid", "pool", "profile",
    })
    dataset = _section(root["dataset"], "dataset", {
        "kind", "version", "corpus", "manifest", "queries", "qrels",
    })
    kind: Literal["benchmark", "fixture"]
    if dataset["kind"] == "fixture":
        kind = "fixture"
    elif dataset["kind"] == "benchmark":
        kind = "benchmark"
    else:
        raise ConfigError("dataset.kind must be benchmark or fixture.")
    version = "synthetic-v1" if kind == "fixture" else "0.1.0"
    if dataset["version"] != version:
        raise ConfigError(f"dataset.version must be {version!r} for {kind} mode.")
    project = Path(__file__).resolve().parents[1]
    fixture_root = (project / "data" / "fixtures").resolve()
    paths = {
        name: _path(dataset[name], f"dataset.{name}", path.parent)
        for name in ("corpus", "manifest", "queries", "qrels")
    }
    if len(set(paths.values())) != len(paths):
        raise ConfigError("Use a distinct path for each dataset input.")
    if any(p.is_relative_to(fixture_root) != (kind == "fixture") for p in paths.values()):
        raise ConfigError("Fixture inputs belong under data/fixtures/ and benchmark inputs must stay outside it.")
    output = _path(root["output_root"], "output_root", path.parent)
    result_type = "fixtures" if kind == "fixture" else "pilot"
    allowed_output = project / "results" / result_type
    if not output.is_relative_to(allowed_output):
        raise ConfigError(f"output_root must be under results/{result_type}/ for {kind} mode.")
    enforce_disjoint_groups = _validate_protocol(root)
    return Config(
        path=path, sha256=sha256(content).hexdigest(), kind=kind, version=version,
        corpus=paths["corpus"], manifest=paths["manifest"], queries=paths["queries"],
        qrels=paths["qrels"], output_root=output,
        seed=_integer(root["seed"], "seed", 0, 2**32 - 1),
        enforce_disjoint_groups=enforce_disjoint_groups,
    )
