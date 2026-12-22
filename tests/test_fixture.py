from dataclasses import replace
from pathlib import Path

import pytest

from khmerrag.config import ConfigError, load_config
from khmerrag.dataset import load_fixture
from khmerrag.experiments import create_run_directory, seeded_random

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixture_config():
    return load_config(ROOT / "configs/fixture.yaml")


def test_fixture_loads_with_known_test_expectations(fixture_config):
    fixture = load_fixture(fixture_config)
    assert set(fixture.passages) == {"p_fixture_1", "p_fixture_2", "p_fixture_3"}
    assert {qid: row["split"] for qid, row in fixture.queries.items()} == {
        "q_fixture_1": "dev", "q_fixture_2": "test",
    }
    assert fixture.qrels["q_fixture_1", "p_fixture_1"] == 2
    assert fixture.qrels["q_fixture_1", "p_fixture_2"] == 0
    assert fixture.qrels["q_fixture_1", "p_fixture_3"] == 1
    assert ("q_fixture_2", "p_fixture_1") not in fixture.qrels


def test_fixture_rejects_changed_bytes(fixture_config, tmp_path):
    altered = tmp_path / fixture_config.corpus.name
    altered.write_bytes(fixture_config.corpus.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        load_fixture(replace(fixture_config, corpus=altered))


def test_benchmark_is_ineligible_for_fixture_loading():
    config = load_config(ROOT / "configs/benchmark.yaml")
    with pytest.raises(ValueError, match="configs/fixture.yaml"):
        load_fixture(config)


def test_config_rejects_duplicate_yaml_key(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("seed: 42\nseed: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unique mapping keys"):
        load_config(path)


def test_seed_and_run_directory(fixture_config, tmp_path):
    original = list(range(10))
    first, second = original.copy(), original.copy()
    seeded_random(fixture_config).shuffle(first)
    seeded_random(fixture_config).shuffle(second)
    assert first == second
    config = replace(fixture_config, output_root=tmp_path)
    start = create_run_directory(config)
    later = create_run_directory(config)
    assert start.is_dir() and later.is_dir()
    assert start != later
    assert start.name.endswith(config.sha256[:12])
