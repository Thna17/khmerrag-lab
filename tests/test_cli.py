from pathlib import Path

import pytest

from khmerrag.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("args", "text"), [
    ([], "KhmerRAG Lab"),
    (["ingest"], "--offline"),
    (["validate"], "--config"),
    (["build"], "--system"),
    (["search"], "--top-k"),
    (["pool"], "--split"),
    (["evaluate"], "--split"),
    (["profile"], "--system"),
    (["report"], "--config"),
])
def test_help(args, text, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([*args, "--help"])
    assert exit_info.value.code == 0
    assert text in capsys.readouterr().out


def test_validate_cli(capsys):
    assert main(["validate", "--config", str(ROOT / "configs/fixture.yaml")]) == 0
    assert "Synthetic fixture: 3 passages, 2 queries, 5 test-only judgments." in capsys.readouterr().out


def test_evaluation_stops_at_phase_boundary(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["evaluate", "--config", str(ROOT / "configs/benchmark.yaml"), "--split", "dev"])
    assert exit_info.value.code == 2
    assert "See Phase 6 in SPEC.md" in capsys.readouterr().err
