"""End-to-end: the 101-E01 walkthrough produces five consistent artifacts."""

from __future__ import annotations

import html.parser
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
WALKTHROUGH = ROOT / "examples" / "101_e01_walkthrough.py"


class _DataScript(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_data = False
        self.text = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script" and ("id", "slate-scope-data") in attrs:
            self._in_data = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_data = False

    def handle_data(self, data: str) -> None:
        if self._in_data:
            self.text += data


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("e01") / "run"
    proc = subprocess.run(
        [sys.executable, str(WALKTHROUGH), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return out


def test_all_outputs_exist(run_dir: Path) -> None:
    for name in (
        "model.safetensors",
        "config.json",
        "vocab.json",
        "train_log.jsonl",
        "toy_summary.json",
        "weights.json",
        "lens.json",
        "obs.json",
        "report.html",
    ):
        assert (run_dir / name).stat().st_size > 0, name


def test_summary_weights_obs_agree(run_dir: Path) -> None:
    toy = _load(run_dir / "toy_summary.json")
    weights = _load(run_dir / "weights.json")
    obs = _load(run_dir / "obs.json")
    assert toy["steps"] == 120
    assert toy["parameter_count"] == weights["parameter_count"]
    assert toy["final_loss"] == obs["train_metrics"]["final_loss"]


def test_report_embeds_same_values(run_dir: Path) -> None:
    parser = _DataScript()
    parser.feed((run_dir / "report.html").read_text(encoding="utf-8"))
    embedded = json.loads(parser.text)
    toy = _load(run_dir / "toy_summary.json")
    weights = _load(run_dir / "weights.json")
    obs = _load(run_dir / "obs.json")
    lens = _load(run_dir / "lens.json")
    assert embedded["toy"] == toy
    assert embedded["weights"] == weights
    assert embedded["obs"] == obs
    assert embedded["lens"] == lens
    assert embedded["toy"]["parameter_count"] == embedded["weights"]["parameter_count"]
    assert embedded["toy"]["final_loss"] == embedded["obs"]["train_metrics"]["final_loss"]


def test_walkthrough_is_deterministic(run_dir: Path, tmp_path: Path) -> None:
    second = tmp_path / "again"
    proc = subprocess.run(
        [sys.executable, str(WALKTHROUGH), "--out", str(second)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    a = _load(run_dir / "toy_summary.json")
    b = _load(second / "toy_summary.json")
    assert a["parameter_count"] == b["parameter_count"]
    assert a["final_loss"] == b["final_loss"]
