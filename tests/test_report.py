from __future__ import annotations

import json
import shutil
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from slate_scope.cli import main
from slate_scope.report import embed_json

REQUIRED_IDS = (
    "loss-chart",
    "dtype-chart",
    "tensor-filter",
    "tensor-table",
    "lens-layer",
    "lens-pos",
    "attn-head",
    "lens-topk",
    "attn-heatmap",
    "obs-alerts",
    "report-warnings",
    "slate-scope-data",
)


class _Page(HTMLParser):
    """Collects ids, data-tab values, script/link tags and the JSON payload script."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.ids: set[str] = set()
        self.tabs: list[str] = []
        self.scripts: list[dict[str, str | None]] = []
        self.links: list[dict[str, str | None]] = []
        self.script_text: dict[str, str] = {}
        self._current: str | None = None
        self._inner_script_tags = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if "id" in a and a["id"]:
            self.ids.add(a["id"])
        if "data-tab" in a and a["data-tab"]:
            self.tabs.append(a["data-tab"])
        if tag == "link":
            self.links.append(a)
        if tag == "script":
            if self._current is not None:
                self._inner_script_tags += 1
            self.scripts.append(a)
            self._current = a.get("id") or f"anon{len(self.scripts)}"
            self.script_text[self._current] = ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self.script_text[self._current] += data


def parse_page(html_text: str) -> _Page:
    page = _Page()
    page.feed(html_text)
    page.close()
    return page


def _strict_loads(text: str) -> Any:
    def bad(name: str) -> Any:
        raise AssertionError(f"non-finite constant {name}")

    return json.loads(text, parse_constant=bad)


def payload_of(html_text: str) -> dict[str, Any]:
    page = parse_page(html_text)
    return _strict_loads(page.script_text["slate-scope-data"])


def run_report(
    capsys: pytest.CaptureFixture[str], *argv: str | Path
) -> tuple[int, dict[str, Any] | None]:
    code = main(["report", "--json", *map(str, argv)])
    out = capsys.readouterr().out
    return code, (json.loads(out) if out.strip() else None)


@pytest.fixture(scope="module")
def full_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run = tmp_path_factory.mktemp("full") / "run"
    assert main(["toy", "train", "--out-dir", str(run), "--steps", "10"]) == 0
    assert main(["weights", str(run), "--stats", "--out", str(run / "weights.json")]) == 0
    assert main(["lens", str(run), "--prompt", "def ", "--out", str(run / "lens.json")]) == 0
    assert main(["obs", "--log", str(run / "train_log.jsonl"), "--out", str(run / "obs.json")]) == 0
    return run


@pytest.fixture
def run_copy(full_run: Path, tmp_path: Path) -> Path:
    dest = tmp_path / "run"
    shutil.copytree(full_run, dest)
    return dest


# ------------------------------------------------------------------ happy path


def test_full_run_dir_defaults_out_and_renders_everything(
    run_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, payload = run_report(capsys, "--run-dir", run_copy)
    assert code == 0 and payload is not None
    assert payload["out"] == str(run_copy / "report.html")
    assert payload["sections"] == ["overview", "weights", "lens", "obs"]
    assert payload["warnings"] == []
    text = (run_copy / "report.html").read_text(encoding="utf-8")
    page = parse_page(text)
    for ident in REQUIRED_IDS:
        assert ident in page.ids, ident
    assert page.tabs == ["overview", "weights", "lens", "obs"]
    for tab in ("overview", "weights", "lens", "obs"):
        assert f"tab-{tab}" in page.ids
    assert payload["schema_version"] == "1.0.0"


def test_lens_attention_present_in_full_run(run_copy: Path) -> None:
    lens = json.loads((run_copy / "lens.json").read_text(encoding="utf-8"))
    assert lens["attention"] is not None


def test_nested_out_creates_parents_and_json_does_not_overwrite_html(
    run_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "a" / "b" / "report.html"
    code, payload = run_report(capsys, "--run-dir", run_copy, "--out", out)
    assert code == 0 and payload is not None
    assert payload["out"] == str(out)
    assert payload["sections"] == ["overview", "weights", "lens", "obs"]
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert not (run_copy / "report.html").exists()


def test_human_output_without_json(
    run_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.html"
    assert main(["report", "--run-dir", str(run_copy), "--out", str(out)]) == 0
    assert capsys.readouterr().out.strip() == f"Wrote report to {out}"


def test_default_and_custom_title(run_copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_report(capsys, "--run-dir", run_copy)
    assert payload_of((run_copy / "report.html").read_text("utf-8"))["title"] == (
        "slate-scope Report"
    )
    run_report(capsys, "--run-dir", run_copy, "--title", "My <b>run</b>")
    text = (run_copy / "report.html").read_text("utf-8")
    assert payload_of(text)["title"] == "My <b>run</b>"
    assert "<title>My &lt;b&gt;run&lt;/b&gt;</title>" in text


# ------------------------------------------------------------------ input errors


def test_empty_title_rejected(run_copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, payload = run_report(capsys, "--run-dir", run_copy, "--title", "   ")
    assert code == 2 and payload is not None and payload["ok"] is False


def test_omitted_run_dir_and_out_exits_2(
    run_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, payload = run_report(capsys, "--obs", run_copy / "obs.json")
    assert code == 2 and payload is not None
    assert "--out is required" in payload["error"]


def test_empty_dir_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    code, _ = run_report(capsys, "--run-dir", empty)
    assert code == 2
    assert not (empty / "report.html").exists()


def test_missing_run_dir_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run_report(capsys, "--run-dir", tmp_path / "nope")
    assert code == 2


# ------------------------------------------------------------------ overrides


def test_explicit_obs_and_lens_override_run_dir(
    run_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    alt_log = tmp_path / "alt.jsonl"
    alt_log.write_text("\n".join(json.dumps({"step": i, "loss": 5.0 - i}) for i in range(4)) + "\n")
    alt_obs = tmp_path / "alt_obs.json"
    assert main(["obs", "--log", str(alt_log), "--out", str(alt_obs)]) == 0
    capsys.readouterr()
    lens = json.loads((run_copy / "lens.json").read_text("utf-8"))
    lens["prompt"] = "override prompt"
    alt_lens = tmp_path / "alt_lens.json"
    alt_lens.write_text(json.dumps(lens))

    code, _ = run_report(capsys, "--run-dir", run_copy, "--obs", alt_obs, "--lens", alt_lens)
    assert code == 0
    data = payload_of((run_copy / "report.html").read_text("utf-8"))
    assert data["lens"]["prompt"] == "override prompt"
    assert data["obs"]["train_metrics"]["steps"] == 4


@pytest.mark.parametrize("flag", ["--toy", "--weights", "--lens", "--obs"])
def test_explicit_missing_or_malformed_override_exits_2(
    flag: str, run_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = run_report(capsys, "--run-dir", run_copy, flag, tmp_path / "missing.json")
    assert code == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    code, _ = run_report(capsys, "--run-dir", run_copy, flag, bad)
    assert code == 2
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"schema_version": "9.9.9"}))
    code, _ = run_report(capsys, "--run-dir", run_copy, flag, wrong)
    assert code == 2


# ------------------------------------------------------------------ logs


def test_explicit_log_missing_or_without_valid_rows_exits_2(
    run_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = run_report(capsys, "--run-dir", run_copy, "--log", tmp_path / "missing.jsonl")
    assert code == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    code, _ = run_report(capsys, "--run-dir", run_copy, "--log", empty)
    assert code == 2
    junk = tmp_path / "junk.jsonl"
    junk.write_text("garbage\n{}\n[1]\n")
    code, _ = run_report(capsys, "--run-dir", run_copy, "--log", junk)
    assert code == 2


def test_explicit_mixed_log_succeeds_with_warnings_and_sanitized_payload(
    run_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "mixed.jsonl"
    log.write_text(
        '{"step": 0, "loss": 3.0, "grad_norm": 1.5}\n'
        "not json\n"
        '{"step": 1, "loss": NaN, "grad_norm": Infinity}\n'
        '{"step": 2, "loss": 1.0, "grad_norm": null}\n'
    )
    code, payload = run_report(capsys, "--run-dir", run_copy, "--log", log)
    assert code == 0 and payload is not None
    assert "log_malformed_lines:1" in payload["warnings"]
    assert "log_nonfinite_values:2" in payload["warnings"]
    data = payload_of((run_copy / "report.html").read_text("utf-8"))
    steps = {s["step"]: s for s in data["train_steps"]}
    assert steps[1]["loss"] is None and steps[1]["grad_norm"] is None
    assert steps[2]["grad_norm"] is None


def test_auto_log_without_valid_rows_is_skipped_with_warning(
    run_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (run_copy / "train_log.jsonl").write_text("garbage\n")
    code, payload = run_report(capsys, "--run-dir", run_copy)
    assert code == 0 and payload is not None
    assert "skipped_invalid_auto_log:train_log.jsonl" in payload["warnings"]
    data = payload_of((run_copy / "report.html").read_text("utf-8"))
    assert data["train_steps"] == []
    assert "overview" in payload["sections"]  # toy summary still present


def test_raw_nan_in_auto_log_is_sanitized(
    run_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (run_copy / "train_log.jsonl").write_text(
        '{"step": 0, "loss": NaN}\n{"step": 1, "loss": 2.0, "grad_norm": NaN}\n'
    )
    code, payload = run_report(capsys, "--run-dir", run_copy)
    assert code == 0 and payload is not None
    assert "log_nonfinite_values:2" in payload["warnings"]
    text = (run_copy / "report.html").read_text("utf-8")
    assert "NaN" not in parse_page(text).script_text["slate-scope-data"]
    payload_of(text)


# ------------------------------------------------------------------ partial runs


def test_partial_run_dir_renders_not_provided(
    run_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (run_copy / "obs.json").unlink()
    (run_copy / "weights.json").write_text("{broken")
    lens = json.loads((run_copy / "lens.json").read_text("utf-8"))
    lens["attention"] = None
    (run_copy / "lens.json").write_text(json.dumps(lens))
    (run_copy / "train_log.jsonl").write_text(
        '{"step": 0, "loss": 2.0}\n{"step": 1, "loss": 1.5, "grad_norm": null}\n'
    )
    code, payload = run_report(capsys, "--run-dir", run_copy)
    assert code == 0 and payload is not None
    assert payload["sections"] == ["overview", "lens"]
    assert "skipped_invalid_auto_sidecar:weights.json" in payload["warnings"]
    text = (run_copy / "report.html").read_text("utf-8")
    page = parse_page(text)
    assert text.count('<p class="not-provided">Not provided</p>') == 2  # weights + obs
    assert "dtype-chart" not in page.ids and "obs-alerts" not in page.ids
    assert "lens-layer" in page.ids
    assert "skipped_invalid_auto_sidecar:weights.json" in text
    data = payload_of(text)
    assert data["lens"]["attention"] is None
    assert data["obs"] is None and data["weights"] is None
    assert data["train_steps"][1]["grad_norm"] is None


def test_only_log_is_enough(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "l.jsonl"
    log.write_text('{"step": 0, "loss": 1.0}\n')
    out = tmp_path / "o.html"
    code, payload = run_report(capsys, "--log", log, "--out", out)
    assert code == 0 and payload is not None
    assert payload["sections"] == ["overview"]


# ------------------------------------------------------------------ safety


def test_script_payload_is_html_safe_and_page_offline(
    run_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evil = "<!--<script>alert(1)</script>-->&</script>"
    lens = json.loads((run_copy / "lens.json").read_text("utf-8"))
    lens["prompt"] = evil
    lens["model_id"] = evil
    (run_copy / "lens.json").write_text(json.dumps(lens))
    weights = json.loads((run_copy / "weights.json").read_text("utf-8"))
    weights["tensors"][0]["name"] = evil
    (run_copy / "weights.json").write_text(json.dumps(weights))
    code, _ = run_report(capsys, "--run-dir", run_copy, "--title", evil)
    assert code == 0

    text = (run_copy / "report.html").read_text("utf-8")
    page = parse_page(text)
    raw = page.script_text["slate-scope-data"]
    assert "<" not in raw and ">" not in raw and "&" not in raw
    assert page._inner_script_tags == 0  # pyright: ignore[reportPrivateUsage]
    assert len(page.scripts) == 2
    data = _strict_loads(raw)
    assert data["lens"]["prompt"] == evil
    assert data["weights"]["tensors"][0]["name"] == evil
    assert data["title"] == evil
    # no <script> or <style> element sneaks into the page from the title either
    assert text.count("<script") == 2

    assert "http://" not in text and "https://" not in text
    for s in page.scripts:
        assert not s.get("src")
    assert page.links == []
    code_js = page.script_text["anon2"]
    assert "innerHTML" not in code_js and "outerHTML" not in code_js
    assert "insertAdjacentHTML" not in code_js and "document.write" not in code_js
    assert "layerIndex === 0" in code_js
    assert "No attention map for embedding layer" in code_js
    assert "attention[layerIndex - 1][headIndex]" in code_js
    assert "createElementNS" in code_js and "textContent" in code_js
    assert 'String(query ?? "").trim().toLowerCase()' in code_js


def test_embed_json_roundtrip_and_no_nonfinite(run_copy: Path) -> None:
    from slate_scope.report import build_report

    report = build_report(
        run_dir=run_copy, toy=None, log=None, weights=None, lens=None, obs=None, title=None
    )
    embedded = embed_json(report)
    assert "<" not in embedded and ">" not in embedded and "&" not in embedded
    assert _strict_loads(embedded) == report.to_dict()
