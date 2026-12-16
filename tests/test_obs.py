from __future__ import annotations

import json
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from slate_scope.cli import main
from slate_scope.obs import _safe_sum  # pyright: ignore[reportPrivateUsage]
from slate_scope.schema import ObsAlert, ObsSummary, parse_train_log

# ------------------------------------------------------------------ helpers


def write_log(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def loss_rows(losses: list[float], **extra: float) -> list[str]:
    return [json.dumps({"step": i, "loss": v, **extra}) for i, v in enumerate(losses)]


def run_obs(
    capsys: pytest.CaptureFixture[str], *argv: str | Path
) -> tuple[int, dict[str, Any]]:
    code = main(["obs", "--json", *map(str, argv)])
    out = capsys.readouterr().out
    return code, json.loads(out)


def codes(payload: dict[str, Any]) -> list[str]:
    return [a["code"] for a in payload["alerts"]]


def alerts_of(payload: dict[str, Any], code: str) -> list[dict[str, Any]]:
    return [a for a in payload["alerts"] if a["code"] == code]


def write_metrics(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ train log


def test_basic_log_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(tmp_path / "t.jsonl", loss_rows([3.0, 2.0, 1.0]))
    code, p = run_obs(capsys, "--log", log)
    assert code == 0
    tm = p["train_metrics"]
    assert tm["steps"] == 3 and tm["valid_records"] == 3
    assert (tm["initial_loss"], tm["final_loss"], tm["min_loss"]) == (3.0, 1.0, 1.0)
    assert p["server_metrics"] is None and p["probe"] is None
    ObsSummary.from_dict(p)


def test_nonfinite_raw_and_null(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(
        tmp_path / "t.jsonl",
        [
            '{"step": 0, "loss": 2.0}',
            '{"step": 1, "loss": NaN, "grad_norm": Infinity}',
            '{"step": 2, "loss": null}',
            '{"step": 3, "loss": 1.0}',
        ],
    )
    parsed = parse_train_log(log)
    assert [r.loss for r in parsed.rows] == [2.0, None, None, 1.0]
    code, p = run_obs(capsys, "--log", log)
    assert code == 0
    assert p["train_metrics"]["valid_records"] == 4
    assert p["train_metrics"]["finite_loss_records"] == 2
    nan_alerts = alerts_of(p, "NAN_OR_INF")
    assert len(nan_alerts) == 3
    assert all(a["severity"] == "critical" and a["source"] == "train_log" for a in nan_alerts)


def test_all_nonfinite_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(
        tmp_path / "t.jsonl",
        ['{"step": 0, "loss": NaN}', '{"step": 1, "loss": Infinity}', '{"step": 2, "loss": null}'],
    )
    code, p = run_obs(capsys, "--log", log)
    assert code == 0
    tm = p["train_metrics"]
    assert tm["final_loss"] is None and tm["initial_loss"] is None and tm["min_loss"] is None
    assert tm["finite_loss_records"] == 0 and tm["valid_records"] == 3
    assert "LOSS_SPIKE" not in codes(p) and "LOSS_PLATEAU" not in codes(p)


def test_grad_explosion(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(
        tmp_path / "t.jsonl",
        [
            '{"step": 0, "loss": 1.0, "grad_norm": 10.0}',
            '{"step": 1, "loss": 1.0, "grad_norm": 10.5}',
        ],
    )
    code, p = run_obs(capsys, "--log", log)
    assert code == 0
    ge = alerts_of(p, "GRAD_EXPLOSION")
    assert len(ge) == 1 and ge[0]["step_or_metric"] == 1 and ge[0]["severity"] == "warning"
    assert p["train_metrics"]["max_grad_norm"] == 10.5
    code, p = run_obs(capsys, "--log", log, "--max-grad-norm", "11")
    assert code == 0 and "GRAD_EXPLOSION" not in codes(p)


def test_loss_spike_even_median(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # prev window of 10: five 1.0 and five 2.0 -> median 1.5 -> threshold 2.25
    window = [1.0] * 5 + [2.0] * 5
    log = write_log(tmp_path / "t.jsonl", loss_rows([*window, 2.2, 2.3]))
    code, p = run_obs(capsys, "--log", log)
    assert code == 0
    spikes = alerts_of(p, "LOSS_SPIKE")
    # step 10: 2.2 <= 2.25 -> no spike; step 11 window median now 2.0 -> 2.3 < 3.0
    assert spikes == []
    log2 = write_log(tmp_path / "t2.jsonl", loss_rows([*window, 2.26]))
    _, p2 = run_obs(capsys, "--log", log2)
    spikes2 = alerts_of(p2, "LOSS_SPIKE")
    assert len(spikes2) == 1 and spikes2[0]["step_or_metric"] == 10
    assert spikes2[0]["severity"] == "warning"


def test_no_spike_before_ten_finite(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(tmp_path / "t.jsonl", loss_rows([1.0] * 9 + [100.0]))
    _, p = run_obs(capsys, "--log", log)
    assert "LOSS_SPIKE" not in codes(p)


def test_loss_plateau_flat_and_diverging(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flat_losses = [1.0 + 0.0001 * (i % 2) for i in range(25)]
    flat = write_log(tmp_path / "flat.jsonl", loss_rows(flat_losses))
    _, p = run_obs(capsys, "--log", flat)
    plateau = alerts_of(p, "LOSS_PLATEAU")
    assert len(plateau) == 1 and plateau[0]["severity"] == "info"
    rising = write_log(tmp_path / "rise.jsonl", loss_rows([1.0 + 0.1 * i for i in range(25)]))
    _, p = run_obs(capsys, "--log", rising)
    assert "LOSS_PLATEAU" not in codes(p)
    short = write_log(tmp_path / "short.jsonl", loss_rows([1.0] * 19))
    _, p = run_obs(capsys, "--log", short)
    assert "LOSS_PLATEAU" not in codes(p)


def test_distinct_vs_duplicate_steps_and_malformed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = write_log(
        tmp_path / "t.jsonl",
        [
            '{"step": 0, "loss": 2.0}',
            '{"step": 0, "loss": 1.9}',
            "not json",
            '{"step": 1, "loss": "bad"}',
            '{"step": 1, "loss": 1.5}',
        ],
    )
    code, p = run_obs(capsys, "--log", log)
    assert code == 0
    tm = p["train_metrics"]
    assert tm["steps"] == 2 and tm["duplicate_steps"] == 1 and tm["valid_records"] == 3
    assert tm["malformed_lines"] == 2


@pytest.mark.parametrize("content", ["", "\n\n", "garbage\nmore garbage\n"])
def test_empty_or_zero_valid_log_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    log = tmp_path / "t.jsonl"
    log.write_text(content)
    code, p = run_obs(capsys, "--log", log)
    assert code == 2 and p["ok"] is False


def test_missing_log_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run_obs(capsys, "--log", tmp_path / "nope.jsonl")
    assert code == 2


# ------------------------------------------------------------------ CLI validation


def test_missing_source_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run_obs(capsys)
    assert code == 2


def test_conflicting_metrics_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = write_metrics(tmp_path / "m.prom", "")
    code, _ = run_obs(capsys, "--metrics-file", m, "--metrics-url", "http://localhost:1/metrics")
    assert code == 2


def test_prev_without_metrics_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(tmp_path / "t.jsonl", loss_rows([1.0]))
    m = write_metrics(tmp_path / "m.prom", "")
    code, _ = run_obs(capsys, "--log", log, "--prev-metrics-file", m)
    assert code == 2


def test_probe_requires_model(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_obs(capsys, "--probe-url", "http://localhost:1")[0] == 2
    assert run_obs(capsys, "--probe-url", "http://localhost:1", "--model", "")[0] == 2


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--elapsed-s", "nan"),
        ("--elapsed-s", "inf"),
        ("--elapsed-s", "0"),
        ("--elapsed-s", "-1"),
        ("--timeout", "nan"),
        ("--timeout", "0"),
        ("--max-tokens", "0"),
        ("--max-grad-norm", "nan"),
        ("--max-grad-norm", "0"),
    ],
)
def test_bad_numeric_options_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    log = write_log(tmp_path / "t.jsonl", loss_rows([1.0]))
    m = write_metrics(tmp_path / "m.prom", "")
    code = main(["obs", "--log", str(log), "--metrics-file", str(m), flag, value])
    capsys.readouterr()
    assert code == 2


def test_human_output_exit_0(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(tmp_path / "t.jsonl", loss_rows([1.0, 0.5]))
    assert main(["obs", "--log", str(log)]) == 0
    assert "obs" in capsys.readouterr().out


# ------------------------------------------------------------------ Prometheus


PROM_BASIC = """\
# HELP llamacpp:tokens_predicted_total predicted
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 120 1700000000
llamacpp:prompt_tokens_total 50
llamacpp:requests_processing 2
llamacpp:requests_deferred 1
llamacpp:kv_cache_usage_ratio 0.95

llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 7
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 3
local_pool_inflight{model="m1",endpoint="http://node-a:11434"} 2
local_pool_inflight{model="m2",endpoint="http://node-a:11434"} 1
local_pool_inflight{model="m1",endpoint="http://node-b:11434"} 4
local_pool_endpoint_cooling{model="m1",endpoint="http://node-a:11434"} 0
local_pool_endpoint_cooling{model="m2",endpoint="http://node-a:11434"} 1
local_pool_endpoint_cooling{model="m1",endpoint="http://node-b:11434"} 0
local_pool_last_ttfb_ms{model="m1",endpoint="http://node-a:11434"} 12.5
local_pool_last_ttfb_ms{model="m2",endpoint="http://node-a:11434"} 40
local_pool_last_ttfb_ms{model="m1",endpoint="http://node-b:11434"} 7
local_pool_slots_held{model="m1"} 2
local_pool_slots_max{model="m1"} 2
local_pool_slots_held{model="m2"} 1
local_pool_requests_total{model="m1",endpoint="http://node-a:11434",outcome="ok"} 10
local_pool_requests_total{model="m1",endpoint="http://node-a:11434",outcome="error"} 1
local_pool_overflow_total{model="m1",reason="busy"} 3
local_pool_overflow_total{model="m2",reason="busy"} 2
local_pool_guard_rejections_total{model="m1",reason="ctx"} 5
unrelated_metric{a="b"} 99
"""

EP_A = "http://node-a:11434"
EP_B = "http://node-b:11434"


def test_metrics_parse_and_aggregate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = write_metrics(tmp_path / "m.prom", PROM_BASIC)
    code, p = run_obs(capsys, "--metrics-file", m)
    assert code == 0
    sm = p["server_metrics"]
    assert sm["llamacpp_counters"] == {"tokens_predicted_total": 120.0, "prompt_tokens_total": 50.0}
    assert sm["llamacpp_gauges"]["requests_processing"] == 2.0
    assert sm["llamacpp_spec_decode_accepted_by_pos"] == {"0": 7.0, "1": 3.0}
    assert sm["llamacpp_rates"] == {}
    assert sm["local_pool_inflight_by_endpoint"] == {EP_A: 3.0, EP_B: 4.0}
    assert sm["local_pool_inflight_total"] == 7.0
    assert sm["local_pool_cooling_by_endpoint"] == {EP_A: True, EP_B: False}
    assert sm["local_pool_ttfb_ms_by_endpoint"] == {EP_A: 40.0, EP_B: 7.0}
    assert sm["local_pool_slots"] == {
        "m1": {"held": 2, "max": 2},
        "m2": {"held": 1, "max": 0},
    }
    reqs = {(r["model"], r["endpoint"], r["outcome"]): r for r in sm["local_pool_requests"]}
    assert reqs[("m1", EP_A, "ok")]["count"] == 10.0
    assert reqs[("m1", EP_A, "ok")]["delta_rate"] is None
    assert sm["local_pool_overflow_total"] == 5.0
    assert sm["local_pool_guard_rejections_total"] == 5.0
    assert {"REQUESTS_DEFERRED", "SLOTS_SATURATED", "KV_CACHE_HIGH"} <= set(codes(p))
    saturated = alerts_of(p, "SLOTS_SATURATED")
    assert [a["step_or_metric"] for a in saturated] == ["m1"]
    assert all(a["source"] == "metrics" for a in p["alerts"])


def test_metrics_absent_totals_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = write_metrics(tmp_path / "m.prom", "llamacpp:requests_processing 0\n")
    code, p = run_obs(capsys, "--metrics-file", m)
    sm = p["server_metrics"]
    assert code == 0
    assert sm["local_pool_inflight_total"] is None
    assert sm["local_pool_overflow_total"] is None
    assert sm["local_pool_guard_rejections_total"] is None
    assert p["alerts"] == []


def test_label_escapes_and_timestamp(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = write_metrics(
        tmp_path / "m.prom",
        'local_pool_inflight{model="a\\"b\\\\c\\nd",endpoint="e",} 1 123\n',
    )
    code, p = run_obs(capsys, "--metrics-file", m)
    assert code == 0
    assert p["server_metrics"]["local_pool_inflight_by_endpoint"] == {"e": 1.0}


def test_nonfinite_metric_value_sanitized(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m = write_metrics(
        tmp_path / "m.prom",
        "llamacpp:requests_processing NaN\nllamacpp:requests_deferred +Inf\n"
        "llamacpp:n_tokens_max -Inf\nllamacpp:n_decode_total 4\n",
    )
    code, p = run_obs(capsys, "--metrics-file", m)
    assert code == 0
    assert len(alerts_of(p, "NONFINITE_METRIC")) == 3
    assert p["server_metrics"]["llamacpp_gauges"] == {}
    assert p["server_metrics"]["llamacpp_counters"] == {"n_decode_total": 4.0}


def test_sum_overflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = write_metrics(
        tmp_path / "m.prom",
        'local_pool_inflight{model="a",endpoint="e1"} 1e308\n'
        'local_pool_inflight{model="b",endpoint="e1"} 1e308\n'
        'local_pool_inflight{model="a",endpoint="e2"} 2\n'
        'local_pool_overflow_total{model="a",reason="x"} 1e308\n'
        'local_pool_overflow_total{model="b",reason="y"} 1e308\n'
        'local_pool_guard_rejections_total{model="a",reason="x"} 1e308\n'
        'local_pool_guard_rejections_total{model="b",reason="y"} 1e308\n',
    )
    code, p = run_obs(capsys, "--metrics-file", m)
    assert code == 0
    sm = p["server_metrics"]
    assert sm["local_pool_inflight_by_endpoint"] == {"e2": 2.0}
    assert sm["local_pool_inflight_total"] is None
    assert sm["local_pool_overflow_total"] is None
    assert sm["local_pool_guard_rejections_total"] is None
    assert len(alerts_of(p, "NONFINITE_METRIC")) >= 4


def test_safe_sum_unit() -> None:
    alerts: list[ObsAlert] = []
    assert _safe_sum([1.0, 2.0], metric_name="x", alerts=alerts) == 3.0
    assert alerts == []
    assert _safe_sum([1e308, 1e308], metric_name="x", alerts=alerts) is None
    assert alerts[0].code == "NONFINITE_METRIC" and alerts[0].step_or_metric == "x"


@pytest.mark.parametrize(
    "text",
    [
        "llamacpp:x\n",
        "llamacpp:x abc\n",
        "llamacpp:x 1_0\n",
        'llamacpp:x{a="b" 1\n',
        "llamacpp:x{a=b} 1\n",
        'llamacpp:x{a="b\\q"} 1\n',
        "llamacpp:x 1 2 3\n",
        "llamacpp:x 1 notatimestamp\n",
        "9bad 1\n",
        'unrelated{a="b} 1\n',
    ],
)
def test_malformed_prometheus_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    m = write_metrics(tmp_path / "m.prom", text)
    code, _ = run_obs(capsys, "--metrics-file", m)
    assert code == 2


def test_missing_metrics_file_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_obs(capsys, "--metrics-file", tmp_path / "nope")[0] == 2


# ------------------------------------------------------------------ rates


def rate_files(
    tmp_path: Path, prev: str, curr: str
) -> tuple[Path, Path]:
    return write_metrics(tmp_path / "prev.prom", prev), write_metrics(tmp_path / "curr.prom", curr)


def test_rates_basic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev, curr = rate_files(
        tmp_path,
        "llamacpp:prompt_tokens_total 100\nllamacpp:prompt_seconds_total 1\n"
        "llamacpp:prompt_tokens_cached_total 100\n"
        "llamacpp:tokens_predicted_total 10\nllamacpp:tokens_predicted_seconds_total 1\n",
        "llamacpp:prompt_tokens_total 300\nllamacpp:prompt_seconds_total 3\n"
        "llamacpp:prompt_tokens_cached_total 300\n"
        "llamacpp:tokens_predicted_total 10\nllamacpp:tokens_predicted_seconds_total 2\n",
    )
    code, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    assert code == 0
    r = p["server_metrics"]["llamacpp_rates"]
    assert r["prompt_tok_per_s"] == 100.0
    assert r["decode_tok_per_s"] == 0.0  # delta_tok == 0, delta_sec > 0
    assert r["cache_hit_ratio"] == 0.5


def test_rate_zero_denominator_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev, curr = rate_files(
        tmp_path,
        "llamacpp:tokens_predicted_total 1\nllamacpp:tokens_predicted_seconds_total 1\n",
        "llamacpp:tokens_predicted_total 5\nllamacpp:tokens_predicted_seconds_total 1\n",
    )
    _, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    r = p["server_metrics"]["llamacpp_rates"]
    assert r["decode_tok_per_s"] is None
    assert "COUNTER_RESET" not in codes(p)


def test_missing_series_none_without_reset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prev, curr = rate_files(
        tmp_path, "llamacpp:n_decode_total 1\n", "llamacpp:tokens_predicted_total 5\n"
    )
    _, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    assert p["server_metrics"]["llamacpp_rates"] == {
        "prompt_tok_per_s": None,
        "decode_tok_per_s": None,
        "cache_hit_ratio": None,
    }
    assert p["alerts"] == []


def test_cache_ratio_asymmetric_reset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev, curr = rate_files(
        tmp_path,
        "llamacpp:prompt_tokens_total 10\nllamacpp:prompt_tokens_cached_total 0\n",
        "llamacpp:prompt_tokens_total 8\nllamacpp:prompt_tokens_cached_total 3\n",
    )
    _, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    assert p["server_metrics"]["llamacpp_rates"]["cache_hit_ratio"] is None
    resets = alerts_of(p, "COUNTER_RESET")
    assert resets and resets[0]["severity"] == "info"


def test_cache_ratio_scale_normalized(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev, curr = rate_files(
        tmp_path,
        "llamacpp:prompt_tokens_total 0\nllamacpp:prompt_tokens_cached_total 0\n",
        "llamacpp:prompt_tokens_total 1e308\nllamacpp:prompt_tokens_cached_total 1e308\n",
    )
    _, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    assert p["server_metrics"]["llamacpp_rates"]["cache_hit_ratio"] == 0.5


def test_cache_ratio_all_zero_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    same = "llamacpp:prompt_tokens_total 4\nllamacpp:prompt_tokens_cached_total 4\n"
    prev, curr = rate_files(tmp_path, same, same)
    _, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    assert p["server_metrics"]["llamacpp_rates"]["cache_hit_ratio"] is None


REQ_PREV = 'local_pool_requests_total{model="m",endpoint="e",outcome="ok"} 10\n'


def test_request_delta_rate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    curr_text = 'local_pool_requests_total{model="m",endpoint="e",outcome="ok"} 30\n'
    prev, curr = rate_files(tmp_path, REQ_PREV, curr_text)
    _, p = run_obs(
        capsys, "--metrics-file", curr, "--prev-metrics-file", prev, "--elapsed-s", "10"
    )
    assert p["server_metrics"]["local_pool_requests"][0]["delta_rate"] == 2.0
    _, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    assert p["server_metrics"]["local_pool_requests"][0]["delta_rate"] is None
    assert p["server_metrics"]["local_pool_requests"][0]["count"] == 30.0


def test_request_counter_reset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    curr_text = 'local_pool_requests_total{model="m",endpoint="e",outcome="ok"} 3\n'
    prev, curr = rate_files(tmp_path, REQ_PREV, curr_text)
    _, p = run_obs(
        capsys, "--metrics-file", curr, "--prev-metrics-file", prev, "--elapsed-s", "10"
    )
    assert p["server_metrics"]["local_pool_requests"][0]["delta_rate"] is None
    assert "COUNTER_RESET" in codes(p)


def test_request_rate_overflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev, curr = rate_files(
        tmp_path,
        'local_pool_requests_total{model="m",endpoint="e",outcome="ok"} 0\n',
        'local_pool_requests_total{model="m",endpoint="e",outcome="ok"} 1e300\n',
    )
    code, p = run_obs(
        capsys, "--metrics-file", curr, "--prev-metrics-file", prev, "--elapsed-s", "1e-308"
    )
    assert code == 0
    assert p["server_metrics"]["local_pool_requests"][0]["delta_rate"] is None
    assert "NONFINITE_METRIC" in codes(p)


def test_llamacpp_rate_overflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev, curr = rate_files(
        tmp_path,
        "llamacpp:prompt_tokens_total 0\nllamacpp:prompt_seconds_total 0\n",
        "llamacpp:prompt_tokens_total 1e308\nllamacpp:prompt_seconds_total 1e-308\n",
    )
    code, p = run_obs(capsys, "--metrics-file", curr, "--prev-metrics-file", prev)
    assert code == 0
    assert p["server_metrics"]["llamacpp_rates"]["prompt_tok_per_s"] is None
    assert "NONFINITE_METRIC" in codes(p)


# ------------------------------------------------------------------ HTTP mocks


class _State:
    def __init__(self) -> None:
        self.metrics_body = b""
        self.chat_response: bytes = b"{}"
        self.chat_delay = 0.0
        self.chat_status = 200
        self.requests: list[dict[str, Any]] = []


@contextmanager
def mock_server(state: _State) -> Generator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/metrics":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(state.metrics_body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            state.requests.append({"path": self.path, "body": json.loads(raw)})
            if state.chat_delay:
                time.sleep(state.chat_delay)
            try:
                self.send_response(state.chat_status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(state.chat_response)
            except OSError:
                pass

    server = ThreadingHTTPServer(("localhost", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://localhost:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def chat_json(**over: Any) -> bytes:
    doc: dict[str, Any] = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "ok"},
                "logprobs": {
                    "content": [
                        {
                            "token": "ok",
                            "logprob": -0.1,
                            "top_logprobs": [
                                {"token": "ok", "logprob": -0.1, "bytes": [111, 107]},
                                {"token": "OK", "logprob": -2.5, "bytes": None},
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {"completion_tokens": 4},
    }
    doc.update(over)
    return json.dumps(doc).encode()


def test_metrics_url(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.metrics_body = b"llamacpp:requests_processing 3\n"
    with mock_server(st) as base:
        code, p = run_obs(capsys, "--metrics-url", f"{base}/metrics")
        assert code == 0
        assert p["server_metrics"]["llamacpp_gauges"] == {"requests_processing": 3.0}
        code, _ = run_obs(capsys, "--metrics-url", f"{base}/missing")
        assert code == 2
    code, _ = run_obs(capsys, "--metrics-url", "file:///etc/passwd")
    assert code == 2


def test_probe_success(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.chat_response = chat_json()
    with mock_server(st) as base:
        code, p = run_obs(
            capsys, "--probe-url", base + "/", "--model", "toy", "--max-tokens", "7"
        )
    assert code == 0
    assert st.requests[0]["path"] == "/v1/chat/completions"
    assert st.requests[0]["body"] == {
        "model": "toy",
        "messages": [{"role": "user", "content": "Reply with one word: ok."}],
        "stream": False,
        "max_tokens": 7,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 5,
    }
    pr = p["probe"]
    assert pr["url"] == base + "/v1/chat/completions" and pr["response_text"] == "ok"
    assert pr["wall_ms"] > 0 and pr["completion_tokens"] == 4
    assert pr["tok_per_s"] == round(4 / (pr["wall_ms"] / 1000.0), 4)
    tops = pr["logprobs"][0]["top_logprobs"]
    assert tops[0]["bytes"] == [111, 107] and tops[1]["bytes"] is None
    assert p["alerts"] == []
    ObsSummary.from_dict(p)


def test_probe_custom_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.chat_response = chat_json()
    with mock_server(st) as base:
        code, _ = run_obs(capsys, "--probe-url", base, "--model", "m", "--prompt", "hi there")
    assert code == 0
    assert st.requests[0]["body"]["messages"][0]["content"] == "hi there"


def test_probe_nonfinite_logprob(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.chat_response = (
        b'{"choices":[{"message":{"content":"ok"},"logprobs":{"content":[{"token":"ok",'
        b'"logprob":NaN,"top_logprobs":[{"token":"ok","logprob":-Infinity}]}]}}],'
        b'"usage":{"completion_tokens":1}}'
    )
    with mock_server(st) as base:
        code, p = run_obs(capsys, "--probe-url", base, "--model", "m")
    assert code == 0
    lp = p["probe"]["logprobs"][0]
    assert lp["logprob"] is None and lp["top_logprobs"][0]["logprob"] is None
    nl = alerts_of(p, "NONFINITE_LOGPROB")
    assert len(nl) == 2 and all(a["source"] == "probe" for a in nl)


def test_probe_no_logprobs_has_usage(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.chat_response = json.dumps(
        {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 2}}
    ).encode()
    with mock_server(st) as base:
        code, p = run_obs(capsys, "--probe-url", base, "--model", "m")
    assert code == 0
    assert codes(p) == ["NO_LOGPROBS"]
    assert p["probe"]["logprobs"] is None and p["probe"]["completion_tokens"] == 2


def test_probe_no_usage_no_logprobs(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.chat_response = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
    with mock_server(st) as base:
        code, p = run_obs(capsys, "--probe-url", base, "--model", "m")
    assert code == 0
    assert set(codes(p)) == {"NO_LOGPROBS", "NO_TOKEN_USAGE"}
    assert p["probe"]["completion_tokens"] is None and p["probe"]["tok_per_s"] is None


def test_probe_usage_fallback_to_logprob_count(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    doc = json.loads(chat_json())
    del doc["usage"]
    st.chat_response = json.dumps(doc).encode()
    with mock_server(st) as base:
        code, p = run_obs(capsys, "--probe-url", base, "--model", "m")
    assert code == 0
    assert p["probe"]["completion_tokens"] == 1
    assert "NO_TOKEN_USAGE" in codes(p)


@pytest.mark.parametrize(
    "response",
    [
        {"choices": [{"message": {"content": "ok"}, "logprobs": "bad"}]},
        {"choices": [{"message": {"content": "ok"}, "logprobs": {"content": "bad"}}]},
        {"choices": [{"message": {"content": "ok"}, "logprobs": {"content": [1]}}]},
        {"choices": [{"message": {"content": "ok"}, "logprobs": {"content": [{"logprob": 0}]}}]},
        {
            "choices": [
                {
                    "message": {"content": "ok"},
                    "logprobs": {"content": [{"token": "a", "top_logprobs": [{"logprob": 1}]}]},
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {"content": "ok"},
                    "logprobs": {
                        "content": [
                            {"token": "a", "top_logprobs": [{"token": "a", "bytes": ["x"]}]}
                        ]
                    },
                }
            ]
        },
        {"choices": [{"message": {"content": None}}]},
        {"choices": []},
        [],
    ],
)
def test_probe_malformed_exit_2(capsys: pytest.CaptureFixture[str], response: Any) -> None:
    st = _State()
    st.chat_response = json.dumps(response).encode()
    with mock_server(st) as base:
        code, _ = run_obs(capsys, "--probe-url", base, "--model", "m")
    assert code == 2


def test_probe_http_error_and_bad_json(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.chat_status = 500
    with mock_server(st) as base:
        assert run_obs(capsys, "--probe-url", base, "--model", "m")[0] == 2
    st2 = _State()
    st2.chat_response = b"not json"
    with mock_server(st2) as base:
        assert run_obs(capsys, "--probe-url", base, "--model", "m")[0] == 2


def test_probe_timeout_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    st.chat_response = chat_json()
    st.chat_delay = 1.0
    with mock_server(st) as base:
        code, _ = run_obs(capsys, "--probe-url", base, "--model", "m", "--timeout", "0.2")
    assert code == 2


def test_probe_connection_refused_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    st = _State()
    with mock_server(st) as base:
        pass  # server closed on exit
    assert run_obs(capsys, "--probe-url", base, "--model", "m")[0] == 2


def test_combined_run_writes_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = write_log(tmp_path / "t.jsonl", loss_rows([2.0, 1.0]))
    m = write_metrics(tmp_path / "m.prom", PROM_BASIC)
    out = tmp_path / "obs.json"
    code, p = run_obs(capsys, "--log", log, "--metrics-file", m, "--out", out)
    assert code == 0
    assert json.loads(out.read_text()) == p
    assert p["train_metrics"] is not None and p["server_metrics"] is not None
