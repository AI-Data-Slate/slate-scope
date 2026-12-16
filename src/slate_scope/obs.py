"""Observability: training-log health, ``llama-server`` / ``local-pool`` metrics, live probe."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from slate_scope.schema import (
    ObsAlert,
    ObsSummary,
    ProbeLogprobToken,
    ProbeResult,
    ProbeTopLogprob,
    RequestSeriesCount,
    ScopeInputError,
    ServerMetrics,
    SlotUsage,
    TrainObsMetrics,
    parse_train_log,
)

DEFAULT_MAX_GRAD_NORM = 10.0
DEFAULT_PROMPT = "Reply with one word: ok."
DEFAULT_MAX_TOKENS = 32
DEFAULT_TIMEOUT_S = 5.0
SPIKE_WINDOW = 10
SPIKE_FACTOR = 1.5
PLATEAU_WINDOW = 20
PLATEAU_REL_CHANGE = 0.005
KV_CACHE_HIGH_RATIO = 0.90
MAX_HTTP_BYTES = 32 * 1024 * 1024
LLAMACPP_PREFIX = "llamacpp:"
SPEC_POS_METRIC = "spec_decode_num_accepted_tokens_per_pos_total"

_NAME_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_LABEL_NAME_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_NUMBER_RE = re.compile(
    r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[iI]nf(?:inity)?|[nN]a[nN])"
)
_TIMESTAMP_RE = re.compile(r"-?\d+")
_WS = " \t"


# --------------------------------------------------------------------------------------
# Alert + arithmetic helpers
# --------------------------------------------------------------------------------------


def _alert(
    code: str,
    severity: str,
    source: str,
    message: str,
    step_or_metric: str | int | None = None,
    value: float | None = None,
) -> ObsAlert:
    if value is not None and not math.isfinite(value):
        value = None
    return ObsAlert(
        code=code,
        severity=severity,
        source=source,
        message=message,
        step_or_metric=step_or_metric,
        value=value,
    )


def _nonfinite(source: str, metric: str, message: str, alerts: list[ObsAlert]) -> None:
    alerts.append(_alert("NONFINITE_METRIC", "warning", source, message, metric))


def _safe_sum(
    values: Iterable[float],
    *,
    metric_name: str,
    alerts: list[ObsAlert],
    source: str = "metrics",
) -> float | None:
    """``math.fsum`` that returns ``None`` (plus an alert) on overflow / non-finite totals."""
    try:
        total = math.fsum(values)
    except (OverflowError, ValueError):
        total = math.inf
    if not math.isfinite(total):
        _nonfinite(source, metric_name, f"aggregate of {metric_name} overflowed", alerts)
        return None
    return total


def _safe_div(
    num: float,
    den: float,
    *,
    metric_name: str,
    alerts: list[ObsAlert],
    source: str = "metrics",
) -> float | None:
    """``num / den`` with non-finite results replaced by ``None`` and an alert."""
    try:
        rate = num / den
    except (OverflowError, ZeroDivisionError):
        rate = math.inf
    if not math.isfinite(rate):
        _nonfinite(source, metric_name, f"derived value {metric_name} is not finite", alerts)
        return None
    return rate


# --------------------------------------------------------------------------------------
# Training log
# --------------------------------------------------------------------------------------


def analyze_train_log(
    path: Path, *, max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
) -> tuple[TrainObsMetrics, list[ObsAlert]]:
    try:
        parsed = parse_train_log(path)
    except FileNotFoundError as exc:
        raise ScopeInputError(f"train log not found: {path}") from exc
    except (OSError, UnicodeError) as exc:
        raise ScopeInputError(f"cannot read train log {path}: {exc}") from exc
    if not parsed.rows:
        raise ScopeInputError(f"train log {path} has no valid records")

    alerts: list[ObsAlert] = []
    for step, fld, _raw in parsed.nonfinite_events:
        alerts.append(
            _alert(
                "NAN_OR_INF",
                "critical",
                "train_log",
                f"non-finite {fld} at step {step}",
                step,
            )
        )

    finite: list[tuple[int, float]] = []
    grad_max: float | None = None
    for row in parsed.rows:
        if row.grad_norm is not None:
            if grad_max is None or row.grad_norm > grad_max:
                grad_max = row.grad_norm
            if row.grad_norm > max_grad_norm:
                alerts.append(
                    _alert(
                        "GRAD_EXPLOSION",
                        "warning",
                        "train_log",
                        f"grad_norm {row.grad_norm} exceeds {max_grad_norm} at step {row.step}",
                        row.step,
                        row.grad_norm,
                    )
                )
        if row.loss is not None:
            idx = len(finite)
            if idx >= SPIKE_WINDOW:
                med = statistics.median(v for _, v in finite[idx - SPIKE_WINDOW : idx])
                if row.loss > SPIKE_FACTOR * med:
                    alerts.append(
                        _alert(
                            "LOSS_SPIKE",
                            "warning",
                            "train_log",
                            f"loss {row.loss} exceeds {SPIKE_FACTOR}x trailing median {med}",
                            row.step,
                            row.loss,
                        )
                    )
            finite.append((row.step, row.loss))

    if len(finite) >= PLATEAU_WINDOW:
        window = [v for _, v in finite[-PLATEAU_WINDOW:]]
        change = abs(window[0] - window[-1]) / max(abs(window[0]), 1e-9)
        if change < PLATEAU_REL_CHANGE:
            alerts.append(
                _alert(
                    "LOSS_PLATEAU",
                    "info",
                    "train_log",
                    f"loss changed {change:.4%} over the last {PLATEAU_WINDOW} finite steps",
                    finite[-1][0],
                    window[-1],
                )
            )

    metrics = TrainObsMetrics(
        steps=parsed.distinct_steps,
        valid_records=len(parsed.rows),
        malformed_lines=parsed.malformed_lines,
        duplicate_steps=parsed.duplicate_steps,
        finite_loss_records=len(finite),
        initial_loss=finite[0][1] if finite else None,
        final_loss=finite[-1][1] if finite else None,
        min_loss=min(v for _, v in finite) if finite else None,
        max_grad_norm=grad_max,
    )
    return metrics, alerts


# --------------------------------------------------------------------------------------
# Prometheus text parser
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Sample:
    name: str
    labels: dict[str, str]
    value: float


@dataclass
class _Snapshot:
    samples: list[_Sample] = field(default_factory=lambda: list[_Sample]())


def _syntax(lineno: int, what: str) -> ScopeInputError:
    return ScopeInputError(f"malformed Prometheus text at line {lineno}: {what}")


def _parse_labels(line: str, pos: int, lineno: int) -> tuple[dict[str, str], int]:
    """Parse ``k="v",...}`` starting just after ``{``; returns labels and index after ``}``."""
    labels: dict[str, str] = {}
    n = len(line)
    while True:
        while pos < n and line[pos] in _WS:
            pos += 1
        if pos >= n:
            raise _syntax(lineno, "unterminated label set")
        if line[pos] == "}":
            return labels, pos + 1
        m = _LABEL_NAME_RE.match(line, pos)
        if m is None:
            raise _syntax(lineno, "invalid label name")
        key = m.group(0)
        pos = m.end()
        while pos < n and line[pos] in _WS:
            pos += 1
        if pos >= n or line[pos] != "=":
            raise _syntax(lineno, "expected '=' after label name")
        pos += 1
        while pos < n and line[pos] in _WS:
            pos += 1
        if pos >= n or line[pos] != '"':
            raise _syntax(lineno, "label value must be quoted")
        pos += 1
        chars: list[str] = []
        while True:
            if pos >= n:
                raise _syntax(lineno, "unterminated label value")
            ch = line[pos]
            if ch == '"':
                pos += 1
                break
            if ch == "\\":
                if pos + 1 >= n:
                    raise _syntax(lineno, "dangling escape in label value")
                esc = line[pos + 1]
                if esc == "\\":
                    chars.append("\\")
                elif esc == '"':
                    chars.append('"')
                elif esc == "n":
                    chars.append("\n")
                else:
                    raise _syntax(lineno, f"unsupported escape \\{esc}")
                pos += 2
                continue
            chars.append(ch)
            pos += 1
        if key in labels:
            raise _syntax(lineno, f"duplicate label {key!r}")
        labels[key] = "".join(chars)
        while pos < n and line[pos] in _WS:
            pos += 1
        if pos < n and line[pos] == ",":
            pos += 1
        elif pos < n and line[pos] != "}":
            raise _syntax(lineno, "expected ',' or '}' in label set")


def _parse_value(token: str, lineno: int) -> float:
    if _NUMBER_RE.fullmatch(token) is None:
        raise _syntax(lineno, f"unparseable sample value {token!r}")
    return float(token)  # overflow-sized literals become inf and are sanitized later


def _is_tracked(name: str) -> bool:
    return name.startswith(LLAMACPP_PREFIX) or name.startswith("local_pool_")


def parse_prometheus(text: str, alerts: list[ObsAlert]) -> _Snapshot:
    snap = _Snapshot()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _NAME_RE.match(line)
        if m is None:
            raise _syntax(lineno, "invalid metric name")
        name = m.group(0)
        pos = m.end()
        labels: dict[str, str] = {}
        if pos < len(line) and line[pos] == "{":
            labels, pos = _parse_labels(line, pos + 1, lineno)
        if pos >= len(line) or line[pos] not in _WS:
            raise _syntax(lineno, "expected whitespace before sample value")
        parts = line[pos:].split()
        if len(parts) not in (1, 2):
            raise _syntax(lineno, "expected 'value [timestamp]'")
        value = _parse_value(parts[0], lineno)
        if len(parts) == 2 and _TIMESTAMP_RE.fullmatch(parts[1]) is None:
            raise _syntax(lineno, f"invalid timestamp {parts[1]!r}")
        if not _is_tracked(name):
            continue
        if not math.isfinite(value):
            _nonfinite("metrics", name, f"non-finite sample value for {name}", alerts)
            continue
        snap.samples.append(_Sample(name=name, labels=labels, value=value))
    return snap


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------


def _llamacpp(
    snap: _Snapshot, alerts: list[ObsAlert]
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    gauges_raw: dict[str, list[float]] = {}
    counters_raw: dict[str, list[float]] = {}
    pos_raw: dict[str, list[float]] = {}
    for s in snap.samples:
        if not s.name.startswith(LLAMACPP_PREFIX):
            continue
        key = s.name[len(LLAMACPP_PREFIX) :]
        if key == SPEC_POS_METRIC:
            position = s.labels.get("position")
            if position is not None:
                pos_raw.setdefault(position, []).append(s.value)
        elif key.endswith("_total"):
            counters_raw.setdefault(key, []).append(s.value)
        else:
            gauges_raw.setdefault(key, []).append(s.value)

    def reduce(raw: dict[str, list[float]], prefix: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in sorted(raw):
            total = _safe_sum(raw[k], metric_name=f"{prefix}{k}", alerts=alerts)
            if total is not None:
                out[k] = total
        return out

    return (
        reduce(gauges_raw, LLAMACPP_PREFIX),
        reduce(counters_raw, LLAMACPP_PREFIX),
        reduce(pos_raw, f"{LLAMACPP_PREFIX}{SPEC_POS_METRIC}:"),
    )


def _delta(curr: Mapping[str, float], prev: Mapping[str, float], key: str) -> float | None:
    if key not in curr or key not in prev:
        return None
    d = curr[key] - prev[key]
    return d if math.isfinite(d) else None


def _two_series_rate(
    num: float | None, den: float | None, name: str, alerts: list[ObsAlert]
) -> float | None:
    if num is None or den is None:
        return None
    if num < 0 or den < 0:
        alerts.append(
            _alert(
                "COUNTER_RESET", "info", "metrics", f"counter reset while computing {name}", name
            )
        )
        return None
    if den == 0:
        return None
    return _safe_div(num, den, metric_name=name, alerts=alerts)


def _cache_hit_ratio(
    d_prompt: float | None, d_cached: float | None, alerts: list[ObsAlert]
) -> float | None:
    if d_prompt is None or d_cached is None:
        return None
    if d_prompt < 0 or d_cached < 0:
        alerts.append(
            _alert(
                "COUNTER_RESET",
                "info",
                "metrics",
                "counter reset while computing cache_hit_ratio",
                "cache_hit_ratio",
            )
        )
        return None
    scale = max(d_prompt, d_cached)
    if scale == 0.0:
        return None
    return (d_cached / scale) / ((d_prompt / scale) + (d_cached / scale))


def _llamacpp_rates(
    curr: Mapping[str, float], prev: Mapping[str, float], alerts: list[ObsAlert]
) -> dict[str, float | None]:
    d = {
        k: _delta(curr, prev, k)
        for k in (
            "prompt_tokens_total",
            "prompt_tokens_cached_total",
            "prompt_seconds_total",
            "tokens_predicted_total",
            "tokens_predicted_seconds_total",
        )
    }
    return {
        "prompt_tok_per_s": _two_series_rate(
            d["prompt_tokens_total"], d["prompt_seconds_total"], "prompt_tok_per_s", alerts
        ),
        "decode_tok_per_s": _two_series_rate(
            d["tokens_predicted_total"],
            d["tokens_predicted_seconds_total"],
            "decode_tok_per_s",
            alerts,
        ),
        "cache_hit_ratio": _cache_hit_ratio(
            d["prompt_tokens_total"], d["prompt_tokens_cached_total"], alerts
        ),
    }


def _pool_series(snap: _Snapshot, name: str) -> list[_Sample]:
    return [s for s in snap.samples if s.name == name]


def _requests(
    snap: _Snapshot, alerts: list[ObsAlert]
) -> dict[tuple[str, str, str], float]:
    raw: dict[tuple[str, str, str], list[float]] = {}
    for s in _pool_series(snap, "local_pool_requests_total"):
        key = (s.labels.get("model", ""), s.labels.get("endpoint", ""), s.labels.get("outcome", ""))
        raw.setdefault(key, []).append(s.value)
    out: dict[tuple[str, str, str], float] = {}
    for key, vals in raw.items():
        total = _safe_sum(
            vals, metric_name="local_pool_requests_total:" + "/".join(key), alerts=alerts
        )
        if total is not None:
            out[key] = total
    return out


def build_server_metrics(
    curr: _Snapshot,
    prev: _Snapshot | None,
    elapsed_s: float | None,
    alerts: list[ObsAlert],
) -> ServerMetrics:
    gauges, counters, by_pos = _llamacpp(curr, alerts)
    rates: dict[str, float | None] = {}
    if prev is not None:
        _, prev_counters, _ = _llamacpp(prev, [])
        rates = _llamacpp_rates(counters, prev_counters, alerts)

    # local_pool_inflight: per endpoint + overall
    inflight = _pool_series(curr, "local_pool_inflight")
    by_ep_raw: dict[str, list[float]] = {}
    for s in inflight:
        by_ep_raw.setdefault(s.labels.get("endpoint", ""), []).append(s.value)
    inflight_by_endpoint: dict[str, float] = {}
    for ep in sorted(by_ep_raw):
        total = _safe_sum(
            by_ep_raw[ep], metric_name=f"local_pool_inflight_by_endpoint:{ep}", alerts=alerts
        )
        if total is not None:
            inflight_by_endpoint[ep] = total
    inflight_total = (
        _safe_sum(
            [s.value for s in inflight], metric_name="local_pool_inflight_total", alerts=alerts
        )
        if inflight
        else None
    )

    cooling: dict[str, bool] = {}
    for s in _pool_series(curr, "local_pool_endpoint_cooling"):
        ep = s.labels.get("endpoint", "")
        cooling[ep] = cooling.get(ep, False) or s.value > 0
    ttfb: dict[str, float] = {}
    for s in _pool_series(curr, "local_pool_last_ttfb_ms"):
        ep = s.labels.get("endpoint", "")
        ttfb[ep] = max(ttfb[ep], s.value) if ep in ttfb else s.value

    held_raw: dict[str, list[float]] = {}
    max_raw: dict[str, list[float]] = {}
    for s in _pool_series(curr, "local_pool_slots_held"):
        held_raw.setdefault(s.labels.get("model", ""), []).append(s.value)
    for s in _pool_series(curr, "local_pool_slots_max"):
        max_raw.setdefault(s.labels.get("model", ""), []).append(s.value)
    slots: dict[str, SlotUsage] = {}
    for model in sorted(set(held_raw) | set(max_raw)):
        held = _safe_sum(
            held_raw.get(model, []), metric_name=f"local_pool_slots_held:{model}", alerts=alerts
        )
        smax = _safe_sum(
            max_raw.get(model, []), metric_name=f"local_pool_slots_max:{model}", alerts=alerts
        )
        if held is None or smax is None:
            continue
        slots[model] = SlotUsage(held=int(held), max=int(smax))

    req_curr = _requests(curr, alerts)
    req_prev = _requests(prev, []) if prev is not None else None
    requests: list[RequestSeriesCount] = []
    for key in sorted(req_curr):
        count = req_curr[key]
        delta_rate: float | None = None
        if req_prev is not None and elapsed_s is not None and key in req_prev:
            if count < req_prev[key]:
                alerts.append(
                    _alert(
                        "COUNTER_RESET",
                        "info",
                        "metrics",
                        f"local_pool_requests_total reset for {'/'.join(key)}",
                        "local_pool_requests_total",
                    )
                )
            else:
                delta_rate = _safe_div(
                    count - req_prev[key],
                    elapsed_s,
                    metric_name="local_pool_requests_total:delta_rate",
                    alerts=alerts,
                )
        requests.append(
            RequestSeriesCount(
                model=key[0],
                endpoint=key[1],
                outcome=key[2],
                count=count,
                delta_rate=delta_rate,
            )
        )

    def pool_total(name: str) -> float | None:
        series = _pool_series(curr, name)
        if not series:
            return None
        return _safe_sum([s.value for s in series], metric_name=name, alerts=alerts)

    overflow_total = pool_total("local_pool_overflow_total")
    guard_total = pool_total("local_pool_guard_rejections_total")

    if gauges.get("requests_deferred", 0.0) > 0:
        alerts.append(
            _alert(
                "REQUESTS_DEFERRED",
                "warning",
                "metrics",
                "llama-server has deferred requests",
                "requests_deferred",
                gauges["requests_deferred"],
            )
        )
    for model, usage in slots.items():
        if usage.max > 0 and usage.held >= usage.max:
            alerts.append(
                _alert(
                    "SLOTS_SATURATED",
                    "warning",
                    "metrics",
                    f"all {usage.max} slots held for model {model!r}",
                    model,
                    float(usage.held),
                )
            )
    kv = gauges.get("kv_cache_usage_ratio")
    if kv is not None and kv > KV_CACHE_HIGH_RATIO:
        alerts.append(
            _alert(
                "KV_CACHE_HIGH",
                "warning",
                "metrics",
                "KV cache usage is high",
                "kv_cache_usage_ratio",
                kv,
            )
        )

    return ServerMetrics(
        llamacpp_gauges=gauges,
        llamacpp_counters=counters,
        llamacpp_spec_decode_accepted_by_pos=by_pos,
        llamacpp_rates=rates,
        local_pool_inflight_total=inflight_total,
        local_pool_inflight_by_endpoint=inflight_by_endpoint,
        local_pool_slots=slots,
        local_pool_ttfb_ms_by_endpoint=ttfb,
        local_pool_cooling_by_endpoint=cooling,
        local_pool_requests=requests,
        local_pool_overflow_total=overflow_total,
        local_pool_guard_rejections_total=guard_total,
    )


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _check_http_url(url: str, what: str) -> None:
    if not re.match(r"https?://[^\s/]+", url):
        raise ScopeInputError(f"{what} must be an http(s) URL")


def _http(req: urllib.request.Request, timeout: float, what: str) -> bytes:
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            data: bytes = resp.read(MAX_HTTP_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise ScopeInputError(f"{what}: HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ScopeInputError(f"{what} failed: {exc}") from exc
    if len(data) > MAX_HTTP_BYTES:
        raise ScopeInputError(f"{what}: response too large")
    return data


def _read_metrics_text(args_file: Path | None, url: str | None, timeout: float) -> str:
    if url is not None:
        _check_http_url(url, "--metrics-url")
        data = _http(urllib.request.Request(url), timeout, "metrics fetch")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ScopeInputError("metrics response is not UTF-8") from exc
    assert args_file is not None
    return _read_text_file(args_file, "metrics file")


def _read_text_file(path: Path, what: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ScopeInputError(f"{what} not found: {path}") from exc
    except (OSError, UnicodeError) as exc:
        raise ScopeInputError(f"cannot read {what} {path}: {exc}") from exc


# --------------------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------------------


def _opt_logprob(v: Any, what: str, alerts: list[ObsAlert]) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ScopeInputError(f"malformed logprobs: {what} must be a number")
    try:
        f = float(v)
    except OverflowError:
        f = math.inf
    if not math.isfinite(f):
        alerts.append(
            _alert("NONFINITE_LOGPROB", "warning", "probe", f"non-finite logprob in {what}", what)
        )
        return None
    return f


def _bytes_list(v: Any, what: str) -> list[int] | None:
    if v is None:
        return None
    if not isinstance(v, list):
        raise ScopeInputError(f"malformed logprobs: {what}.bytes must be a list")
    out: list[int] = []
    for b in v:  # pyright: ignore[reportUnknownVariableType]
        if isinstance(b, bool) or not isinstance(b, int):
            raise ScopeInputError(f"malformed logprobs: {what}.bytes must hold integers")
        out.append(b)
    return out


def _normalize_logprobs(content: Any, alerts: list[ObsAlert]) -> list[ProbeLogprobToken]:
    if not isinstance(content, list):
        raise ScopeInputError("malformed logprobs: content must be a list")
    tokens: list[ProbeLogprobToken] = []
    for i, entry in enumerate(content):  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(entry, dict):
            raise ScopeInputError(f"malformed logprobs: content[{i}] must be an object")
        token = entry.get("token")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        if not isinstance(token, str):
            raise ScopeInputError(f"malformed logprobs: content[{i}].token must be a string")
        tops_raw = entry.get("top_logprobs", [])  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        if tops_raw is None:
            tops_raw = []
        if not isinstance(tops_raw, list):
            raise ScopeInputError(f"malformed logprobs: content[{i}].top_logprobs must be a list")
        tops: list[ProbeTopLogprob] = []
        for j, top in enumerate(tops_raw):  # pyright: ignore[reportUnknownVariableType]
            where = f"content[{i}].top_logprobs[{j}]"
            if not isinstance(top, dict):
                raise ScopeInputError(f"malformed logprobs: {where} must be an object")
            ttok = top.get("token")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
            if not isinstance(ttok, str):
                raise ScopeInputError(f"malformed logprobs: {where}.token must be a string")
            tops.append(
                ProbeTopLogprob(
                    token=ttok,
                    logprob=_opt_logprob(top.get("logprob"), where, alerts),  # pyright: ignore[reportUnknownMemberType]
                    bytes=_bytes_list(top.get("bytes"), where),  # pyright: ignore[reportUnknownMemberType]
                )
            )
        tokens.append(
            ProbeLogprobToken(
                token=token,
                logprob=_opt_logprob(entry.get("logprob"), f"content[{i}]", alerts),  # pyright: ignore[reportUnknownMemberType]
                top_logprobs=tops,
            )
        )
    return tokens


def run_probe(
    base_url: str,
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    alerts: list[ObsAlert],
) -> ProbeResult:
    _check_http_url(base_url, "--probe-url")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 5,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    raw = _http(req, timeout, "probe request")
    t_end = time.perf_counter()
    wall_ms = (t_end - t_start) * 1000.0
    try:
        doc: Any = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ScopeInputError(f"probe response is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ScopeInputError("probe response must be a JSON object")
    choices: Any = doc.get("choices")  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ScopeInputError("probe response has no choices[0]")
    choice: dict[str, Any] = choices[0]  # pyright: ignore[reportUnknownVariableType]
    message: Any = choice.get("message")
    text: Any = message.get("content") if isinstance(message, dict) else None  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(text, str):
        raise ScopeInputError("probe response lacks choices[0].message.content string")

    lp_raw: Any = choice.get("logprobs")
    tokens: list[ProbeLogprobToken] | None = None
    if lp_raw is not None:
        if not isinstance(lp_raw, dict):
            raise ScopeInputError("malformed logprobs: expected an object")
        content: Any = lp_raw.get("content")  # pyright: ignore[reportUnknownMemberType]
        if content is not None:
            normalized = _normalize_logprobs(content, alerts)
            tokens = normalized or None
    if not tokens:
        tokens = None
        alerts.append(
            _alert(
                "NO_LOGPROBS", "info", "probe", "response carried no logprobs.content", "logprobs"
            )
        )

    completion_tokens: int | None = None
    usage: Any = doc.get("usage")  # pyright: ignore[reportUnknownMemberType]
    ct: Any = usage.get("completion_tokens") if isinstance(usage, dict) else None  # pyright: ignore[reportUnknownMemberType]
    if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0:
        completion_tokens = ct
    else:
        alerts.append(
            _alert(
                "NO_TOKEN_USAGE",
                "info",
                "probe",
                "response lacks a valid usage.completion_tokens",
                "usage.completion_tokens",
            )
        )
        if tokens:
            completion_tokens = len(tokens)

    tok_per_s: float | None = None
    if completion_tokens is not None:
        if wall_ms > 0 and math.isfinite(wall_ms):
            rate = _safe_div(
                float(completion_tokens),
                wall_ms / 1000.0,
                metric_name="tok_per_s",
                alerts=alerts,
                source="probe",
            )
            tok_per_s = None if rate is None else round(rate, 4)
            if tok_per_s is not None and not math.isfinite(tok_per_s):
                tok_per_s = None
        else:
            _nonfinite("probe", "tok_per_s", "wall time is not positive and finite", alerts)

    return ProbeResult(
        url=url,
        model=model,
        wall_ms=wall_ms,
        completion_tokens=completion_tokens,
        tok_per_s=tok_per_s,
        response_text=text,
        logprobs=tokens,
    )


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _positive_finite(v: float | None, name: str) -> None:
    if v is not None and not (math.isfinite(v) and v > 0.0):
        raise ScopeInputError(f"{name} must be a finite number > 0")


def _handle_obs(args: argparse.Namespace) -> dict[str, Any]:
    log: Path | None = args.log
    metrics_file: Path | None = args.metrics_file
    metrics_url: str | None = args.metrics_url
    prev_file: Path | None = args.prev_metrics_file
    probe_url: str | None = args.probe_url
    model: str | None = args.model
    elapsed_s: float | None = args.elapsed_s
    timeout: float = args.timeout
    max_tokens: int = args.max_tokens
    max_grad_norm: float = args.max_grad_norm

    _positive_finite(elapsed_s, "--elapsed-s")
    _positive_finite(timeout, "--timeout")
    _positive_finite(max_grad_norm, "--max-grad-norm")
    if max_tokens < 1:
        raise ScopeInputError("--max-tokens must be >= 1")
    if log is None and metrics_file is None and metrics_url is None and probe_url is None:
        raise ScopeInputError(
            "provide at least one of --log, --metrics-file, --metrics-url, --probe-url"
        )
    if metrics_file is not None and metrics_url is not None:
        raise ScopeInputError("--metrics-file and --metrics-url are mutually exclusive")
    if prev_file is not None and metrics_file is None and metrics_url is None:
        raise ScopeInputError("--prev-metrics-file requires --metrics-file or --metrics-url")
    if probe_url is not None and not (model and model.strip()):
        raise ScopeInputError("--probe-url requires a non-empty --model")

    alerts: list[ObsAlert] = []
    train: TrainObsMetrics | None = None
    server: ServerMetrics | None = None
    probe: ProbeResult | None = None

    if log is not None:
        train, train_alerts = analyze_train_log(log, max_grad_norm=max_grad_norm)
        alerts.extend(train_alerts)

    if metrics_file is not None or metrics_url is not None:
        curr = parse_prometheus(_read_metrics_text(metrics_file, metrics_url, timeout), alerts)
        prev: _Snapshot | None = None
        if prev_file is not None:
            prev = parse_prometheus(_read_text_file(prev_file, "previous metrics file"), [])
        server = build_server_metrics(curr, prev, elapsed_s, alerts)

    if probe_url is not None:
        assert model is not None
        probe = run_probe(
            probe_url,
            model=model,
            prompt=args.prompt,
            max_tokens=max_tokens,
            timeout=timeout,
            alerts=alerts,
        )

    summary = ObsSummary(train_metrics=train, server_metrics=server, probe=probe, alerts=alerts)
    return summary.to_dict()


def register_cli(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    parser = subparsers.add_parser(
        "obs", help="training-log health, llama-server metrics and live OpenAI probe"
    )
    parser.add_argument("--log", type=Path, default=None, help="train_log.jsonl to analyze")
    parser.add_argument("--metrics-file", type=Path, default=None, help="Prometheus text file")
    parser.add_argument("--metrics-url", default=None, help="Prometheus /metrics URL")
    parser.add_argument(
        "--prev-metrics-file", type=Path, default=None, help="earlier snapshot for counter rates"
    )
    parser.add_argument("--elapsed-s", type=float, default=None, help="seconds between snapshots")
    parser.add_argument("--probe-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--model", default=None, help="model id for the probe")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.set_defaults(handler=_handle_obs)
