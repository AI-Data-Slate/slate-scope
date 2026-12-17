"""``slate-scope report``: one standalone, offline, interactive HTML/SVG report."""

from __future__ import annotations

import argparse
import html
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from slate_scope.schema import (
    SCHEMA_VERSION,
    LensTrace,
    ObsSummary,
    ScopeInputError,
    ScopeReport,
    ToyTrainStep,
    ToyTrainSummary,
    WeightCensus,
    parse_train_log,
    reject_duplicate_keys,
)

DEFAULT_TITLE = "slate-scope Report"
SECTION_ORDER = ("overview", "weights", "lens", "obs")
_SECTION_TITLES = {
    "overview": "Overview & Toy Training",
    "weights": "Weight Autopsy",
    "lens": "Logit Lens & Attention",
    "obs": "Observability & Probe",
}


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def _load_sidecar[T](path: Path, from_dict: Callable[[Mapping[str, Any]], T]) -> T:
    text = path.read_text(encoding="utf-8")
    data = json.loads(
        text, object_pairs_hook=reject_duplicate_keys, parse_constant=_reject_constant
    )
    return from_dict(data)


def _resolve_sidecar[T](
    label: str,
    explicit: Path | None,
    run_dir: Path | None,
    filename: str,
    from_dict: Callable[[Mapping[str, Any]], T],
    warnings: list[str],
) -> T | None:
    if explicit is not None:
        try:
            return _load_sidecar(explicit, from_dict)
        except (OSError, ValueError, RecursionError) as exc:
            raise ScopeInputError(f"--{label} {explicit}: {exc}") from exc
    if run_dir is None:
        return None
    path = run_dir / filename
    if not path.exists():
        return None
    try:
        return _load_sidecar(path, from_dict)
    except (OSError, ValueError, RecursionError):
        warnings.append(f"skipped_invalid_auto_sidecar:{filename}")
        return None


def _resolve_log(
    explicit: Path | None, run_dir: Path | None, warnings: list[str]
) -> list[ToyTrainStep]:
    if explicit is not None:
        parsed = parse_train_log(explicit)  # FileNotFoundError -> exit 2 in cli.py
        if not parsed.rows:
            raise ScopeInputError(f"--log {explicit}: no valid training rows")
    else:
        if run_dir is None:
            return []
        path = run_dir / "train_log.jsonl"
        if not path.exists():
            return []
        try:
            parsed = parse_train_log(path)
        except OSError:
            warnings.append("skipped_invalid_auto_log:train_log.jsonl")
            return []
        if not parsed.rows:
            warnings.append("skipped_invalid_auto_log:train_log.jsonl")
            return []
    if parsed.malformed_lines > 0:
        warnings.append(f"log_malformed_lines:{parsed.malformed_lines}")
    if parsed.nonfinite_events:
        warnings.append(f"log_nonfinite_values:{len(parsed.nonfinite_events)}")
    return list(parsed.rows)


def build_report(
    *,
    run_dir: Path | None,
    toy: Path | None,
    log: Path | None,
    weights: Path | None,
    lens: Path | None,
    obs: Path | None,
    title: str | None,
) -> ScopeReport:
    if title is None:
        report_title = DEFAULT_TITLE
    elif not title.strip():
        raise ScopeInputError("--title must not be empty")
    else:
        report_title = title
    if run_dir is not None and not run_dir.is_dir():
        raise ScopeInputError(f"--run-dir {run_dir} is not a directory")
    warnings: list[str] = []
    toy_s = _resolve_sidecar(
        "toy", toy, run_dir, "toy_summary.json", ToyTrainSummary.from_dict, warnings
    )
    weights_s = _resolve_sidecar(
        "weights", weights, run_dir, "weights.json", WeightCensus.from_dict, warnings
    )
    lens_s = _resolve_sidecar("lens", lens, run_dir, "lens.json", LensTrace.from_dict, warnings)
    obs_s = _resolve_sidecar("obs", obs, run_dir, "obs.json", ObsSummary.from_dict, warnings)
    steps = _resolve_log(log, run_dir, warnings)
    if toy_s is None and weights_s is None and lens_s is None and obs_s is None and not steps:
        raise ScopeInputError("no report inputs found: provide --run-dir or explicit sidecars")
    return ScopeReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        title=report_title,
        toy=toy_s,
        weights=weights_s,
        lens=lens_s,
        obs=obs_s,
        train_steps=steps,
        warnings=warnings,
    )


def report_sections(report: ScopeReport) -> list[str]:
    sections: list[str] = []
    if report.toy is not None or bool(report.train_steps):
        sections.append("overview")
    if report.weights is not None:
        sections.append("weights")
    if report.lens is not None:
        sections.append("lens")
    if report.obs is not None:
        sections.append("obs")
    return sections


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def embed_json(report: ScopeReport) -> str:
    """JSON safe inside ``<script type="application/json">`` (no ``<``, ``>`` or ``&``)."""
    raw = json.dumps(report.to_dict(), allow_nan=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


_NOT_PROVIDED = '<p class="not-provided">Not provided</p>'

_BODIES = {
    "overview": '<div id="kpi-overview" class="cards"></div>\n'
    "<h3>Loss &amp; gradient norm</h3>\n"
    '<div id="loss-chart"></div>',
    "weights": '<div id="weights-summary" class="cards"></div>\n'
    "<h3>Parameters by dtype</h3>\n"
    '<div id="dtype-chart"></div>\n'
    "<h3>LoRA health</h3>\n"
    '<div id="lora-table"></div>\n'
    "<h3>Tensors</h3>\n"
    '<label>Filter by name <input id="tensor-filter" type="search" '
    'placeholder="e.g. attn" autocomplete="off"></label> '
    '<span id="tensor-count" class="muted"></span>\n'
    '<div class="scroll"><table id="tensor-table"><thead></thead><tbody></tbody></table></div>',
    "lens": '<div id="lens-meta" class="muted"></div>\n'
    '<div class="controls">'
    '<label>Layer <select id="lens-layer"></select></label> '
    '<label>Position <select id="lens-pos"></select></label> '
    '<label>Head <select id="attn-head"></select></label>'
    "</div>\n"
    "<h3>Top-k next tokens</h3>\n"
    '<div class="scroll"><table id="lens-topk"><thead></thead><tbody></tbody></table></div>\n'
    "<h3>Attention</h3>\n"
    '<div id="attn-heatmap"></div>',
    "obs": "<h3>Alerts</h3>\n"
    '<div id="obs-alerts"></div>\n'
    "<h3>Training metrics</h3>\n"
    '<div id="obs-train"></div>\n'
    "<h3>Server metrics</h3>\n"
    '<div id="obs-server"></div>\n'
    "<h3>Probe</h3>\n"
    '<div id="obs-probe"></div>',
}

_CSS = """
:root { color-scheme: light dark; --fg:#1b1f24; --bg:#fff; --mut:#667; --acc:#1f6feb;
  --line:#d0d7de; --card:#f6f8fa; }
@media (prefers-color-scheme: dark) { :root { --fg:#e6edf3; --bg:#0d1117; --mut:#8b949e;
  --acc:#58a6ff; --line:#30363d; --card:#161b22; } }
body { font:14px/1.45 system-ui,sans-serif; margin:0; color:var(--fg); background:var(--bg); }
header { padding:16px 24px; border-bottom:1px solid var(--line); }
h1 { margin:0; font-size:20px; } h3 { margin:18px 0 6px; font-size:15px; }
nav { display:flex; gap:4px; padding:8px 24px 0; border-bottom:1px solid var(--line); }
nav button { border:1px solid var(--line); border-bottom:none; background:var(--card);
  color:var(--fg); padding:6px 14px; border-radius:6px 6px 0 0; cursor:pointer; font:inherit; }
nav button.active { background:var(--bg); color:var(--acc); font-weight:600; }
main { padding:16px 24px 48px; }
.muted { color:var(--mut); } .not-provided { color:var(--mut); font-style:italic; }
.cards { display:flex; flex-wrap:wrap; gap:8px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:6px;
  padding:8px 12px; min-width:120px; }
.card .label { display:block; color:var(--mut); font-size:12px; }
.card .value { font-size:16px; }
.controls { display:flex; gap:16px; flex-wrap:wrap; margin:8px 0; }
.scroll { overflow:auto; max-height:420px; }
table { border-collapse:collapse; } th,td { border:1px solid var(--line); padding:3px 8px;
  text-align:left; font-variant-numeric:tabular-nums; }
th { background:var(--card); position:sticky; top:0; }
svg text { fill:var(--fg); font-size:11px; }
.s-loss { fill:none; stroke:var(--acc); stroke-width:1.6; }
.s-grad { fill:none; stroke:#d29922; stroke-width:1.6; }
.bar { fill:var(--acc); }
pre.resp { background:var(--card); border:1px solid var(--line); padding:8px;
  white-space:pre-wrap; }
#report-warnings { color:#9a6700; }
"""

_JS = r"""
"use strict";
const DATA = JSON.parse(document.getElementById("slate-scope-data").textContent);
const SVGNS = "ht" + "tp://www.w3.org/2000/svg"; // namespace id, never fetched
const MAX_TENSOR_ROWS = 2000;

function filterTensors(tensors, query) {
  const q = String(query ?? "").trim().toLowerCase();
  if (q === "") return [...tensors];
  return tensors.filter((t) => String(t.name).toLowerCase().includes(q));
}

function selectAttentionMatrix(trace, layerIndex, headIndex) {
  if (!trace || !Array.isArray(trace.attention)) return null;
  if (!Number.isInteger(layerIndex) || !Number.isInteger(headIndex)) return null;
  // layerIndex === 0 is "embed": no attention. Otherwise attention[layerIndex - 1][headIndex].
  if (layerIndex <= 0) return null;
  if (layerIndex - 1 >= trace.attention.length) return null;
  const layerAttn = trace.attention[layerIndex - 1];
  if (!Array.isArray(layerAttn) || headIndex < 0 || headIndex >= layerAttn.length) return null;
  return layerAttn[headIndex];
}

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined && text !== null) n.textContent = String(text);
  if (cls) n.className = cls;
  return n;
}
function svgEl(tag, attrs, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k of Object.keys(attrs || {})) n.setAttribute(k, String(attrs[k]));
  if (text !== undefined) n.textContent = String(text);
  return n;
}
function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }
function byId(id) { return document.getElementById(id); }
function fmt(v) {
  if (v === null || v === undefined) return "\u2014";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toPrecision(5);
  if (Array.isArray(v)) return v.join("\u00d7");
  return String(v);
}
function notProvided(node, msg) {
  clear(node);
  node.appendChild(el("p", msg || "Not provided", "not-provided"));
}
function cards(node, pairs) {
  clear(node);
  for (const [label, value] of pairs) {
    const c = el("div", null, "card");
    c.appendChild(el("span", label, "label"));
    c.appendChild(el("strong", fmt(value), "value"));
    node.appendChild(c);
  }
}
function fillRows(tbody, rows) {
  clear(tbody);
  for (const r of rows) {
    const tr = document.createElement("tr");
    for (const cell of r) tr.appendChild(el("td", fmt(cell)));
    tbody.appendChild(tr);
  }
}
function setHead(thead, headers) {
  clear(thead);
  const tr = document.createElement("tr");
  for (const h of headers) tr.appendChild(el("th", h));
  thead.appendChild(tr);
}
function simpleTable(headers, rows) {
  const t = document.createElement("table");
  const head = document.createElement("thead");
  const body = document.createElement("tbody");
  setHead(head, headers);
  fillRows(body, rows);
  t.appendChild(head);
  t.appendChild(body);
  const wrap = el("div", null, "scroll");
  wrap.appendChild(t);
  return wrap;
}
function range(vals) {
  let lo = Infinity, hi = -Infinity;
  for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, hi];
}

/* ---------------------------------------------------------------- overview */
function renderLossChart(node, steps) {
  clear(node);
  if (!steps.length) { notProvided(node); return; }
  const W = 640, H = 240, P = 40;
  const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H,
    role: "img", "aria-label": "Training loss and gradient norm" });
  const [x0, x1] = range(steps.map((s) => s.step));
  const sx = (x) => P + (x1 === x0 ? 0 : ((x - x0) / (x1 - x0)) * (W - 2 * P));
  svg.appendChild(svgEl("line", { x1: P, y1: H - P, x2: W - P, y2: H - P, stroke: "gray" }));
  svg.appendChild(svgEl("line", { x1: P, y1: P / 2, x2: P, y2: H - P, stroke: "gray" }));
  svg.appendChild(svgEl("text", { x: P, y: H - P + 14 }, "step " + x0));
  svg.appendChild(svgEl("text", { x: W - P, y: H - P + 14, "text-anchor": "end" }, "step " + x1));
  let legendY = 14;
  const series = [["loss", "s-loss", "loss"], ["grad_norm", "s-grad", "grad_norm"]];
  for (const [key, cls, label] of series) {
    const pts = steps.filter((s) => typeof s[key] === "number" && Number.isFinite(s[key]));
    if (!pts.length) continue;
    const [lo, hi] = range(pts.map((s) => s[key]));
    const sy = (y) => (H - P) - (hi === lo ? 0.5 : (y - lo) / (hi - lo)) * (H - P - P / 2);
    svg.appendChild(svgEl("polyline", { class: cls,
      points: pts.map((s) => sx(s.step).toFixed(1) + "," + sy(s[key]).toFixed(1)).join(" ") }));
    svg.appendChild(svgEl("text", { x: W - P, y: legendY, "text-anchor": "end" },
      label + " [" + fmt(lo) + " .. " + fmt(hi) + "]"));
    legendY += 13;
  }
  node.appendChild(svg);
}
function renderOverview() {
  const kpi = byId("kpi-overview");
  if (!kpi) return;
  const t = DATA.toy;
  if (t) {
    cards(kpi, [["parameter_count", t.parameter_count], ["steps", t.steps],
      ["initial_loss", t.initial_loss], ["final_loss", t.final_loss],
      ["wall_seconds", t.wall_seconds]]);
  } else {
    notProvided(kpi);
  }
  renderLossChart(byId("loss-chart"), DATA.train_steps || []);
}

/* ----------------------------------------------------------------- weights */
function renderDtypeChart(node, breakdown) {
  clear(node);
  const entries = Object.entries(breakdown || {}).sort((a, b) => b[1] - a[1]);
  if (!entries.length) { notProvided(node); return; }
  const rowH = 20, labelW = 90, W = 640, H = entries.length * rowH + 6;
  const max = Math.max(...entries.map((e) => e[1]), 1);
  const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H,
    role: "img", "aria-label": "Parameters by dtype" });
  entries.forEach(([name, count], i) => {
    const w = Math.max(1, (count / max) * (W - labelW - 110));
    svg.appendChild(svgEl("text", { x: 4, y: i * rowH + 14 }, name));
    svg.appendChild(svgEl("rect", { class: "bar", x: labelW, y: i * rowH + 3, width: w.toFixed(1),
      height: rowH - 6 }));
    svg.appendChild(svgEl("text", { x: labelW + w + 6, y: i * rowH + 14 }, fmt(count)));
  });
  node.appendChild(svg);
}
function renderWeights() {
  const w = DATA.weights;
  const summary = byId("weights-summary");
  if (!w || !summary) return;
  const v = w.vram_estimate || {};
  cards(summary, [["format", w.format], ["arch", w.arch], ["tensor_count", w.tensor_count],
    ["parameter_count", w.parameter_count], ["total_bytes", w.total_bytes],
    ["est_total_vram_gb", v.est_total_vram_gb], ["kv_cache_bytes", v.kv_cache_bytes]]);
  renderDtypeChart(byId("dtype-chart"), w.dtype_breakdown);
  const lora = byId("lora-table");
  clear(lora);
  if (!w.lora_pairs || !w.lora_pairs.length) {
    lora.appendChild(el("p", "No LoRA pairs", "not-provided"));
  } else {
    lora.appendChild(simpleTable(
      ["prefix", "rank", "a_shape", "b_shape", "delta_frobenius", "sigma_max", "status"],
      w.lora_pairs.map((p) => [p.prefix, p.rank, p.a_shape, p.b_shape, p.delta_frobenius,
        p.sigma_max, p.status])));
  }
  const table = byId("tensor-table");
  setHead(table.tHead, ["name", "shape", "dtype", "byte_length", "shard", "mean", "std",
    "abs_max", "zero_frac", "nonfinite"]);
  const input = byId("tensor-filter");
  const count = byId("tensor-count");
  const tensors = w.tensors || [];
  function draw() {
    const rows = filterTensors(tensors, input.value);
    const shown = rows.slice(0, MAX_TENSOR_ROWS);
    fillRows(table.tBodies[0], shown.map((t) => {
      const s = t.stats || {};
      return [t.name, t.shape, t.dtype, t.byte_length, t.shard, s.mean, s.std, s.abs_max,
        s.zero_frac, s.nonfinite_count];
    }));
    count.textContent = rows.length + " of " + tensors.length + " tensors" +
      (rows.length > shown.length ? " (showing first " + shown.length + ")" : "");
  }
  input.addEventListener("input", draw);
  draw();
}

/* -------------------------------------------------------------------- lens */
function renderHeatmap(node, trace, layerIndex, headIndex) {
  clear(node);
  if (layerIndex === 0) {
    node.appendChild(el("p", "No attention map for embedding layer", "not-provided"));
    return;
  }
  if (!Array.isArray(trace.attention)) { notProvided(node); return; }
  const mat = selectAttentionMatrix(trace, layerIndex, headIndex);
  if (!mat) { notProvided(node, "No attention map for this layer/head"); return; }
  const n = mat.length;
  const cell = Math.max(4, Math.min(32, Math.floor(360 / Math.max(n, 1))));
  const labelW = 70, size = n * cell;
  const svg = svgEl("svg", { viewBox: "0 0 " + (labelW + size) + " " + (size + labelW),
    width: labelW + size, height: size + labelW, role: "img",
    "aria-label": "Attention, layer " + layerIndex + " head " + headIndex });
  for (let r = 0; r < n; r++) {
    if (n <= 32) {
      svg.appendChild(svgEl("text", { x: labelW - 4, y: r * cell + cell * 0.7,
        "text-anchor": "end" }, trace.tokens[r]));
    }
    for (let c = 0; c < n; c++) {
      const v = Math.min(1, Math.max(0, mat[r][c]));
      const rect = svgEl("rect", { x: labelW + c * cell, y: r * cell, width: cell, height: cell,
        fill: "#1f6feb", "fill-opacity": v.toFixed(3) });
      rect.appendChild(svgEl("title", {}, "q" + r + " \u2192 k" + c + ": " + v.toFixed(4)));
      svg.appendChild(rect);
    }
  }
  node.appendChild(svg);
}
function renderLens() {
  const trace = DATA.lens;
  const layerSel = byId("lens-layer");
  if (!trace || !layerSel) return;
  const posSel = byId("lens-pos");
  const headSel = byId("attn-head");
  const topk = byId("lens-topk");
  const heat = byId("attn-heatmap");
  byId("lens-meta").textContent = "model " + trace.model_id + " \u00b7 prompt " +
    JSON.stringify(trace.prompt) + " \u00b7 " + trace.n_layers + " layers \u00b7 " +
    trace.n_heads + " heads";
  const names = new Map();
  const byKey = new Map();
  for (const lp of trace.layers) {
    names.set(lp.layer_index, lp.layer_name);
    byKey.set(lp.layer_index + ":" + lp.position, lp);
  }
  for (let i = 0; i <= trace.n_layers; i++) {
    const o = el("option", i + " \u00b7 " + (names.get(i) ?? ""));
    o.value = String(i);
    layerSel.appendChild(o);
  }
  for (const p of trace.positions) {
    const o = el("option", p + " \u00b7 " + trace.tokens[p]);
    o.value = String(p);
    posSel.appendChild(o);
  }
  for (let h = 0; h < trace.n_heads; h++) {
    const o = el("option", "head " + h);
    o.value = String(h);
    headSel.appendChild(o);
  }
  setHead(topk.tHead, ["token_text", "prob", "logit", "entropy_nats"]);
  function update() {
    const layerIndex = Number.parseInt(layerSel.value, 10);
    const pos = Number.parseInt(posSel.value, 10);
    const headIndex = Number.parseInt(headSel.value, 10);
    const lp = byKey.get(layerIndex + ":" + pos);
    fillRows(topk.tBodies[0], lp ? lp.top_k.map((t) => [JSON.stringify(t.token_text), t.prob,
      t.logit, lp.entropy_nats]) : []);
    renderHeatmap(heat, trace, layerIndex, headIndex);
  }
  for (const s of [layerSel, posSel, headSel]) s.addEventListener("change", update);
  update();
}

/* --------------------------------------------------------------------- obs */
function renderObs() {
  const o = DATA.obs;
  const alertsNode = byId("obs-alerts");
  if (!o || !alertsNode) return;
  clear(alertsNode);
  if (!o.alerts.length) {
    alertsNode.appendChild(el("p", "No alerts", "not-provided"));
  } else {
    alertsNode.appendChild(simpleTable(
      ["code", "severity", "source", "message", "step_or_metric", "value"],
      o.alerts.map((a) => [a.code, a.severity, a.source, a.message, a.step_or_metric, a.value])));
  }
  const train = byId("obs-train");
  if (o.train_metrics) {
    const m = o.train_metrics;
    cards(train, [["steps", m.steps], ["valid_records", m.valid_records],
      ["malformed_lines", m.malformed_lines], ["duplicate_steps", m.duplicate_steps],
      ["finite_loss_records", m.finite_loss_records], ["initial_loss", m.initial_loss],
      ["final_loss", m.final_loss], ["min_loss", m.min_loss],
      ["max_grad_norm", m.max_grad_norm]]);
  } else {
    notProvided(train);
  }
  const server = byId("obs-server");
  clear(server);
  const s = o.server_metrics;
  if (!s) {
    notProvided(server);
  } else {
    server.appendChild(el("h4", "llamacpp_rates"));
    server.appendChild(simpleTable(["metric", "rate"], Object.entries(s.llamacpp_rates)));
    server.appendChild(el("h4", "local_pool_slots"));
    server.appendChild(simpleTable(["endpoint", "held", "max"],
      Object.entries(s.local_pool_slots).map(([k, v]) => [k, v.held, v.max])));
    server.appendChild(el("h4", "local_pool_requests"));
    server.appendChild(simpleTable(["model", "endpoint", "outcome", "count", "delta_rate"],
      s.local_pool_requests.map((r) => [r.model, r.endpoint, r.outcome, r.count, r.delta_rate])));
  }
  const probe = byId("obs-probe");
  if (o.probe) {
    const p = o.probe;
    cards(probe, [["url", p.url], ["model", p.model], ["wall_ms", p.wall_ms],
      ["completion_tokens", p.completion_tokens], ["tok_per_s", p.tok_per_s]]);
    probe.appendChild(el("pre", p.response_text, "resp"));
  } else {
    notProvided(probe);
  }
}

/* -------------------------------------------------------------------- tabs */
function activate(name) {
  for (const b of document.querySelectorAll("[data-tab]")) {
    const on = b.dataset.tab === name;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
  }
  for (const p of document.querySelectorAll("[data-panel]")) p.hidden = p.id !== "tab-" + name;
}
for (const b of document.querySelectorAll("[data-tab]")) {
  b.addEventListener("click", () => activate(b.dataset.tab));
}
renderOverview();
renderWeights();
renderLens();
renderObs();
"""


def render_html(report: ScopeReport) -> str:
    present = set(report_sections(report))
    first = next((s for s in SECTION_ORDER if s in present), SECTION_ORDER[0])
    tabs: list[str] = []
    panels: list[str] = []
    for name in SECTION_ORDER:
        active = name == first
        tabs.append(
            f'<button type="button" data-tab="{name}" role="tab" '
            f'class="{"active" if active else ""}" aria-selected="{str(active).lower()}">'
            f"{html.escape(_SECTION_TITLES[name])}</button>"
        )
        body = _BODIES[name] if name in present else _NOT_PROVIDED
        hidden = "" if active else " hidden"
        panels.append(
            f'<section id="tab-{name}" data-panel role="tabpanel"{hidden}>\n'
            f"<h2>{html.escape(_SECTION_TITLES[name])}</h2>\n{body}\n</section>"
        )
    if report.warnings:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in report.warnings)
        warnings_html = f'<ul id="report-warnings">{items}</ul>'
    else:
        warnings_html = '<ul id="report-warnings"></ul>'
    title = html.escape(report.title)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n"
        f"<header><h1>{title}</h1>\n"
        f'<div class="muted">generated {html.escape(report.generated_at)} \u00b7 '
        f"schema {html.escape(report.schema_version)}</div>\n{warnings_html}</header>\n"
        f'<nav role="tablist">{"".join(tabs)}</nav>\n'
        f"<main>\n{chr(10).join(panels)}\n</main>\n"
        f'<script type="application/json" id="slate-scope-data">{embed_json(report)}</script>\n'
        f"<script>{_JS}</script>\n</body>\n</html>\n"
    )


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _handle_report(args: argparse.Namespace) -> dict[str, Any]:
    run_dir: Path | None = args.run_dir
    out_arg: Path | None = args.out
    if out_arg is not None:
        out_path = out_arg
    elif run_dir is not None:
        out_path = run_dir / "report.html"
    else:
        raise ScopeInputError("--out is required when --run-dir is omitted")
    report = build_report(
        run_dir=run_dir,
        toy=args.toy,
        log=args.log,
        weights=args.weights,
        lens=args.lens,
        obs=args.obs,
        title=args.title,
    )
    text = render_html(report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return {
        "schema_version": SCHEMA_VERSION,
        "out": str(out_path),
        "sections": report_sections(report),
        "warnings": list(report.warnings),
    }


def register_cli(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    parser = subparsers.add_parser(
        "report", help="build a standalone interactive HTML/SVG report from run artifacts"
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="directory of run artifacts")
    parser.add_argument("--toy", type=Path, default=None, help="toy_summary.json override")
    parser.add_argument("--log", type=Path, default=None, help="train_log.jsonl override")
    parser.add_argument("--weights", type=Path, default=None, help="weights.json override")
    parser.add_argument("--lens", type=Path, default=None, help="lens.json override")
    parser.add_argument("--obs", type=Path, default=None, help="obs.json override")
    parser.add_argument("--title", default=None, help="report title")
    parser.set_defaults(handler=_handle_report)
