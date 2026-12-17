# slate-scope

Glass-box LLM inspector companion CLI for *AI Data Slate 101*:

1. **Toy CPU Transformer (`slate-scope toy train`)**: Deterministic `<120K`-parameter GPT trainer on CPU producing `.safetensors`, `config.json`, `vocab.json`, `train_log.jsonl`, and `toy_summary.json`.
2. **Dual-Format Weight Autopsy (`slate-scope weights`)**: Lazy `.safetensors` (single/sharded) and `.gguf` (v2/v3, little/big-endian, full GGML quantization table) header inspection, KV/VRAM sizing, streaming `O(1)` `--stats`, and LoRA diagnostics.
3. **Logit Lens & Attention Capture (`slate-scope lens`)**: Layer-by-layer residual stream projection (`embed` and `block_0..N-1`) with nats entropy, top-k probabilities, attention heatmaps, and optional HuggingFace `--hf` (`transformers>=5.0,<6.0`) support.
4. **Run & Server Observability (`slate-scope obs`)**: Training JSONL anomaly detection, multi-label Prometheus (`llamacpp:*` and `local_pool_*`) metric aggregation with counter rates, and OpenAI `/v1/chat/completions` probing.
5. **Offline HTML Report (`slate-scope report`)**: Single-file zero-CDN interactive 4-tab HTML/SVG report.

## Install

```sh
uv sync --locked              # core CLI
uv sync --locked --extra hf   # optional: HuggingFace model support
```

## Usage

Every subcommand accepts `--json` (print machine-readable JSON) and `--out FILE` (also write JSON there).

```sh
uv run slate-scope toy train --out-dir runs/demo --steps 120 --seed 1337
uv run slate-scope weights runs/demo --stats --out runs/demo/weights.json
uv run slate-scope lens runs/demo --prompt "def hello():" --out runs/demo/lens.json
uv run slate-scope obs --log runs/demo/train_log.jsonl --out runs/demo/obs.json
uv run slate-scope report --run-dir runs/demo --out runs/demo/report.html
```

Exit codes: `0` success, `2` bad input, `1` unexpected error.

## 101-E01 walkthrough

`examples/101_e01_walkthrough.py` runs the five commands above end to end with the fixed seed `1337` and writes everything to one directory:

```sh
uv sync --locked
uv run python examples/101_e01_walkthrough.py --out reports/e01
```

Open `reports/e01/report.html` in any browser; it is a single offline file. The artifacts are consistent with each other: `toy_summary.json` and `weights.json` report the same `parameter_count`, `toy_summary.json` and `obs.json` report the same final loss, and the report embeds those same values.

## Development

```sh
uv sync --locked
uv run ruff check .
uv run basedpyright
uv run pytest -q -m "not hf"
```

See [docs/PLAN.md](docs/PLAN.md) for the full architecture and schema specification.
