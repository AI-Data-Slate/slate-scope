# slate-scope

Glass-box LLM inspector companion CLI for *AI Data Slate 101*:

1. **Toy CPU Transformer (`slate-scope toy train`)**: Deterministic `<120K`-parameter GPT trainer on CPU producing `.safetensors`, `config.json`, `vocab.json`, `train_log.jsonl`, and `toy_summary.json`.
2. **Dual-Format Weight Autopsy (`slate-scope weights`)**: Lazy `.safetensors` (single/sharded) and `.gguf` (v2/v3, little/big-endian, full GGML quantization table) header inspection, KV/VRAM sizing, streaming `O(1)` `--stats`, and LoRA diagnostics.
3. **Logit Lens & Attention Capture (`slate-scope lens`)**: Layer-by-layer residual stream projection (`embed` and `block_0..N-1`) with nats entropy, top-k probabilities, attention heatmaps, and optional HuggingFace `--hf` (`transformers>=5.0,<6.0`) support.
4. **Run & Server Observability (`slate-scope obs`)**: Training JSONL anomaly detection, multi-label Prometheus (`llamacpp:*` and `local_pool_*`) metric aggregation with counter rates, and OpenAI `/v1/chat/completions` probing.
5. **Offline HTML Report (`slate-scope report`)**: Single-file zero-CDN interactive 4-tab HTML/SVG report.

See [docs/PLAN.md](docs/PLAN.md) for the full architecture and schema specification.
