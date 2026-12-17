"""Logit Lens and attention capture for the bundled ToyGPT and optional Hugging Face models."""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.attention
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from slate_scope.schema import LayerPrediction, LensTrace, ScopeInputError, TopKToken
from slate_scope.toy import decode_ids, encode_text, load_toy_checkpoint

MAX_ATTN_ELEMENTS = 16_777_216
MAX_SINGLE_LAYER_ATTN_ELEMENTS = 16_777_216
MAX_ATTN_MASK_ELEMENTS = 16_777_216
MAX_LOGIT_CHUNK_ELEMENTS = 4_194_304

HF_MODEL_TYPES = frozenset({"llama", "qwen2", "qwen3", "mistral", "gpt2"})

# (entropy_nats, [(token_id, prob, logit), ...])
_Projection = tuple[float, list[tuple[int, float, float]]]


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def _validate_top_k(top_k: int) -> None:
    if top_k <= 0:
        raise ScopeInputError("--top-k must be >= 1")


def _resolve_positions(seq_len: int, pos: int, all_positions: bool) -> list[int]:
    if all_positions:
        return list(range(seq_len))
    normalized = seq_len + pos if pos < 0 else pos
    if normalized < 0 or normalized >= seq_len:
        raise ScopeInputError(f"--pos {pos} is out of range for a prompt of {seq_len} token(s)")
    return [normalized]


def _layer_name(layer_index: int) -> str:
    return "embed" if layer_index == 0 else f"block_{layer_index - 1}"


def _lm_head_vocab_size(lm_head: Any) -> int | None:
    weight = getattr(lm_head, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        return int(weight.shape[0])
    out_features = getattr(lm_head, "out_features", None)
    return out_features if isinstance(out_features, int) else None


def _project_small(
    sel: torch.Tensor, lm_head: Any, top_k: int, vocab: int | None
) -> list[_Projection]:
    chunk_pos = max(1, MAX_LOGIT_CHUNK_ELEMENTS // max(1, vocab or 1))
    out: list[_Projection] = []
    for start in range(0, int(sel.shape[0]), chunk_pos):
        logits = lm_head(sel[start : start + chunk_pos]).float()
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
        k = min(top_k, int(logits.shape[-1]))
        top_logits, top_ids = torch.topk(logits, k, dim=-1)
        top_probs = probs.gather(-1, top_ids)
        for row in range(int(logits.shape[0])):
            out.append(
                (
                    max(0.0, float(entropy[row].item())),
                    list(
                        zip(
                            top_ids[row].tolist(),
                            top_probs[row].tolist(),
                            top_logits[row].tolist(),
                            strict=True,
                        )
                    ),
                )
            )
        del logits, probs
    return out


def _project_vocab_chunked(h1: torch.Tensor, lm_head: Any, top_k: int, vocab: int) -> _Projection:
    """Exact entropy/top-k for one position using a 2-pass sweep over the vocabulary axis."""
    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise ScopeInputError("lm_head has no tensor weight; cannot chunk the vocabulary axis")
    bias = getattr(lm_head, "bias", None)
    bias = bias if isinstance(bias, torch.Tensor) else None
    v_chunk = max(1, MAX_LOGIT_CHUNK_ELEMENTS)
    k = min(top_k, vocab)

    def chunk_logits(v0: int) -> torch.Tensor:
        v1 = min(vocab, v0 + v_chunk)
        b = None if bias is None else bias[v0:v1]
        return F.linear(h1, weight[v0:v1], b).float().squeeze(0)

    max_logit = -math.inf
    sum_exp = 0.0
    cands: list[tuple[float, int]] = []
    for v0 in range(0, vocab, v_chunk):
        lc = chunk_logits(v0)
        chunk_max = float(lc.max().item())
        if chunk_max > max_logit:
            sum_exp = sum_exp * math.exp(max_logit - chunk_max) if sum_exp > 0.0 else 0.0
            max_logit = chunk_max
        sum_exp += float(torch.exp(lc - max_logit).sum().item())
        vals, ids = torch.topk(lc, min(k, int(lc.shape[0])))
        cands.extend(
            (float(v), int(i) + v0) for v, i in zip(vals.tolist(), ids.tolist(), strict=True)
        )
        cands.sort(key=lambda c: (-c[0], c[1]))
        del cands[k:]
        del lc
    log_z = max_logit + math.log(sum_exp)
    entropy = 0.0
    for v0 in range(0, vocab, v_chunk):
        lc = chunk_logits(v0)
        p = torch.exp(lc - log_z)
        entropy += float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
        del lc, p
    top = [(tid, math.exp(logit - log_z), logit) for logit, tid in cands]
    return max(0.0, entropy), top


def _project(sel: torch.Tensor, lm_head: Any, top_k: int) -> list[_Projection]:
    """Bounded projection of ``(P, d)`` hidden vectors (already normalised) through ``lm_head``."""
    vocab = _lm_head_vocab_size(lm_head)
    if vocab is not None and vocab > MAX_LOGIT_CHUNK_ELEMENTS:
        return [
            _project_vocab_chunked(sel[p : p + 1], lm_head, top_k, vocab)
            for p in range(int(sel.shape[0]))
        ]
    return _project_small(sel, lm_head, top_k, vocab)


def _build_layers(
    hiddens: list[torch.Tensor],
    *,
    norm: Callable[[torch.Tensor], torch.Tensor],
    last_is_normed: bool,
    lm_head: Any,
    positions: list[int],
    tokens: list[str],
    top_k: int,
    decode: Callable[[int], str],
) -> list[LayerPrediction]:
    pos_t = torch.tensor(positions, dtype=torch.long)
    layers: list[LayerPrediction] = []
    last = len(hiddens) - 1
    for layer_index, h in enumerate(hiddens):
        sel = h[0, pos_t]
        if not (last_is_normed and layer_index == last):
            sel = norm(sel)
        for position, (entropy, top) in zip(positions, _project(sel, lm_head, top_k), strict=True):
            layers.append(
                LayerPrediction(
                    layer_index=layer_index,
                    layer_name=_layer_name(layer_index),
                    position=position,
                    token_text=tokens[position],
                    entropy_nats=entropy,
                    top_k=[
                        TopKToken(token_id=tid, token_text=decode(tid), prob=prob, logit=logit)
                        for tid, prob, logit in top
                    ],
                )
            )
        del sel
    return layers


def _attention_to_lists(attentions: Any, n_layers: int) -> list[list[list[list[float]]]] | None:
    if attentions is None:
        return None
    items = list(attentions)
    if len(items) != n_layers or any(a is None for a in items):
        return None
    return [a[0].float().tolist() for a in items]


# --------------------------------------------------------------------------------------
# ToyGPT path
# --------------------------------------------------------------------------------------


def lens_toy(
    checkpoint_dir: Path,
    prompt: str,
    *,
    pos: int = -1,
    all_positions: bool = False,
    top_k: int = 5,
) -> LensTrace:
    _validate_top_k(top_k)
    model, cfg, vocab = load_toy_checkpoint(checkpoint_dir)
    model.eval()
    ids = encode_text(prompt, vocab)
    seq_len = len(ids)
    if seq_len < 1:
        raise ScopeInputError("prompt encodes to 0 tokens")
    if seq_len > cfg.block_size:
        raise ScopeInputError(f"prompt has {seq_len} tokens; block_size is {cfg.block_size}")
    positions = _resolve_positions(seq_len, pos, all_positions)
    warnings: list[str] = []
    est = cfg.n_layers * cfg.n_heads * seq_len * seq_len
    capture = est <= MAX_ATTN_ELEMENTS
    if not capture:
        warnings.append("attention_omitted_budget")
    tokens = [decode_ids([i], vocab) for i in ids]
    with torch.inference_mode():
        idx = torch.tensor([ids], dtype=torch.long)
        _logits, residuals, attentions = model.forward_with_trace(idx, capture_attentions=capture)
        layers = _build_layers(
            residuals,
            norm=model.ln_f,
            last_is_normed=False,
            lm_head=model.lm_head,
            positions=positions,
            tokens=tokens,
            top_k=top_k,
            decode=lambda tid: decode_ids([tid], vocab),
        )
        attention = _attention_to_lists(attentions, cfg.n_layers) if capture else None
    return LensTrace(
        model_id=str(checkpoint_dir),
        prompt=prompt,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        token_ids=list(ids),
        tokens=tokens,
        positions=positions,
        layers=layers,
        attention=attention,
        warnings=warnings,
    )


# --------------------------------------------------------------------------------------
# Hugging Face path
# --------------------------------------------------------------------------------------


def _import_transformers() -> Any:
    try:
        import transformers  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ScopeInputError(
            "--hf requires the optional 'transformers' extra (pip install 'slate-scope[hf]')"
        ) from exc
    return transformers


def _cfg_int(cfg: Any, *names: str) -> int | None:
    for name in names:
        value = getattr(cfg, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _max_ctx(cfg: Any) -> int | None:
    return _cfg_int(cfg, "max_position_embeddings", "n_positions")


def _check_model_type(cfg: Any) -> str | None:
    model_type = getattr(cfg, "model_type", None)
    if model_type not in HF_MODEL_TYPES:
        raise ScopeInputError(
            f"unsupported model_type {model_type!r}; supported: {sorted(HF_MODEL_TYPES)}"
        )
    return str(model_type)


def _check_mask_budget(cfg: Any, seq_len: int, *, want_attentions: bool, has_padding: bool) -> None:
    if want_attentions:
        return
    window = getattr(cfg, "sliding_window", None)
    windowed = isinstance(window, int) and not isinstance(window, bool) and seq_len >= window
    if (windowed or has_padding) and seq_len * seq_len > MAX_ATTN_MASK_ELEMENTS:
        raise ScopeInputError(
            f"4D attention mask for {seq_len} tokens exceeds {MAX_ATTN_MASK_ELEMENTS} elements"
        )


def _load_hf_model(tf: Any, model_id: str, *, want_attentions: bool) -> Any:
    if want_attentions:
        kwargs: dict[str, Any] = {
            "output_attentions": True,
            "output_hidden_states": True,
            "attn_implementation": "eager",
        }
    else:
        kwargs = {
            "attn_implementation": "sdpa",
            "output_attentions": False,
            "output_hidden_states": True,
        }
    auto = tf.AutoModelForCausalLM
    try:
        try:
            model = auto.from_pretrained(model_id, **kwargs)
        except TypeError:  # lightweight mocks that do not take attn_implementation
            kwargs.pop("attn_implementation")
            model = auto.from_pretrained(model_id, **kwargs)
    except ValueError as exc:
        raise ScopeInputError(f"could not load {model_id!r}: {exc}") from exc
    model.eval()
    return model


def _hf_parts(model: Any, model_type: str) -> tuple[Any | None, Callable[[Any], Any], Any]:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ScopeInputError("model has no lm_head")
    base = getattr(model, "transformer" if model_type == "gpt2" else "model", None)
    norm = (
        getattr(base, "ln_f" if model_type == "gpt2" else "norm", None)
        if base is not None
        else None
    )
    if base is None:
        norm = getattr(model, "norm", None)  # lightweight mock without a backbone
    if norm is None:
        raise ScopeInputError("could not locate the final norm layer of this model")
    return base, norm, lm_head


def _hf_forward(model: Any, base: Any | None, inputs: dict[str, Any], want_attentions: bool) -> Any:
    if base is not None:
        return base(
            **inputs,
            output_attentions=want_attentions,
            output_hidden_states=True,
            use_cache=False,
        )
    try:
        return model(
            **inputs,
            output_attentions=want_attentions,
            output_hidden_states=True,
            use_cache=False,
            logits_to_keep=1,
        )
    except TypeError:
        return model(**inputs, output_attentions=want_attentions, output_hidden_states=True)


def _guarded_forward(model: Any, base: Any | None, inputs: dict[str, Any], per_layer: int) -> Any:
    """Forward with ``output_attentions=False`` without letting SDPA allocate a quadratic matrix."""

    def run() -> Any:
        return _hf_forward(model, base, inputs, False)

    attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if attn_impl == "eager":
        if per_layer > MAX_SINGLE_LAYER_ATTN_ELEMENTS:
            raise ScopeInputError(
                f"eager attention would allocate {per_layer} elements per layer "
                f"(limit {MAX_SINGLE_LAYER_ATTN_ELEMENTS})"
            )
        return run()
    try:
        with torch.nn.attention.sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
        ):
            return run()
    except RuntimeError:
        pass
    if per_layer > MAX_SINGLE_LAYER_ATTN_ELEMENTS:
        raise ScopeInputError(
            f"no fused attention kernel available and the math fallback would allocate "
            f"{per_layer} elements per layer (limit {MAX_SINGLE_LAYER_ATTN_ELEMENTS})"
        )
    with torch.nn.attention.sdpa_kernel([SDPBackend.MATH]):
        return run()


def lens_hf(
    model_id_or_dir: str,
    prompt: str,
    *,
    pos: int = -1,
    all_positions: bool = False,
    top_k: int = 5,
) -> LensTrace:
    _validate_top_k(top_k)
    tf = _import_transformers()
    tokenizer = tf.AutoTokenizer.from_pretrained(model_id_or_dir)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    token_ids: list[int] = [int(t) for t in enc["input_ids"][0].tolist()]
    seq_len = len(token_ids)
    if seq_len < 1:
        raise ScopeInputError("prompt encodes to 0 tokens")
    inputs: dict[str, Any] = {k: enc[k] for k in ("input_ids", "attention_mask") if k in enc}
    mask = inputs.get("attention_mask")
    has_padding = isinstance(mask, torch.Tensor) and bool((mask == 0).any().item())
    tokens = [tokenizer.decode([t], skip_special_tokens=False) for t in token_ids]

    cfg: Any = None
    auto_config = getattr(tf, "AutoConfig", None)
    if auto_config is not None:
        try:
            cfg = auto_config.from_pretrained(model_id_or_dir)
        except (OSError, ValueError):
            cfg = None

    def budget(c: Any) -> tuple[int | None, int | None]:
        return _cfg_int(c, "num_hidden_layers", "n_layer"), _cfg_int(
            c, "num_attention_heads", "n_head"
        )

    def check_ctx(c: Any) -> None:
        max_ctx = _max_ctx(c)
        if max_ctx is not None and seq_len > max_ctx:
            raise ScopeInputError(f"prompt has {seq_len} tokens; model context is {max_ctx}")

    positions = _resolve_positions(seq_len, pos, all_positions)
    warnings: list[str] = []
    n_layers: int | None = None
    n_heads: int | None = None
    want = True
    model: Any = None
    model_type: str | None = None
    if cfg is not None:
        model_type = _check_model_type(cfg)
        check_ctx(cfg)
        n_layers, n_heads = budget(cfg)
        if n_layers is not None and n_heads is not None:
            want = n_layers * n_heads * seq_len * seq_len <= MAX_ATTN_ELEMENTS
            _check_mask_budget(cfg, seq_len, want_attentions=want, has_padding=has_padding)
    with torch.inference_mode():
        model = _load_hf_model(tf, model_id_or_dir, want_attentions=want)
        if cfg is None:
            cfg = getattr(model, "config", None)
            model_type = _check_model_type(cfg)
            check_ctx(cfg)
            n_layers, n_heads = budget(cfg)
            if n_layers is not None and n_heads is not None:
                needed = n_layers * n_heads * seq_len * seq_len <= MAX_ATTN_ELEMENTS
                if needed != want:
                    want = needed
                    _check_mask_budget(cfg, seq_len, want_attentions=want, has_padding=has_padding)
                    model = _load_hf_model(tf, model_id_or_dir, want_attentions=want)
        assert model_type is not None
        base, norm, lm_head = _hf_parts(model, model_type)
        per_layer = (n_heads or 0) * seq_len * seq_len
        if want:
            outputs = _hf_forward(model, base, inputs, True)
        else:
            warnings.append("attention_omitted_budget")
            outputs = _guarded_forward(model, base, inputs, per_layer)
        hidden = list(outputs.hidden_states)
        attentions = getattr(outputs, "attentions", None)
        if n_layers is None:
            n_layers = len(hidden) - 1
        if n_heads is None and attentions and attentions[0] is not None:
            n_heads = int(attentions[0].shape[1])
        if n_layers <= 0 or n_heads is None or n_heads <= 0:
            raise ScopeInputError("could not determine n_layers / n_heads for this model")
        if len(hidden) != n_layers + 1:
            raise ScopeInputError("model returned an unexpected number of hidden states")
        if want and n_layers * n_heads * seq_len * seq_len > MAX_ATTN_ELEMENTS:
            want = False
            warnings.append("attention_omitted_budget")
        layers = _build_layers(
            hidden,
            norm=norm,
            last_is_normed=True,
            lm_head=lm_head,
            positions=positions,
            tokens=tokens,
            top_k=top_k,
            decode=lambda tid: tokenizer.decode([tid], skip_special_tokens=False),
        )
        attention = _attention_to_lists(attentions, n_layers) if want else None
        if want and attention is None:
            warnings.append("attention_unavailable")
    return LensTrace(
        model_id=model_id_or_dir,
        prompt=prompt,
        n_layers=n_layers,
        n_heads=n_heads,
        token_ids=token_ids,
        tokens=tokens,
        positions=positions,
        layers=layers,
        attention=attention,
        warnings=warnings,
    )


# --------------------------------------------------------------------------------------
# CLI plugin
# --------------------------------------------------------------------------------------


def _handle_lens(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint: Path | None = args.checkpoint
    hf: str | None = args.hf
    top_k: int = args.top_k
    _validate_top_k(top_k)
    if (checkpoint is None) == (hf is None):
        raise ScopeInputError("provide exactly one of a checkpoint directory or --hf")
    if hf is not None:
        trace = lens_hf(
            hf, args.prompt, pos=args.pos, all_positions=bool(args.all_positions), top_k=top_k
        )
    else:
        assert checkpoint is not None
        trace = lens_toy(
            checkpoint,
            args.prompt,
            pos=args.pos,
            all_positions=bool(args.all_positions),
            top_k=top_k,
        )
    return trace.to_dict()


def register_cli(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    parser = subparsers.add_parser("lens", help="logit lens and attention capture")
    parser.add_argument("checkpoint", type=Path, nargs="?", default=None, help="toy checkpoint dir")
    parser.add_argument("--hf", default=None, metavar="MODEL_ID_OR_DIR", help="Hugging Face model")
    parser.add_argument("--prompt", required=True, help="prompt text")
    parser.add_argument("--pos", type=int, default=-1, help="token position (default: last)")
    parser.add_argument("--all-positions", action="store_true", help="emit every position")
    parser.add_argument("--top-k", type=int, default=5, help="candidates per prediction")
    parser.set_defaults(handler=_handle_lens)
