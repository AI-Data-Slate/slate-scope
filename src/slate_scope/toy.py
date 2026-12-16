"""A tiny CPU-trainable GPT, its deterministic trainer and checkpoint (de)serialization."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.attention
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.attention import SDPBackend

from slate_scope.schema import (
    ScopeInputError,
    ToyConfig,
    ToyTrainStep,
    ToyTrainSummary,
    VocabFile,
    reject_duplicate_keys,
)

MAX_TOY_VOCAB_SIZE = 127
MAX_TOY_D_MODEL = 512
MAX_TOY_LAYERS = 16
MAX_TOY_D_FF = 2048
MAX_TOY_BLOCK_SIZE = 1024
MAX_TOY_ATTN_ELEMENTS = 16_777_216

SEQ_LEN = 32
BATCH_SIZE = 8
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 0.01
MIN_SEED = -0x8000_0000_0000_0000
MAX_SEED = 0xFFFF_FFFF_FFFF_FFFF

_SNIPPETS = (
    """def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

print([fibonacci(i) for i in range(10)])
""",
    """def softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    total = sum(es)
    return [e / total for e in es]

print(softmax([1.0, 2.0, 3.0]))
""",
    """class Counter:
    def __init__(self):
        self.counts = {}

    def add(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1

    def most_common(self):
        return max(self.counts, key=self.counts.get)
""",
    """Transformer notes:
A token embedding maps each token id to a vector.
A position embedding tells the model where each token sits.
Each block applies layer norm, causal self-attention, and a small MLP.
Residual connections add each block output back to its input.
The final layer norm feeds a linear head that predicts the next token.
""",
    """Attention notes:
Queries are compared with keys to score every earlier position.
A causal mask hides future tokens so the model cannot peek ahead.
Softmax turns the scores into weights that sum to one.
The weights mix the value vectors into a new representation.
Several heads look at the same sequence in different ways.
""",
    """for i in range(1, 16):
    if i % 15 == 0:
        print("fizzbuzz")
    elif i % 5 == 0:
        print("buzz")
    elif i % 3 == 0:
        print("fizz")
    else:
        print(i)
""",
    """def is_prime(n):
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True

primes = [n for n in range(50) if is_prime(n)]
""",
    """Training notes:
The loss is the average negative log likelihood of the next token.
A learning rate that is too large makes the loss jump around.
A learning rate that is too small makes the loss fall very slowly.
Gradient norms that explode or vanish are a sign of trouble.
The optimizer nudges every weight a little after each step.
""",
    """def merge_sort(xs):
    if len(xs) <= 1:
        return xs
    mid = len(xs) // 2
    left, right = merge_sort(xs[:mid]), merge_sort(xs[mid:])
    out = []
    while left and right:
        out.append(left.pop(0) if left[0] <= right[0] else right.pop(0))
    return out + left + right
""",
    """def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def matmul(a, b):
    cols = list(zip(*b))
    return [[dot(row, col) for col in cols] for row in a]

print(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))
""",
    """Logit lens notes:
Project the residual stream after every layer through the output head.
Early layers often predict common or copied tokens.
Later layers sharpen the distribution toward the true next token.
Entropy falls as the model grows more certain of its answer.
""",
    """def word_count(text):
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

print(word_count("the cat and the hat and the bat"))
""",
)

DEFAULT_CORPUS = "\n".join(_SNIPPETS * 2)


# --------------------------------------------------------------------------------------
# Vocabulary / corpus helpers
# --------------------------------------------------------------------------------------


def build_vocab(text: str) -> VocabFile:
    """``<unk>`` at id 0 followed by the sorted set of single characters in ``text``."""
    itos = ["<unk>", *sorted(set(text))]
    return VocabFile(itos=itos, stoi={tok: i for i, tok in enumerate(itos)})


def encode_text(text: str, vocab: VocabFile) -> list[int]:
    return [vocab.stoi.get(ch, vocab.unk_id) for ch in text]


def decode_ids(ids: list[int], vocab: VocabFile) -> str:
    return "".join(vocab.itos[i] if 0 <= i < len(vocab.itos) else vocab.unk_token for i in ids)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ToyConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_model = cfg.d_model
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, capture_attentions: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t, _ = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        att: torch.Tensor | None = None
        if capture_attentions:
            scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            mask = ~torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(mask, float("-inf"))
            att = F.softmax(scores, dim=-1)
            y = att @ v
        else:
            per_layer_attn_elements = b * self.n_heads * t * t
            y = None
            try:
                with torch.nn.attention.sdpa_kernel(
                    [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
                ):
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            except RuntimeError:
                y = None
            if y is None:
                if per_layer_attn_elements > MAX_TOY_ATTN_ELEMENTS:
                    raise ValueError(
                        f"attention matrix too large for the math fallback: "
                        f"{per_layer_attn_elements} > {MAX_TOY_ATTN_ELEMENTS} elements"
                    )
                with torch.nn.attention.sdpa_kernel([SDPBackend.MATH]):
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.proj(y), att


class Block(nn.Module):
    def __init__(self, cfg: ToyConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(
        self, x: torch.Tensor, capture_attentions: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        a, att = self.attn(self.ln_1(x), capture_attentions)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, att


class ToyGPT(nn.Module):
    def __init__(self, cfg: ToyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(_init_weights)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward_with_trace(
        self, idx: torch.Tensor, *, capture_attentions: bool = True
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
        if idx.dim() != 2:
            raise ValueError("idx must have shape (batch, seq_len) or (seq_len,)")
        batch, seq_len = int(idx.shape[0]), int(idx.shape[1])
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if seq_len > self.cfg.block_size:
            raise ValueError(f"seq_len {seq_len} exceeds block_size {self.cfg.block_size}")
        if capture_attentions:
            est = batch * self.cfg.n_layers * self.cfg.n_heads * seq_len * seq_len
            if est > MAX_TOY_ATTN_ELEMENTS:
                raise ValueError(
                    f"attention capture too large: {est} > {MAX_TOY_ATTN_ELEMENTS} elements"
                )
        pos = torch.arange(seq_len, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        residuals: list[torch.Tensor] = [x]
        attentions: list[torch.Tensor] = []
        for block in self.blocks:
            x, att = block(x, capture_attentions)
            residuals.append(x)
            if att is not None:
                attentions.append(att)
        logits = self.lm_head(self.ln_f(x))
        return logits, residuals, attentions

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.forward_with_trace(idx, capture_attentions=False)[0]


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module) -> int:
    """Unique parameter count (tied weights counted once)."""
    return sum(p.numel() for p in set(model.parameters()))


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_toy_checkpoint(model: ToyGPT, cfg: ToyConfig, vocab: VocabFile, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "config.json", cfg.to_dict())
    _write_json(out_dir / "vocab.json", vocab.to_dict())
    state = {
        k: v.detach().clone().contiguous()
        for k, v in model.state_dict().items()
        if not (cfg.tie_weights and k == "lm_head.weight")
    }
    save_file(state, str(out_dir / "model.safetensors"))


def expected_tensor_shapes(cfg: ToyConfig) -> dict[str, tuple[int, ...]]:
    d, ff = cfg.d_model, cfg.d_ff
    shapes: dict[str, tuple[int, ...]] = {
        "tok_emb.weight": (cfg.vocab_size, d),
        "pos_emb.weight": (cfg.block_size, d),
    }
    for i in range(cfg.n_layers):
        p = f"blocks.{i}"
        shapes[f"{p}.ln_1.weight"] = (d,)
        shapes[f"{p}.ln_1.bias"] = (d,)
        shapes[f"{p}.attn.qkv.weight"] = (3 * d, d)
        shapes[f"{p}.attn.proj.weight"] = (d, d)
        shapes[f"{p}.ln_2.weight"] = (d,)
        shapes[f"{p}.ln_2.bias"] = (d,)
        shapes[f"{p}.mlp.0.weight"] = (ff, d)
        shapes[f"{p}.mlp.0.bias"] = (ff,)
        shapes[f"{p}.mlp.2.weight"] = (d, ff)
        shapes[f"{p}.mlp.2.bias"] = (d,)
    shapes["ln_f.weight"] = (d,)
    shapes["ln_f.bias"] = (d,)
    if not cfg.tie_weights:
        shapes["lm_head.weight"] = (cfg.vocab_size, d)
    return shapes


def _parse_constant_reject(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=_parse_constant_reject,
        )
    except (ValueError, OSError) as exc:
        raise ScopeInputError(f"{path.name}: {exc}") from exc


def load_toy_checkpoint(ckpt_dir: Path) -> tuple[ToyGPT, ToyConfig, VocabFile]:
    """Load a checkpoint, validating everything before any ``ToyGPT`` is constructed."""
    try:
        cfg = ToyConfig.from_dict(_read_json(ckpt_dir / "config.json"))
        vocab = VocabFile.from_dict(_read_json(ckpt_dir / "vocab.json"))
    except ValueError as exc:
        raise ScopeInputError(str(exc)) from exc
    if cfg.vocab_size != vocab.vocab_size:
        raise ScopeInputError("config.vocab_size does not match vocab.json")
    if vocab.unk_id != 0 or vocab.itos[0] != vocab.unk_token:
        raise ScopeInputError("vocab.json must have unk_token at id 0")
    for name, value, limit in (
        ("vocab_size", cfg.vocab_size, MAX_TOY_VOCAB_SIZE),
        ("d_model", cfg.d_model, MAX_TOY_D_MODEL),
        ("n_layers", cfg.n_layers, MAX_TOY_LAYERS),
        ("d_ff", cfg.d_ff, MAX_TOY_D_FF),
        ("block_size", cfg.block_size, MAX_TOY_BLOCK_SIZE),
    ):
        if value > limit:
            raise ScopeInputError(f"config.{name}={value} exceeds the toy limit {limit}")
    expected = expected_tensor_shapes(cfg)
    weights_path = ckpt_dir / "model.safetensors"
    try:
        max_bytes = 4 * sum(math.prod(s) for s in expected.values()) + 1_000_000
        if weights_path.stat().st_size > max_bytes:
            raise ScopeInputError("model.safetensors is larger than the config allows")
        state = load_file(str(weights_path))
    except ScopeInputError:
        raise
    except Exception as exc:
        raise ScopeInputError(f"model.safetensors: {exc}") from exc
    if set(state.keys()) != set(expected.keys()):
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        raise ScopeInputError(f"model.safetensors keys mismatch: missing={missing} extra={extra}")
    clean: dict[str, torch.Tensor] = {}
    for key, t in state.items():
        if tuple(t.shape) != expected[key]:
            raise ScopeInputError(f"tensor {key}: shape {tuple(t.shape)} != {expected[key]}")
        if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ScopeInputError(f"tensor {key}: unsupported dtype {t.dtype}")
        if not bool(torch.isfinite(t).all().item()):
            raise ScopeInputError(f"tensor {key}: contains non-finite values")
        clean[key] = t.to(torch.float32)
    model = ToyGPT(cfg)
    model.load_state_dict(clean, strict=not cfg.tie_weights)
    if cfg.tie_weights:
        model.lm_head.weight = model.tok_emb.weight
    return model, cfg, vocab


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def _prepare_ids(text: str, vocab: VocabFile, min_len: int) -> list[int]:
    base_ids = encode_text(text, vocab)
    if len(base_ids) < min_len:
        base_ids = base_ids * math.ceil(min_len / len(base_ids))
    return base_ids


def train_toy(
    out_dir: Path,
    *,
    steps: int = 120,
    seed: int = 1337,
    corpus: str | None = None,
    tie_weights: bool = True,
) -> ToyTrainSummary:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ScopeInputError("--steps must be an integer >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or not MIN_SEED <= seed <= MAX_SEED:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ScopeInputError(f"--seed must be an integer in [{MIN_SEED}, {MAX_SEED}]")
    text = DEFAULT_CORPUS if corpus is None else corpus
    if len(text) < 2:
        raise ScopeInputError("corpus must contain at least 2 characters")
    vocab = build_vocab(text)
    if vocab.vocab_size > MAX_TOY_VOCAB_SIZE:
        raise ScopeInputError(
            f"corpus has {vocab.vocab_size - 1} distinct characters; "
            f"vocabulary limit is {MAX_TOY_VOCAB_SIZE} including <unk>"
        )
    ids = _prepare_ids(text, vocab, SEQ_LEN + 2)
    data = torch.tensor(ids, dtype=torch.long)

    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    g = torch.Generator().manual_seed(seed)
    cfg = ToyConfig(vocab_size=vocab.vocab_size, tie_weights=tie_weights)
    model = ToyGPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    high = len(ids) - SEQ_LEN - 1
    train_steps: list[ToyTrainStep] = []
    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        starts = torch.randint(0, high, (BATCH_SIZE,), generator=g)
        batch = torch.stack([data[int(s) : int(s) + SEQ_LEN + 1] for s in starts])
        x, y = batch[:, :-1], batch[:, 1:]
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab.vocab_size), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf")).item()
        )
        optimizer.step()
        dt = max(time.perf_counter() - t0, 1e-9)
        train_steps.append(
            ToyTrainStep(
                step=step,
                loss=float(loss.item()),
                grad_norm=grad_norm,
                lr=LEARNING_RATE,
                step_ms=dt * 1000.0,
                tokens_per_s=BATCH_SIZE * SEQ_LEN / dt,
            )
        )
    wall = time.perf_counter() - started
    initial, final = train_steps[0].loss, train_steps[-1].loss
    if initial is None or final is None or not math.isfinite(initial) or not math.isfinite(final):
        raise RuntimeError("training produced a non-finite loss")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    save_toy_checkpoint(model, cfg, vocab, out_dir)
    with (out_dir / "train_log.jsonl").open("w", encoding="utf-8") as fh:
        for row in train_steps:
            fh.write(json.dumps(row.to_dict(), allow_nan=False) + "\n")
    summary = ToyTrainSummary(
        seed=seed,
        steps=steps,
        parameter_count=count_parameters(model),
        initial_loss=initial,
        final_loss=final,
        wall_seconds=wall,
        out_dir=str(out_dir),
        artifacts={
            "config": str(out_dir / "config.json"),
            "vocab": str(out_dir / "vocab.json"),
            "weights": str(out_dir / "model.safetensors"),
            "train_log": str(out_dir / "train_log.jsonl"),
        },
    )
    _write_json(out_dir / "toy_summary.json", summary.to_dict())
    return summary


# --------------------------------------------------------------------------------------
# CLI plugin
# --------------------------------------------------------------------------------------


def _handle_train(args: argparse.Namespace) -> dict[str, Any]:
    corpus: str | None = None
    if args.corpus is not None:
        corpus_path: Path = args.corpus
        corpus = corpus_path.read_text(encoding="utf-8")
    summary = train_toy(
        args.out_dir,
        steps=args.steps,
        seed=args.seed,
        corpus=corpus,
        tie_weights=not args.untied,
    )
    return summary.to_dict()


def register_cli(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    parser = subparsers.add_parser("toy", help="train and inspect the bundled toy GPT")
    toy_sub = parser.add_subparsers(dest="toy_command", required=True)
    train = toy_sub.add_parser("train", help="train the toy GPT on CPU and write a checkpoint")
    train.add_argument("--out-dir", type=Path, required=True, help="checkpoint/run directory")
    train.add_argument("--steps", type=int, default=120)
    train.add_argument("--seed", type=int, default=1337)
    train.add_argument("--corpus", type=Path, default=None, help="UTF-8 text file to train on")
    train.add_argument("--untied", action="store_true", help="do not tie lm_head to tok_emb")
    train.set_defaults(handler=_handle_train)
