"""Deterministic fixture factories shared by the weight-autopsy tests."""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from slate_scope.toy import train_toy
from slate_scope.weights import GGML_TYPES

TOK_EMB = (torch.arange(128, dtype=torch.float32).reshape(16, 8) * 0.125).contiguous()
ATTN_W = (
    ((torch.arange(64, dtype=torch.float32).reshape(8, 8) - 32.0) * 0.125)
    .to(torch.float16)
    .contiguous()
)
CONFIG = {"n_layers": 1, "n_heads": 2, "hidden_size": 8}


def _write_config(base: Path) -> None:
    (base / "config.json").write_text(json.dumps(CONFIG))


def write_raw_safetensors(path: Path, header: dict[str, object], payload: bytes) -> Path:
    """Write a safetensors file from an explicit header dict (no validation)."""
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return path


def make_safetensors_dir(
    base_dir: Path,
    *,
    sharded: bool = False,
    broken_shard: bool = False,
    bad_traversal: bool = False,
    with_extra_unindexed: bool = False,
    with_unmapped_in_shard: bool = False,
) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    _write_config(base_dir)
    tok = {"tok_emb.weight": TOK_EMB}
    attn = {"blocks.0.attn.weight": ATTN_W}
    if bad_traversal:
        save_file(tok | attn, str(base_dir / "model.safetensors"))
        index = {"weight_map": {"tok_emb.weight": "../escape.safetensors"}}
        (base_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        return base_dir
    if sharded or broken_shard or with_unmapped_in_shard:
        s1 = dict(tok)
        if with_unmapped_in_shard:
            s1["zz.extra.weight"] = torch.ones(2, 2)
        save_file(s1, str(base_dir / "model-00001-of-00002.safetensors"))
        if not broken_shard:
            save_file(attn, str(base_dir / "model-00002-of-00002.safetensors"))
        weight_map = {
            "tok_emb.weight": "model-00001-of-00002.safetensors",
            "blocks.0.attn.weight": "model-00002-of-00002.safetensors",
        }
        (base_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )
        return base_dir
    save_file(tok | attn, str(base_dir / "model.safetensors"))
    if with_extra_unindexed:
        save_file({"other.weight": torch.zeros(4)}, str(base_dir / "extra.safetensors"))
    return base_dir


# ------------------------------------------------------------------------------ GGUF writer


def _s(endian: str, text: str) -> bytes:
    raw = text.encode()
    return struct.pack(endian + "Q", len(raw)) + raw


def kv_u32(endian: str, key: str, value: int) -> bytes:
    return _s(endian, key) + struct.pack(endian + "II", 4, value)


def kv_str(endian: str, key: str, value: str) -> bytes:
    return _s(endian, key) + struct.pack(endian + "I", 8) + _s(endian, value)


def gguf_bytes(
    *,
    version: int = 3,
    endian: str = "<",
    alignment: int = 32,
    kvs: list[bytes] | None = None,
    tensors: list[tuple[str, list[int], int, int, bytes]],
    truncate_tail: int = 0,
) -> bytes:
    """Assemble a GGUF file. tensors: (name, raw_dims, ggml_type, offset, payload)."""
    kv_blobs = list(kvs or [])
    head = b"GGUF" + struct.pack(endian + "I", version)
    head += struct.pack(endian + "QQ", len(tensors), len(kv_blobs)) + b"".join(kv_blobs)
    for name, dims, ggml_type, offset, _ in tensors:
        head += _s(endian, name) + struct.pack(endian + "I", len(dims))
        head += b"".join(struct.pack(endian + "Q", d) for d in dims)
        head += struct.pack(endian + "IQ", ggml_type, offset)
    head += b"\x00" * (-len(head) % alignment)
    data = b""
    for _, _, _, offset, payload in tensors:
        data += b"\x00" * max(0, offset - len(data)) + payload
    blob = head + data
    return blob[: len(blob) - truncate_tail] if truncate_tail else blob


def _payload(type_id: int, byte_length: int, endian: str) -> bytes:
    if type_id == 0:
        return b"".join(struct.pack(endian + "f", i * 0.25) for i in range(256))
    if type_id == 1:
        return np.array(
            [(i - 128) * 0.5 for i in range(256)], dtype=np.dtype(endian + "f2")
        ).tobytes()
    if type_id == 28:
        return np.arange(256, dtype=np.dtype(endian + "f8")).tobytes()
    if type_id == 30:
        t = torch.arange(256, dtype=torch.float32).to(torch.bfloat16).view(torch.int16)
        return t.numpy().astype(np.dtype(endian + "i2")).tobytes()
    if 24 <= type_id <= 27:
        dt = {24: "i1", 25: "i2", 26: "i4", 27: "i8"}[type_id]
        return (np.arange(256) % 100).astype(np.dtype(endian + dt)).tobytes()
    return bytes(((i + type_id) % 251) + 1 for i in range(byte_length))


def _byte_length(type_id: int, n: int) -> int:
    _, block, size = GGML_TYPES[type_id]
    return (n // block) * size


def make_gguf_file(
    base_dir: Path,
    *,
    version: int = 3,
    endian: str = "<",
    alignment: int = 32,
    unknown_type: bool = False,
    missing_arch: bool = False,
    bad_offset: bool = False,
    bad_tensor_offset_align: bool = False,
    bad_alignment: bool = False,
    bad_n_dims: bool = False,
    truncated_final_padding: bool = False,
    types: tuple[int, ...] = (0, 1, 2, 8, 12, 18, 40),
) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    kvs: list[bytes] = []
    if not missing_arch:
        kvs.append(kv_str(endian, "general.architecture", "llama"))
        for key, val in (
            ("block_count", 2),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("embedding_length", 256),
            ("attention.key_length", 64),
        ):
            kvs.append(kv_u32(endian, f"llama.{key}", val))
    if alignment != 32:
        kvs.append(kv_u32(endian, "general.alignment", alignment))
    if bad_alignment:
        kvs = [k for k in kvs if b"general.alignment" not in k]
        kvs.append(kv_u32(endian, "general.alignment", 24))
    entries: list[tuple[str, list[int], int, int, bytes]] = []
    offset = 0
    for i, type_id in enumerate(types):
        n = 256
        byte = _byte_length(type_id, n)
        payload = _payload(type_id, byte, endian)
        padded = -(-byte // alignment) * alignment
        payload += b"\x00" * (padded - byte)
        entries.append((f"t{i}_{GGML_TYPES[type_id][0].lower()}", [n], type_id, offset, payload))
        offset += padded
    if unknown_type:
        entries.append(("t_unknown", [256], 99, offset, b"\x00" * alignment))
    if bad_offset:
        idx = 1 if len(entries) > 1 else 0
        n_, d_, t_, o_, p_ = entries[idx]
        entries[idx] = (n_, d_, t_, o_ + alignment, p_)
    if bad_tensor_offset_align:
        n_, d_, t_, o_, p_ = entries[0]
        entries[0] = (n_, d_, t_, o_ + 1, p_)
    if bad_n_dims:
        n_, _, t_, o_, p_ = entries[0]
        entries[0] = (n_, [1, 1, 1, 1, 256], t_, o_, p_)
    path = base_dir / "model.gguf"
    path.write_bytes(
        gguf_bytes(
            version=version,
            endian=endian,
            alignment=alignment,
            kvs=kvs,
            tensors=entries,
            truncate_tail=1 if truncated_final_padding else 0,
        )
    )
    return path


def make_gguf_lora_file(
    base_dir: Path, *, endian: str = "<", include_token_embd: bool = True
) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)

    def f32(rows: int, cols: int, fn: Callable[[int, int], float]) -> bytes:
        vals = [float(fn(r, c)) for r in range(rows) for c in range(cols)]
        return np.array(vals, dtype=np.dtype(endian + "f4")).tobytes()

    specs: list[tuple[str, list[int], bytes]] = [
        ("layer0.lora_a", [8, 4], f32(4, 8, lambda r, c: 0.25 if r == c else 0.0)),
        ("layer0.lora_b", [4, 12], f32(12, 4, lambda r, c: 1.0 if r == c else 0.0)),
    ]
    if include_token_embd:
        specs += [
            ("token_embd.weight.lora_a", [4, 16], f32(16, 4, lambda i, r: 0.5 if i == r else 0.0)),
            ("token_embd.weight.lora_b", [4, 12], f32(12, 4, lambda o, r: 1.0 if o == r else 0.0)),
        ]
    entries: list[tuple[str, list[int], int, int, bytes]] = []
    offset = 0
    for name, dims, payload in specs:
        entries.append((name, dims, 0, offset, payload))
        offset += -(-len(payload) // 32) * 32
    kvs = [kv_str(endian, "general.architecture", "llama")]
    path = base_dir / "lora.gguf"
    path.write_bytes(gguf_bytes(endian=endian, kvs=kvs, tensors=entries))
    return path


def make_lora_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    a0 = torch.randn(4, 8, generator=g) * 0.25
    b0 = torch.randn(8, 4, generator=g) * 0.25
    tensors = {
        "layer0.lora_A.weight": a0,
        "layer0.lora_B.weight": b0,
        "layer1.lora_A.weight": torch.zeros(4, 8),
        "layer1.lora_B.weight": torch.zeros(8, 4),
        "layer2.lora_A.weight": torch.full((4, 8), 4.0),
        "layer2.lora_B.weight": torch.full((8, 4), 4.0),
        "layer3.lora_A.weight": torch.ones(4, 8),
        "layer3.lora_B.weight": torch.ones(8, 5),
        "layer4.lora_A.weight": torch.ones(4, 8),
    }
    save_file(
        {k: v.contiguous() for k, v in tensors.items()}, str(base_dir / "adapter.safetensors")
    )
    return base_dir


def make_toy_run_dir(base_dir: Path, *, steps: int = 120, seed: int = 1337) -> Path:
    train_toy(base_dir / "toy_run", steps=steps, seed=seed)
    return base_dir / "toy_run"
