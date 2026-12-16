"""Static weight autopsy for ``.safetensors`` (single/sharded) and ``.gguf`` checkpoints.

Headers are validated with hard size limits before any allocation; tensor payloads are only
touched by the optional, budgeted ``--stats`` / ``--lora`` passes, which stream in bounded chunks.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch

from slate_scope.schema import (
    LoraPairSummary,
    ScopeInputError,
    TensorStats,
    TensorSummary,
    VramEstimate,
    WeightCensus,
    reject_duplicate_keys,
)

MAX_HEADER_BYTES = 104_857_600
MAX_INDEX_JSON_BYTES = 16_777_216
MAX_CONFIG_JSON_BYTES = 1_048_576
MAX_STRING_BYTES = 1_048_576
MAX_ARRAY_LEN = 1_000_000
MAX_ARRAY_DEPTH = 4
STATS_CHUNK_ELEMS = 65_536

DEFAULT_CTX = 8192
DEFAULT_MAX_TENSORS = 64
DEFAULT_MAX_EVAL_BYTES = 67_108_864

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "U16": 2,
    "U32": 4,
    "U64": 8,
    "BOOL": 1,
    "C64": 8,
    "F8_E4M3": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1,
    "F8_E5M2FNUZ": 1,
}

STATS_SUPPORTED_DTYPES = frozenset(
    {"F64", "F32", "F16", "BF16", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL"}
)
_FLOAT_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})
_LORA_DTYPES = _FLOAT_DTYPES

# numpy type codes (byte order is prepended at decode time); BF16 is read as int16 and re-viewed.
_NP_CODES: dict[str, str] = {
    "F64": "f8",
    "F32": "f4",
    "F16": "f2",
    "BF16": "i2",
    "I8": "i1",
    "I16": "i2",
    "I32": "i4",
    "I64": "i8",
    "U8": "u1",
    "U16": "u2",
    "U32": "u4",
    "U64": "u8",
    "BOOL": "u1",
}

# ggml type id -> (name, block_size, type_bytes); ggml-org/llama.cpp@692475695d22, types 0..43, 143.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
    143: ("PTQ1_0", 128, 28),
}

# GGUF metadata value types: id -> (struct code, width) for fixed-width scalars.
_GGUF_SCALARS: dict[int, tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9

_LORA_NAME = re.compile(r"^(?P<prefix>.+)\.lora_(?P<role>[ABab])(?:\.weight)?$")


# --------------------------------------------------------------------------------------
# Internal tensor record
# --------------------------------------------------------------------------------------


@dataclass
class _Tensor:
    name: str
    shape: list[int]
    dtype: str
    byte_length: int
    shard: str
    path: Path
    file_offset: int
    endian: str
    stats: TensorStats | None = None

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


@dataclass
class _Checkpoint:
    fmt: str
    tensors: dict[str, _Tensor]
    warnings: list[str]
    unknown_byte_tensors: int
    arch: str | None
    # architecture inputs: n_layers, n_heads, n_kv_heads, hidden_size, head_dim (None if absent)
    n_layers: int | None
    n_heads: int | None
    n_kv_heads: int | None
    hidden_size: int | None
    head_dim: int | None
    arch_known: bool


# --------------------------------------------------------------------------------------
# Safetensors
# --------------------------------------------------------------------------------------


def _loads_strict(raw: bytes, what: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{what}: not valid UTF-8") from exc


def _int_strict(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass
class _StEntry:
    dtype: str
    shape: list[int]
    start: int
    end: int


def _read_safetensors_header(path: Path) -> tuple[dict[str, _StEntry], int]:
    """Validate a safetensors header; returns entries and the absolute payload start offset."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path.name}: file shorter than the 8-byte safetensors prefix")
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        if header_len > MAX_HEADER_BYTES:
            raise ValueError(f"{path.name}: header of {header_len} bytes exceeds MAX_HEADER_BYTES")
        if 8 + header_len > file_size:
            raise ValueError(f"{path.name}: truncated header")
        raw = f.read(header_len)
    obj = _loads_strict(raw, f"{path.name} header")
    if not isinstance(obj, dict):
        raise ValueError(f"{path.name}: header is not a JSON object")
    header: dict[str, Any] = obj
    entries: dict[str, _StEntry] = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"{path.name}: tensor {name!r} entry is not an object")
        entry: dict[str, Any] = spec
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"{path.name}: tensor {name!r} has unsupported dtype {dtype!r}")
        shape = entry.get("shape")
        if not isinstance(shape, list) or not all(_int_strict(d) and d >= 0 for d in shape):  # pyright: ignore[reportUnknownVariableType]
            raise ValueError(f"{path.name}: tensor {name!r} has an invalid shape")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2  # pyright: ignore[reportUnknownArgumentType]
            or not all(_int_strict(o) for o in offsets)  # pyright: ignore[reportUnknownVariableType]
        ):
            raise ValueError(f"{path.name}: tensor {name!r} has invalid data_offsets")
        start, end = int(offsets[0]), int(offsets[1])  # pyright: ignore[reportUnknownArgumentType]
        if start < 0 or end < start:
            raise ValueError(f"{path.name}: tensor {name!r} has invalid data_offsets")
        dims = [int(d) for d in shape]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        if end - start != math.prod(dims) * SAFETENSORS_DTYPE_BYTES[dtype]:
            raise ValueError(f"{path.name}: tensor {name!r} byte length does not match shape")
        entries[name] = _StEntry(dtype, dims, start, end)
    data_bytes = file_size - 8 - header_len
    expected = 0
    for name, e in sorted(entries.items(), key=lambda kv: (kv[1].start, kv[1].end, kv[0])):
        if e.start != expected:
            raise ValueError(f"{path.name}: tensor {name!r} leaves a gap or overlaps at {e.start}")
        expected = e.end
    if expected != data_bytes:
        raise ValueError(f"{path.name}: data_offsets cover {expected} of {data_bytes} bytes")
    return entries, 8 + header_len


def _st_tensor(name: str, e: _StEntry, path: Path, base: int, shard: str) -> _Tensor:
    return _Tensor(
        name=name,
        shape=e.shape,
        dtype=e.dtype,
        byte_length=e.end - e.start,
        shard=shard,
        path=path,
        file_offset=base + e.start,
        endian="<",
    )


def _load_json_config(config_path: Path, warnings: list[str]) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    if config_path.stat().st_size > MAX_CONFIG_JSON_BYTES:
        warnings.append("oversized_config_json")
        return {}
    try:
        obj = _loads_strict(config_path.read_bytes(), "config.json")
    except ValueError:
        warnings.append("invalid_config_json")
        return {}
    if not isinstance(obj, dict):
        warnings.append("invalid_config_json")
        return {}
    return obj  # pyright: ignore[reportUnknownVariableType]


def _pos_int(v: Any) -> int | None:
    return v if _int_strict(v) and v > 0 else None


def _first_pos_int(cfg: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        v = _pos_int(cfg.get(key))
        if v is not None:
            return v
    return None


def _config_arch(cfg: dict[str, Any]) -> str | None:
    model_type = cfg.get("model_type")
    if isinstance(model_type, str) and model_type:
        return model_type
    archs = cfg.get("architectures")
    if isinstance(archs, list) and archs:
        first = archs[0]  # pyright: ignore[reportUnknownVariableType]
        if isinstance(first, str) and first:
            return first
    if "norm_type" in cfg and "d_model" in cfg:
        return "toygpt"
    return None


def _safetensors_checkpoint(tensors: dict[str, _Tensor], config_dir: Path, warnings: list[str]):
    cfg = _load_json_config(config_dir / "config.json", warnings)
    n_heads = _first_pos_int(cfg, ("num_attention_heads", "n_head", "n_heads"))
    return _Checkpoint(
        fmt="safetensors",
        tensors=tensors,
        warnings=warnings,
        unknown_byte_tensors=0,
        arch=_config_arch(cfg),
        n_layers=_first_pos_int(cfg, ("num_hidden_layers", "n_layer", "n_layers")),
        n_heads=n_heads,
        n_kv_heads=_first_pos_int(cfg, ("num_key_value_heads",)),
        hidden_size=_first_pos_int(cfg, ("hidden_size", "n_embd", "d_model")),
        head_dim=_pos_int(cfg.get("head_dim")),
        arch_known=True,
    )


def _load_single_safetensors(path: Path) -> _Checkpoint:
    entries, base = _read_safetensors_header(path)
    tensors = {n: _st_tensor(n, e, path, base, path.name) for n, e in entries.items()}
    warnings: list[str] = []
    return _safetensors_checkpoint(tensors, path.parent, warnings)


def _load_index(index_path: Path) -> _Checkpoint:
    if index_path.stat().st_size > MAX_INDEX_JSON_BYTES:
        raise ValueError(f"{index_path.name}: exceeds MAX_INDEX_JSON_BYTES")
    obj = _loads_strict(index_path.read_bytes(), index_path.name)
    if not isinstance(obj, dict):
        raise ValueError(f"{index_path.name}: not a JSON object")
    weight_map = obj.get("weight_map")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{index_path.name}: weight_map must be a non-empty object")
    index_dir = index_path.parent.resolve()
    mapping: dict[str, str] = {}
    for tname, shard_name in weight_map.items():  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(shard_name, str) or not shard_name:
            raise ValueError(f"{index_path.name}: weight_map[{tname!r}] is not a shard name")
        if Path(shard_name).is_absolute() or not (index_dir / shard_name).resolve().is_relative_to(
            index_dir
        ):
            raise ValueError(f"{index_path.name}: shard {shard_name!r} escapes the checkpoint dir")
        mapping[str(tname)] = shard_name  # pyright: ignore[reportUnknownArgumentType]
    headers: dict[str, tuple[dict[str, _StEntry], int]] = {}
    for shard_name in sorted(set(mapping.values())):
        shard_path = index_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing shard file: {shard_name}")
        headers[shard_name] = _read_safetensors_header(shard_path)
    tensors: dict[str, _Tensor] = {}
    for tname, shard_name in mapping.items():
        entries, base = headers[shard_name]
        if tname not in entries:
            raise ValueError(f"{index_path.name}: {tname!r} missing from shard {shard_name}")
        tensors[tname] = _st_tensor(tname, entries[tname], index_dir / shard_name, base, shard_name)
    warnings: list[str] = []
    for shard_name in sorted(headers):
        for tname in sorted(headers[shard_name][0]):
            if tname not in mapping:
                warnings.append(f"unmapped_shard_tensor:{shard_name}:{tname}")
    return _safetensors_checkpoint(tensors, index_dir, warnings)


# --------------------------------------------------------------------------------------
# GGUF
# --------------------------------------------------------------------------------------


def _check_header_pos(pos: int, need: int, file_size: int) -> None:
    """Raise before reading/skipping ``need`` bytes at ``pos`` if the header bounds are broken."""
    if need < 0 or pos + need > MAX_HEADER_BYTES:
        raise ValueError("GGUF header exceeds MAX_HEADER_BYTES")
    if pos + need > file_size:
        raise ValueError("GGUF header is truncated")


class _GgufReader:
    def __init__(self, f: BinaryIO, file_size: int, endian: str, pos: int) -> None:
        self.f = f
        self.file_size = file_size
        self.endian = endian
        self.pos = pos

    def take(self, n: int) -> bytes:
        _check_header_pos(self.pos, n, self.file_size)
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError("GGUF header is truncated")
        self.pos += n
        return data

    def skip(self, n: int) -> None:
        _check_header_pos(self.pos, n, self.file_size)
        self.f.seek(n, 1)
        self.pos += n

    def unpack(self, code: str) -> Any:
        fmt = self.endian + code
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def _string_len(self) -> int:
        n = int(self.unpack("Q"))
        if n > MAX_STRING_BYTES:
            raise ValueError(f"GGUF string of {n} bytes exceeds MAX_STRING_BYTES")
        return n

    def string(self) -> str:
        return self.take(self._string_len()).decode("utf-8")

    def skip_array(self, depth: int) -> None:
        if depth > MAX_ARRAY_DEPTH:
            raise ValueError("GGUF array nesting exceeds MAX_ARRAY_DEPTH")
        elem_type = int(self.unpack("I"))
        count = int(self.unpack("Q"))
        if elem_type not in _GGUF_SCALARS and elem_type not in (_GGUF_STRING, _GGUF_ARRAY):
            raise ValueError(f"unknown GGUF array element type {elem_type}")
        if count > MAX_ARRAY_LEN:
            raise ValueError(f"GGUF array of {count} elements exceeds MAX_ARRAY_LEN")
        if elem_type in _GGUF_SCALARS:
            self.skip(count * _GGUF_SCALARS[elem_type][1])
        elif elem_type == _GGUF_STRING:
            for _ in range(count):
                self.skip(self._string_len())
        else:
            for _ in range(count):
                self.skip_array(depth + 1)

    def value(self, vtype: int) -> Any:
        if vtype == _GGUF_STRING:
            return self.string()
        if vtype == _GGUF_ARRAY:
            self.skip_array(1)
            return None
        if vtype not in _GGUF_SCALARS:
            raise ValueError(f"unknown GGUF metadata value_type {vtype}")
        return self.unpack(_GGUF_SCALARS[vtype][0])


def _load_gguf(path: Path) -> _Checkpoint:
    file_size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8 or prefix[:4] != b"GGUF":
            raise ValueError(f"{path.name}: not a GGUF file")
        (raw_ver,) = struct.unpack("<I", prefix[4:8])
        endian: str
        if raw_ver in (2, 3):
            endian = "<"
        elif (raw_ver & 0xFFFF) == 0 and struct.unpack(">I", prefix[4:8])[0] in (2, 3):
            endian = ">"
        else:
            raise ValueError(f"{path.name}: unsupported GGUF version")
        rd = _GgufReader(f, file_size, endian, 8)
        tensor_count = int(rd.unpack("Q"))
        kv_count = int(rd.unpack("Q"))
        if tensor_count > MAX_ARRAY_LEN or kv_count > MAX_ARRAY_LEN:
            raise ValueError(f"{path.name}: tensor/metadata count exceeds MAX_ARRAY_LEN")
        kv: dict[str, Any] = {}
        alignment = 32
        for _ in range(kv_count):
            key = rd.string()
            if key in kv:
                raise ValueError(f"{path.name}: duplicate GGUF metadata key {key!r}")
            vtype = int(rd.unpack("I"))
            value = rd.value(vtype)
            kv[key] = value
            if key == "general.alignment":
                if vtype != 4:
                    raise ValueError(f"{path.name}: general.alignment must be uint32")
                alignment = int(value)
        if alignment == 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"{path.name}: invalid GGUF alignment {alignment}")
        infos: list[tuple[str, list[int], int, int]] = []
        seen: set[str] = set()
        for _ in range(tensor_count):
            name = rd.string()
            if name in seen:
                raise ValueError(f"{path.name}: duplicate GGUF tensor name {name!r}")
            seen.add(name)
            n_dims = int(rd.unpack("I"))
            if n_dims < 1 or n_dims > 4:
                raise ValueError(f"{path.name}: tensor {name!r} has n_dims={n_dims}")
            raw_dims = [int(rd.unpack("Q")) for _ in range(n_dims)]
            if any(d <= 0 for d in raw_dims):
                raise ValueError(f"{path.name}: tensor {name!r} has a zero dimension")
            ggml_type = int(rd.unpack("I"))
            offset = int(rd.unpack("Q"))
            infos.append((name, raw_dims, ggml_type, offset))
    data_offset = ((rd.pos + alignment - 1) // alignment) * alignment
    if data_offset > file_size:
        raise ValueError(f"{path.name}: tensor data section starts past end of file")

    warnings: list[str] = []
    tensors: dict[str, _Tensor] = {}
    unknown = 0
    expected = 0
    after_unknown = False
    for name, raw_dims, ggml_type, offset in infos:
        if offset % alignment != 0 or offset < expected:
            raise ValueError(f"{path.name}: tensor {name!r} has a misaligned/overlapping offset")
        if not after_unknown and offset != expected:
            raise ValueError(f"{path.name}: tensor {name!r} offset leaves a gap or overlaps")
        info = GGML_TYPES.get(ggml_type)
        if info is None:
            if data_offset + offset + alignment > file_size:
                raise ValueError(f"{path.name}: tensor {name!r} is truncated")
            expected = offset + alignment
            after_unknown = True
            dtype, byte_length = f"UNKNOWN_{ggml_type}", 0
            unknown += 1
            warnings.append(f"unknown_ggml_type:{ggml_type}")
        else:
            dtype, block, type_bytes = info
            if block > 1 and raw_dims[0] % block != 0:
                raise ValueError(f"{path.name}: tensor {name!r} row is not a multiple of {block}")
            byte_length = (math.prod(raw_dims) // block) * type_bytes
            padded_end = ((offset + byte_length + alignment - 1) // alignment) * alignment
            if data_offset + padded_end > file_size:
                raise ValueError(f"{path.name}: tensor {name!r} payload is truncated")
            expected = padded_end
            after_unknown = False
        tensors[name] = _Tensor(
            name=name,
            shape=list(reversed(raw_dims)),
            dtype=dtype,
            byte_length=byte_length,
            shard=path.name,
            path=path,
            file_offset=data_offset + offset,
            endian=endian,
        )

    arch_raw = kv.get("general.architecture")
    arch = arch_raw if isinstance(arch_raw, str) and arch_raw else None

    def kv_int(suffix: str) -> int | None:
        return None if arch is None else _pos_int(kv.get(f"{arch}.{suffix}"))

    return _Checkpoint(
        fmt="gguf",
        tensors=tensors,
        warnings=warnings,
        unknown_byte_tensors=unknown,
        arch=arch,
        n_layers=kv_int("block_count"),
        n_heads=kv_int("attention.head_count"),
        n_kv_heads=kv_int("attention.head_count_kv"),
        hidden_size=kv_int("embedding_length"),
        head_dim=kv_int("attention.key_length"),
        arch_known=arch is not None,
    )


# --------------------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------------------


def _load_checkpoint(path: Path) -> _Checkpoint:
    if not path.exists():
        raise FileNotFoundError(f"no such checkpoint: {path}")
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        single = path / "model.safetensors"
        if index.is_file():
            return _load_index(index)
        if single.is_file():
            return _load_single_safetensors(single)
        sts = sorted(p for p in path.glob("*.safetensors") if p.is_file())
        if len(sts) > 1:
            raise FileNotFoundError(f"{path}: ambiguous, {len(sts)} .safetensors files")
        if sts:
            return _load_single_safetensors(sts[0])
        ggufs = sorted(p for p in path.glob("*.gguf") if p.is_file())
        if len(ggufs) > 1:
            raise FileNotFoundError(f"{path}: ambiguous, {len(ggufs)} .gguf files")
        if ggufs:
            return _load_gguf(ggufs[0])
        raise FileNotFoundError(f"{path}: no .safetensors or .gguf checkpoint found")
    name = path.name
    if name.endswith(".gguf"):
        return _load_gguf(path)
    if name.endswith(".index.json"):
        return _load_index(path)
    if name.endswith(".safetensors"):
        return _load_single_safetensors(path)
    raise ValueError(f"{path}: unsupported checkpoint file (expected .safetensors/.gguf)")


# --------------------------------------------------------------------------------------
# Payload decoding and streaming statistics
# --------------------------------------------------------------------------------------


def _decode_numpy(raw: bytes, dtype: str, endian: str) -> np.ndarray[Any, Any]:
    """Decode raw payload bytes into a writable, native-order numpy array."""
    code = _NP_CODES[dtype]
    src = np.frombuffer(raw, dtype=np.dtype(endian + code))
    return src.astype(np.dtype(code))


def _float_tensor(arr: np.ndarray[Any, Any], dtype: str) -> torch.Tensor:
    """Native-precision torch tensor: float64 for F64, float32 for F32/F16/BF16."""
    t = torch.from_numpy(arr)
    if dtype == "BF16":
        return t.view(torch.bfloat16).to(torch.float32)
    if dtype == "F16":
        return t.to(torch.float32)
    return t


def _stream_stats(t: _Tensor) -> TensorStats:
    numel = t.numel
    if numel == 0:
        return TensorStats(mean=None, std=None, abs_max=None, zero_frac=None, nonfinite_count=0)
    width = SAFETENSORS_DTYPE_BYTES[t.dtype]
    is_float = t.dtype in _FLOAT_DTYPES
    n_a, s_a, mu_a, m2_a = 0, 0.0, 0.0, 0.0
    abs_max: float | None = None
    zero_count = 0
    nonfinite = 0
    with t.path.open("rb") as f:
        f.seek(t.file_offset)
        left = numel
        while left > 0:
            n = min(left, STATS_CHUNK_ELEMS)
            raw = f.read(n * width)
            if len(raw) != n * width:
                raise ValueError(f"{t.path.name}: truncated payload for tensor {t.name!r}")
            left -= n
            arr = _decode_numpy(raw, t.dtype, t.endian)
            del raw
            mask: np.ndarray[Any, Any] | None
            if is_float:
                if t.dtype == "BF16":
                    wide = (arr.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
                    src = wide.astype(np.float64)
                    del wide
                else:
                    src = arr.astype(np.float64)
                del arr
                mask = np.isfinite(src)
                k_fin = int(np.count_nonzero(mask))
                nonfinite += n - k_fin
                if k_fin == 0:
                    del src, mask
                    continue
                zero_count += int(np.count_nonzero(mask & (src == 0.0)))
                clean = np.where(mask, src, 0.0)
                del src
            else:
                k_fin = n
                zero_count += int(np.count_nonzero(arr == 0))
                mask = None
                clean = arr.astype(np.float64)
                del arr
            cmax = float(np.abs(clean).max())
            abs_max = cmax if abs_max is None else max(abs_max, cmax)
            if cmax == 0.0:
                s_b, mu_b, m2_b = 0.0, 0.0, 0.0
                del clean, mask
            else:
                s_b = cmax
                clean /= s_b
                mu_b = float(clean.sum()) / k_fin
                clean -= mu_b
                if mask is not None:
                    clean[~mask] = 0.0
                clean *= clean
                m2_b = float(clean.sum())
                del clean, mask
            if n_a == 0:
                n_a, s_a, mu_a, m2_a = k_fin, s_b, mu_b, m2_b
            elif s_a == 0.0 and s_b == 0.0:
                n_a += k_fin
            elif s_a == 0.0:
                n_new = n_a + k_fin
                mu_new = mu_b * (k_fin / n_new)
                m2_new = m2_b + (mu_b * mu_b) * ((n_a / n_new) * k_fin)
                n_a, s_a, mu_a, m2_a = n_new, s_b, mu_new, m2_new
            elif s_b == 0.0:
                n_new = n_a + k_fin
                mu_new = mu_a * (n_a / n_new)
                m2_new = m2_a + (mu_a * mu_a) * ((n_a / n_new) * k_fin)
                n_a, m2_a, mu_a = n_new, m2_new, mu_new
            else:
                s_new = max(s_a, s_b)
                r_a, r_b = s_a / s_new, s_b / s_new
                mu_ar, mu_br = mu_a * r_a, mu_b * r_b
                m2_ar, m2_br = m2_a * (r_a * r_a), m2_b * (r_b * r_b)
                n_new = n_a + k_fin
                delta = mu_br - mu_ar
                mu_new = mu_ar + delta * (k_fin / n_new)
                m2_new = m2_ar + m2_br + (delta * delta) * ((n_a / n_new) * k_fin)
                n_a, s_a, mu_a, m2_a = n_new, s_new, mu_new, m2_new
    if n_a == 0 or abs_max is None:
        return TensorStats(mean=None, std=None, abs_max=None, zero_frac=0.0, nonfinite_count=numel)
    return TensorStats(
        mean=float(s_a * mu_a),
        std=float(s_a * math.sqrt(max(0.0, m2_a / n_a))),
        abs_max=float(abs_max),
        zero_frac=float(zero_count / numel),
        nonfinite_count=nonfinite,
    )


def _stats_pass(
    ordered: list[_Tensor], max_tensors: int, remaining: int, warnings: list[str]
) -> int:
    warned: set[str] = set()
    for t in ordered[:max_tensors]:
        if t.dtype in STATS_SUPPORTED_DTYPES:
            est = max(t.byte_length, t.numel * 4) + min(t.numel, STATS_CHUNK_ELEMS) * 32
            if est > remaining:
                warnings.append("stats_budget_exhausted")
                break
            remaining -= est
            t.stats = _stream_stats(t)
        elif t.dtype == "C64" or t.dtype.startswith("F8_"):
            tag = f"stats_unsupported_dtype:{t.dtype}"
            if tag not in warned:
                warned.add(tag)
                warnings.append(tag)
        elif "stats_skipped_quantized" not in warned:
            warned.add("stats_skipped_quantized")
            warnings.append("stats_skipped_quantized")
    return remaining


# --------------------------------------------------------------------------------------
# LoRA diagnostics
# --------------------------------------------------------------------------------------


def _read_dense(t: _Tensor) -> torch.Tensor:
    with t.path.open("rb") as f:
        f.seek(t.file_offset)
        raw = f.read(t.byte_length)
    if len(raw) != t.byte_length:
        raise ValueError(f"{t.path.name}: truncated payload for tensor {t.name!r}")
    arr = _decode_numpy(raw, t.dtype, t.endian)
    return _float_tensor(arr, t.dtype).to(torch.float32).reshape(t.shape)


def _lora_pairs(
    ordered: list[_Tensor], fmt: str, remaining: int, warnings: list[str]
) -> list[LoraPairSummary]:
    roles: dict[str, dict[str, _Tensor]] = {}
    for t in ordered:
        m = _LORA_NAME.match(t.name)
        if m is None:
            continue
        role = m.group("role").upper()
        slot = roles.setdefault(m.group("prefix"), {})
        if role in slot:
            warnings.append(f"unpaired_lora:{t.name}")
        else:
            slot[role] = t
    rows: list[LoraPairSummary] = []
    for prefix in sorted(roles):
        slot = roles[prefix]
        if "A" not in slot or "B" not in slot:
            for t in slot.values():
                warnings.append(f"unpaired_lora:{t.name}")
            continue
        a, b = slot["A"], slot["B"]
        embd = fmt == "gguf" and (
            prefix == "token_embd.weight" or prefix.endswith(".token_embd.weight")
        )
        rows.append(_one_pair(prefix, a, b, embd, remaining, warnings))
        if rows[-1].status in ("ok", "dead", "exploding", "nonfinite_or_svd_failed"):
            remaining = _lora_remaining(a, b, embd, remaining)
    return rows


def _lora_est(a: _Tensor, b: _Tensor, embd: bool) -> int:
    m = b.shape[0]
    n = a.shape[0] if embd else a.shape[1]
    k, m_max = min(m, n), max(m, n)
    return a.byte_length + b.byte_length + (a.numel + b.numel) * 4 + (m * n * 3 + 8 * k * m_max) * 4


def _lora_remaining(a: _Tensor, b: _Tensor, embd: bool, remaining: int) -> int:
    return remaining - _lora_est(a, b, embd)


def _one_pair(
    prefix: str, a: _Tensor, b: _Tensor, embd: bool, remaining: int, warnings: list[str]
) -> LoraPairSummary:
    def row(rank: int | None, fro: float | None, sig: float | None, status: str):
        return LoraPairSummary(
            prefix=prefix,
            rank=rank,
            a_shape=list(a.shape),
            b_shape=list(b.shape),
            delta_frobenius=fro,
            sigma_max=sig,
            status=status,
        )

    if len(a.shape) != 2 or len(b.shape) != 2:
        return row(None, None, None, "shape_mismatch")
    if embd:
        mismatch = a.shape[1] != b.shape[1] or a.shape[1] <= 0
        rank_dim = a.shape[1]
    else:
        mismatch = b.shape[1] != a.shape[0] or a.shape[0] <= 0
        rank_dim = a.shape[0]
    if mismatch:
        return row(None, None, None, "shape_mismatch")
    rank = int(rank_dim)
    if a.dtype not in _LORA_DTYPES or b.dtype not in _LORA_DTYPES:
        return row(rank, None, None, "skipped_quantized")
    if _lora_est(a, b, embd) > remaining:
        return row(rank, None, None, "skipped_budget")
    mat_a, mat_b = _read_dense(a), _read_dense(b)
    fro: float | None = None
    sig: float | None = None
    try:
        if bool(torch.isfinite(mat_a).all()) and bool(torch.isfinite(mat_b).all()):
            delta = mat_b @ (mat_a.T if embd else mat_a)
            if bool(torch.isfinite(delta).all()):
                fro = float(torch.linalg.matrix_norm(delta, ord="fro").item())
                sig = float(torch.linalg.matrix_norm(delta, ord=2).item())
    except RuntimeError:
        fro = sig = None
    if fro is None or sig is None or not math.isfinite(fro) or not math.isfinite(sig):
        warnings.append(f"lora_eval_failed:{prefix}")
        return row(rank, None, None, "nonfinite_or_svd_failed")
    status = "dead" if fro < 1e-8 else ("exploding" if sig > 10.0 else "ok")
    return row(rank, fro, sig, status)


# --------------------------------------------------------------------------------------
# Census
# --------------------------------------------------------------------------------------


def inspect_weights(
    path: Path,
    *,
    ctx_len: int = DEFAULT_CTX,
    stats: bool = False,
    lora: bool = False,
    max_tensors: int = DEFAULT_MAX_TENSORS,
    max_eval_bytes: int = DEFAULT_MAX_EVAL_BYTES,
) -> WeightCensus:
    if ctx_len < 1:
        raise ScopeInputError("--ctx must be >= 1")
    if max_tensors < 0:
        raise ScopeInputError("--max-tensors must be >= 0")
    if max_eval_bytes < 0:
        raise ScopeInputError("--max-eval-bytes must be >= 0")
    ck = _load_checkpoint(Path(path))
    warnings = ck.warnings
    ordered = [ck.tensors[n] for n in sorted(ck.tensors)]

    remaining = max_eval_bytes
    if stats:
        remaining = _stats_pass(ordered, max_tensors, remaining, warnings)
    lora_rows: list[LoraPairSummary] = []
    if lora:
        lora_rows = _lora_pairs(ordered, ck.fmt, remaining, warnings)

    total_bytes = sum(t.byte_length for t in ordered)
    dtype_breakdown: dict[str, int] = {}
    for t in ordered:
        dtype_breakdown[t.dtype] = dtype_breakdown.get(t.dtype, 0) + t.byte_length

    n_heads = ck.n_heads
    n_kv_heads = ck.n_kv_heads if ck.n_kv_heads is not None else n_heads
    head_dim = ck.head_dim
    if head_dim is None and ck.hidden_size and n_heads and ck.hidden_size % n_heads == 0:
        head_dim = ck.hidden_size // n_heads
    n_layers = ck.n_layers
    kv_bytes: int | None = None
    vram_gb: float | None = None
    if n_layers and n_kv_heads and head_dim:
        kv_bytes = 2 * n_layers * n_kv_heads * head_dim * ctx_len * 2
        vram_gb = round((total_bytes + kv_bytes) * 1.15 / (1024**3), 4)
    else:
        warnings.append("missing_arch_metadata_for_kv")

    return WeightCensus(
        source=str(path),
        format=ck.fmt,
        arch=ck.arch,
        tensor_count=len(ordered),
        parameter_count=sum(t.numel for t in ordered),
        total_bytes=total_bytes,
        unknown_byte_tensors=ck.unknown_byte_tensors,
        dtype_breakdown=dict(sorted(dtype_breakdown.items())),
        vram_estimate=VramEstimate(
            ctx_len=ctx_len,
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            weights_bytes=total_bytes,
            kv_cache_bytes=kv_bytes,
            est_total_vram_gb=vram_gb,
        ),
        lora_pairs=lora_rows,
        tensors=[
            TensorSummary(
                name=t.name,
                shape=list(t.shape),
                dtype=t.dtype,
                byte_length=t.byte_length,
                shard=t.shard,
                stats=t.stats,
            )
            for t in ordered
        ],
        warnings=warnings,
    )


# --------------------------------------------------------------------------------------
# CLI plugin
# --------------------------------------------------------------------------------------


def _handle_weights(args: argparse.Namespace) -> dict[str, Any]:
    ctx: int = args.ctx
    max_tensors: int = args.max_tensors
    max_eval_bytes: int = args.max_eval_bytes
    if ctx < 1:
        raise ScopeInputError("--ctx must be >= 1")
    if max_tensors < 0:
        raise ScopeInputError("--max-tensors must be >= 0")
    if max_eval_bytes < 0:
        raise ScopeInputError("--max-eval-bytes must be >= 0")
    census = inspect_weights(
        args.path,
        ctx_len=ctx,
        stats=bool(args.stats),
        lora=bool(args.lora),
        max_tensors=max_tensors,
        max_eval_bytes=max_eval_bytes,
    )
    return census.to_dict()


def register_cli(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
) -> None:
    parser = subparsers.add_parser(
        "weights", help="static census of a .safetensors / .gguf checkpoint"
    )
    parser.add_argument("path", type=Path, help="checkpoint file or directory")
    parser.add_argument("--stats", action="store_true", help="bounded per-tensor statistics")
    parser.add_argument("--lora", action="store_true", help="LoRA pair diagnostics")
    parser.add_argument("--max-tensors", type=int, default=DEFAULT_MAX_TENSORS)
    parser.add_argument("--max-eval-bytes", type=int, default=DEFAULT_MAX_EVAL_BYTES)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    parser.set_defaults(handler=_handle_weights)


__all__ = [
    "GGML_TYPES",
    "MAX_ARRAY_DEPTH",
    "MAX_ARRAY_LEN",
    "MAX_CONFIG_JSON_BYTES",
    "MAX_HEADER_BYTES",
    "MAX_INDEX_JSON_BYTES",
    "MAX_STRING_BYTES",
    "SAFETENSORS_DTYPE_BYTES",
    "STATS_CHUNK_ELEMS",
    "STATS_SUPPORTED_DTYPES",
    "inspect_weights",
    "register_cli",
]
