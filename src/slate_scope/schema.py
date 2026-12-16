"""Shared JSON artifact schema, validation helpers and the normalized train-log parser."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, cast

SCHEMA_VERSION = "1.0.0"


class ScopeInputError(Exception):
    """Invalid user input (CLI exit code 2). Deliberately not a ``ValueError``."""


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` for ``json.loads`` that rejects duplicate object keys."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


# --------------------------------------------------------------------------------------
# Validation helpers (all raise plain ValueError)
# --------------------------------------------------------------------------------------


def _mapping(data: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{what}: expected a JSON object, got {type(data).__name__}")
    return data


def _need(d: Mapping[str, Any], key: str, what: str) -> Any:
    if key not in d:
        raise ValueError(f"{what}: missing required field {key!r}")
    return d[key]


def _int(v: Any, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{name}: expected int, got {type(v).__name__}")
    return v


def _float(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name}: expected float, got {type(v).__name__}")
    try:
        f = float(v)
    except OverflowError as exc:
        raise ValueError(f"{name}: number out of range") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name}: non-finite float")
    return f


def _str(v: Any, name: str) -> str:
    if not isinstance(v, str):
        raise ValueError(f"{name}: expected str, got {type(v).__name__}")
    return v


def _bool(v: Any, name: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{name}: expected bool, got {type(v).__name__}")
    return v


def _list(v: Any, name: str) -> list[Any]:
    if not isinstance(v, list):
        raise ValueError(f"{name}: expected list, got {type(v).__name__}")
    return v


def _opt[T](v: Any, fn: Callable[[Any, str], T], name: str) -> T | None:
    return None if v is None else fn(v, name)


def _int_list(v: Any, name: str) -> list[int]:
    return [_int(x, f"{name}[]") for x in _list(v, name)]


def _str_list(v: Any, name: str) -> list[str]:
    return [_str(x, f"{name}[]") for x in _list(v, name)]


def _str_map[T](v: Any, fn: Callable[[Any, str], T], name: str) -> dict[str, T]:
    m = _mapping(v, name)
    out: dict[str, T] = {}
    for k, x in m.items():
        if not isinstance(k, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"{name}: non-string key {k!r}")
        out[k] = fn(x, f"{name}[{k!r}]")
    return out


def _check_version(data: Mapping[str, Any], what: str) -> None:
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{what}: unsupported schema_version {data.get('schema_version')!r} "
            f"(expected {SCHEMA_VERSION!r})"
        )


def _jsonify(v: Any) -> Any:
    if isinstance(v, _Schema):
        return v.to_dict()
    if isinstance(v, (list, tuple)):
        return [_jsonify(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonify(x) for k, x in v.items()}
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


class _Schema:
    """Mixin providing a generic, deep-copying ``to_dict``."""

    def to_dict(self) -> dict[str, Any]:
        fields = dataclasses.fields(cast(Any, self))
        return {f.name: _jsonify(getattr(self, f.name)) for f in fields}


# --------------------------------------------------------------------------------------
# Toy model artifacts
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class ToyConfig(_Schema):
    schema_version: str = SCHEMA_VERSION
    vocab_size: int
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    block_size: int = 64
    tie_weights: bool = True
    norm_type: str = "layernorm"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ToyConfig"
        d = _mapping(data, what)
        _check_version(d, what)
        cfg = cls(
            vocab_size=_int(_need(d, "vocab_size", what), "vocab_size"),
            d_model=_int(d.get("d_model", 64), "d_model"),
            n_heads=_int(d.get("n_heads", 4), "n_heads"),
            n_layers=_int(d.get("n_layers", 2), "n_layers"),
            d_ff=_int(d.get("d_ff", 256), "d_ff"),
            block_size=_int(d.get("block_size", 64), "block_size"),
            tie_weights=_bool(d.get("tie_weights", True), "tie_weights"),
            norm_type=_str(d.get("norm_type", "layernorm"), "norm_type"),
        )
        if cfg.vocab_size < 2:
            raise ValueError("ToyConfig: vocab_size must be >= 2")
        if cfg.d_model < 1 or cfg.n_heads < 1:
            raise ValueError("ToyConfig: d_model and n_heads must be >= 1")
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("ToyConfig: d_model must be divisible by n_heads")
        if cfg.n_layers < 1 or cfg.d_ff < 1 or cfg.block_size < 1:
            raise ValueError("ToyConfig: n_layers, d_ff and block_size must be >= 1")
        if cfg.norm_type != "layernorm":
            raise ValueError("ToyConfig: norm_type must be 'layernorm'")
        return cfg


@dataclass(frozen=True, kw_only=True)
class VocabFile(_Schema):
    schema_version: str = SCHEMA_VERSION
    unk_token: str = "<unk>"
    unk_id: int = 0
    itos: list[str]
    stoi: dict[str, int]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "VocabFile"
        d = _mapping(data, what)
        _check_version(d, what)
        itos = _str_list(_need(d, "itos", what), "itos")
        stoi = _str_map(_need(d, "stoi", what), _int, "stoi")
        voc = cls(
            unk_token=_str(d.get("unk_token", "<unk>"), "unk_token"),
            unk_id=_int(d.get("unk_id", 0), "unk_id"),
            itos=itos,
            stoi=stoi,
        )
        if len(itos) < 1:
            raise ValueError("VocabFile: itos must be non-empty")
        if not 0 <= voc.unk_id < len(itos):
            raise ValueError("VocabFile: unk_id out of range")
        if itos[voc.unk_id] != voc.unk_token:
            raise ValueError("VocabFile: itos[unk_id] must equal unk_token")
        if len(set(itos)) != len(itos):
            raise ValueError("VocabFile: itos contains duplicate tokens")
        if len(stoi) != len(itos):
            raise ValueError("VocabFile: stoi and itos differ in size")
        for idx, tok in enumerate(itos):
            if stoi.get(tok) != idx:
                raise ValueError(f"VocabFile: stoi[{tok!r}] does not invert itos")
        return voc


@dataclass(frozen=True, kw_only=True)
class ToyTrainStep(_Schema):
    step: int
    loss: float | None
    grad_norm: float | None = None
    lr: float | None = None
    step_ms: float | None = None
    tokens_per_s: float | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ToyTrainStep"
        d = _mapping(data, what)
        return cls(
            step=_int(_need(d, "step", what), "step"),
            loss=_opt(_need(d, "loss", what), _float, "loss"),
            grad_norm=_opt(d.get("grad_norm"), _float, "grad_norm"),
            lr=_opt(d.get("lr"), _float, "lr"),
            step_ms=_opt(d.get("step_ms"), _float, "step_ms"),
            tokens_per_s=_opt(d.get("tokens_per_s"), _float, "tokens_per_s"),
        )


@dataclass(frozen=True, kw_only=True)
class ToyTrainSummary(_Schema):
    schema_version: str = SCHEMA_VERSION
    seed: int
    steps: int
    parameter_count: int
    initial_loss: float
    final_loss: float
    wall_seconds: float
    out_dir: str
    artifacts: dict[str, str]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ToyTrainSummary"
        d = _mapping(data, what)
        _check_version(d, what)
        return cls(
            seed=_int(_need(d, "seed", what), "seed"),
            steps=_int(_need(d, "steps", what), "steps"),
            parameter_count=_int(_need(d, "parameter_count", what), "parameter_count"),
            initial_loss=_float(_need(d, "initial_loss", what), "initial_loss"),
            final_loss=_float(_need(d, "final_loss", what), "final_loss"),
            wall_seconds=_float(_need(d, "wall_seconds", what), "wall_seconds"),
            out_dir=_str(_need(d, "out_dir", what), "out_dir"),
            artifacts=_str_map(_need(d, "artifacts", what), _str, "artifacts"),
        )


# --------------------------------------------------------------------------------------
# Weight census artifacts
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class TensorStats(_Schema):
    mean: float | None
    std: float | None
    abs_max: float | None
    zero_frac: float | None
    nonfinite_count: int

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "TensorStats"
        d = _mapping(data, what)
        return cls(
            mean=_opt(_need(d, "mean", what), _float, "mean"),
            std=_opt(_need(d, "std", what), _float, "std"),
            abs_max=_opt(_need(d, "abs_max", what), _float, "abs_max"),
            zero_frac=_opt(_need(d, "zero_frac", what), _float, "zero_frac"),
            nonfinite_count=_int(_need(d, "nonfinite_count", what), "nonfinite_count"),
        )


@dataclass(frozen=True, kw_only=True)
class TensorSummary(_Schema):
    name: str
    shape: list[int]
    dtype: str
    byte_length: int
    shard: str
    stats: TensorStats | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "TensorSummary"
        d = _mapping(data, what)
        stats = d.get("stats")
        return cls(
            name=_str(_need(d, "name", what), "name"),
            shape=_int_list(_need(d, "shape", what), "shape"),
            dtype=_str(_need(d, "dtype", what), "dtype"),
            byte_length=_int(_need(d, "byte_length", what), "byte_length"),
            shard=_str(_need(d, "shard", what), "shard"),
            stats=None if stats is None else TensorStats.from_dict(stats),
        )


@dataclass(frozen=True, kw_only=True)
class LoraPairSummary(_Schema):
    prefix: str
    rank: int | None
    a_shape: list[int]
    b_shape: list[int]
    delta_frobenius: float | None
    sigma_max: float | None
    status: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "LoraPairSummary"
        d = _mapping(data, what)
        return cls(
            prefix=_str(_need(d, "prefix", what), "prefix"),
            rank=_opt(_need(d, "rank", what), _int, "rank"),
            a_shape=_int_list(_need(d, "a_shape", what), "a_shape"),
            b_shape=_int_list(_need(d, "b_shape", what), "b_shape"),
            delta_frobenius=_opt(_need(d, "delta_frobenius", what), _float, "delta_frobenius"),
            sigma_max=_opt(_need(d, "sigma_max", what), _float, "sigma_max"),
            status=_str(_need(d, "status", what), "status"),
        )


@dataclass(frozen=True, kw_only=True)
class VramEstimate(_Schema):
    ctx_len: int
    n_layers: int | None
    n_kv_heads: int | None
    head_dim: int | None
    weights_bytes: int
    kv_cache_bytes: int | None
    est_total_vram_gb: float | None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "VramEstimate"
        d = _mapping(data, what)
        return cls(
            ctx_len=_int(_need(d, "ctx_len", what), "ctx_len"),
            n_layers=_opt(_need(d, "n_layers", what), _int, "n_layers"),
            n_kv_heads=_opt(_need(d, "n_kv_heads", what), _int, "n_kv_heads"),
            head_dim=_opt(_need(d, "head_dim", what), _int, "head_dim"),
            weights_bytes=_int(_need(d, "weights_bytes", what), "weights_bytes"),
            kv_cache_bytes=_opt(_need(d, "kv_cache_bytes", what), _int, "kv_cache_bytes"),
            est_total_vram_gb=_opt(
                _need(d, "est_total_vram_gb", what), _float, "est_total_vram_gb"
            ),
        )


@dataclass(frozen=True, kw_only=True)
class WeightCensus(_Schema):
    schema_version: str = SCHEMA_VERSION
    source: str
    format: str
    arch: str | None
    tensor_count: int
    parameter_count: int
    total_bytes: int
    unknown_byte_tensors: int
    dtype_breakdown: dict[str, int]
    vram_estimate: VramEstimate
    lora_pairs: list[LoraPairSummary]
    tensors: list[TensorSummary]
    warnings: list[str]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "WeightCensus"
        d = _mapping(data, what)
        _check_version(d, what)
        return cls(
            source=_str(_need(d, "source", what), "source"),
            format=_str(_need(d, "format", what), "format"),
            arch=_opt(_need(d, "arch", what), _str, "arch"),
            tensor_count=_int(_need(d, "tensor_count", what), "tensor_count"),
            parameter_count=_int(_need(d, "parameter_count", what), "parameter_count"),
            total_bytes=_int(_need(d, "total_bytes", what), "total_bytes"),
            unknown_byte_tensors=_int(
                _need(d, "unknown_byte_tensors", what), "unknown_byte_tensors"
            ),
            dtype_breakdown=_str_map(_need(d, "dtype_breakdown", what), _int, "dtype_breakdown"),
            vram_estimate=VramEstimate.from_dict(_need(d, "vram_estimate", what)),
            lora_pairs=[
                LoraPairSummary.from_dict(x)
                for x in _list(_need(d, "lora_pairs", what), "lora_pairs")
            ],
            tensors=[
                TensorSummary.from_dict(x) for x in _list(_need(d, "tensors", what), "tensors")
            ],
            warnings=_str_list(_need(d, "warnings", what), "warnings"),
        )


# --------------------------------------------------------------------------------------
# Logit-lens artifacts
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class TopKToken(_Schema):
    token_id: int
    token_text: str
    prob: float
    logit: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "TopKToken"
        d = _mapping(data, what)
        return cls(
            token_id=_int(_need(d, "token_id", what), "token_id"),
            token_text=_str(_need(d, "token_text", what), "token_text"),
            prob=_float(_need(d, "prob", what), "prob"),
            logit=_float(_need(d, "logit", what), "logit"),
        )


@dataclass(frozen=True, kw_only=True)
class LayerPrediction(_Schema):
    layer_index: int
    layer_name: str
    position: int
    token_text: str
    entropy_nats: float
    top_k: list[TopKToken]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "LayerPrediction"
        d = _mapping(data, what)
        return cls(
            layer_index=_int(_need(d, "layer_index", what), "layer_index"),
            layer_name=_str(_need(d, "layer_name", what), "layer_name"),
            position=_int(_need(d, "position", what), "position"),
            token_text=_str(_need(d, "token_text", what), "token_text"),
            entropy_nats=_float(_need(d, "entropy_nats", what), "entropy_nats"),
            top_k=[TopKToken.from_dict(x) for x in _list(_need(d, "top_k", what), "top_k")],
        )


def _validate_attention(
    attention: list[Any], *, n_layers: int, n_heads: int, seq_len: int
) -> list[list[list[list[float]]]]:
    if len(attention) != n_layers:
        raise ValueError("LensTrace: attention must have n_layers entries")
    out: list[list[list[list[float]]]] = []
    for layer in attention:
        heads = _list(layer, "attention[layer]")
        if len(heads) != n_heads:
            raise ValueError("LensTrace: attention layer must have n_heads entries")
        head_out: list[list[list[float]]] = []
        for head in heads:
            mat = _list(head, "attention[layer][head]")
            if len(mat) != seq_len:
                raise ValueError("LensTrace: attention head must have seq_len rows")
            rows: list[list[float]] = []
            for row in mat:
                r = _list(row, "attention row")
                if len(r) != seq_len:
                    raise ValueError("LensTrace: attention row must have seq_len entries")
                rows.append([_float(x, "attention value") for x in r])
            head_out.append(rows)
        out.append(head_out)
    return out


@dataclass(frozen=True, kw_only=True)
class LensTrace(_Schema):
    schema_version: str = SCHEMA_VERSION
    model_id: str
    prompt: str
    n_layers: int
    n_heads: int
    token_ids: list[int]
    tokens: list[str]
    positions: list[int]
    layers: list[LayerPrediction]
    attention: list[list[list[list[float]]]] | None
    warnings: list[str] = field(default_factory=lambda: [])

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "LensTrace"
        d = _mapping(data, what)
        _check_version(d, what)
        token_ids = _int_list(_need(d, "token_ids", what), "token_ids")
        tokens = _str_list(_need(d, "tokens", what), "tokens")
        n_layers = _int(_need(d, "n_layers", what), "n_layers")
        n_heads = _int(_need(d, "n_heads", what), "n_heads")
        positions = _int_list(_need(d, "positions", what), "positions")
        layers = [LayerPrediction.from_dict(x) for x in _list(_need(d, "layers", what), "layers")]
        raw_attn = _need(d, "attention", what)
        if len(token_ids) < 1:
            raise ValueError("LensTrace: token_ids must be non-empty")
        if len(tokens) != len(token_ids):
            raise ValueError("LensTrace: tokens and token_ids differ in length")
        if n_layers < 1 or n_heads < 1:
            raise ValueError("LensTrace: n_layers and n_heads must be >= 1")
        if not positions:
            raise ValueError("LensTrace: positions must be non-empty")
        for i, p in enumerate(positions):
            if not 0 <= p < len(token_ids):
                raise ValueError("LensTrace: position out of range")
            if i > 0 and positions[i - 1] >= p:
                raise ValueError("LensTrace: positions must be strictly increasing")
        pos_set = set(positions)
        if len(layers) != (n_layers + 1) * len(positions):
            raise ValueError("LensTrace: layers must cover (n_layers + 1) x positions exactly")
        seen: set[tuple[int, int]] = set()
        for lp in layers:
            if not 0 <= lp.layer_index <= n_layers:
                raise ValueError("LensTrace: layer_index out of range")
            if lp.position not in pos_set:
                raise ValueError("LensTrace: layer position not in positions")
            if lp.entropy_nats < 0.0:
                raise ValueError("LensTrace: entropy_nats must be >= 0")
            if len(lp.top_k) < 1:
                raise ValueError("LensTrace: top_k must be non-empty")
            key = (lp.layer_index, lp.position)
            if key in seen:
                raise ValueError("LensTrace: duplicate (layer_index, position)")
            seen.add(key)
        attention = (
            None
            if raw_attn is None
            else _validate_attention(
                _list(raw_attn, "attention"),
                n_layers=n_layers,
                n_heads=n_heads,
                seq_len=len(token_ids),
            )
        )
        return cls(
            model_id=_str(_need(d, "model_id", what), "model_id"),
            prompt=_str(_need(d, "prompt", what), "prompt"),
            n_layers=n_layers,
            n_heads=n_heads,
            token_ids=token_ids,
            tokens=tokens,
            positions=positions,
            layers=layers,
            attention=attention,
            warnings=_str_list(d.get("warnings", []), "warnings"),
        )


# --------------------------------------------------------------------------------------
# Observability artifacts
# --------------------------------------------------------------------------------------


def _step_or_metric(v: Any, name: str) -> str | int | None:
    if v is None or isinstance(v, str):
        return v
    return _int(v, name)


@dataclass(frozen=True, kw_only=True)
class ObsAlert(_Schema):
    code: str
    severity: str
    source: str
    message: str
    step_or_metric: str | int | None
    value: float | None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ObsAlert"
        d = _mapping(data, what)
        return cls(
            code=_str(_need(d, "code", what), "code"),
            severity=_str(_need(d, "severity", what), "severity"),
            source=_str(_need(d, "source", what), "source"),
            message=_str(_need(d, "message", what), "message"),
            step_or_metric=_step_or_metric(_need(d, "step_or_metric", what), "step_or_metric"),
            value=_opt(_need(d, "value", what), _float, "value"),
        )


@dataclass(frozen=True, kw_only=True)
class TrainObsMetrics(_Schema):
    steps: int
    valid_records: int
    malformed_lines: int
    duplicate_steps: int
    finite_loss_records: int
    initial_loss: float | None
    final_loss: float | None
    min_loss: float | None
    max_grad_norm: float | None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "TrainObsMetrics"
        d = _mapping(data, what)
        return cls(
            steps=_int(_need(d, "steps", what), "steps"),
            valid_records=_int(_need(d, "valid_records", what), "valid_records"),
            malformed_lines=_int(_need(d, "malformed_lines", what), "malformed_lines"),
            duplicate_steps=_int(_need(d, "duplicate_steps", what), "duplicate_steps"),
            finite_loss_records=_int(
                _need(d, "finite_loss_records", what), "finite_loss_records"
            ),
            initial_loss=_opt(_need(d, "initial_loss", what), _float, "initial_loss"),
            final_loss=_opt(_need(d, "final_loss", what), _float, "final_loss"),
            min_loss=_opt(_need(d, "min_loss", what), _float, "min_loss"),
            max_grad_norm=_opt(_need(d, "max_grad_norm", what), _float, "max_grad_norm"),
        )


@dataclass(frozen=True, kw_only=True)
class RequestSeriesCount(_Schema):
    model: str
    endpoint: str
    outcome: str
    count: float
    delta_rate: float | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "RequestSeriesCount"
        d = _mapping(data, what)
        return cls(
            model=_str(_need(d, "model", what), "model"),
            endpoint=_str(_need(d, "endpoint", what), "endpoint"),
            outcome=_str(_need(d, "outcome", what), "outcome"),
            count=_float(_need(d, "count", what), "count"),
            delta_rate=_opt(d.get("delta_rate"), _float, "delta_rate"),
        )


@dataclass(frozen=True, kw_only=True)
class SlotUsage(_Schema):
    held: int
    max: int

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "SlotUsage"
        d = _mapping(data, what)
        return cls(
            held=_int(_need(d, "held", what), "held"),
            max=_int(_need(d, "max", what), "max"),
        )


def _slot_usage(v: Any, name: str) -> SlotUsage:
    del name
    return SlotUsage.from_dict(v)


@dataclass(frozen=True, kw_only=True)
class ServerMetrics(_Schema):
    llamacpp_gauges: dict[str, float]
    llamacpp_counters: dict[str, float]
    llamacpp_spec_decode_accepted_by_pos: dict[str, float]
    llamacpp_rates: dict[str, float | None]
    local_pool_inflight_total: float | None
    local_pool_inflight_by_endpoint: dict[str, float]
    local_pool_slots: dict[str, SlotUsage]
    local_pool_ttfb_ms_by_endpoint: dict[str, float]
    local_pool_cooling_by_endpoint: dict[str, bool]
    local_pool_requests: list[RequestSeriesCount]
    local_pool_overflow_total: float | None
    local_pool_guard_rejections_total: float | None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ServerMetrics"
        d = _mapping(data, what)

        def opt_float(v: Any, name: str) -> float | None:
            return _opt(v, _float, name)

        return cls(
            llamacpp_gauges=_str_map(_need(d, "llamacpp_gauges", what), _float, "llamacpp_gauges"),
            llamacpp_counters=_str_map(
                _need(d, "llamacpp_counters", what), _float, "llamacpp_counters"
            ),
            llamacpp_spec_decode_accepted_by_pos=_str_map(
                _need(d, "llamacpp_spec_decode_accepted_by_pos", what),
                _float,
                "llamacpp_spec_decode_accepted_by_pos",
            ),
            llamacpp_rates=_str_map(_need(d, "llamacpp_rates", what), opt_float, "llamacpp_rates"),
            local_pool_inflight_total=opt_float(
                _need(d, "local_pool_inflight_total", what), "local_pool_inflight_total"
            ),
            local_pool_inflight_by_endpoint=_str_map(
                _need(d, "local_pool_inflight_by_endpoint", what),
                _float,
                "local_pool_inflight_by_endpoint",
            ),
            local_pool_slots=_str_map(
                _need(d, "local_pool_slots", what), _slot_usage, "local_pool_slots"
            ),
            local_pool_ttfb_ms_by_endpoint=_str_map(
                _need(d, "local_pool_ttfb_ms_by_endpoint", what),
                _float,
                "local_pool_ttfb_ms_by_endpoint",
            ),
            local_pool_cooling_by_endpoint=_str_map(
                _need(d, "local_pool_cooling_by_endpoint", what),
                _bool,
                "local_pool_cooling_by_endpoint",
            ),
            local_pool_requests=[
                RequestSeriesCount.from_dict(x)
                for x in _list(_need(d, "local_pool_requests", what), "local_pool_requests")
            ],
            local_pool_overflow_total=opt_float(
                _need(d, "local_pool_overflow_total", what), "local_pool_overflow_total"
            ),
            local_pool_guard_rejections_total=opt_float(
                _need(d, "local_pool_guard_rejections_total", what),
                "local_pool_guard_rejections_total",
            ),
        )


@dataclass(frozen=True, kw_only=True)
class ProbeTopLogprob(_Schema):
    token: str
    logprob: float | None
    bytes: list[int] | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ProbeTopLogprob"
        d = _mapping(data, what)
        raw_bytes = d.get("bytes")
        return cls(
            token=_str(_need(d, "token", what), "token"),
            logprob=_opt(_need(d, "logprob", what), _float, "logprob"),
            bytes=None if raw_bytes is None else _int_list(raw_bytes, "bytes"),
        )


@dataclass(frozen=True, kw_only=True)
class ProbeLogprobToken(_Schema):
    token: str
    logprob: float | None
    top_logprobs: list[ProbeTopLogprob]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ProbeLogprobToken"
        d = _mapping(data, what)
        return cls(
            token=_str(_need(d, "token", what), "token"),
            logprob=_opt(_need(d, "logprob", what), _float, "logprob"),
            top_logprobs=[
                ProbeTopLogprob.from_dict(x)
                for x in _list(_need(d, "top_logprobs", what), "top_logprobs")
            ],
        )


@dataclass(frozen=True, kw_only=True)
class ProbeResult(_Schema):
    url: str
    model: str
    wall_ms: float
    completion_tokens: int | None
    tok_per_s: float | None
    response_text: str
    logprobs: list[ProbeLogprobToken] | None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ProbeResult"
        d = _mapping(data, what)
        raw_lp = _need(d, "logprobs", what)
        return cls(
            url=_str(_need(d, "url", what), "url"),
            model=_str(_need(d, "model", what), "model"),
            wall_ms=_float(_need(d, "wall_ms", what), "wall_ms"),
            completion_tokens=_opt(
                _need(d, "completion_tokens", what), _int, "completion_tokens"
            ),
            tok_per_s=_opt(_need(d, "tok_per_s", what), _float, "tok_per_s"),
            response_text=_str(_need(d, "response_text", what), "response_text"),
            logprobs=None
            if raw_lp is None
            else [ProbeLogprobToken.from_dict(x) for x in _list(raw_lp, "logprobs")],
        )


@dataclass(frozen=True, kw_only=True)
class ObsSummary(_Schema):
    schema_version: str = SCHEMA_VERSION
    train_metrics: TrainObsMetrics | None
    server_metrics: ServerMetrics | None
    probe: ProbeResult | None
    alerts: list[ObsAlert]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ObsSummary"
        d = _mapping(data, what)
        _check_version(d, what)
        tm = _need(d, "train_metrics", what)
        sm = _need(d, "server_metrics", what)
        pr = _need(d, "probe", what)
        return cls(
            train_metrics=None if tm is None else TrainObsMetrics.from_dict(tm),
            server_metrics=None if sm is None else ServerMetrics.from_dict(sm),
            probe=None if pr is None else ProbeResult.from_dict(pr),
            alerts=[ObsAlert.from_dict(x) for x in _list(_need(d, "alerts", what), "alerts")],
        )


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class ScopeReport(_Schema):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    title: str
    toy: ToyTrainSummary | None
    weights: WeightCensus | None
    lens: LensTrace | None
    obs: ObsSummary | None
    train_steps: list[ToyTrainStep]
    warnings: list[str]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ScopeReport"
        d = _mapping(data, what)
        _check_version(d, what)
        toy = _need(d, "toy", what)
        weights = _need(d, "weights", what)
        lens = _need(d, "lens", what)
        obs = _need(d, "obs", what)
        return cls(
            generated_at=_str(_need(d, "generated_at", what), "generated_at"),
            title=_str(_need(d, "title", what), "title"),
            toy=None if toy is None else ToyTrainSummary.from_dict(toy),
            weights=None if weights is None else WeightCensus.from_dict(weights),
            lens=None if lens is None else LensTrace.from_dict(lens),
            obs=None if obs is None else ObsSummary.from_dict(obs),
            train_steps=[
                ToyTrainStep.from_dict(x)
                for x in _list(_need(d, "train_steps", what), "train_steps")
            ],
            warnings=_str_list(_need(d, "warnings", what), "warnings"),
        )


# --------------------------------------------------------------------------------------
# Shared train-log parser
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class ParsedTrainLog(_Schema):
    rows: list[ToyTrainStep]
    distinct_steps: int
    malformed_lines: int
    duplicate_steps: int
    nonfinite_events: list[tuple[int, str, float | None]]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        what = "ParsedTrainLog"
        d = _mapping(data, what)
        events: list[tuple[int, str, float | None]] = []
        for ev in _list(_need(d, "nonfinite_events", what), "nonfinite_events"):
            parts = _list(ev, "nonfinite_events[]")
            if len(parts) != 3:
                raise ValueError("ParsedTrainLog: nonfinite event must have 3 items")
            events.append(
                (_int(parts[0], "step"), _str(parts[1], "field"), _opt(parts[2], _float, "raw"))
            )
        return cls(
            rows=[ToyTrainStep.from_dict(x) for x in _list(_need(d, "rows", what), "rows")],
            distinct_steps=_int(_need(d, "distinct_steps", what), "distinct_steps"),
            malformed_lines=_int(_need(d, "malformed_lines", what), "malformed_lines"),
            duplicate_steps=_int(_need(d, "duplicate_steps", what), "duplicate_steps"),
            nonfinite_events=events,
        )


_NUMERIC_FIELDS = ("grad_norm", "lr", "step_ms", "tokens_per_s")


def _parse_constant(name: str) -> float:
    return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}[name]


class _BadRow(Exception):
    pass


def _row_number(
    obj: dict[str, Any],
    key: str,
    step: int,
    events: list[tuple[int, str, float | None]],
    *,
    null_is_event: bool = False,
) -> float | None:
    v = obj[key]
    if v is None:
        if null_is_event:
            events.append((step, key, None))
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _BadRow(key)
    try:
        f = float(v)
    except OverflowError as exc:
        raise _BadRow(key) from exc
    if not math.isfinite(f):
        events.append((step, key, None))
        return None
    return f


def parse_train_log(path: Path) -> ParsedTrainLog:
    """Parse ``train_log.jsonl`` with atomic per-row validation and NaN/Inf sanitization."""
    rows: list[ToyTrainStep] = []
    nonfinite: list[tuple[int, str, float | None]] = []
    malformed = 0
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line, parse_constant=_parse_constant)
            except (ValueError, RecursionError):
                malformed += 1
                continue
            if not isinstance(obj, dict):
                malformed += 1
                continue
            row_events: list[tuple[int, str, float | None]] = []
            try:
                step = obj.get("step")
                if isinstance(step, bool) or not isinstance(step, int):
                    raise _BadRow("step")
                if "loss" not in obj:
                    raise _BadRow("loss")
                loss = _row_number(obj, "loss", step, row_events, null_is_event=True)
                extras: dict[str, float | None] = {}
                for key in _NUMERIC_FIELDS:
                    extras[key] = _row_number(obj, key, step, row_events) if key in obj else None
            except _BadRow:
                malformed += 1
                continue
            rows.append(ToyTrainStep(step=step, loss=loss, **extras))
            nonfinite.extend(row_events)
    distinct = len({r.step for r in rows})
    return ParsedTrainLog(
        rows=rows,
        distinct_steps=distinct,
        malformed_lines=malformed,
        duplicate_steps=len(rows) - distinct,
        nonfinite_events=nonfinite,
    )
