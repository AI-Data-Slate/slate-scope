from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

import slate_scope
from slate_scope.schema import (
    SCHEMA_VERSION,
    LensTrace,
    ObsSummary,
    ScopeInputError,
    ScopeReport,
    ToyConfig,
    ToyTrainStep,
    ToyTrainSummary,
    VocabFile,
    WeightCensus,
    parse_train_log,
    reject_duplicate_keys,
)


def _roundtrip(obj: Any) -> None:
    data = json.loads(json.dumps(obj.to_dict(), allow_nan=False))
    assert type(obj).from_dict(data) == obj


def _vocab() -> VocabFile:
    itos = ["<unk>", "a", "b"]
    return VocabFile(itos=itos, stoi={t: i for i, t in enumerate(itos)})


def _summary() -> ToyTrainSummary:
    return ToyTrainSummary(
        seed=1,
        steps=3,
        parameter_count=10,
        initial_loss=4.0,
        final_loss=2.0,
        wall_seconds=0.5,
        out_dir="/x",
        artifacts={"config": "/x/config.json"},
    )


def _weights_dict() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "m",
        "format": "safetensors",
        "arch": None,
        "tensor_count": 1,
        "parameter_count": 4,
        "total_bytes": 16,
        "unknown_byte_tensors": 0,
        "dtype_breakdown": {"F32": 16},
        "vram_estimate": {
            "ctx_len": 8,
            "n_layers": None,
            "n_kv_heads": None,
            "head_dim": None,
            "weights_bytes": 16,
            "kv_cache_bytes": None,
            "est_total_vram_gb": None,
        },
        "lora_pairs": [
            {
                "prefix": "p",
                "rank": 2,
                "a_shape": [2, 4],
                "b_shape": [4, 2],
                "delta_frobenius": 1.0,
                "sigma_max": None,
                "status": "ok",
            }
        ],
        "tensors": [
            {
                "name": "w",
                "shape": [2, 2],
                "dtype": "F32",
                "byte_length": 16,
                "shard": "m.safetensors",
                "stats": {
                    "mean": 0.0,
                    "std": 1.0,
                    "abs_max": 2.0,
                    "zero_frac": 0.0,
                    "nonfinite_count": 0,
                },
            }
        ],
        "warnings": [],
    }


def _lens_dict(positions: list[int] | None = None, attention: bool = False) -> dict[str, Any]:
    positions = [0, 2] if positions is None else positions
    n_layers, n_heads, seq = 2, 2, 3
    layers = [
        {
            "layer_index": li,
            "layer_name": f"layer_{li}",
            "position": p,
            "token_text": "a",
            "entropy_nats": 0.5,
            "top_k": [{"token_id": 1, "token_text": "a", "prob": 0.9, "logit": 1.0}],
        }
        for li in range(n_layers + 1)
        for p in positions
    ]
    attn = [
        [[[1.0 / seq] * seq for _ in range(seq)] for _ in range(n_heads)] for _ in range(n_layers)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": "toy",
        "prompt": "abc",
        "n_layers": n_layers,
        "n_heads": n_heads,
        "token_ids": [1, 2, 1],
        "tokens": ["a", "b", "a"],
        "positions": positions,
        "layers": layers,
        "attention": attn if attention else None,
        "warnings": [],
    }


def _obs_dict() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "train_metrics": {
            "steps": 2,
            "valid_records": 2,
            "malformed_lines": 0,
            "duplicate_steps": 0,
            "finite_loss_records": 2,
            "initial_loss": 3.0,
            "final_loss": 2.0,
            "min_loss": 2.0,
            "max_grad_norm": 1.5,
        },
        "server_metrics": {
            "llamacpp_gauges": {"requests_processing": 1.0},
            "llamacpp_counters": {"prompt_tokens_total": 10.0},
            "llamacpp_spec_decode_accepted_by_pos": {"0": 1.0},
            "llamacpp_rates": {"prompt_tok_per_s": None},
            "local_pool_inflight_total": None,
            "local_pool_inflight_by_endpoint": {"e": 1.0},
            "local_pool_slots": {"e": {"held": 1, "max": 2}},
            "local_pool_ttfb_ms_by_endpoint": {"e": 3.0},
            "local_pool_cooling_by_endpoint": {"e": False},
            "local_pool_requests": [
                {"model": "m", "endpoint": "e", "outcome": "ok", "count": 2.0, "delta_rate": None}
            ],
            "local_pool_overflow_total": None,
            "local_pool_guard_rejections_total": 0.0,
        },
        "probe": {
            "url": "http://x",
            "model": "m",
            "wall_ms": 5.0,
            "completion_tokens": 3,
            "tok_per_s": None,
            "response_text": "hi",
            "logprobs": [
                {
                    "token": "h",
                    "logprob": -0.1,
                    "top_logprobs": [{"token": "h", "logprob": None, "bytes": [104]}],
                }
            ],
        },
        "alerts": [
            {
                "code": "c",
                "severity": "warn",
                "source": "train_log",
                "message": "m",
                "step_or_metric": 3,
                "value": None,
            }
        ],
    }


# ---------------------------------------------------------------- round trips


def test_package_exports() -> None:
    assert slate_scope.__version__ == "0.1.0"
    assert slate_scope.SCHEMA_VERSION == SCHEMA_VERSION == "1.0.0"
    assert slate_scope.__all__ == ["SCHEMA_VERSION", "__version__"]


def test_all_artifacts_roundtrip() -> None:
    _roundtrip(ToyConfig(vocab_size=3))
    _roundtrip(_vocab())
    _roundtrip(ToyTrainStep(step=1, loss=None, grad_norm=1.0))
    _roundtrip(_summary())
    _roundtrip(WeightCensus.from_dict(_weights_dict()))
    _roundtrip(LensTrace.from_dict(_lens_dict(attention=True)))
    _roundtrip(ObsSummary.from_dict(_obs_dict()))
    report = ScopeReport(
        generated_at="2026-01-01T00:00:00Z",
        title="t",
        toy=_summary(),
        weights=WeightCensus.from_dict(_weights_dict()),
        lens=LensTrace.from_dict(_lens_dict()),
        obs=ObsSummary.from_dict(_obs_dict()),
        train_steps=[ToyTrainStep(step=1, loss=1.0)],
        warnings=["w"],
    )
    _roundtrip(report)


def test_to_dict_returns_fresh_containers() -> None:
    trace = LensTrace.from_dict(_lens_dict(attention=True))
    d = trace.to_dict()
    d["tokens"].append("zzz")
    d["attention"][0][0][0][0] = 9.0
    assert trace.tokens == ["a", "b", "a"]
    assert trace.attention is not None and trace.attention[0][0][0][0] != 9.0


def test_dataclasses_are_frozen() -> None:
    cfg = ToyConfig(vocab_size=3)
    with pytest.raises(AttributeError):
        cfg.d_model = 1  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]


def test_scope_input_error_is_not_value_error() -> None:
    assert not isinstance(ScopeInputError("x"), ValueError)


def test_reject_duplicate_keys() -> None:
    assert json.loads('{"a": 1}', object_pairs_hook=reject_duplicate_keys) == {"a": 1}
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        json.loads('{"a": 1, "a": 2}', object_pairs_hook=reject_duplicate_keys)


# ---------------------------------------------------------------- from_dict rejections


@pytest.mark.parametrize(
    "cls,data",
    [
        (ToyConfig, ToyConfig(vocab_size=3).to_dict()),
        (VocabFile, _vocab().to_dict()),
        (ToyTrainSummary, _summary().to_dict()),
        (WeightCensus, _weights_dict()),
        (LensTrace, _lens_dict()),
        (ObsSummary, _obs_dict()),
    ],
)
def test_top_level_version_checked(cls: Any, data: dict[str, Any]) -> None:
    bad = copy.deepcopy(data)
    bad["schema_version"] = "0.9.0"
    with pytest.raises(ValueError, match="schema_version"):
        cls.from_dict(bad)
    del bad["schema_version"]
    with pytest.raises(ValueError):
        cls.from_dict(bad)
    with pytest.raises(ValueError):
        cls.from_dict([])  # not a mapping


def test_missing_nested_and_wrong_types() -> None:
    d = _weights_dict()
    del d["vram_estimate"]["ctx_len"]
    with pytest.raises(ValueError, match="ctx_len"):
        WeightCensus.from_dict(d)
    d = _weights_dict()
    del d["tensors"][0]["stats"]["mean"]
    with pytest.raises(ValueError):
        WeightCensus.from_dict(d)
    d = _weights_dict()
    d["tensor_count"] = True
    with pytest.raises(ValueError, match="int"):
        WeightCensus.from_dict(d)
    d = _weights_dict()
    d["tensors"][0]["stats"]["std"] = True
    with pytest.raises(ValueError, match="float"):
        WeightCensus.from_dict(d)
    d = _weights_dict()
    d["tensors"][0]["stats"]["std"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        WeightCensus.from_dict(d)
    d = _weights_dict()
    d["tensor_count"] = 1.5
    with pytest.raises(ValueError):
        WeightCensus.from_dict(d)


def test_nested_dataclasses_do_not_check_version() -> None:
    step = ToyTrainStep.from_dict({"step": 1, "loss": 1.0, "schema_version": "junk"})
    assert step.step == 1


@pytest.mark.parametrize(
    "patch",
    [
        {"d_model": 10, "n_heads": 4},
        {"vocab_size": 1},
        {"norm_type": "rmsnorm"},
        {"n_layers": 0},
        {"d_ff": 0},
        {"block_size": 0},
        {"n_heads": 0},
        {"d_model": True},
        {"tie_weights": 1},
    ],
)
def test_toy_config_rejects(patch: dict[str, Any]) -> None:
    data = ToyConfig(vocab_size=3).to_dict() | patch
    with pytest.raises(ValueError):
        ToyConfig.from_dict(data)


def test_toy_config_defaults_and_value_error_type() -> None:
    cfg = ToyConfig.from_dict({"schema_version": SCHEMA_VERSION, "vocab_size": 5})
    assert (cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.block_size) == (
        64,
        4,
        2,
        256,
        64,
    )
    with pytest.raises(ValueError) as ei:
        ToyConfig.from_dict({"schema_version": SCHEMA_VERSION, "vocab_size": 1})
    assert not isinstance(ei.value, ScopeInputError)


@pytest.mark.parametrize(
    "patch",
    [
        {"itos": ["<unk>", "a", "a"], "stoi": {"<unk>": 0, "a": 1}},  # duplicate
        {"stoi": {"<unk>": 0, "a": 2, "b": 1}},  # wrong bijection
        {"stoi": {"<unk>": 0, "a": 1}},  # size mismatch
        {"unk_id": 3},
        {"unk_id": 1},  # itos[1] != unk_token
        {"itos": [], "stoi": {}},
        {"unk_token": "<other>"},
    ],
)
def test_vocab_rejects(patch: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        VocabFile.from_dict(_vocab().to_dict() | patch)


def test_vocab_size_property() -> None:
    assert _vocab().vocab_size == 3


# ---------------------------------------------------------------- LensTrace


def test_lens_sparse_positions_ok() -> None:
    trace = LensTrace.from_dict(_lens_dict([0, 2]))
    assert trace.positions == [0, 2]
    assert len(trace.layers) == 6


@pytest.mark.parametrize("positions", [[], [2, 0], [1, 1], [0, 3], [-1, 1]])
def test_lens_rejects_bad_positions(positions: list[int]) -> None:
    d = _lens_dict([0, 1])
    d["positions"] = positions
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)


def test_lens_rejects_missing_and_duplicate_pairs() -> None:
    d = _lens_dict()
    d["layers"].pop()
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict()
    d["layers"][-1] = copy.deepcopy(d["layers"][0])  # same count, one pair duplicated
    with pytest.raises(ValueError, match="duplicate|not in positions"):
        LensTrace.from_dict(d)
    d = _lens_dict()
    d["layers"][0]["layer_index"] = 9
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict()
    d["layers"][0]["position"] = 1  # not in positions
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict()
    d["layers"][0]["top_k"] = []
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict()
    d["layers"][0]["entropy_nats"] = -0.1
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)


def test_lens_rejects_basic_invariants() -> None:
    for key, value in (
        ("tokens", ["a"]),
        ("token_ids", []),
        ("n_layers", 0),
        ("n_heads", 0),
    ):
        d = _lens_dict()
        d[key] = value
        with pytest.raises(ValueError):
            LensTrace.from_dict(d)


def test_lens_rejects_bad_attention() -> None:
    d = _lens_dict(attention=True)
    d["attention"].pop()
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict(attention=True)
    d["attention"][0].pop()
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict(attention=True)
    d["attention"][0][0].pop()
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict(attention=True)
    d["attention"][0][0][0].pop()
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict(attention=True)
    d["attention"][0][0][0][0] = True
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)
    d = _lens_dict(attention=True)
    d["attention"][0][0][0][0] = math.inf
    with pytest.raises(ValueError):
        LensTrace.from_dict(d)


# ---------------------------------------------------------------- parse_train_log


def _log(tmp_path: Path, lines: list[str]) -> Path:
    p = tmp_path / "train_log.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_parse_train_log_basic(tmp_path: Path) -> None:
    p = _log(
        tmp_path,
        [
            '{"step": 1, "loss": 3.0, "grad_norm": 1.0}',
            "",
            '{"step": 2, "loss": 2.5}',
            '{"step": 2, "loss": 2.4}',
            '{"step": 1, "loss": 2.3}',
        ],
    )
    out = parse_train_log(p)
    assert [r.step for r in out.rows] == [1, 2, 2, 1]
    assert out.distinct_steps == 2
    assert out.duplicate_steps == 2
    assert out.malformed_lines == 0
    assert out.rows[1].grad_norm is None
    assert out.nonfinite_events == []


def test_parse_train_log_malformed_lines(tmp_path: Path) -> None:
    p = _log(
        tmp_path,
        [
            "not json",
            "[1, 2]",
            '"str"',
            '{"step": 1}',  # missing loss
            '{"step": true, "loss": 1.0}',
            '{"step": 1.5, "loss": 1.0}',
            '{"step": 1, "loss": "x"}',
            '{"step": 1, "loss": true}',
            '{"step": 1, "loss": 1.0, "lr": "fast"}',
            '{"step": 1, "loss": 1.0, "step_ms": false}',
            '{"step": 9, "loss": 1.0}',
        ],
    )
    out = parse_train_log(p)
    assert out.malformed_lines == 10
    assert [r.step for r in out.rows] == [9]


def test_parse_train_log_rejected_row_never_leaks_nonfinite(tmp_path: Path) -> None:
    p = _log(
        tmp_path,
        [
            '{"step": 1, "loss": NaN, "lr": "bad"}',
            '{"step": 2, "loss": Infinity, "grad_norm": true}',
            '{"step": 3, "loss": 1.0}',
        ],
    )
    out = parse_train_log(p)
    assert out.malformed_lines == 2
    assert out.nonfinite_events == []
    assert [r.step for r in out.rows] == [3]


def test_parse_train_log_missing_null_nonfinite(tmp_path: Path) -> None:
    p = _log(
        tmp_path,
        [
            '{"step": 1, "loss": null}',
            '{"step": 2, "loss": NaN, "grad_norm": Infinity, "lr": -Infinity}',
            '{"step": 3, "loss": 1.0, "grad_norm": null, "tokens_per_s": NaN}',
            '{"step": 4}',
        ],
    )
    out = parse_train_log(p)
    assert out.malformed_lines == 1
    assert [r.loss for r in out.rows] == [None, None, 1.0]
    assert out.nonfinite_events == [
        (1, "loss", None),
        (2, "loss", None),
        (2, "grad_norm", None),
        (2, "lr", None),
        (3, "tokens_per_s", None),
    ]
    json.dumps([r.to_dict() for r in out.rows], allow_nan=False)
    json.dumps(out.to_dict(), allow_nan=False)
    _roundtrip(out)
