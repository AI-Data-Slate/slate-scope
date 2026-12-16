from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import (
    gguf_bytes,
    kv_str,
    kv_u32,
    make_gguf_file,
    make_gguf_lora_file,
    make_lora_dir,
    make_safetensors_dir,
    write_raw_safetensors,
)
from safetensors.torch import save_file

from slate_scope import weights as W
from slate_scope.cli import main
from slate_scope.schema import ScopeInputError, WeightCensus
from slate_scope.weights import inspect_weights

# ------------------------------------------------------------------ safetensors


def test_single_safetensors_census_and_stats(tmp_path: Path) -> None:
    d = make_safetensors_dir(tmp_path / "m")
    c = inspect_weights(d, stats=True)
    assert c.format == "safetensors"
    assert c.parameter_count == 192 and c.total_bytes == 640
    by = {t.name: t for t in c.tensors}
    s1, s2 = by["tok_emb.weight"].stats, by["blocks.0.attn.weight"].stats
    assert s1 is not None and s2 is not None
    assert (s1.mean, s1.abs_max) == (7.9375, 15.875)
    assert (s2.mean, s2.abs_max) == (-0.0625, 4.0)
    assert s1.zero_frac == 1 / 128 and s2.zero_frac == 1 / 64
    assert c.vram_estimate.kv_cache_bytes == 262144
    assert c.vram_estimate.est_total_vram_gb == 0.0003
    assert c.vram_estimate.n_kv_heads == 2 and c.vram_estimate.head_dim == 4
    WeightCensus.from_dict(c.to_dict())


def test_sharded_and_unmapped(tmp_path: Path) -> None:
    c = inspect_weights(make_safetensors_dir(tmp_path / "s", sharded=True))
    assert c.parameter_count == 192 and c.total_bytes == 640
    assert {t.shard for t in c.tensors} == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    u = inspect_weights(make_safetensors_dir(tmp_path / "u", with_unmapped_in_shard=True))
    assert u.parameter_count == 192 and u.tensor_count == 2
    assert "unmapped_shard_tensor:model-00001-of-00002.safetensors:zz.extra.weight" in u.warnings


def test_safetensors_negative_dirs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        inspect_weights(make_safetensors_dir(tmp_path / "b", broken_shard=True))
    with pytest.raises(ValueError, match="escapes"):
        inspect_weights(make_safetensors_dir(tmp_path / "t", bad_traversal=True))
    e = inspect_weights(make_safetensors_dir(tmp_path / "e", with_extra_unindexed=True))
    assert e.tensor_count == 2 and e.tensors[0].shard == "model.safetensors"
    with pytest.raises(FileNotFoundError):
        inspect_weights(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        inspect_weights(tmp_path / "empty")


def test_ambiguous_dirs(tmp_path: Path) -> None:
    d = tmp_path / "amb"
    d.mkdir()
    save_file({"a": torch.zeros(1)}, str(d / "a.safetensors"))
    save_file({"b": torch.zeros(1)}, str(d / "b.safetensors"))
    with pytest.raises(FileNotFoundError):
        inspect_weights(d)
    g = tmp_path / "gg"
    make_gguf_file(g)
    (g / "second.gguf").write_bytes((g / "model.gguf").read_bytes())
    with pytest.raises(FileNotFoundError):
        inspect_weights(g)


def test_index_json_rules(tmp_path: Path) -> None:
    d = make_safetensors_dir(tmp_path / "i", sharded=True)
    idx = d / "model.safetensors.index.json"
    idx.write_text('{"weight_map": {}}')
    with pytest.raises(ValueError, match="non-empty"):
        inspect_weights(d)
    idx.write_text('{"weight_map": {"a": "model-00001-of-00002.safetensors", "a": "x"}}')
    with pytest.raises(ValueError, match="Duplicate"):
        inspect_weights(d)
    idx.write_text('{"weight_map": {"nope": "model-00001-of-00002.safetensors"}}')
    with pytest.raises(ValueError, match="missing from shard"):
        inspect_weights(d)
    idx.write_bytes(b" " * (W.MAX_INDEX_JSON_BYTES + 1))
    with pytest.raises(ValueError, match="MAX_INDEX_JSON_BYTES"):
        inspect_weights(d)


def test_safetensors_header_rules(tmp_path: Path) -> None:
    def ent(dtype: str, shape: list[int], a: int, b: int) -> dict[str, Any]:
        return {"dtype": dtype, "shape": shape, "data_offsets": [a, b]}

    cases: dict[str, tuple[dict[str, Any], bytes]] = {
        "hole": ({"a": ent("U8", [2], 0, 2), "b": ent("U8", [2], 3, 5)}, b"\0" * 5),
        "overlap": ({"a": ent("U8", [3], 0, 3), "b": ent("U8", [2], 2, 4)}, b"\0" * 4),
        "leading": ({"a": ent("U8", [2], 1, 3)}, b"\0" * 3),
        "uncovered": ({"a": ent("U8", [2], 0, 2)}, b"\0" * 4),
        "dtype": ({"a": ent("F128", [1], 0, 1)}, b"\0"),
        "length": ({"a": ent("F32", [2], 0, 4)}, b"\0" * 4),
    }
    for name, (header, payload) in cases.items():
        p = write_raw_safetensors(tmp_path / f"{name}.safetensors", header, payload)
        with pytest.raises(ValueError):
            inspect_weights(p)
    dup = tmp_path / "dup.safetensors"
    raw = b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{}}'
    dup.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0")
    with pytest.raises(ValueError, match="Duplicate"):
        inspect_weights(dup)
    short = tmp_path / "short.safetensors"
    short.write_bytes(b"123")
    with pytest.raises(ValueError):
        inspect_weights(short)
    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(struct.pack("<Q", 500) + b"{}")
    with pytest.raises(ValueError, match="truncated"):
        inspect_weights(trunc)
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", W.MAX_HEADER_BYTES + 1) + b"{}")
    with pytest.raises(ValueError, match="MAX_HEADER_BYTES"):
        inspect_weights(huge)
    notdict = tmp_path / "list.safetensors"
    notdict.write_bytes(struct.pack("<Q", 2) + b"[]")
    with pytest.raises(ValueError):
        inspect_weights(notdict)


def test_arch_precedence_and_config_limits(tmp_path: Path) -> None:
    d = make_safetensors_dir(tmp_path / "a")
    cfg = d / "config.json"
    assert inspect_weights(d).arch is None
    cfg.write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "n_layers": 1}))
    assert inspect_weights(d).arch == "LlamaForCausalLM"
    cfg.write_text(json.dumps({"model_type": "llama", "architectures": ["X"]}))
    assert inspect_weights(d).arch == "llama"
    cfg.write_text(json.dumps({"norm_type": "layernorm", "d_model": 8}))
    assert inspect_weights(d).arch == "toygpt"
    cfg.write_text("{nope")
    assert "invalid_config_json" in inspect_weights(d).warnings
    cfg.write_bytes(b" " * (W.MAX_CONFIG_JSON_BYTES + 1))
    c = inspect_weights(d)
    assert "oversized_config_json" in c.warnings and c.arch is None
    assert "missing_arch_metadata_for_kv" in c.warnings


def test_real_safetensors_parity(tmp_path: Path) -> None:
    t = {"w": torch.randn(5, 7), "v": torch.arange(6, dtype=torch.int32)}
    save_file(t, str(tmp_path / "x.safetensors"))
    c = inspect_weights(tmp_path / "x.safetensors", stats=True)
    by = {x.name: x for x in c.tensors}
    assert by["w"].shape == [5, 7] and by["w"].dtype == "F32"
    st = by["w"].stats
    assert st is not None and st.mean is not None and st.std is not None
    assert math.isclose(st.mean, float(t["w"].double().mean()), rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(st.std, float(t["w"].double().std(unbiased=False)), rel_tol=1e-6)
    assert by["v"].stats is not None and by["v"].stats.zero_frac == 1 / 6


# ------------------------------------------------------------------ stats numerics


def _stats_of(tmp_path: Path, values: list[float], dtype: torch.dtype = torch.float64) -> Any:
    p = tmp_path / "s.safetensors"
    save_file({"x": torch.tensor(values, dtype=dtype)}, str(p))
    c = inspect_weights(p, stats=True)
    return c.tensors[0].stats


def test_overflow_safe_reductions(tmp_path: Path) -> None:
    s = _stats_of(tmp_path, [1e308, 1e308])
    assert math.isclose(s.mean, 1e308) and s.std == 0.0
    s = _stats_of(tmp_path, [1e308, -1e308])
    assert s.mean == 0.0 and math.isclose(s.std, 1e308)
    s = _stats_of(tmp_path, [1e40, -1e40, 1e-50])
    assert s.nonfinite_count == 0 and s.zero_frac == 0.0 and math.isclose(s.abs_max, 1e40)
    n = W.STATS_CHUNK_ELEMS
    for vals in ([0.0] * n + [1e-200] * n, [1e-200] * n + [0.0] * n):
        s = _stats_of(tmp_path, vals)
        assert math.isclose(s.mean, 5e-201, rel_tol=1e-9)
        assert math.isclose(s.std, 5e-201, rel_tol=1e-9)
    s = _stats_of(tmp_path, [1e-5] * n + [1e308] * n)
    assert math.isclose(s.mean, 5e307, rel_tol=1e-9)
    assert math.isclose(s.std, 5e307, rel_tol=1e-9)


def test_stats_edge_tensors(tmp_path: Path) -> None:
    s = _stats_of(tmp_path, [3.0])
    assert s.mean == 3.0 and s.std == 0.0 and s.zero_frac == 0.0
    s = _stats_of(tmp_path, [float("nan"), float("inf")], torch.float32)
    assert s.mean is None and s.std is None and s.abs_max is None
    assert s.zero_frac == 0.0 and s.nonfinite_count == 2
    s = _stats_of(tmp_path, [0.0, 2.0, float("nan"), -2.0], torch.float32)
    assert s.nonfinite_count == 1 and math.isclose(s.zero_frac, 0.25)
    assert s.mean == 0.0 and math.isclose(s.std, math.sqrt(8 / 3))


def test_stats_skip_dtypes(tmp_path: Path) -> None:
    p = tmp_path / "f8.safetensors"
    save_file({"x": torch.zeros(4, dtype=torch.float8_e4m3fn)}, str(p))
    c = inspect_weights(p, stats=True, lora=True)
    assert c.tensors[0].stats is None
    assert "stats_unsupported_dtype:F8_E4M3" in c.warnings


# ------------------------------------------------------------------ budgets & CLI


def test_stats_budget_exhaustion(tmp_path: Path) -> None:
    p = tmp_path / "big.safetensors"
    save_file({"x": torch.zeros(11_000_000, dtype=torch.float16)}, str(p))
    c = inspect_weights(p, stats=True, max_eval_bytes=25_000_000)
    assert c.tensors[0].stats is None and "stats_budget_exhausted" in c.warnings


def test_lora_budget_skip(tmp_path: Path) -> None:
    p = tmp_path / "l.safetensors"
    save_file(
        {
            "p.lora_A.weight": torch.zeros(1, 5_000_000, dtype=torch.float64),
            "p.lora_B.weight": torch.zeros(5_000_000, 1, dtype=torch.float64),
        },
        str(p),
    )
    c = inspect_weights(p, lora=True, max_eval_bytes=1000)
    assert c.lora_pairs[0].status == "skipped_budget" and c.lora_pairs[0].rank == 1


def test_cli_domain_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = make_safetensors_dir(tmp_path / "c")
    for flag in (["--ctx", "0"], ["--max-tensors", "-1"], ["--max-eval-bytes", "-1"]):
        assert main(["weights", str(d), "--json", *flag]) == 2
    capsys.readouterr()
    assert main(["weights", str(d), "--json", "--max-tensors", "0", "--stats"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["parameter_count"] == 192
    assert all(t["stats"] is None for t in out["tensors"])
    assert main(["weights", str(d), "--stats", "--json"]) == 0
    assert main(["weights", str(tmp_path / "nope"), "--json"]) == 2


def test_streaming_stats_subprocess(tmp_path: Path) -> None:
    p = tmp_path / "huge.safetensors"
    n = 16_777_216
    save_file({"x": torch.arange(n, dtype=torch.float32) % 1000.0}, str(p))
    script = tmp_path / "probe_run.py"
    script.write_text(
        textwrap.dedent(
            """
            import json, sys, tracemalloc
            from pathlib import Path
            import io
            from slate_scope import weights as W

            def hwm():
                for line in Path("/proc/self/status").read_text().splitlines():
                    if line.startswith("VmHWM"):
                        return int(line.split()[1]) * 1024
                return 0

            sizes = []
            real_open = Path.open
            class Spy:
                def __init__(self, f): self.f = f
                def read(self, n=-1):
                    b = self.f.read(n)
                    sizes.append(len(b))
                    return b
                def __getattr__(self, k): return getattr(self.f, k)
                def __enter__(self): return self
                def __exit__(self, *a): return self.f.__exit__(*a)

            def spy_open(self, mode="r", *a, **k):
                f = real_open(self, mode, *a, **k)
                return Spy(f) if "rb" in mode and self.name.endswith("huge.safetensors") else f

            Path.open = spy_open
            # warm up imports
            W.inspect_weights(Path(sys.argv[2]), stats=True)
            sizes.clear()
            with open(sys.argv[1], "rb") as hf:
                header_bytes = 8 + int.from_bytes(hf.read(8), "little")
            base = hwm()
            tracemalloc.start()
            c = W.inspect_weights(Path(sys.argv[1]), stats=True, max_eval_bytes=134_217_728)
            peak = tracemalloc.get_traced_memory()[1]
            sizes_payload = sizes[:]
            print(json.dumps({
                "stats": c.tensors[0].stats is not None,
                "warn": "stats_budget_exhausted" in c.warnings,
                "hwm_delta": hwm() - base,
                "peak": peak,
                "total": sum(sizes_payload) - header_bytes,
                "maxread": max(sizes_payload),
            }))
            """
        )
    )
    warm = tmp_path / "warm.safetensors"
    save_file({"w": torch.randn(3 * W.STATS_CHUNK_ELEMS + 7)}, str(warm))
    r = subprocess.run(
        [sys.executable, str(script), str(p), str(warm)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["stats"] and not out["warn"]
    assert out["hwm_delta"] < 24 * 1024 * 1024
    assert out["peak"] < 12 * 1024 * 1024
    assert out["maxread"] <= W.STATS_CHUNK_ELEMS * 4
    assert out["total"] == 67_108_864


# ------------------------------------------------------------------ GGUF


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("endian", ["<", ">"])
def test_gguf_default(tmp_path: Path, version: int, endian: str) -> None:
    f = make_gguf_file(tmp_path, version=version, endian=endian, alignment=64)
    c = inspect_weights(f, stats=True)
    assert c.format == "gguf" and c.arch == "llama"
    assert c.total_bytes == 2338 and c.unknown_byte_tensors == 0
    assert c.vram_estimate.kv_cache_bytes == 8388608
    by = {t.dtype: t for t in c.tensors}
    assert by["F32"].shape == [256] and by["F32"].stats is not None
    assert (by["F32"].stats.mean, by["F32"].stats.abs_max) == (31.875, 63.75)
    assert by["F32"].stats.zero_frac == 1 / 256
    assert (by["F16"].stats.mean, by["F16"].stats.abs_max) == (-0.25, 64.0)  # type: ignore[union-attr]
    assert by["Q4_0"].stats is None and "stats_skipped_quantized" in c.warnings


def test_gguf_other_types(tmp_path: Path) -> None:
    c = inspect_weights(make_gguf_file(tmp_path, types=(9, 39, 41, 143)), stats=True)
    assert c.total_bytes == 516
    assert {t.name.split("_", 1)[1]: t.byte_length for t in c.tensors} == {
        "q8_1": 288,
        "mxfp4": 136,
        "q1_0": 36,
        "ptq1_0": 56,
    }
    assert all(t.stats is None for t in c.tensors)
    c = inspect_weights(make_gguf_file(tmp_path / "f8", types=(43, 28, 30, 24)), stats=True)
    by = {t.dtype: t for t in c.tensors}
    assert by["F8_E4M3"].stats is None
    assert "stats_unsupported_dtype:F8_E4M3" in c.warnings
    assert by["F64"].stats is not None and by["BF16"].stats is not None
    for tid in (0, 1, 2, 8, 9, 12, 18, 39, 40, 41, 42, 43, 143):
        f = make_gguf_file(tmp_path / f"t{tid}", types=(tid,))
        assert inspect_weights(f).tensor_count == 1


def test_gguf_unknown_and_missing_arch(tmp_path: Path) -> None:
    c = inspect_weights(make_gguf_file(tmp_path / "u", unknown_type=True))
    assert c.unknown_byte_tensors == 1 and "unknown_ggml_type:99" in c.warnings
    assert any(t.dtype == "UNKNOWN_99" and t.byte_length == 0 for t in c.tensors)
    m = inspect_weights(make_gguf_file(tmp_path / "m", missing_arch=True))
    assert m.arch is None and "missing_arch_metadata_for_kv" in m.warnings
    assert m.vram_estimate.kv_cache_bytes is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bad_offset": True},
        {"bad_tensor_offset_align": True},
        {"bad_alignment": True},
        {"bad_n_dims": True},
        {"truncated_final_padding": True},
        {"truncated_final_padding": True, "unknown_type": True},
        {"version": 3, "types": (0,), "bad_offset": True},
    ],
)
def test_gguf_rejections(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        inspect_weights(make_gguf_file(tmp_path, **kwargs))


def test_gguf_unknown_offset_rules(tmp_path: Path) -> None:
    f32 = bytes(1024)
    with pytest.raises(ValueError):
        p = tmp_path / "a.gguf"
        p.write_bytes(
            gguf_bytes(
                tensors=[("u", [256], 99, 0, bytes(32)), ("k", [256], 0, 0, f32)],
            )
        )
        inspect_weights(p)
    with pytest.raises(ValueError):
        p = tmp_path / "b.gguf"
        p.write_bytes(
            gguf_bytes(
                tensors=[
                    ("u", [256], 99, 0, bytes(32)),
                    ("k1", [8], 0, 32, bytes(32)),
                    ("k2", [8], 0, 96, bytes(32)),
                ],
            )
        )
        inspect_weights(p)
    ok = tmp_path / "ok.gguf"
    ok.write_bytes(
        gguf_bytes(
            tensors=[
                ("u", [256], 99, 0, bytes(32)),
                ("k1", [8], 0, 32, bytes(32)),
                ("k2", [8], 0, 64, bytes(32)),
            ],
        )
    )
    assert inspect_weights(ok).tensor_count == 3


def test_gguf_header_limits(tmp_path: Path) -> None:
    def write(name: str, kvs: list[bytes]) -> Path:
        p = tmp_path / name
        p.write_bytes(gguf_bytes(kvs=kvs, tensors=[]))
        return p

    key = struct.pack("<Q", 1) + b"k"
    cases = {
        "dupkv": [kv_u32("<", "a", 1), kv_u32("<", "a", 2)],
        "badtype": [key + struct.pack("<I", 99) + b"\0" * 8],
        "bigstr": [key + struct.pack("<II", 8, 0) + struct.pack("<Q", W.MAX_STRING_BYTES + 1)],
        "bigarr": [key + struct.pack("<IIQ", 9, 4, W.MAX_ARRAY_LEN + 1)],
    }
    deep = struct.pack("<IQ", 9, 1) * 6 + struct.pack("<IQ", 4, 0)
    cases["deep"] = [key + struct.pack("<I", 9) + deep]
    for name, kvs in cases.items():
        with pytest.raises(ValueError):
            inspect_weights(write(f"{name}.gguf", kvs))
    ok = write("arr.gguf", [key + struct.pack("<IIQ", 9, 4, 2) + struct.pack("<II", 1, 2)])
    assert inspect_weights(ok).tensor_count == 0
    # aggregate > MAX_HEADER_BYTES is rejected from file size / cumulative guard before reading.
    with pytest.raises(ValueError):
        W._check_header_pos(W.MAX_HEADER_BYTES - 4, 8, 10**9)  # pyright: ignore[reportPrivateUsage]
    assert pytest.raises(ValueError, W._check_header_pos, 0, 10, 5)  # pyright: ignore[reportPrivateUsage]
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"NOPE" + bytes(32))
    with pytest.raises(ValueError):
        inspect_weights(junk)
    badver = tmp_path / "badver.gguf"
    badver.write_bytes(b"GGUF" + struct.pack("<I", 7) + bytes(16))
    with pytest.raises(ValueError):
        inspect_weights(badver)


def test_gguf_duplicate_tensor_and_dims(tmp_path: Path) -> None:
    p = tmp_path / "d.gguf"
    p.write_bytes(gguf_bytes(tensors=[("a", [8], 0, 0, bytes(32)), ("a", [8], 0, 32, bytes(32))]))
    with pytest.raises(ValueError, match="duplicate"):
        inspect_weights(p)
    z = tmp_path / "z.gguf"
    z.write_bytes(gguf_bytes(tensors=[("a", [0], 0, 0, b"")]))
    with pytest.raises(ValueError):
        inspect_weights(z)
    q = tmp_path / "q.gguf"
    q.write_bytes(gguf_bytes(tensors=[("a", [33], 2, 0, bytes(64))]))
    with pytest.raises(ValueError):
        inspect_weights(q)


def test_gguf_logical_shape(tmp_path: Path) -> None:
    p = tmp_path / "s.gguf"
    p.write_bytes(
        gguf_bytes(
            kvs=[kv_str("<", "general.architecture", "llama")],
            tensors=[("w", [8, 4], 0, 0, bytes(128))],
        )
    )
    c = inspect_weights(p)
    assert c.tensors[0].shape == [4, 8] and c.parameter_count == 32


# ------------------------------------------------------------------ LoRA


def test_lora_dir_statuses(tmp_path: Path) -> None:
    c = inspect_weights(make_lora_dir(tmp_path / "l"), lora=True)
    rows = {r.prefix: r for r in c.lora_pairs}
    assert rows["layer0"].status == "ok" and rows["layer0"].sigma_max is not None
    assert 0.5 < rows["layer0"].sigma_max < 2.0
    assert rows["layer1"].status == "dead"
    assert rows["layer2"].status == "exploding"
    assert rows["layer3"].status == "shape_mismatch" and rows["layer3"].rank is None
    assert "layer4" not in rows
    assert "unpaired_lora:layer4.lora_A.weight" in c.warnings


def test_lora_scalar_and_1d_mismatch(tmp_path: Path) -> None:
    p = tmp_path / "m.safetensors"
    save_file({"q.lora_A.weight": torch.ones(4), "q.lora_B.weight": torch.ones(4, 4)}, str(p))
    r = inspect_weights(p, lora=True).lora_pairs[0]
    assert r.status == "shape_mismatch" and r.rank is None


def test_lora_skipped_quantized_and_nonfinite(tmp_path: Path) -> None:
    p = tmp_path / "q.safetensors"
    save_file(
        {
            "a.lora_A.weight": torch.zeros(2, 2, dtype=torch.float8_e5m2),
            "a.lora_B.weight": torch.zeros(2, 2, dtype=torch.float8_e5m2),
            "b.lora_A.weight": torch.full((2, 2), 2e38),
            "b.lora_B.weight": torch.full((2, 2), 2e38),
        },
        str(p),
    )
    c = inspect_weights(p, lora=True)
    rows = {r.prefix: r for r in c.lora_pairs}
    assert rows["a"].status == "skipped_quantized" and rows["a"].rank == 2
    assert rows["b"].status == "nonfinite_or_svd_failed" and rows["b"].sigma_max is None
    assert "lora_eval_failed:b" in c.warnings


def test_gguf_lora(tmp_path: Path) -> None:
    for endian in ("<", ">"):
        f = make_gguf_lora_file(
            tmp_path / endian.replace("<", "le").replace(">", "be"), endian=endian
        )
        rows = {r.prefix: r for r in inspect_weights(f, lora=True).lora_pairs}
        assert rows["layer0"].status == "ok" and rows["layer0"].rank == 4
        assert rows["layer0"].a_shape == [4, 8] and rows["layer0"].b_shape == [12, 4]
        assert rows["layer0"].sigma_max is not None and rows["layer0"].delta_frobenius is not None
        assert math.isclose(rows["layer0"].sigma_max, 0.25, rel_tol=1e-6)
        assert math.isclose(rows["layer0"].delta_frobenius, 0.5, rel_tol=1e-6)
        e = rows["token_embd.weight"]
        assert e.status == "ok" and e.rank == 4
        assert e.sigma_max is not None and e.delta_frobenius is not None
        assert math.isclose(e.sigma_max, 0.5, rel_tol=1e-6)
        assert math.isclose(e.delta_frobenius, 1.0, rel_tol=1e-6)
    f = make_gguf_lora_file(tmp_path / "noemb", include_token_embd=False)
    assert [r.prefix for r in inspect_weights(f, lora=True).lora_pairs] == ["layer0"]


def test_gguf_lora_quantized_skip(tmp_path: Path) -> None:
    p = tmp_path / "qq.gguf"
    p.write_bytes(
        gguf_bytes(
            tensors=[
                ("x.lora_a", [128, 4], 143, 0, bytes(128)),
                ("x.lora_b", [4, 8], 0, 128, bytes(128)),
            ]
        )
    )
    r = inspect_weights(p, lora=True).lora_pairs[0]
    assert r.status == "skipped_quantized" and r.rank == 4


def test_scope_input_error_is_not_value_error() -> None:
    assert not issubclass(ScopeInputError, ValueError)
    with pytest.raises(ScopeInputError):
        inspect_weights(Path("."), ctx_len=0)
