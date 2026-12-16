from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from slate_scope.cli import main
from slate_scope.schema import ScopeInputError, ToyConfig, parse_train_log
from slate_scope.toy import (
    MAX_TOY_VOCAB_SIZE,
    ToyGPT,
    build_vocab,
    count_parameters,
    decode_ids,
    encode_text,
    load_toy_checkpoint,
    train_toy,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("toy")
    train_toy(out, steps=40, seed=7)
    return out


def test_train_artifacts_and_loss_drop(trained: Path) -> None:
    for name in ("config.json", "vocab.json", "model.safetensors", "train_log.jsonl"):
        assert (trained / name).is_file()
    summary = json.loads((trained / "toy_summary.json").read_text())
    assert summary["final_loss"] < summary["initial_loss"]
    log = parse_train_log(trained / "train_log.jsonl")
    assert log.distinct_steps == 40 and log.malformed_lines == 0
    assert "lm_head.weight" not in load_file(str(trained / "model.safetensors"))


def test_deterministic(tmp_path: Path) -> None:
    a = train_toy(tmp_path / "a", steps=5, seed=3)
    b = train_toy(tmp_path / "b", steps=5, seed=3)
    assert a.final_loss == b.final_loss and a.initial_loss == b.initial_loss


def test_load_roundtrip_and_forward(trained: Path) -> None:
    model, cfg, vocab = load_toy_checkpoint(trained)
    assert model.lm_head.weight is model.tok_emb.weight
    ids = torch.tensor(encode_text("def f(x):", vocab))
    logits, residuals, attns = model.forward_with_trace(ids)
    assert logits.shape == (1, len(ids), cfg.vocab_size)
    assert len(residuals) == cfg.n_layers + 1 and len(attns) == cfg.n_layers
    assert attns[0].shape == (1, cfg.n_heads, len(ids), len(ids))
    assert torch.allclose(attns[0].sum(-1), torch.ones(1, cfg.n_heads, len(ids)), atol=1e-5)
    plain = model(ids.unsqueeze(0))
    assert torch.allclose(plain, logits, atol=1e-4)
    assert decode_ids(encode_text("héllo", vocab), vocab).startswith("h")


def test_untied_roundtrip(tmp_path: Path) -> None:
    train_toy(tmp_path, steps=2, seed=1, tie_weights=False)
    model, cfg, _ = load_toy_checkpoint(tmp_path)
    assert not cfg.tie_weights
    assert model.lm_head.weight is not model.tok_emb.weight
    assert count_parameters(model) > 0


def test_seq_len_too_long(trained: Path) -> None:
    model, cfg, _ = load_toy_checkpoint(trained)
    with pytest.raises(ValueError, match="block_size"):
        model.forward_with_trace(torch.zeros(1, cfg.block_size + 1, dtype=torch.long))


def test_build_vocab() -> None:
    v = build_vocab("ba")
    assert v.itos == ["<unk>", "a", "b"] and v.unk_id == 0
    assert encode_text("abz", v) == [1, 2, 0]


@pytest.mark.parametrize("steps", [0, -1])
def test_bad_steps(tmp_path: Path, steps: int) -> None:
    with pytest.raises(ScopeInputError):
        train_toy(tmp_path, steps=steps)


@pytest.mark.parametrize("seed", [-0x8000_0000_0000_0001, 0x1_0000_0000_0000_0000])
def test_bad_seed(tmp_path: Path, seed: int) -> None:
    with pytest.raises(ScopeInputError):
        train_toy(tmp_path, steps=1, seed=seed)


def test_seed_extremes_accepted(tmp_path: Path) -> None:
    train_toy(tmp_path / "lo", steps=1, seed=-0x8000_0000_0000_0000)
    train_toy(tmp_path / "hi", steps=1, seed=0xFFFF_FFFF_FFFF_FFFF)


def test_vocab_limit(tmp_path: Path) -> None:
    corpus = "".join(chr(0x4E00 + i) for i in range(MAX_TOY_VOCAB_SIZE))
    with pytest.raises(ScopeInputError, match="vocabulary"):
        train_toy(tmp_path, steps=1, corpus=corpus)


def _copy(src: Path, dst: Path) -> None:
    dst.mkdir()
    for p in src.iterdir():
        if p.is_file():
            (dst / p.name).write_bytes(p.read_bytes())


def test_load_rejects_bad_checkpoints(trained: Path, tmp_path: Path) -> None:
    # missing weights key
    d = tmp_path / "missing"
    _copy(trained, d)
    state = load_file(str(d / "model.safetensors"))
    state.pop("ln_f.bias")
    save_file(state, str(d / "model.safetensors"))
    with pytest.raises(ScopeInputError, match="keys mismatch"):
        load_toy_checkpoint(d)
    # wrong shape
    d = tmp_path / "shape"
    _copy(trained, d)
    state = load_file(str(d / "model.safetensors"))
    state["ln_f.bias"] = torch.zeros(3)
    save_file(state, str(d / "model.safetensors"))
    with pytest.raises(ScopeInputError, match="shape"):
        load_toy_checkpoint(d)
    # non-finite
    d = tmp_path / "nan"
    _copy(trained, d)
    state = load_file(str(d / "model.safetensors"))
    state["ln_f.bias"][0] = float("nan")
    save_file(state, str(d / "model.safetensors"))
    with pytest.raises(ScopeInputError, match="non-finite"):
        load_toy_checkpoint(d)
    # oversized config
    d = tmp_path / "big"
    _copy(trained, d)
    cfg = json.loads((d / "config.json").read_text())
    cfg["d_model"] = 4096
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ScopeInputError, match="toy limit"):
        load_toy_checkpoint(d)
    # duplicate JSON key
    d = tmp_path / "dup"
    _copy(trained, d)
    (d / "config.json").write_text('{"vocab_size": 3, "vocab_size": 4}')
    with pytest.raises(ScopeInputError, match="Duplicate"):
        load_toy_checkpoint(d)
    # NaN constant
    d = tmp_path / "const"
    _copy(trained, d)
    (d / "vocab.json").write_text('{"unk_id": NaN}')
    with pytest.raises(ScopeInputError):
        load_toy_checkpoint(d)
    # vocab size mismatch
    d = tmp_path / "vmis"
    _copy(trained, d)
    cfg = json.loads((d / "config.json").read_text())
    cfg["vocab_size"] += 1
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ScopeInputError, match="vocab"):
        load_toy_checkpoint(d)
    # missing file
    with pytest.raises(ScopeInputError):
        load_toy_checkpoint(tmp_path / "nope")


def test_toygpt_constructs() -> None:
    model = ToyGPT(ToyConfig(vocab_size=10))
    assert count_parameters(model) > 0


# ---------------------------------------------------------------- CLI


def test_cli_toy_train_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        ["toy", "train", "--out-dir", str(tmp_path / "run"), "--steps", "2", "--json",
         "--out", str(tmp_path / "sub" / "o.json")]
    )
    assert rc == 0
    payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert payload["steps"] == 2 and payload["schema_version"] == "1.0.0"
    assert json.loads((tmp_path / "sub" / "o.json").read_text()) == payload


def test_cli_human_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["toy", "train", "--out-dir", str(tmp_path), "--steps", "1"]) == 0
    assert "final_loss" in capsys.readouterr().out


def test_cli_input_errors_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["toy", "train", "--out-dir", str(tmp_path), "--steps", "0", "--json"])
    assert rc == 2
    err: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert err["ok"] is False and err["error_type"] == "ScopeInputError"
    rc = main(["toy", "train", "--out-dir", str(tmp_path), "--seed", str(2**70)])
    assert rc == 2
    assert "error" in capsys.readouterr().err
    rc = main(["toy", "train", "--out-dir", str(tmp_path), "--corpus", str(tmp_path / "x.txt")])
    assert rc == 2


def test_cli_argparse_error_exit_2() -> None:
    assert main(["toy", "train"]) == 2
    assert main(["nonsense"]) == 2


def test_cli_module_invocation(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "slate_scope.cli", "toy", "train", "--out-dir", str(tmp_path),
         "--steps", "1", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["steps"] == 1
