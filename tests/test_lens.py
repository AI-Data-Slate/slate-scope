from __future__ import annotations

import contextlib
import functools
import json
import math
import sys
import types
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import slate_scope.lens as lens_mod
from slate_scope.cli import main
from slate_scope.lens import lens_hf, lens_toy
from slate_scope.schema import LensTrace, ScopeInputError
from slate_scope.toy import load_toy_checkpoint, train_toy


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("lens_toy")
    train_toy(out, steps=10, seed=11)
    return out


def _probs_sum(ckpt: Path, prompt: str = "def f(x):") -> list[float]:
    trace = lens_toy(ckpt, prompt, all_positions=True, top_k=10_000)
    return [sum(t.prob for t in lp.top_k) for lp in trace.layers]


# --------------------------------------------------------------------------------------
# ToyGPT
# --------------------------------------------------------------------------------------


def test_toy_matches_manual_projection(ckpt: Path) -> None:
    prompt = "def f(x):"
    trace = lens_toy(ckpt, prompt, all_positions=True, top_k=3)
    model, cfg, vocab = load_toy_checkpoint(ckpt)
    model.eval()
    ids = [vocab.stoi.get(c, 0) for c in prompt]
    assert trace.model_id == str(ckpt)
    assert trace.n_layers == cfg.n_layers and trace.n_heads == cfg.n_heads
    assert trace.positions == list(range(len(ids)))
    assert len(trace.layers) == (cfg.n_layers + 1) * len(ids)
    assert {(lp.layer_index, lp.position) for lp in trace.layers} == {
        (li, p) for li in range(cfg.n_layers + 1) for p in range(len(ids))
    }
    with torch.inference_mode():
        _, residuals, attns = model.forward_with_trace(torch.tensor([ids]))
        for lp in trace.layers:
            assert lp.layer_name == (
                "embed" if lp.layer_index == 0 else f"block_{lp.layer_index - 1}"
            )
            assert lp.token_text == prompt[lp.position]
            logits = model.lm_head(model.ln_f(residuals[lp.layer_index][0, lp.position])).float()
            probs = torch.softmax(logits, -1)
            expected_entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
            assert math.isfinite(lp.entropy_nats) and lp.entropy_nats >= 0.0
            assert lp.entropy_nats == pytest.approx(expected_entropy, abs=1e-5)
            assert len(lp.top_k) == 3
            assert [t.prob for t in lp.top_k] == sorted((t.prob for t in lp.top_k), reverse=True)
            top = torch.topk(logits, 3)
            assert [t.token_id for t in lp.top_k] == top.indices.tolist()
            for t, v in zip(lp.top_k, top.values.tolist(), strict=True):
                assert t.logit == pytest.approx(v, abs=1e-5)
                assert t.prob == pytest.approx(float(probs[t.token_id]), abs=1e-5)
                assert t.token_text == vocab.itos[t.token_id]
    assert trace.attention is not None
    assert len(trace.attention) == cfg.n_layers
    for layer, ref in zip(trace.attention, attns, strict=True):
        assert torch.allclose(torch.tensor(layer), ref[0], atol=1e-6)
        assert torch.allclose(
            torch.tensor(layer).sum(-1), torch.ones(cfg.n_heads, len(ids)), atol=1e-4
        )
    LensTrace.from_dict(json.loads(json.dumps(trace.to_dict(), allow_nan=False)))


def test_toy_full_vocab_probability_sum(ckpt: Path) -> None:
    for total in _probs_sum(ckpt):
        assert total == pytest.approx(1.0, abs=1e-4)


def test_toy_over_budget_attention_is_omitted(ckpt: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    trace = lens_toy(ckpt, "def f")
    assert trace.attention is None
    assert "attention_omitted_budget" in trace.warnings
    assert len(trace.layers) == trace.n_layers + 1


def test_toy_position_handling(ckpt: Path) -> None:
    assert lens_toy(ckpt, "abcd", pos=-1).positions == [3]
    assert lens_toy(ckpt, "abcd", pos=-4).positions == [0]
    assert lens_toy(ckpt, "abcd", pos=2).positions == [2]
    for bad in (4, -5, 999):
        with pytest.raises(ScopeInputError):
            lens_toy(ckpt, "abcd", pos=bad)
    assert lens_toy(ckpt, "abcd", pos=999, all_positions=True).positions == [0, 1, 2, 3]
    with pytest.raises(ScopeInputError):
        lens_toy(ckpt, "")
    with pytest.raises(ScopeInputError):
        lens_toy(ckpt, "a" * 100_000)


def test_toy_top_k_edges(ckpt: Path) -> None:
    for bad in (0, -1):
        with pytest.raises(ScopeInputError):
            lens_toy(ckpt, "abc", top_k=bad)
    _, cfg, _ = load_toy_checkpoint(ckpt)
    trace = lens_toy(ckpt, "abc", top_k=cfg.vocab_size + 50)
    assert all(len(lp.top_k) == cfg.vocab_size for lp in trace.layers)


def _spy_lm_head(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    shapes: list[tuple[int, ...]] = []
    real = lens_mod.load_toy_checkpoint

    def patched(path: Path) -> Any:
        model, cfg, vocab = real(path)
        model.lm_head.register_forward_pre_hook(
            lambda _m, args: shapes.append(tuple(args[0].shape))
        )
        return model, cfg, vocab

    monkeypatch.setattr(lens_mod, "load_toy_checkpoint", patched)
    return shapes


def test_toy_vocab_axis_chunking_matches_unchunked(
    ckpt: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = "def f(x):"
    base = lens_toy(ckpt, prompt, all_positions=True, top_k=4)
    _, cfg, _ = load_toy_checkpoint(ckpt)
    shapes = _spy_lm_head(monkeypatch)
    monkeypatch.setattr(lens_mod, "MAX_LOGIT_CHUNK_ELEMENTS", max(1, cfg.vocab_size // 3))
    chunked = lens_toy(ckpt, prompt, all_positions=True, top_k=4)
    # Only the single full forward_with_trace call touches lm_head; the lens never does.
    assert shapes == [(1, len(prompt), cfg.d_model)]
    for a, b in zip(base.layers, chunked.layers, strict=True):
        assert [t.token_id for t in a.top_k] == [t.token_id for t in b.top_k]
        assert a.entropy_nats == pytest.approx(b.entropy_nats, abs=1e-4)
        for ta, tb in zip(a.top_k, b.top_k, strict=True):
            assert ta.prob == pytest.approx(tb.prob, abs=1e-5)
            assert ta.logit == pytest.approx(tb.logit, abs=1e-5)


def test_toy_position_chunking_matches_unchunked(
    ckpt: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = "def f(x):"
    base = lens_toy(ckpt, prompt, all_positions=True)
    _, cfg, _ = load_toy_checkpoint(ckpt)
    shapes = _spy_lm_head(monkeypatch)
    monkeypatch.setattr(lens_mod, "MAX_LOGIT_CHUNK_ELEMENTS", cfg.vocab_size * 2)
    chunked = lens_toy(ckpt, prompt, all_positions=True)
    assert max(s[0] for s in shapes[1:]) == 2
    for a, b in zip(base.layers, chunked.layers, strict=True):
        assert [t.token_id for t in a.top_k] == [t.token_id for t in b.top_k]
        assert a.entropy_nats == pytest.approx(b.entropy_nats, abs=1e-5)


def test_cli_toy_json_and_errors(
    ckpt: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    out = tmp_path / "lens.json"
    assert main(["lens", str(ckpt), "--prompt", "def ", "--json", "--out", str(out)]) == 0
    payload = json.loads(capsys.readouterr().out)
    trace = LensTrace.from_dict(payload)
    assert trace.positions == [3] and out.is_file()
    assert main(["lens", str(ckpt), "--prompt", "def ", "--all-positions", "--pos", "999"]) == 0
    capsys.readouterr()
    for argv in (
        ["lens", str(ckpt), "--prompt", "def ", "--pos", "4"],
        ["lens", str(ckpt), "--prompt", "def ", "--pos", "-5"],
        ["lens", str(ckpt), "--prompt", "def ", "--top-k", "0"],
        ["lens", str(ckpt), "--prompt", ""],
        ["lens", "--prompt", "abc"],
        ["lens", str(ckpt), "--hf", "some/model", "--prompt", "abc"],
        ["lens", str(tmp_path / "missing"), "--prompt", "abc"],
    ):
        assert main(argv) == 2, argv
        capsys.readouterr()
    assert main(["lens", str(ckpt), "--prompt", "def ", "--top-k", "100000"]) == 0


def test_missing_transformers_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ScopeInputError):
        lens_hf("some/model", "abc")
    assert main(["lens", "--hf", "some/model", "--prompt", "abc"]) == 2


# --------------------------------------------------------------------------------------
# HF path against a lightweight fake ``transformers`` (no extra required)
# --------------------------------------------------------------------------------------

V, D, L, H = 11, 8, 2, 2


class _Backbone(nn.Module):
    def __init__(self, attn_none: bool, calls: list[dict[str, Any]]) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(V, D)
        self.layers = nn.ModuleList([nn.Linear(D, D) for _ in range(L)])
        self.norm = nn.LayerNorm(D)
        with torch.no_grad():
            self.norm.weight.mul_(1.7)
            self.norm.bias.add_(0.3)
        self.attn_none = attn_none
        self.calls = calls

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        x = self.emb(input_ids)
        hs = [x]
        for lin in self.layers:
            x = x + torch.tanh(lin(x))
            hs.append(x)
        hs[-1] = self.norm(x)  # like HF: the last hidden state is already normalised
        t = int(input_ids.shape[1])
        attn = None
        if kwargs.get("output_attentions") and not self.attn_none:
            attn = tuple(torch.softmax(torch.randn(1, H, t, t), -1) for _ in range(L))
        return SimpleNamespace(hidden_states=tuple(hs), attentions=attn)


class _FakeCausalLM(nn.Module):
    def __init__(self, config: Any, attn_none: bool, calls: list[dict[str, Any]]) -> None:
        super().__init__()
        self.config = config
        self.model = _Backbone(attn_none, calls)
        self.lm_head = nn.Linear(D, V, bias=False)


class _Fake:
    def __init__(self) -> None:
        self.forward_calls: list[dict[str, Any]] = []
        self.load_kwargs: list[dict[str, Any]] = []
        self.tok_kwargs: list[dict[str, Any]] = []
        self.decode_kwargs: list[dict[str, Any]] = []
        self.lm_head_shapes: list[tuple[int, ...]] = []
        self.model: _FakeCausalLM | None = None


def _install_fake(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cfg: dict[str, Any] | None = None,
    attn_none: bool = False,
    reject_sdpa: bool = False,
    config_raises: bool = False,
    forced_attn_impl: str | None = None,
    n_tokens: int = 5,
) -> _Fake:
    fake = _Fake()
    config = SimpleNamespace(
        model_type="llama",
        num_hidden_layers=L,
        num_attention_heads=H,
        max_position_embeddings=64,
        sliding_window=None,
        _attn_implementation="eager",
    )
    for key, value in (cfg or {}).items():
        setattr(config, key, value)

    class Tok:
        @staticmethod
        def from_pretrained(_id: str) -> Any:
            def call(prompt: str, **kwargs: Any) -> dict[str, torch.Tensor]:
                fake.tok_kwargs.append(kwargs)
                ids = torch.tensor([[(i * 3 + 1) % V for i in range(n_tokens)]])
                return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

            def decode(ids: list[int], **kwargs: Any) -> str:
                fake.decode_kwargs.append(kwargs)
                return f"<{ids[0]}>"

            return _Callable(call, decode)

    class Cfg:
        @staticmethod
        def from_pretrained(_id: str) -> Any:
            if config_raises:
                raise OSError("no config")
            return config

    class Model:
        @staticmethod
        def from_pretrained(_id: str, **kwargs: Any) -> Any:
            fake.load_kwargs.append(dict(kwargs))
            if reject_sdpa and kwargs.get("attn_implementation") == "sdpa":
                raise ValueError("sdpa not supported")
            model = _FakeCausalLM(config, attn_none, fake.forward_calls)
            config._attn_implementation = forced_attn_impl or kwargs.get(  # pyright: ignore[reportPrivateUsage]
                "attn_implementation", "eager"
            )
            model.lm_head.register_forward_pre_hook(
                lambda _m, args: fake.lm_head_shapes.append(tuple(args[0].shape))
            )
            fake.model = model
            return model

    module = types.ModuleType("transformers")
    module.AutoTokenizer = Tok  # pyright: ignore[reportAttributeAccessIssue]
    module.AutoConfig = Cfg  # pyright: ignore[reportAttributeAccessIssue]
    module.AutoModelForCausalLM = Model  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "transformers", module)
    return fake


class _Callable:
    def __init__(self, call: Any, decode: Any) -> None:
        self._call = call
        self.decode = decode

    def __call__(self, prompt: str, **kwargs: Any) -> Any:
        return self._call(prompt, **kwargs)


def test_hf_fake_projection_no_double_norm_and_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch)
    trace = lens_hf("fake/model", "hello", all_positions=True, top_k=3)
    assert fake.tok_kwargs == [{"return_tensors": "pt", "add_special_tokens": True}]
    assert fake.decode_kwargs and all(
        k == {"skip_special_tokens": False} for k in fake.decode_kwargs
    )
    assert fake.load_kwargs[0]["attn_implementation"] == "eager"
    assert fake.load_kwargs[0]["output_attentions"] is True
    assert trace.model_id == "fake/model" and trace.n_layers == L and trace.n_heads == H
    assert trace.tokens == [f"<{t}>" for t in trace.token_ids]
    assert trace.attention is not None and trace.warnings == []
    for layer in trace.attention:
        assert torch.allclose(torch.tensor(layer).sum(-1), torch.ones(H, 5), atol=1e-4)
    model = fake.model
    assert model is not None
    with torch.inference_mode():
        hs = model.model(torch.tensor([trace.token_ids])).hidden_states
        for lp in trace.layers:
            h = hs[lp.layer_index][0, lp.position]
            h = h if lp.layer_index == L else model.model.norm(h)
            logits = model.lm_head(h).float()
            probs = torch.softmax(logits, -1)
            assert lp.top_k[0].token_id == int(torch.argmax(logits))
            assert lp.top_k[0].prob == pytest.approx(float(probs.max()), abs=1e-5)
            assert lp.top_k[0].token_text == f"<{lp.top_k[0].token_id}>"
            assert lp.token_text == trace.tokens[lp.position]
    assert all(c["use_cache"] is False for c in fake.forward_calls[:1])


def test_hf_fake_lm_head_only_sees_selected_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch)
    lens_hf("fake/model", "hello", pos=-1)
    assert fake.lm_head_shapes == [(1, D)] * (L + 1)
    base = lens_hf("fake/model", "hello", all_positions=True)
    fake.lm_head_shapes.clear()
    monkeypatch.setattr(lens_mod, "MAX_LOGIT_CHUNK_ELEMENTS", V * 2)
    chunked = lens_hf("fake/model", "hello", all_positions=True)
    assert max(s[0] for s in fake.lm_head_shapes) == 2 and len(fake.lm_head_shapes) == (L + 1) * 3
    for a, b in zip(base.layers, chunked.layers, strict=True):
        assert [t.token_id for t in a.top_k] == [t.token_id for t in b.top_k]
        assert a.entropy_nats == pytest.approx(b.entropy_nats, abs=1e-5)


def test_hf_fake_vocab_axis_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch)
    base = lens_hf("fake/model", "hello", all_positions=True, top_k=4)
    fake.lm_head_shapes.clear()
    monkeypatch.setattr(lens_mod, "MAX_LOGIT_CHUNK_ELEMENTS", 3)
    chunked = lens_hf("fake/model", "hello", all_positions=True, top_k=4)
    assert fake.lm_head_shapes == []
    for a, b in zip(base.layers, chunked.layers, strict=True):
        assert [t.token_id for t in a.top_k] == [t.token_id for t in b.top_k]
        assert a.entropy_nats == pytest.approx(b.entropy_nats, abs=1e-4)
        for ta, tb in zip(a.top_k, b.top_k, strict=True):
            assert ta.prob == pytest.approx(tb.prob, abs=1e-5)


def test_hf_fake_attentions_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake(monkeypatch, attn_none=True)
    trace = lens_hf("fake/model", "hello")
    assert trace.attention is None and "attention_unavailable" in trace.warnings


def test_hf_fake_over_budget_requests_sdpa(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch)
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    trace = lens_hf("fake/model", "hello")
    assert fake.load_kwargs[0]["attn_implementation"] == "sdpa"
    assert fake.load_kwargs[0]["output_attentions"] is False
    assert fake.forward_calls[0]["output_attentions"] is False
    assert trace.attention is None and "attention_omitted_budget" in trace.warnings


def test_hf_fake_rejected_sdpa_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake(monkeypatch, reject_sdpa=True)
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    with pytest.raises(ScopeInputError):
        lens_hf("fake/model", "hello")
    assert main(["lens", "--hf", "fake/model", "--prompt", "hello"]) == 2


def test_hf_fake_context_and_model_type(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake(monkeypatch, cfg={"max_position_embeddings": 3})
    with pytest.raises(ScopeInputError):
        lens_hf("fake/model", "hello")
    _install_fake(monkeypatch, cfg={"model_type": "bert"})
    with pytest.raises(ScopeInputError):
        lens_hf("fake/model", "hello")


def test_hf_fake_config_fallback_to_model_config(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch, config_raises=True)
    trace = lens_hf("fake/model", "hello")
    assert trace.n_layers == L and trace.attention is not None
    assert len(fake.load_kwargs) == 1


@contextlib.contextmanager
def _fake_sdpa_kernel(
    log: list[list[Any]], backends: list[Any], *, fail_fused: bool
) -> Generator[None]:
    log.append(list(backends))
    if fail_fused and lens_mod.SDPBackend.MATH not in backends:
        raise RuntimeError("No available kernel")
    yield


def test_hf_fake_fused_failure_retries_in_math(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch)
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    log: list[list[Any]] = []
    monkeypatch.setattr(
        torch.nn.attention,
        "sdpa_kernel",
        functools.partial(_fake_sdpa_kernel, log, fail_fused=True),
    )
    trace = lens_hf("fake/model", "hello")
    assert log == [
        [lens_mod.SDPBackend.FLASH_ATTENTION, lens_mod.SDPBackend.EFFICIENT_ATTENTION],
        [lens_mod.SDPBackend.MATH],
    ]
    assert trace.attention is None and len(fake.forward_calls) == 1


def test_hf_fake_fused_failure_over_single_layer_budget_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake(monkeypatch)
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    monkeypatch.setattr(lens_mod, "MAX_SINGLE_LAYER_ATTN_ELEMENTS", 1)
    log: list[list[Any]] = []
    monkeypatch.setattr(
        torch.nn.attention,
        "sdpa_kernel",
        functools.partial(_fake_sdpa_kernel, log, fail_fused=True),
    )
    with pytest.raises(ScopeInputError):
        lens_hf("fake/model", "hello")
    assert len(log) == 1  # never retried inside MATH


def test_hf_fake_eager_config_skips_sdpa_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch, forced_attn_impl="eager")
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    log: list[list[Any]] = []
    monkeypatch.setattr(
        torch.nn.attention,
        "sdpa_kernel",
        functools.partial(_fake_sdpa_kernel, log, fail_fused=False),
    )
    trace = lens_hf("fake/model", "hello")
    assert log == [] and fake.forward_calls[0]["output_attentions"] is False
    assert trace.attention is None


def test_hf_fake_eager_config_over_single_layer_budget_fails_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_fake(monkeypatch, forced_attn_impl="eager")
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    monkeypatch.setattr(lens_mod, "MAX_SINGLE_LAYER_ATTN_ELEMENTS", 1)
    with pytest.raises(ScopeInputError):
        lens_hf("fake/model", "hello")
    assert fake.forward_calls == []


def test_hf_fake_sliding_window_mask_budget_fails_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_fake(monkeypatch, cfg={"model_type": "mistral", "sliding_window": 2})
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    monkeypatch.setattr(lens_mod, "MAX_ATTN_MASK_ELEMENTS", 1)
    with pytest.raises(ScopeInputError):
        lens_hf("fake/model", "hello")
    assert fake.forward_calls == [] and fake.load_kwargs == []


# --------------------------------------------------------------------------------------
# Real tiny HF models (offline, ``--extra hf``)
# --------------------------------------------------------------------------------------


def _real_tf() -> Any:
    return pytest.importorskip("transformers")


def _make_real(tmp_path: Path, kind: str) -> Path:
    tf = _real_tf()
    torch.manual_seed(0)
    if kind == "gpt2":
        cfg = tf.GPT2Config(vocab_size=V * 5, n_positions=32, n_embd=16, n_layer=2, n_head=2)
        model = tf.GPT2LMHeadModel(cfg)
    elif kind == "llama":
        cfg = tf.LlamaConfig(
            vocab_size=V * 5,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        model = tf.LlamaForCausalLM(cfg)
    else:
        cfg = tf.MistralConfig(
            vocab_size=V * 5,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            sliding_window=4,
        )
        model = tf.MistralForCausalLM(cfg)
    out = tmp_path / kind
    model.save_pretrained(out)
    return out


def _install_real(
    monkeypatch: pytest.MonkeyPatch, n_tokens: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tf = _real_tf()
    tok_kwargs: list[dict[str, Any]] = []
    decode_kwargs: list[dict[str, Any]] = []
    load_kwargs: list[dict[str, Any]] = []

    def tok_from_pretrained(_id: str) -> Any:
        def call(_prompt: str, **kwargs: Any) -> dict[str, torch.Tensor]:
            tok_kwargs.append(kwargs)
            ids = torch.tensor([[(i * 7 + 3) % (V * 5) for i in range(n_tokens)]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(ids: list[int], **kwargs: Any) -> str:
            decode_kwargs.append(kwargs)
            return f"<{ids[0]}>"

        return _Callable(call, decode)

    class Model:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> Any:
            load_kwargs.append(dict(kwargs))
            return tf.AutoModelForCausalLM.from_pretrained(path, **kwargs)

    ns = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=tok_from_pretrained),
        AutoConfig=tf.AutoConfig,
        AutoModelForCausalLM=Model,
    )
    monkeypatch.setattr(lens_mod, "_import_transformers", lambda: ns)
    _ = tok_kwargs, decode_kwargs
    return load_kwargs, decode_kwargs


@pytest.mark.hf
@pytest.mark.parametrize("kind", ["llama", "gpt2", "mistral"])
def test_real_hf_final_layer_matches_model_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    tf = _real_tf()
    path = _make_real(tmp_path, kind)
    load_kwargs, decode_kwargs = _install_real(monkeypatch, 6)
    trace = lens_hf(str(path), "ignored", all_positions=True, top_k=V * 5)
    assert load_kwargs[0]["attn_implementation"] == "eager"
    assert decode_kwargs and all(k == {"skip_special_tokens": False} for k in decode_kwargs)
    assert trace.n_layers == 2 and trace.n_heads == 2 and trace.attention is not None
    for layer in trace.attention:
        assert torch.allclose(torch.tensor(layer).sum(-1), torch.ones(2, 6), atol=1e-4)
    model = tf.AutoModelForCausalLM.from_pretrained(str(path)).eval()
    with torch.inference_mode():
        logits = model(torch.tensor([trace.token_ids])).logits[0].float()
    probs = torch.softmax(logits, -1)
    for lp in trace.layers:
        assert sum(t.prob for t in lp.top_k) == pytest.approx(1.0, abs=1e-4)
        if lp.layer_index == trace.n_layers:
            got = torch.zeros(V * 5)
            for t in lp.top_k:
                got[t.token_id] = t.prob
            assert torch.allclose(got, probs[lp.position], atol=1e-4)


@pytest.mark.hf
def test_real_hf_lm_head_never_sees_full_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tf = _real_tf()
    path = _make_real(tmp_path, "llama")
    _install_real(monkeypatch, 6)
    shapes: list[tuple[int, ...]] = []
    real = tf.AutoModelForCausalLM.from_pretrained

    def spy(p: str, **kwargs: Any) -> Any:
        model = real(p, **kwargs)

        def hook(_m: Any, a: Any) -> None:
            shapes.append(tuple(a[0].shape))

        model.lm_head.register_forward_pre_hook(hook)
        return model

    ns = lens_mod._import_transformers()  # pyright: ignore[reportPrivateUsage]
    ns.AutoModelForCausalLM = SimpleNamespace(from_pretrained=spy)
    lens_hf(str(path), "ignored", pos=-1)
    assert shapes == [(1, 16)] * 3


@pytest.mark.hf
def test_real_hf_context_overflow_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _make_real(tmp_path, "llama")
    _install_real(monkeypatch, 40)
    with pytest.raises(ScopeInputError):
        lens_hf(str(path), "ignored")
    assert main(["lens", "--hf", str(path), "--prompt", "x"]) == 2


@pytest.mark.hf
def test_real_mistral_over_budget_and_mask_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _make_real(tmp_path, "mistral")
    load_kwargs, _ = _install_real(monkeypatch, 6)
    monkeypatch.setattr(lens_mod, "MAX_ATTN_ELEMENTS", 1)
    trace = lens_hf(str(path), "ignored")
    assert load_kwargs[0]["attn_implementation"] == "sdpa"
    assert load_kwargs[0]["output_attentions"] is False
    assert trace.attention is None and "attention_omitted_budget" in trace.warnings
    # fused kernels unavailable -> small per-layer matrix retries in MATH and still succeeds
    log: list[list[Any]] = []
    monkeypatch.setattr(
        torch.nn.attention,
        "sdpa_kernel",
        functools.partial(_fake_sdpa_kernel, log, fail_fused=True),
    )
    assert lens_hf(str(path), "ignored").attention is None and len(log) == 2
    monkeypatch.setattr(lens_mod, "MAX_SINGLE_LAYER_ATTN_ELEMENTS", 1)
    with pytest.raises(ScopeInputError):
        lens_hf(str(path), "ignored")
    monkeypatch.setattr(lens_mod, "MAX_ATTN_MASK_ELEMENTS", 1)
    load_kwargs.clear()
    with pytest.raises(ScopeInputError):
        lens_hf(str(path), "ignored")
    assert load_kwargs == []
