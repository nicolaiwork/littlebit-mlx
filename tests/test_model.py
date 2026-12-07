"""End to end: the MLX runtime must reproduce the official PyTorch float32 logits on tiny checkpoints.

Fixtures come from scripts/make_tiny_reference.py (run in the PyTorch environment).

Two tolerances are used on purpose. Fed one token at a time, the runtime is exact to float32 rounding.
Fed a whole prompt at once, attention uses MLX's float32 matrix multiply, which runs at reduced precision
by default on M5-class chips and moves logits by up to about 0.02. Launch with MLX_ENABLE_TF32=0 and the
whole-prompt tests use the exact tolerance too.
"""
import os

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import make_prompt_cache

from littlebit_mlx import LittleBitLinear, load, memory_report

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
EXACT = 2e-4
BATCHED = EXACT if os.environ.get("MLX_ENABLE_TF32") == "0" else 5e-2
HALF_DENSE = 5e-2  # embeddings and output head stored in float16


def _load(name, **kw):
    path = os.path.join(FIXTURES, name)
    if not os.path.exists(os.path.join(path, "reference_logits.npy")):
        pytest.skip("fixture missing: run scripts/make_tiny_reference.py")
    model, _ = load(path, **kw)
    return model, np.load(os.path.join(path, "input_ids.npy")), np.load(os.path.join(path, "reference_logits.npy"))


def _token_by_token(model, ids):
    cache = make_prompt_cache(model)
    return np.concatenate([np.array(model(mx.array(ids[:, i:i + 1]), cache=cache)[0]) for i in range(ids.shape[1])])


@pytest.mark.parametrize("name", ["tiny_residual", "tiny_plain"])
def test_token_by_token_logits_match_pytorch_reference_exactly(name):
    model, ids, want = _load(name, dense_dtype=mx.float32)
    got = _token_by_token(model, ids)
    np.testing.assert_allclose(got, want, rtol=0, atol=EXACT)
    assert (got.argmax(-1) == want.argmax(-1)).all()


@pytest.mark.parametrize("name", ["tiny_residual", "tiny_plain"])
def test_whole_prompt_logits_match_pytorch_reference(name):
    model, ids, want = _load(name, dense_dtype=mx.float32)
    np.testing.assert_allclose(np.array(model(mx.array(ids))[0]), want, rtol=0, atol=BATCHED)


@pytest.mark.parametrize("name", ["tiny_residual", "tiny_plain"])
def test_half_precision_dense_layers_stay_close(name):
    model, ids, want = _load(name)
    np.testing.assert_allclose(_token_by_token(model, ids), want, rtol=0, atol=HALF_DENSE)


def test_prompt_then_incremental_decoding_matches_whole_prompt():
    model, ids, _ = _load("tiny_residual", dense_dtype=mx.float32)
    full = np.array(model(mx.array(ids))[0])
    cache = make_prompt_cache(model)
    steps = [np.array(model(mx.array(ids[:, :10]), cache=cache)[0])]
    steps += [np.array(model(mx.array(ids[:, i:i + 1]), cache=cache)[0]) for i in range(10, ids.shape[1])]
    np.testing.assert_allclose(np.concatenate(steps), full, rtol=0, atol=BATCHED)


def test_every_linear_layer_is_packed():
    model, _, _ = _load("tiny_residual")
    layers = [m for _, m in model.named_modules() if isinstance(m, LittleBitLinear)]
    assert len(layers) == 2 * 7
    assert all(m.v_bits.dtype == mx.uint32 and m.u_bits.dtype == mx.uint32 for m in layers)
    rep = memory_report(model)
    assert rep["packed_sign_bits"] == sum(m.v_bits.nbytes + m.u_bits.nbytes for m in layers)


def test_refuses_checkpoint_with_custom_code(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "qwen3", "auto_map": {"AutoModel": "evil.Model"}}')
    with pytest.raises(ValueError, match="auto_map"):
        load(tmp_path)
