import mlx.core as mx
import numpy as np
import pytest

from littlebit_mlx.kernels import sign_matmul_in, sign_matmul_out
from littlebit_mlx.layers import LittleBitLinear


def unpack(bits):
    """uint32 [..., W] -> float32 signs [..., W*32], bit 1 = -1, least-significant bit first."""
    b = (bits[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    return (1.0 - 2.0 * b.astype(np.float32)).reshape(*bits.shape[:-1], -1)


@pytest.mark.parametrize("G,R,N,T,chunk", [(1, 8, 64, 1, 8), (2, 40, 128, 1, 2), (2, 40, 128, 5, 3), (2, 208, 4096, 3, 8)])
def test_sign_matmul_in_matches_numpy(G, R, N, T, chunk):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2**32, size=(G, R, N // 32), dtype=np.uint32)
    a = rng.standard_normal((T, G, N), dtype=np.float32)
    got = np.array(sign_matmul_in(mx.array(bits), mx.array(a), chunk=chunk))
    rp = -(-R // 32) * 32
    assert got.shape == (T, G, rp)
    want = np.einsum("grn,tgn->tgr", unpack(bits), a)
    np.testing.assert_allclose(got[:, :, :R], want, rtol=1e-4, atol=1e-3)
    assert not got[:, :, R:].any(), "padding rows must be zero"


@pytest.mark.parametrize("G,O,RP,T", [(1, 16, 32, 1), (2, 64, 64, 4), (2, 1024, 224, 2)])
def test_sign_matmul_out_matches_numpy(G, O, RP, T):
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2**32, size=(G, O, RP // 32), dtype=np.uint32)
    gv = rng.standard_normal((T, G, RP), dtype=np.float32)
    u1 = rng.standard_normal((G, O), dtype=np.float32)
    got = np.array(sign_matmul_out(mx.array(bits), mx.array(gv), mx.array(u1)))
    want = np.einsum("go,gor,tgr->to", u1, unpack(bits), gv)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3)


def test_layer_matches_dense_formula_with_unaligned_rank():
    rng = np.random.default_rng(2)
    G, in_f, out_f, r = 2, 128, 96, 40  # r is not a multiple of 32
    rp = 64
    v_bits = rng.integers(0, 2**32, size=(G, r, in_f // 32), dtype=np.uint32)
    u_bits = rng.integers(0, 2**32, size=(G, out_f, rp // 32), dtype=np.uint32)
    v2 = rng.standard_normal((G, in_f), dtype=np.float32)
    v1u2 = np.zeros((G, rp), dtype=np.float32)
    v1u2[:, :r] = rng.standard_normal((G, r), dtype=np.float32)
    u1 = rng.standard_normal((G, out_f), dtype=np.float32)
    layer = LittleBitLinear(*(mx.array(t) for t in (v_bits, u_bits, v2, v1u2, u1)))
    x = rng.standard_normal((2, 3, in_f), dtype=np.float32)
    got = np.array(layer(mx.array(x)))
    V, U = unpack(v_bits), unpack(u_bits)[:, :, :r]
    want = sum(((((x * v2[g]) @ V[g].T) * v1u2[g, :r]) @ U[g].T) * u1[g] for g in range(G))
    assert got.shape == (2, 3, out_f)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-2)
