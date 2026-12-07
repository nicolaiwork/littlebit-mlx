"""MLX modules for a LittleBit model: the bit-packed linear layer and 16-bit embedding / output head."""
import mlx.core as mx
import mlx.nn as nn

from .kernels import sign_matmul_in, sign_matmul_out


class LittleBitLinear(nn.Module):
    """y = sum over paths of  u1 * (U_sign @ ((v1 * u2) * (V_sign @ (v2 * x)))).

    A path is the main factorisation or the residual one; both are stored stacked on the first axis.
    The sign matrices stay bit-packed in memory (1 bit per entry).
    """

    def __init__(self, v_bits, u_bits, v2, v1u2, u1, chunk: int = 8):
        super().__init__()
        self.v_bits = v_bits  # uint32 [G, r, in/32]
        self.u_bits = u_bits  # uint32 [G, out, ceil(r/32)]
        self.v2 = v2  # float32 [G, in]
        self.v1u2 = v1u2  # float32 [G, r padded to a multiple of 32], padding zero
        self.u1 = u1  # float32 [G, out]
        self._chunk = chunk
        self.freeze()

    @property
    def in_features(self):
        return self.v2.shape[1]

    @property
    def out_features(self):
        return self.u1.shape[1]

    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        a = x[:, None, :] * self.v2[None]
        # Splitting each row into chunks keeps the GPU busy when there is a single token. With many tokens
        # there are enough threads already, and the per-chunk partial sums would only cost memory.
        tokens = x.shape[0]
        chunk = self._chunk if tokens == 1 else self._chunk * 4 if tokens < 16 else self.v_bits.shape[2]
        h = sign_matmul_in(self.v_bits, a, chunk)
        y = sign_matmul_out(self.u_bits, h * self.v1u2[None], self.u1)
        return y.reshape(*lead, -1)


class HalfEmbedding(nn.Module):
    """Embedding table stored in float16, returning float32 activations."""

    def __init__(self, weight: mx.array):
        super().__init__()
        self.weight = weight
        self.freeze()

    def __call__(self, ids: mx.array) -> mx.array:
        return self.weight[ids].astype(mx.float32)

    def as_linear(self, x: mx.array) -> mx.array:
        return (x.astype(self.weight.dtype) @ self.weight.T).astype(mx.float32)


class HalfLinear(nn.Module):
    """Dense output head stored in float16. The input is cast down so the weights are never widened."""

    def __init__(self, weight: mx.array):
        super().__init__()
        self.weight = weight
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        return (x.astype(self.weight.dtype) @ self.weight.T).astype(mx.float32)
