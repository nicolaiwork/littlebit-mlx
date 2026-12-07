"""MLX on M5: float32 matrix multiplication runs at reduced precision by default.

On hardware with dedicated matrix-multiplication units, MLX's GPU matmul keeps about 11 significant bits of
each float32 operand when both sides have two or more rows/columns. This is documented behaviour
(docs/src/usage/precision.rst, and ml-explore/mlx issue 4411), not a bug. Turn it off with

    MLX_ENABLE_TF32=0 python repro/mlx_tf32_matmul.py

Vector-matrix products are not affected, so token-by-token decoding is exact either way.
"""
import os

import mlx.core as mx
import numpy as np

mx.random.seed(0)
print("mlx", mx.__version__, "|", mx.device_info()["device_name"], "| MLX_ENABLE_TF32 =", os.environ.get("MLX_ENABLE_TF32", "(unset)"))
for m, k, n in ((1, 64, 64), (2, 2, 2), (64, 64, 64), (512, 512, 512)):
    a, b = mx.random.normal((m, k)), mx.random.normal((k, n))
    ref = np.array(a).astype(np.float64) @ np.array(b).astype(np.float64)
    err = np.abs(np.array(a @ b) - ref).max() / np.abs(ref).max()
    print(f"  ({m},{k}) @ ({k},{n}): relative error {err:.1e}")
x = mx.array([[1.0, 1.0 + 2**-12], [1.0, 1.0]])
print("  (1 + 2^-12) survives a multiply by the identity:", bool(np.array(x @ mx.eye(2))[0, 1] != 1.0))
