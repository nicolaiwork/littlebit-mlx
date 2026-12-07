"""One-layer speed test: candidate Metal kernels for y[t, g, r] = sum_j sign(bits[g, r, j]) * a[t, g, j].

bits are packed 32 per uint32 word, least-significant bit first, bit 1 = -1 (the LittleBit checkpoint format).
Run: .venv-mlx/bin/python -I bench/kernel_variants.py
"""
import time

import mlx.core as mx
import numpy as np

# ---- variant A: walk the bits, 4 at a time ----
BITLOOP = """
    uint R = bits_shape[1], W = bits_shape[2], G = bits_shape[0];
    uint N = a_shape[2];
    uint gr = thread_position_in_grid.x, t = thread_position_in_grid.y, c = thread_position_in_grid.z;
    uint g = gr / R;
    uint w0 = c * CHUNK, w1 = min(w0 + CHUNK, W);
    const uint4 sh = uint4(0u, 1u, 2u, 3u);
    float4 acc = float4(0.0f);
    uint abase = (t * G + g) * N;
    for (uint w = w0; w < w1; ++w) {
        uint word = bits[gr * W + w];
        uint base = abase + w * 32u;
        for (uint b = 0u; b < 32u; b += 4u) {
            float4 v = float4(a[base + b], a[base + b + 1u], a[base + b + 2u], a[base + b + 3u]);
            uint4 m = ((uint4(word >> b) >> sh) & 1u) << 31u;
            acc += as_type<float4>(as_type<uint4>(v) ^ m);
        }
    }
    out[((t * G + g) * R + (gr - g * R)) * NCH + c] = acc.x + acc.y + acc.z + acc.w;
"""

# ---- variant B: 8-bit lookup tables ----
TABLE8 = """
    uint G = a_shape[1], N = a_shape[2];
    uint idx = thread_position_in_grid.x, tg = thread_position_in_grid.y;
    uint k = idx >> 8u, m = idx & 255u;
    uint base = tg * N + k * 8u;
    float acc = 0.0f;
    for (uint b = 0u; b < 8u; ++b) {
        float v = a[base + b];
        acc += ((m >> b) & 1u) ? -v : v;
    }
    table[tg * (N / 8u) * 256u + idx] = acc;
"""
LOOKUP8 = """
    uint R = bits_shape[1], W = bits_shape[2], G = bits_shape[0];
    uint gr = thread_position_in_grid.x, t = thread_position_in_grid.y, c = thread_position_in_grid.z;
    uint g = gr / R;
    uint w0 = c * CHUNK, w1 = min(w0 + CHUNK, W);
    uint tbase = (t * G + g) * W * 1024u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint w = w0; w < w1; ++w) {
        uint word = bits[gr * W + w];
        uint tb = tbase + w * 1024u;
        acc0 += table[tb + (word & 255u)];
        acc1 += table[tb + 256u + ((word >> 8u) & 255u)];
        acc2 += table[tb + 512u + ((word >> 16u) & 255u)];
        acc3 += table[tb + 768u + (word >> 24u)];
    }
    out[((t * G + g) * R + (gr - g * R)) * NCH + c] = (acc0 + acc1) + (acc2 + acc3);
"""

_cache = {}


def _kern(name, inputs, outputs, src, **consts):
    key = (name, tuple(sorted(consts.items())))
    if key not in _cache:
        header = "".join(f"#define {k} {v}u\n" for k, v in consts.items())
        _cache[key] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=src,
                                          header=header)
    return _cache[key]


def signdot_bitloop(bits, a, chunk=None, tdtype=mx.float32):
    G, R, W = bits.shape
    T = a.shape[0]
    chunk = chunk or W
    nch = -(-W // chunk)
    k = _kern("lb_bitloop", ["bits", "a"], ["out"], BITLOOP, CHUNK=chunk, NCH=nch)
    out = k(inputs=[bits, a], grid=(G * R, T, nch), threadgroup=(32, 1, 1),
            output_shapes=[(T, G, R, nch)], output_dtypes=[mx.float32])[0]
    return out.sum(axis=-1) if nch > 1 else out[..., 0]


def signdot_lut8(bits, a, chunk=None, tdtype=mx.float32):
    G, R, W = bits.shape
    T, _, N = a.shape
    chunk = chunk or W
    nch = -(-W // chunk)
    tk = _kern("lb_table8", ["a"], ["table"], TABLE8)
    table = tk(inputs=[a], grid=(N // 8 * 256, T * G, 1), threadgroup=(256, 1, 1),
               output_shapes=[(T, G, N // 8, 256)], output_dtypes=[tdtype])[0]
    lk = _kern("lb_lookup8", ["bits", "table"], ["out"], LOOKUP8, CHUNK=chunk, NCH=nch)
    out = lk(inputs=[bits, table], grid=(G * R, T, nch), threadgroup=(32, 1, 1),
             output_shapes=[(T, G, R, nch)], output_dtypes=[mx.float32])[0]
    return out.sum(axis=-1) if nch > 1 else out[..., 0]


def reference(bits_np, a_np):
    G, R, W = bits_np.shape
    b = ((bits_np[..., None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(G, R, W * 32)
    s = 1.0 - 2.0 * b.astype(np.float32)
    return np.einsum("grn,tgn->tgr", s, a_np)


# Qwen3-8B at 0.55 bpw: (name, G, R, N) for the V stage and the U stage of each layer shape, and how many per block.
STAGES = [
    ("q/o   V", 2, 544, 4096, 2), ("q/o   U", 2, 4096, 544, 2),
    ("k/v   V", 2, 208, 4096, 2), ("k/v   U", 2, 1024, 224, 2),
    ("gt/up V", 2, 824, 4096, 2), ("gt/up U", 2, 12288, 832, 2),
    ("down  V", 2, 824, 12288, 1), ("down  U", 2, 4096, 832, 1),
]


def timeit(fn, n=30):
    mx.eval(fn())
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(fn())
    return (time.perf_counter() - t) / n * 1e3


def main():
    rng = np.random.default_rng(0)
    variants = {
        "bitloop": lambda b, a: signdot_bitloop(b, a),
        "bitloop/ch8": lambda b, a: signdot_bitloop(b, a, chunk=8),
        "lut8": lambda b, a: signdot_lut8(b, a),
        "lut8/ch8": lambda b, a: signdot_lut8(b, a, chunk=8),
        "lut8/ch32": lambda b, a: signdot_lut8(b, a, chunk=32),
        "lut8 f16tab": lambda b, a: signdot_lut8(b, a, tdtype=mx.float16),
    }
    for T in (1, 64):
        print(f"\n=== T={T} tokens per call (ms per call; 'block' = one transformer block)")
        print(f"{'stage':10s}" + "".join(f"{v:>14s}" for v in variants) + f"{'dense f16':>12s}")
        totals = dict.fromkeys(list(variants) + ["dense"], 0.0)
        for name, G, R, N, per_block in STAGES:
            W = N // 32
            bits_np = rng.integers(0, 2**32, size=(G, R, W), dtype=np.uint32)
            a_np = rng.standard_normal((T, G, N), dtype=np.float32)
            bits, a = mx.array(bits_np), mx.array(a_np)
            ref = reference(bits_np, a_np) if T == 1 else None
            row = f"{name:10s}"
            for vname, fn in variants.items():
                if ref is not None:
                    got = np.array(fn(bits, a))
                    err = np.abs(got - ref).max() / np.abs(ref).max()
                    assert err < (2e-3 if "f16" in vname else 1e-4), (vname, name, err)
                ms = timeit(lambda: fn(bits, a))
                totals[vname] += ms * per_block
                row += f"{ms:14.3f}"
            dense = mx.array(rng.standard_normal((G, R, N), dtype=np.float32)).astype(mx.float16)
            a16 = a.astype(mx.float16)
            ms = timeit(lambda: (a16[:, :, None, :] @ dense.swapaxes(-1, -2)[None]) if False else mx.einsum("grn,tgn->tgr", dense, a16))
            totals["dense"] += ms * per_block
            print(row + f"{ms:12.3f}")
        print(f"{'block':10s}" + "".join(f"{totals[v]:14.3f}" for v in variants) + f"{totals['dense']:12.3f}")
        print(f"{'36 blocks':10s}" + "".join(f"{totals[v] * 36:14.1f}" for v in variants) + f"{totals['dense'] * 36:12.1f}"
              + "   ms per forward pass (binary matmuls only)")


if __name__ == "__main__":
    main()
