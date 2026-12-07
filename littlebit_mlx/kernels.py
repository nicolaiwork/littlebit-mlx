"""Metal kernels that multiply directly against bit-packed +-1 matrices.

Packing (the LittleBit checkpoint format): 32 signs per uint32 word, row-major, least-significant bit first,
bit 0 = +1 and bit 1 = -1. A sign is applied by XOR-ing it into the float's sign bit, so the weights are
never expanded in memory.
"""
import mlx.core as mx

# h[t, g, r, c] = sum over one chunk of words of sign(bits[g, r, j]) * a[t, g, j].
# Rows r >= R (padding up to RP) are written as zero so the next stage can read whole words.
_V_SOURCE = """
    uint G = bits_shape[0], R = bits_shape[1], W = bits_shape[2];
    uint N = a_shape[2];
    uint gr = thread_position_in_grid.x, t = thread_position_in_grid.y, c = thread_position_in_grid.z;
    uint g = gr / RP, r = gr - g * RP;
    float res = 0.0f;
    if (r < R) {
        const uint4 sh = uint4(0u, 1u, 2u, 3u);
        float4 acc = float4(0.0f);
        uint w1 = min((c + 1u) * CHUNK, W);
        uint abase = (t * G + g) * N;
        uint bbase = (g * R + r) * W;
        for (uint w = c * CHUNK; w < w1; ++w) {
            uint word = bits[bbase + w];
            uint base = abase + w * 32u;
            for (uint b = 0u; b < 32u; b += 4u) {
                float4 v = float4(a[base + b], a[base + b + 1u], a[base + b + 2u], a[base + b + 3u]);
                uint4 m = ((uint4(word >> b) >> sh) & 1u) << 31u;
                acc += as_type<float4>(as_type<uint4>(v) ^ m);
            }
        }
        res = (acc.x + acc.y) + (acc.z + acc.w);
    }
    out[((t * G + g) * RP + r) * NCH + c] = res;
"""

# y[t, o] = sum_g u1[g, o] * sum_j sign(bits[g, o, j]) * gv[t, g, j]
_U_SOURCE = """
    uint G = bits_shape[0], O = bits_shape[1], W = bits_shape[2];
    uint o = thread_position_in_grid.x, t = thread_position_in_grid.y;
    const uint4 sh = uint4(0u, 1u, 2u, 3u);
    float y = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        float4 acc = float4(0.0f);
        uint bbase = (g * O + o) * W;
        uint gbase = (t * G + g) * W * 32u;
        for (uint w = 0u; w < W; ++w) {
            uint word = bits[bbase + w];
            uint base = gbase + w * 32u;
            for (uint b = 0u; b < 32u; b += 4u) {
                float4 v = float4(gv[base + b], gv[base + b + 1u], gv[base + b + 2u], gv[base + b + 3u]);
                uint4 m = ((uint4(word >> b) >> sh) & 1u) << 31u;
                acc += as_type<float4>(as_type<uint4>(v) ^ m);
            }
        }
        y += u1[g * O + o] * ((acc.x + acc.y) + (acc.z + acc.w));
    }
    out[t * O + o] = y;
"""

_kernels = {}


def _kernel(name, inputs, source, **consts):
    key = (name, tuple(sorted(consts.items())))
    if key not in _kernels:
        header = "".join(f"#define {k} {v}u\n" for k, v in consts.items())
        _kernels[key] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=["out"], source=source,
                                            header=header)
    return _kernels[key]


def sign_matmul_in(bits: mx.array, a: mx.array, chunk: int = 8) -> mx.array:
    """First stage. bits: uint32 [G, R, N/32]; a: float32 [T, G, N]. Returns float32 [T, G, RP],
    RP = R rounded up to a multiple of 32, with the padding rows zero."""
    G, R, W = bits.shape
    T = a.shape[0]
    rp = -(-R // 32) * 32
    chunk = min(chunk, W)
    nch = -(-W // chunk)
    k = _kernel("littlebit_v", ["bits", "a"], _V_SOURCE, RP=rp, NCH=nch, CHUNK=chunk)
    out = k(inputs=[bits, a], grid=(G * rp, T, nch), threadgroup=(32, 1, 1),
            output_shapes=[(T, G, rp, nch)], output_dtypes=[mx.float32])[0]
    return out.sum(axis=-1)


def sign_matmul_out(bits: mx.array, gv: mx.array, u1: mx.array) -> mx.array:
    """Second stage. bits: uint32 [G, O, RP/32]; gv: float32 [T, G, RP]; u1: float32 [G, O].
    Returns float32 [T, O], already summed over the G paths."""
    G, O, W = bits.shape
    T = gv.shape[0]
    k = _kernel("littlebit_u", ["bits", "gv", "u1"], _U_SOURCE)
    return k(inputs=[bits, gv, u1], grid=(O, T, 1), threadgroup=(32, 1, 1),
             output_shapes=[(T, O)], output_dtypes=[mx.float32])[0]
