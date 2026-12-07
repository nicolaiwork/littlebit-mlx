"""Load a LittleBit checkpoint (the SamsungLabs safetensors format) into an MLX model, keeping the signs packed.

Only numpy and mlx are needed: the safetensors file is parsed directly and nothing in it is executed.
"""
import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .layers import HalfEmbedding, HalfLinear, LittleBitLinear

_NP_DTYPES = {"F32": np.float32, "F16": np.float16, "I32": np.int32, "I64": np.int64, "U32": np.uint32}


class SafetensorsFile:
    """Minimal read-only safetensors reader (memory-mapped)."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self._offset = 8 + n
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def keys(self):
        return self.header.keys()

    def _raw(self, key, dtype):
        info = self.header[key]
        start, end = info["data_offsets"]
        buf = self._mm[self._offset + start:self._offset + end]
        return np.frombuffer(buf, dtype=dtype).reshape(info["shape"])

    def get(self, key) -> np.ndarray:
        """Integer tensors as stored; float tensors as stored, except bfloat16 which is widened to float32."""
        dt = self.header[key]["dtype"]
        if dt == "BF16":
            return (self._raw(key, np.uint16).astype(np.uint32) << 16).view(np.float32)
        if dt not in _NP_DTYPES:
            raise ValueError(f"{key}: unsupported dtype {dt}")
        return self._raw(key, _NP_DTYPES[dt])

    def float_blocks(self, key, rows=16384):
        """Yield a 2-D float tensor as float32 row blocks, so a large table is never held whole in float32."""
        info = self.header[key]
        raw = self._raw(key, np.uint16 if info["dtype"] == "BF16" else _NP_DTYPES[info["dtype"]])
        for i in range(0, raw.shape[0], rows):
            block = raw[i:i + rows]
            yield (block.astype(np.uint32) << 16).view(np.float32) if info["dtype"] == "BF16" else block.astype(np.float32)

    def get_float(self, key, dtype) -> np.ndarray:
        """Float tensor converted to `dtype`, in row blocks so a large table is never held twice in float32."""
        info = self.header[key]
        if info["dtype"] != "BF16" or len(info["shape"]) != 2:
            return self.get(key).astype(dtype)
        raw = self._raw(key, np.uint16)
        out = np.empty(raw.shape, dtype=dtype)
        step = 16384
        for i in range(0, raw.shape[0], step):
            out[i:i + step] = (raw[i:i + step].astype(np.uint32) << 16).view(np.float32)
        return out


def _weight_files(path: Path):
    index = path / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [path / n for n in names]
    single = path / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No model.safetensors in {path}")
    return [single]


def _set_module(root, dotted, module):
    parts = dotted.split(".")
    obj = root
    for p in parts[:-1]:
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    last = parts[-1]
    if last.isdigit():
        obj[int(last)] = module
    else:
        setattr(obj, last, module)


def _get_module(root, dotted):
    obj = root
    for p in dotted.split("."):
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    return obj


def _build_littlebit_linear(get, prefix, has_residual, chunk):
    suffixes = ["", "_R"] if has_residual else [""]
    v_bits, u_bits, v2, v1u2, u1 = [], [], [], [], []
    for s in suffixes:
        out_f, r = (int(d) for d in get(f"{prefix}.U{s}_shape"))
        r2, in_f = (int(d) for d in get(f"{prefix}.V{s}_shape"))
        vp = get(f"{prefix}.V{s}_packed").view(np.uint32)
        up = get(f"{prefix}.U{s}_packed").view(np.uint32)
        if r != r2 or in_f % 32 or vp.shape != (r, in_f // 32) or up.shape != (out_f, -(-r // 32)):
            raise ValueError(f"{prefix}: unexpected packed shapes U{up.shape} V{vp.shape} for out={out_f} r={r} in={in_f}")
        rp = up.shape[1] * 32
        scale = np.zeros(rp, dtype=np.float32)
        scale[:r] = (get(f"{prefix}.v1{s}").astype(np.float32) * get(f"{prefix}.u2{s}").astype(np.float32)).reshape(-1)
        v_bits.append(vp)
        u_bits.append(up)
        v2.append(get(f"{prefix}.v2{s}").astype(np.float32).reshape(-1))
        v1u2.append(scale)
        u1.append(get(f"{prefix}.u1{s}").astype(np.float32).reshape(-1))
    return LittleBitLinear(mx.array(np.stack(v_bits)), mx.array(np.stack(u_bits)), mx.array(np.stack(v2)),
                           mx.array(np.stack(v1u2)), mx.array(np.stack(u1)), chunk=chunk)


def load(path, dense_dtype=mx.float16, embed_bits=None, chunk=8):
    """Build the model from a LittleBit checkpoint directory.

    dense_dtype: storage for the layers LittleBit leaves dense (embeddings, output head).
    embed_bits: if set (4 or 8), quantise those dense layers further with MLX's affine quantisation.
    Returns (model, config dict).
    """
    from mlx_lm.utils import _get_classes

    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if "auto_map" in config:
        raise ValueError("config.json has an auto_map entry (custom code); refusing to load it.")
    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))

    files = [SafetensorsFile(f) for f in _weight_files(path)]
    where = {k: f for f in files for k in f.keys()}

    def get(key):
        return where[key].get(key)

    np_dense = np.float16 if dense_dtype == mx.float16 else np.float32
    lb_prefixes = sorted(k[:-len(".U_packed")] for k in where if k.endswith(".U_packed"))
    if not lb_prefixes:
        raise ValueError("No packed LittleBit layers found (legacy unpacked checkpoints are not supported).")
    for prefix in lb_prefixes:
        if (prefix + ".bias") in where:
            raise ValueError(f"{prefix}: LittleBit layers with a bias are not supported.")
        _set_module(model, prefix, _build_littlebit_linear(get, prefix, f"{prefix}.U_R_packed" in where, chunk))

    lb_set = set(lb_prefixes)
    for key in where:
        prefix, _, leaf = key.rpartition(".")
        if prefix in lb_set:
            continue
        if leaf != "weight":
            raise ValueError(f"Unexpected tensor in checkpoint: {key}")
        if len(where[key].header[key]["shape"]) == 2:
            target = _get_module(model, prefix)
            if not isinstance(target, (nn.Embedding, nn.Linear)):
                raise ValueError(f"{key}: don't know how to load a dense matrix into {type(target).__name__}")
            is_embedding = isinstance(target, nn.Embedding)
            if embed_bits:
                module = _quantized_table(where[key], key, embed_bits, is_embedding)
            else:
                w = mx.array(where[key].get_float(key, np_dense))
                module = HalfEmbedding(w) if is_embedding else HalfLinear(w)
            _set_module(model, prefix, module)
        else:
            _get_module(model, prefix).weight = mx.array(get(key).astype(np.float32))

    leftover = [n for n, m in model.named_modules() if type(m) in (nn.Linear, nn.Embedding)]
    if leftover:
        raise ValueError(f"Layers with no weights in the checkpoint: {leftover}")

    model.freeze()
    model.eval()
    mx.eval(model.parameters())
    return model, config


def _quantized_table(file, key, bits, is_embedding, group_size=64):
    """MLX affine quantisation of a dense table, done in row blocks to keep load-time memory low."""
    rows, cols = file.header[key]["shape"]
    parts = []
    for block in file.float_blocks(key):
        q = mx.quantize(mx.array(block), group_size, bits)
        mx.eval(*q)
        parts.append(q)
    weight, scales, biases = (mx.concatenate([p[i] for p in parts], axis=0) for i in range(3))
    mx.eval(weight, scales, biases)
    if is_embedding:
        module = nn.QuantizedEmbedding(rows, cols, group_size=group_size, bits=bits)
    else:
        module = nn.QuantizedLinear(cols, rows, bias=False, group_size=group_size, bits=bits)
    module.weight, module.scales, module.biases = weight, scales, biases
    module.freeze()
    return module


def memory_report(model):
    """Bytes held by the model's tensors, split into packed sign bits, LittleBit scales and dense layers."""
    packed = scales = dense = 0
    for name, v in tree_flatten(model.parameters()):
        if not isinstance(v, mx.array):
            continue
        if name.endswith(("v_bits", "u_bits")):
            packed += v.nbytes
        elif name.endswith((".v2", ".v1u2", ".u1")):
            scales += v.nbytes
        else:
            dense += v.nbytes
    return {"packed_sign_bits": packed, "littlebit_scales": scales, "dense_layers": dense,
            "total": packed + scales + dense}
