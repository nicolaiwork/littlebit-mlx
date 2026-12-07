"""PyTorch on the Mac GPU: scaled_dot_product_attention(is_causal=True) is wrong in half precision.

With float16 or bfloat16 inputs on the "mps" device and a sequence of 17 or more tokens, the result no
longer matches the CPU, and position 0 depends on later tokens. float32 is fine, and so is passing an
explicit mask instead of is_causal=True.

Affected: torch 2.8.0 to 2.12.1. Fixed in 2.13.0. (Tested on an M5, macOS 27.2.)
Hugging Face transformers uses is_causal=True when it can, so any model run in half precision on a Mac
with an affected version gives wrong whole-prompt results while token-by-token decoding looks fine.
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
for length in (16, 17, 64):
    q, k, v = (torch.randn(1, 4, length, 32) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        out = F.scaled_dot_product_attention(*(t.to("mps", dtype) for t in (q, k, v)), is_causal=True)
        err = float((out.float().cpu() - ref).norm() / ref.norm())
        print(f"  length {length:2d} {str(dtype).split('.')[1]:8s} relative error {err:.4f}" + ("   <-- wrong" if err > 0.05 else ""))
