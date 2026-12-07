"""Find where the garbage output comes from: the checkpoint, or 16-bit maths on the Mac GPU.

Usage: .venv/bin/python -I scripts/diagnose.py <checkpoint_dir> [--dtype bf16] [--no_fold]
"""
import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "LittleBit"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from quantization.hub import LittleBitModel
from quantization.modules import LittleBitLinear

TEXT = (
    "Copenhagen is the capital and most populous city of Denmark. It is situated on the eastern coast of the "
    "island of Zealand, and another small portion of the city is located on Amager. The city is separated from "
    "Malmo, Sweden, by the strait of Oresund. Originally a Viking fishing village established in the 10th century, "
    "Copenhagen became the capital of Denmark in the early 15th century. During the 17th century, under the reign "
    "of Christian IV, it developed into an important regional centre, consolidating its position as capital with "
    "its institutions, defences and armed forces."
)

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--device", default="mps")
p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
p.add_argument("--no_fold", action="store_true")
args = p.parse_args()
dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

lb = LittleBitModel.from_pretrained(args.checkpoint, torch_dtype=dtype, device=args.device, fold=not args.no_fold)
model = lb.model.eval()
tok = AutoTokenizer.from_pretrained(args.checkpoint)
print(f"\n##### device={args.device} dtype={args.dtype} fold={not args.no_fold}")

# 1. Per-layer check: the same LittleBit layer on this device/dtype against float32 on the CPU.
layers = [(n, m) for n, m in model.named_modules() if isinstance(m, LittleBitLinear)]
torch.manual_seed(0)
for name, m in [layers[0], layers[4], layers[len(layers) // 2], layers[-1]]:
    x = torch.randn(4, m.in_features)
    if m._folded:
        ref = F.linear(F.linear(x, m.W_in.float().cpu()), m.W_out.float().cpu())
    else:
        ref = sum((((x * getattr(m, "v2" + s).float().cpu()) @ getattr(m, "V" + s).float().cpu().t())
                   * (getattr(m, "v1" + s) * getattr(m, "u2" + s)).float().cpu())
                  @ getattr(m, "U" + s).float().cpu().t() * getattr(m, "u1" + s).float().cpu()
                  for s in (["", "_R"] if m.residual else [""]))
    with torch.no_grad():
        got = m(x.to(args.device, dtype)).float().cpu()
    rel = ((got - ref).norm() / ref.norm()).item()
    print(f"LAYER {name}: rel_err_vs_cpu_fp32={rel:.4f} ref_norm={ref.norm():.2f} finite={torch.isfinite(got).all().item()}")

# 2. Whole model on plain text: perplexity and hidden-state health.
ids = tok(TEXT, return_tensors="pt").input_ids.to(args.device)
with torch.no_grad():
    out = model(ids, output_hidden_states=True)
logits = out.logits.float()
loss = F.cross_entropy(logits[0, :-1], ids[0, 1:])
print(f"PLAIN TEXT: tokens={ids.shape[1]} loss={loss.item():.3f} ppl={math.exp(min(loss.item(), 20)):.1f} "
      f"logits_finite={torch.isfinite(logits).all().item()}")
for i in (0, 1, 2, 6, 12, 18, 24, 30, 35, 36):
    h = out.hidden_states[i].float()
    print(f"  hidden[{i}] absmax={h.abs().max().item():.1f} rms={h.pow(2).mean().sqrt().item():.3f} "
          f"finite={torch.isfinite(h).all().item()}")

# 3. Greedy continuation of plain text, no chat template.
prompt = tok("The capital of France is", return_tensors="pt").to(args.device)
with torch.no_grad():
    gen = model.generate(**prompt, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
print("CONTINUATION:", repr(tok.decode(gen[0], skip_special_tokens=True)))
