"""Dump the PyTorch (official loader, Mac GPU, bfloat16) outputs for a fixed passage, to compare the MLX runtime with.

    .venv/bin/python -I scripts/dump_reference.py models/qwen3-8b-0.55bpw
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "LittleBit"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from quantization.hub import LittleBitModel

PASSAGE = open(os.path.join(ROOT, "bench", "passage.txt")).read().strip()
ck = sys.argv[1]
model = LittleBitModel.from_pretrained(ck, torch_dtype=torch.bfloat16, device="mps").model.eval()
tok = AutoTokenizer.from_pretrained(ck)
ids = tok(PASSAGE, return_tensors="pt").input_ids.to("mps")
# Token by token with the key/value cache. On the Mac GPU, PyTorch's whole-prompt forward pass is not
# reliable for this model: its logits at a position change with the length of the prompt (and it reports a
# perplexity of 7.6 on this passage instead of 17.9). The incremental path is causal by construction.
rows, past = [], None
with torch.no_grad():
    for i in range(ids.shape[1]):
        o = model(ids[:, i:i + 1], past_key_values=past, use_cache=True)
        past = o.past_key_values
        rows.append(o.logits[0, 0].float().cpu())
    whole = model(ids).logits[0].float().cpu()
logits = torch.stack(rows)
nll = F.cross_entropy(logits[:-1], ids[0, 1:].cpu(), reduction="none")
whole_ppl = float(torch.exp(F.cross_entropy(whole[:-1], ids[0, 1:].cpu())))
print(f"whole-prompt forward pass (unreliable on mps): ppl={whole_ppl:.3f}")
prompt = tok("The city of Copenhagen is known for", return_tensors="pt").to("mps")
with torch.no_grad():
    gen = model.generate(**prompt, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
out = ck.rstrip("/") + ".reference.npz"
np.savez(out, input_ids=ids[0].cpu().numpy(), logits=logits.numpy().astype(np.float16), nll=nll.numpy(),
         greedy_prompt_ids=prompt.input_ids[0].cpu().numpy(), greedy_ids=gen[0].cpu().numpy())
print(f"tokens={ids.shape[1]} ppl={float(torch.exp(nll.mean())):.3f} saved {out}")
print("greedy:", tok.decode(gen[0], skip_special_tokens=True))
