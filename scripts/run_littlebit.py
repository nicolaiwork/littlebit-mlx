"""Load a LittleBit checkpoint with the official SamsungLabs loader and generate text on Apple Silicon.

Usage: .venv/bin/python -I scripts/run_littlebit.py <checkpoint_dir> [--device mps] [--dtype bf16] [--max_new_tokens 200]
"""
import argparse
import json
import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "LittleBit"))

import torch
from transformers import AutoTokenizer

from quantization.hub import LittleBitModel
from quantization.modules import LittleBitLinear

# Plain-text continuations by default: the community checkpoints were distilled on C4 + WikiText only,
# and the one tested here produces garbage on chat-formatted or question/answer prompts (use --chat to see it).
PROMPTS = [
    "The city of Copenhagen is known for",
    "The sky appears blue because",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
]


def gb(n):
    return n / 1024**3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--no_fold", action="store_true")
    p.add_argument("--chat", action="store_true", help="wrap prompts in the tokenizer chat template")
    args = p.parse_args()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    # Never fetch anything: the checkpoint directory must be complete and local.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    disk = sum(os.path.getsize(os.path.join(args.checkpoint, f)) for f in os.listdir(args.checkpoint)
               if f.endswith(".safetensors"))

    t0 = time.time()
    lb = LittleBitModel.from_pretrained(args.checkpoint, torch_dtype=dtype, device=args.device, fold=not args.no_fold)
    model = lb.model.eval()
    load_s = time.time() - t0
    tok = AutoTokenizer.from_pretrained(args.checkpoint)

    lb_layers = [m for m in model.modules() if isinstance(m, LittleBitLinear)]
    orig_w = sum(m.in_features * m.out_features for m in lb_layers)
    bits = sum(m.total_bit_usage for m in lb_layers)
    runtime_bytes = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))

    stats = {
        "device": args.device,
        "dtype": args.dtype,
        "load_seconds": round(load_s, 1),
        "weights_on_disk_gb": round(gb(disk), 2),
        "littlebit_layers": len(lb_layers),
        "original_linear_weights_billion": round(orig_w / 1e9, 2),
        "effective_bits_per_weight": round(bits / orig_w, 3),
        "binary_part_on_disk_gb": round(gb(bits / 8), 2),
        "tensors_in_memory_gb": round(gb(runtime_bytes), 2),
    }
    print("STATS", json.dumps(stats, indent=2))

    gen_stats = []
    for prompt in PROMPTS:
        text = prompt
        if args.chat:
            msgs = [{"role": "user", "content": prompt}]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(args.device)
        if args.device == "mps":
            torch.mps.synchronize()
        t = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False, repetition_penalty=1.1,
                                 pad_token_id=tok.eos_token_id)
        if args.device == "mps":
            torch.mps.synchronize()
        dt = time.time() - t
        new = out[0, ids["input_ids"].shape[1]:]
        gen_stats.append((len(new), dt))
        print(f"\n=== PROMPT: {prompt}\n--- {len(new)} tokens in {dt:.1f}s = {len(new) / dt:.1f} tok/s")
        print(tok.decode(new, skip_special_tokens=True))

    total_tok = sum(n for n, _ in gen_stats[1:]) or gen_stats[0][0]
    total_s = sum(s for _, s in gen_stats[1:]) or gen_stats[0][1]
    mem = {
        "tokens_per_second_after_warmup": round(total_tok / total_s, 1),
        "peak_process_rss_gb": round(gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 2),
    }
    if args.device == "mps":
        mem["mps_driver_allocated_gb"] = round(gb(torch.mps.driver_allocated_memory()), 2)
    print("\nRESULT", json.dumps(mem, indent=2))


if __name__ == "__main__":
    main()
