"""Command line for the LittleBit MLX runtime.

    python -m littlebit_mlx generate <checkpoint> --prompt "The city of Copenhagen is known for"
    python -m littlebit_mlx bench    <checkpoint>
    python -m littlebit_mlx verify   <checkpoint> --reference <checkpoint>.reference.npz

Checkpoints are read from a local directory; nothing is downloaded.
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import numpy as np

from . import load, memory_report

GB = 1024**3
LONG_PROMPT = (
    "Copenhagen is the capital and most populous city of Denmark. It is situated on the eastern coast of the "
    "island of Zealand, and another small portion of the city is located on Amager. The city is separated from "
    "Malmo, Sweden, by the strait of Oresund. Originally a Viking fishing village established in the 10th century, "
    "Copenhagen became the capital of Denmark in the early 15th century. During the 17th century, under the reign "
    "of Christian IV, it developed into an important regional centre, consolidating its position as capital with "
    "its institutions, defences and armed forces."
)
BENCH_PROMPTS = [
    "The city of Copenhagen is known for",
    "The sky appears blue because",
    "In the early years of the twentieth century, the railway",
]


def _load(args):
    t = time.perf_counter()
    model, config = load(args.checkpoint, embed_bits=args.embed_bits,
                         dense_dtype=mx.float32 if args.dense == "fp32" else mx.float16)
    return model, config, time.perf_counter() - t


def _tokenizer(path):
    from mlx_lm.utils import load_tokenizer
    return load_tokenizer(path)


def _memory(model):
    rep = memory_report(model)
    return {k + "_gb": round(v / GB, 3) for k, v in rep.items()}


def _generate(model, tok, prompt, max_tokens, temp=0.0, rep_penalty=1.1, echo=True):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    last = None
    mx.reset_peak_memory()
    for last in stream_generate(model, tok, prompt, max_tokens=max_tokens, sampler=make_sampler(temp=temp),
                                logits_processors=make_logits_processors(repetition_penalty=rep_penalty)):
        if echo:
            text = last.text
            if last.generation_tokens == 1 and text and not text[0].isspace() and tok.decode([last.token])[:1] == " ":
                text = " " + text  # the streaming detokenizer drops the first token's leading space
            print(text, end="", flush=True)
    if echo:
        print()
    return last


def cmd_generate(args):
    model, _, load_s = _load(args)
    tok = _tokenizer(args.checkpoint)
    prompt = args.prompt
    if args.chat:
        prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    print(prompt, end="", flush=True)
    r = _generate(model, tok, prompt, args.max_tokens, args.temp, args.repetition_penalty)
    print(f"\n[{r.generation_tokens} tokens, {r.generation_tps:.1f} tok/s, prompt {r.prompt_tps:.0f} tok/s, "
          f"peak memory {mx.get_peak_memory() / GB:.2f} GB, load {load_s:.1f}s]")


def cmd_bench(args):
    model, _, load_s = _load(args)
    load_peak = mx.get_peak_memory()
    tok = _tokenizer(args.checkpoint)
    mx.reset_peak_memory()
    _generate(model, tok, BENCH_PROMPTS[0], 16, echo=False)  # warm up: compiles the kernels
    runs = []
    for p in BENCH_PROMPTS:
        r = _generate(model, tok, p, args.max_tokens, echo=False)
        runs.append(r.generation_tps)
        print(f"  {r.generation_tps:6.1f} tok/s  {p!r}")
    r = _generate(model, tok, LONG_PROMPT, 8, echo=False)
    print("RESULT", json.dumps({
        "load_seconds": round(load_s, 1),
        "generation_tokens_per_second": round(float(np.mean(runs)), 1),
        "prompt_tokens_per_second": round(r.prompt_tps, 1),
        "model_tensors": _memory(model),
        "mlx_active_memory_gb": round(mx.get_active_memory() / GB, 2),
        "mlx_peak_memory_generating_gb": round(mx.get_peak_memory() / GB, 2),
        "mlx_peak_memory_loading_gb": round(load_peak / GB, 2),
    }, indent=2))


def cmd_verify(args):
    from mlx_lm.models.cache import make_prompt_cache

    model, _, _ = _load(args)
    ref = np.load(args.reference)
    ids = ref["input_ids"]
    cache = make_prompt_cache(model)
    rows = []
    for i in range(len(ids)):  # token by token: the exact path
        rows.append(np.array(model(mx.array(ids[None, i:i + 1]), cache=cache)[0, 0]))
    logits = np.stack(rows)
    want = ref["logits"].astype(np.float32)
    lse = lambda z: np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1)) + z.max(-1)
    nll = (lse(logits) - logits[np.arange(len(ids)), np.append(ids[1:], 0)])[:-1]
    out = {
        "tokens": int(len(ids)),
        "perplexity": round(float(math.exp(nll.mean())), 3),
        "reference_perplexity": round(float(math.exp(ref["nll"].mean())), 3),
        "top1_agreement_with_reference": round(float((logits.argmax(-1) == want.argmax(-1)).mean()), 4),
        "max_abs_logit_difference": round(float(np.abs(logits - want).max()), 3),
        "mean_abs_logit_difference": round(float(np.abs(logits - want).mean()), 4),
        "reference_logit_std": round(float(want.std()), 3),
    }
    if "greedy_ids" in ref:
        n0 = len(ref["greedy_prompt_ids"])
        cache = make_prompt_cache(model)
        tok_ids = [int(t) for t in ref["greedy_prompt_ids"]]
        logit = model(mx.array([tok_ids]), cache=cache)[0, -1]
        got = []
        for _ in range(len(ref["greedy_ids"]) - n0):
            nxt = int(mx.argmax(logit))
            got.append(nxt)
            logit = model(mx.array([[nxt]]), cache=cache)[0, -1]
        want_ids = [int(t) for t in ref["greedy_ids"][n0:]]
        same = next((i for i, (a, b) in enumerate(zip(got, want_ids)) if a != b), len(want_ids))
        out["greedy_tokens_identical_to_reference"] = f"{same} of {len(want_ids)}"
    print("VERIFY", json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser(prog="littlebit_mlx", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("checkpoint", help="directory with config.json, model.safetensors and tokenizer files")
        sp.add_argument("--embed-bits", type=int, choices=[4, 8], default=None,
                        help="also quantise the embeddings and output head (lossy; default keeps them 16-bit)")
        sp.add_argument("--dense", choices=["fp16", "fp32"], default="fp16", help="storage of the dense layers")

    g = sub.add_parser("generate")
    common(g)
    g.add_argument("--prompt", required=True)
    g.add_argument("--max-tokens", type=int, default=200)
    g.add_argument("--temp", type=float, default=0.0)
    g.add_argument("--repetition-penalty", type=float, default=1.1)
    g.add_argument("--chat", action="store_true", help="wrap the prompt in the tokenizer's chat template")
    g.set_defaults(fn=cmd_generate)

    b = sub.add_parser("bench")
    common(b)
    b.add_argument("--max-tokens", type=int, default=120)
    b.set_defaults(fn=cmd_bench)

    v = sub.add_parser("verify")
    common(v)
    v.add_argument("--reference", required=True, help="npz written by scripts/dump_reference.py")
    v.set_defaults(fn=cmd_verify)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
