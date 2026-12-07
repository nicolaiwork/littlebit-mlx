"""Step 1: is a LittleBit model better than an ordinary small model of the same size?

Runs one model through the same tests and writes bench/results/<label>.json:
  - WikiText-2 test perplexity (official LittleBit protocol: 2048-token windows; first N windows)
  - HumanEval perplexity (Python code: text the LittleBit checkpoint was not trained on)
  - ARC-Easy accuracy (science multiple choice, scored by log-likelihood as lm-eval does)
  - 20 simple chat questions (hand-written; does the chat format work at all?)
  - generation speed and memory

    .venv-mlx/bin/python -I bench/compare.py <label> <model_dir> [--littlebit] [--embed-bits 8]
    .venv-mlx/bin/python -I bench/compare.py --summary
"""
import argparse
import json
import math
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyarrow.parquet as pq
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache

GB = 1024**3
DATA = os.path.join(ROOT, "bench", "data")
RESULTS = os.path.join(ROOT, "bench", "results")
SPEED_PROMPTS = [
    "The city of Copenhagen is known for",
    "The sky appears blue because",
    "In the early years of the twentieth century, the railway",
]
CHAT = [
    ("What is the capital of France?", "paris"), ("What is 7 plus 5?", "12"),
    ("What colour do you get when you mix blue and yellow?", "green"),
    ("Which planet is known as the Red Planet?", "mars"), ("How many days are there in a week?", "7|seven"),
    ("What is the chemical symbol for water?", "h2o|h₂o"), ("Who wrote the play Romeo and Juliet?", "shakespeare"),
    ("What is the largest ocean on Earth?", "pacific"), ("What is the opposite of hot?", "cold"),
    ("How many legs does a spider have?", "8|eight"), ("What is the capital of Japan?", "tokyo"),
    ("What gas do humans need to breathe to stay alive?", "oxygen"), ("What is 9 times 9?", "81"),
    ("In which country are the pyramids of Giza?", "egypt"), ("What is the freezing point of water in Celsius?", "0|zero"),
    ("Which animal is known as man's best friend?", "dog"), ("What is the first month of the year?", "january"),
    ("How many continents are there?", "7|seven"), ("What is the capital of Denmark?", "copenhagen"),
    ("What do bees make?", "honey"),
]


def head(model, h):
    if getattr(model.args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def nll(model, ids):
    """Sum of next-token losses over ids[1:], and the count. One forward pass, output head applied in slices."""
    h = model.model(mx.array([ids]))
    total = 0.0
    for s in range(0, len(ids) - 1, 256):
        e = min(s + 256, len(ids) - 1)
        logits = head(model, h[:, s:e]).astype(mx.float32)[0]
        total += nn.losses.cross_entropy(logits, mx.array(ids[s + 1:e + 1]), reduction="sum").item()
    return total, len(ids) - 1


def enc(tok, text):
    return tok.encode(text, add_special_tokens=False)


def wikitext_ppl(model, tok, windows, seqlen=2048):
    text = "\n\n".join(pq.read_table(os.path.join(DATA, "wikitext2-test.parquet")).column("text").to_pylist())
    ids = enc(tok, text)
    n = min(windows, len(ids) // seqlen)
    tot = cnt = 0
    for i in range(n):
        t, c = nll(model, ids[i * seqlen:(i + 1) * seqlen])
        tot, cnt = tot + t, cnt + c
    return {"ppl": math.exp(tot / cnt), "windows": n, "tokens": cnt, "ids_checksum": int(sum(ids[:n * seqlen]) % 1000003)}


def humaneval_ppl(model, tok):
    rows = pq.read_table(os.path.join(DATA, "humaneval.parquet")).to_pylist()
    tot = cnt = 0
    for r in rows:
        t, c = nll(model, enc(tok, r["prompt"] + r["canonical_solution"]))
        tot, cnt = tot + t, cnt + c
    return {"ppl": math.exp(tot / cnt), "problems": len(rows), "tokens": cnt}


def _logprobs(logits):
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def _choice_scores(model, ctx, conts):
    """Log-likelihood of each continuation after ctx. The context is run once and its cache reused."""
    cache = make_prompt_cache(model)
    first = _logprobs(model(mx.array([ctx]), cache=cache)[0, -1])
    mx.eval(first)
    state = [c.state for c in cache]
    scores = []
    for cont in conts:
        s = first[cont[0]].item()
        if len(cont) > 1:
            for c, st in zip(cache, state):
                c.state = st
            lp = _logprobs(model(mx.array([cont[:-1]]), cache=cache)[0])
            s += sum(lp[i, cont[i + 1]].item() for i in range(len(cont) - 1))
        scores.append(s)
    return scores


def _choice_scores_plain(model, ctx, conts):
    scores = []
    for cont in conts:
        lp = _logprobs(model(mx.array([ctx + cont]))[0])
        scores.append(sum(lp[len(ctx) - 1 + i, cont[i]].item() for i in range(len(cont))))
    return scores


def arc_easy(model, tok, limit):
    rows = pq.read_table(os.path.join(DATA, "arc-easy-test.parquet")).slice(0, limit).to_pylist()
    correct = 0
    for k, r in enumerate(rows):
        ctx = enc(tok, f"Question: {r['question']}\nAnswer:")
        conts = [enc(tok, " " + t) for t in r["choices"]["text"]]
        scores = _choice_scores(model, ctx, conts)
        if k < 3:  # guard: the cached path must agree with the plain one
            plain = _choice_scores_plain(model, ctx, conts)
            assert max(abs(a - b) for a, b in zip(scores, plain)) < 0.5, (scores, plain)
        correct += r["choices"]["label"][int(np.argmax(scores))] == r["answerKey"]
    return {"accuracy": correct / len(rows), "questions": len(rows),
            "chance": float(np.mean([1 / len(r["choices"]["text"]) for r in rows]))}


def _generate(model, tok, prompt, max_tokens):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    text, last = "", None
    for last in stream_generate(model, tok, prompt, max_tokens=max_tokens, sampler=make_sampler(temp=0.0)):
        text += last.text
    return text, last


def chat_check(model, tok):
    right, samples = 0, []
    for q, want in CHAT:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        text, _ = _generate(model, tok, prompt, 40)
        ok = re.search(r"(?<![\w.])(" + want + r")(?![\w])", text.lower()) is not None
        right += ok
        if len(samples) < 3:
            samples.append({"q": q, "a": text.strip()[:120]})
    return {"correct": right, "questions": len(CHAT), "samples": samples}


def speed(model, tok):
    _generate(model, tok, SPEED_PROMPTS[0], 16)
    mx.reset_peak_memory()
    tps = [_generate(model, tok, p, 120)[1].generation_tps for p in SPEED_PROMPTS]
    return {"tokens_per_second": float(np.mean(tps)), "peak_memory_generating_gb": mx.get_peak_memory() / GB}


def run(args):
    t = time.perf_counter()
    if args.littlebit:
        from mlx_lm.utils import load_tokenizer

        from littlebit_mlx import load
        model, _ = load(args.model, embed_bits=args.embed_bits)
        tok = load_tokenizer(args.model)
    else:
        from mlx_lm import load
        model, tok = load(args.model)
    out = {"label": args.label, "model": args.model, "load_seconds": time.perf_counter() - t,
           "weights_on_disk_gb": sum(os.path.getsize(os.path.join(args.model, f)) for f in os.listdir(args.model)
                                     if f.endswith(".safetensors")) / GB,
           "model_in_memory_gb": mx.get_active_memory() / GB,
           "parameters_billion": None}
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.label + ".json")
    for name, fn in (("speed", lambda: speed(model, tok)), ("chat", lambda: chat_check(model, tok)),
                     ("arc_easy", lambda: arc_easy(model, tok, args.arc_limit)),
                     ("humaneval", lambda: humaneval_ppl(model, tok)),
                     ("wikitext2", lambda: wikitext_ppl(model, tok, args.windows))):
        t = time.perf_counter()
        out[name] = fn()
        out[name]["seconds"] = time.perf_counter() - t
        print(name, json.dumps(out[name])[:300], flush=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=2)


def summary():
    rows = [json.load(open(os.path.join(RESULTS, f))) for f in sorted(os.listdir(RESULTS)) if f.endswith(".json")]
    rows.sort(key=lambda r: r["model_in_memory_gb"])
    print(f"{'model':30s} {'mem GB':>7s} {'tok/s':>6s} {'wiki ppl':>9s} {'code ppl':>9s} {'ARC-Easy':>9s} {'chat':>6s}")
    for r in rows:
        g = lambda k, sub, fmt: format(r[k][sub], fmt) if k in r else "-"
        chat = f"{r['chat']['correct']}/{r['chat']['questions']}" if "chat" in r else "-"
        print(f"{r['label']:30s} {r['model_in_memory_gb']:7.2f} {g('speed', 'tokens_per_second', '6.1f'):>6s} "
              f"{g('wikitext2', 'ppl', '9.2f'):>9s} {g('humaneval', 'ppl', '9.2f'):>9s} "
              f"{g('arc_easy', 'accuracy', '9.1%'):>9s} {chat:>6s}")
    sums = {r["wikitext2"]["ids_checksum"] for r in rows if "wikitext2" in r}
    print("same WikiText tokens for every model:", len(sums) == 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label", nargs="?")
    p.add_argument("model", nargs="?")
    p.add_argument("--littlebit", action="store_true")
    p.add_argument("--embed-bits", type=int, default=None)
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--arc-limit", type=int, default=500)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    summary() if a.summary else run(a)
