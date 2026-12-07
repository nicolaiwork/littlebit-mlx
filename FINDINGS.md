# Findings

Notes from two days of testing LittleBit on a Mac (6–7 December 2026): checking the public claims, running the
reference code, building a packed runtime, and comparing the result with ordinary small models.

**Conclusion.** LittleBit works as described and the storage numbers are real. A proper runtime makes it fast
and small in memory. It is still not a practical way to run a good model locally: the one trained checkpoint
available loses to a conventionally quantised model of the same size on every test, and the papers' own
numbers suggest full training would narrow that gap without closing it.

Everything below was measured on an M5 MacBook Pro (24 GB, macOS 27.2) unless a source is given.

## 1. The claims

LittleBit got wide attention through a
[short video](https://youtube.com/shorts/urog0oiJ2H4) titled "Samsung Found a Way to Store AI in 0.1 Bits Per
Weight". Its figures match the papers ([LittleBit](https://arxiv.org/abs/2506.13771),
[LittleBit-2](https://arxiv.org/abs/2603.00042)):

| Claim | In the papers |
|---|---|
| A 70B model shrinks from 138 GB to under 2 GB | Llama2-70B, 138.04 GB to 1.98 GB at 0.1 bits per weight |
| Llama2-7B at 0.3 bits: previous best collapses to ~1,800 perplexity, LittleBit stays at 12 | STBLLM 1.8e3, LittleBit 12.00 (WikiText-2) |
| LittleBit at 0.1 bits beats the previous best at 0.7 bits | 15.92 against 19.17 on Llama2-7B |
| LittleBit-2 improves Llama3-8B at 1 bit from 16.3 to 11.5 | 16.30 to 11.53 |

What the summary leaves out, also from the papers:

- **Quality loss is large.** Uncompressed Llama2-7B scores 5.47, so 12.00 at 0.3 bits is about 2.2 times
  worse and 15.92 at 0.1 bits about 2.9 times worse. LittleBit-2's 11.53 at 1 bit compares with 6.10
  uncompressed. The first paper describes a "quantization cliff" between 0.3 and 0.1 bits.
- **The 70B figure is storage arithmetic.** No perplexity is reported for the 70B model, and the embeddings
  and output head stay at 16-bit.
- **The 0.1-against-0.7 result is not general.** LittleBit at 0.1 bits loses to STBLLM at 0.7 bits on
  Llama2-13B (15.09 against 14.00), Phi-4 and QwQ-32B.
- **The comparison is uneven.** LittleBit retrains the model with knowledge distillation for five epochs;
  STBLLM is applied after training with no retraining.
- **Speed is barely measured.** The reported 11.6x speed-up is one custom CUDA kernel on one layer on an A100.
- **The baseline is other extreme-compression methods.** Neither paper compares with simply using a smaller
  model at the same memory, which is the choice a user actually faces. Section 5 does.

## 2. Running the reference code on a Mac

Samsung has published code but, as far as I could find, no trained models. The training script is built around CUDA and DeepSpeed and
does not run on a Mac. Inference does: the official loader, pointed at a
[community checkpoint](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw) of Qwen3-8B at 0.55
bits per weight, runs on the Mac GPU through PyTorch.

| | |
|---|---|
| Weights file | 2.76 GB, of which the packed sign matrices are 0.44 GB |
| Speed | about 7.5 tokens/s |
| Memory while running | 9.5 GB |
| Load time | 11 to 14 s |

Two things stand out. The saving is on disk only, because the loader unpacks every stored sign into a 16-bit
number. And most of the file is not compressed at all: the embeddings and output head stay at 16-bit and
make up 2.3 GB.

## 3. The packed runtime

The runtime in this repository keeps the signs packed and multiplies against them in a Metal kernel. The
README has the design and the results; in short, 41 tokens/s in 2.8 GB with exact output, or 50 tokens/s in
1.8 GB with the embeddings and output head at 8-bit.

A few things learned while building it:

- **Walking the bits beat lookup tables.** `bench/kernel_variants.py` compares a kernel that applies signs
  four at a time with one that precomputes 8-bit lookup tables. The table version does eight times fewer
  operations per output, but was two to four times slower once 64 tokens were processed together. For a
  single token it was slightly ahead, in a test dominated by per-call overhead rather than arithmetic.
- **Chunking matters for single tokens.** With one token there are few output rows, so each row is split
  into chunks to give the GPU enough threads. With many tokens the chunks are merged again to save memory.
- **After packing, the uncompressed parts dominate.** The dense output head takes about 40% of the time per
  token in exact mode, which is why quantising it gives a further 20% speed-up.
- **Quantise big tables in blocks.** Converting the embedding tables to 8-bit in one go peaked at 9.4 GB
  during loading; doing it in row blocks brought the peak to 2.4 GB.

## 4. Two numerical surprises

Both came up while verifying the runtime, and both would have led to wrong conclusions if taken at face value.

**PyTorch's whole-prompt pass on the Mac GPU is unreliable for this model.** With PyTorch 2.8.0 and
transformers 4.51.3, the logits the official loader produces at a given position change with the length of
the prompt. On a 125-token passage, one pass over the whole passage gives a perplexity of 7.63; feeding the
same tokens one at a time with the key/value cache gives 17.85. A 16-token prefix processed alone agrees
with the token-by-token result, a 32-token prefix does not. The same happens in bfloat16 and float16. The
token-by-token path is causal by construction, and it is the one this runtime matches, so
`scripts/dump_reference.py` uses it. The cause was not investigated further. Anyone benchmarking perplexity
through PyTorch on a Mac should check for this.

**MLX's GPU matrix multiply rounds its inputs to 16-bit.** With MLX 0.32.5 on the M5, a float32
matrix-matrix product on the GPU has a relative error of about 7e-4, and the error disappears when the
inputs are exactly representable in float16. Vector-matrix products are exact. In this runtime that affects
attention when a whole prompt is processed at once (logits move by up to about 0.02 on the tiny test
models), not the packed layers, and not token-by-token decoding.

## 5. Against ordinary small models

`bench/compare.py` runs each model through the same four tests:

- **WikiText-2 perplexity** on the first 20 windows of 2048 tokens of the test set, following the official
  evaluation protocol. This is in the LittleBit checkpoint's training domain.
- **Code perplexity** on the 164 HumanEval prompts with their reference solutions: text it was not trained on.
- **ARC-Easy accuracy** on the first 500 test questions, scored by log-likelihood. Guessing scores 25%.
- **Chat questions:** 20 hand-written one-line questions through the chat template. A rough check only.

| Model | Memory | Tokens/s | WikiText-2 ppl | Code ppl | ARC-Easy | Chat questions |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B, 8-bit | 0.59 GB | 159 | 20.35 | 3.89 | 60.6% | 18/20 |
| Qwen3-1.7B, 4-bit | 0.90 GB | 111 | 18.95 | 3.97 | 65.8% | 19/20 |
| Qwen3-1.7B, 8-bit | 1.70 GB | 62 | 16.35 | 3.76 | 68.6% | 20/20 |
| **LittleBit Qwen3-8B, 0.55 bpw** | 1.76 GB | 50 | 22.84 | 35.89 | 46.8% | 0/20 |
| Qwen3-4B, 4-bit | 2.11 GB | 51 | 14.17 | 3.57 | 78.6% | 20/20 |
| Qwen3-8B, 4-bit | 4.29 GB | 28 | 10.00 | 3.09 | 81.8% | 20/20 |

- At the same memory, Qwen3-1.7B at 8-bit is faster and better on all four tests.
- The LittleBit checkpoint loses on WikiText, its own training material, even to the 0.6B model at a third
  of the memory.
- Outside that material it collapses: code perplexity is about ten times worse than any baseline, and it
  answered none of the chat questions.
- The runtime is not the limit. At 50 tokens/s it matches 4-bit Qwen3-4B, which is about the same size.
- The numbers agree with the checkpoint's model card (24.48 on the full WikiText-2 test set, 44.4% on
  ARC-Easy), so the test setup is sound.

## 6. Would more training fix it?

The checkpoint tested had half an epoch of distillation on web and Wikipedia text; the paper uses five
epochs. So this is not the method's ceiling, and a checkpoint trained with chat data would at least answer
chat prompts.

It probably would not be enough. In the papers, fully trained models below 1 bit per weight still have about
twice the perplexity of the uncompressed original (1.9 times at 1 bit, 2.2 times at 0.3 bits). Uncompressed
Qwen3-8B scores 9.73 on WikiText-2 according to the checkpoint's model card, which would put a fully trained
LittleBit version at roughly 19 to 21. Qwen3-1.7B at 8-bit, the same size in memory, scores 16.35. This is
an extrapolation from Llama results to Qwen3, not a measurement.

Training is also not cheap. The community checkpoint's training log shows 10,346 steps over 8.1 hours on one
H200 for that half epoch. At a cloud list price of about $5 per H200-hour (Modal, December 2026) that is
about $40, and five epochs would be about $400.

## 7. Open questions

- A fully trained checkpoint might do better than the papers' ratios suggest. Not measured here.
- The method may only pay off on much larger models, such as the 70B case, where no small conventional
  model can follow. The papers give size but no quality figures there.
- Whether the PyTorch behaviour in section 4 is specific to this model, this PyTorch version or this
  hardware is not known.
