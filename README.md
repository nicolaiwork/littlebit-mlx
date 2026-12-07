# littlebit-mlx

A bit-packed runtime for [LittleBit](https://github.com/SamsungLabs/LittleBit) sub-1-bit language models on
Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx).

LittleBit (Samsung Research, NeurIPS 2025 / ICML 2026) stores each weight matrix of a language model as two thin
matrices of ±1 signs plus a few scale vectors, reaching 0.1 to 1 bit per weight. The official code unpacks every
sign into a 16-bit number at load time, so the saving exists on disk only. This runtime keeps the signs packed
in memory and multiplies against them directly with a custom Metal kernel.

**Read this first:** the runtime works, and it is about five times faster and five times smaller in memory
than the reference loader. The model it runs is still not worth using. On every test here, the available
LittleBit checkpoint loses to an ordinary small model of the same size. Details are in
[FINDINGS.md](FINDINGS.md).

## Results

Qwen3-8B at 0.55 bits per weight
([community checkpoint](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw)) on an M5 MacBook Pro
with 24 GB:

| | Tokens/s | Model in memory | Peak while generating | Perplexity, test passage |
|---|---:|---:|---:|---:|
| Official PyTorch loader (Mac GPU) | 7.5 | 9.2 GB | 9.5 GB | 17.85 |
| This runtime | 41 | 2.8 GB | 3.6 GB | 17.89 |
| This runtime, `--embed-bits 8` | 50 | 1.8 GB | 2.5 GB | 17.88 |
| This runtime, `--embed-bits 4` | 57 | 1.2 GB | 2.0 GB | 18.47 |

Loading takes about 1.3 seconds, against 11 to 14 for the reference loader.

## Quick start

Requires an Apple Silicon Mac and Python 3.11 or newer.

```sh
git clone https://github.com/nicolaiwork/littlebit-mlx && cd littlebit-mlx
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# A checkpoint: 2.8 GB, community-trained, CC BY-NC 4.0
hf download LittleBitLLM/littlebit-qwen3-8b-0.55bpw --local-dir models/qwen3-8b-0.55bpw \
    --include "*.json" --include "*.txt" --include "model.safetensors"

python -m littlebit_mlx generate models/qwen3-8b-0.55bpw --embed-bits 8 \
    --prompt "The city of Copenhagen is known for"
python -m littlebit_mlx bench models/qwen3-8b-0.55bpw --embed-bits 8
```

`--embed-bits 8` stores the embeddings and output head at 8-bit instead of 16-bit. LittleBit does not
compress those two tables, and at 16-bit they are 2.3 GB of the 2.8 GB. On the test passage 8-bit made no
measurable difference to accuracy; 4-bit raised perplexity by about 3%.

Use plain-text prompts with this checkpoint. It was trained on web and Wikipedia text only, and produces
garbage on chat-formatted prompts (`--chat` shows this).

## How it works

A LittleBit layer computes

```
y = Σ over paths   u1 ⊙ ( U± · ( (v1 ⊙ u2) ⊙ ( V± · (v2 ⊙ x) ) ) )
```

where `U±` and `V±` are sign matrices and a path is the main factorisation or the residual one. The
checkpoint stores the signs 32 to a word. `littlebit_mlx/kernels.py` has two Metal kernels, one per sign
matrix. Each reads the packed words and applies a sign by XOR-ing it into the float's sign bit, four values
at a time, so the weights are never expanded. On the M5 GPU this processes about 350 billion signs per second.

Everything else (attention, normalisation, the key/value cache, sampling) is MLX-LM's stock Qwen3
implementation; the loader swaps its linear layers for packed ones. Per token on the 8B model, the packed
layers take about 12 ms, the rest of the network about 4 ms, and the dense 16-bit output head about 10 ms.

The loader parses the safetensors file directly with numpy. Nothing in a checkpoint is executed, and a
`config.json` that asks for custom code (`auto_map`) is refused.

## Verification

```sh
pip install -e ".[dev]"
python -m pytest
```

- `tests/test_kernels.py` checks both kernels and the layer against a plain numpy computation.
- `tests/test_model.py` loads two tiny random LittleBit checkpoints (made with the official SamsungLabs code,
  see `scripts/make_tiny_reference.py`) and compares logits with the official PyTorch loader running in
  32-bit on the CPU. Fed token by token, the runtime matches to within 0.0002.
- On the real 8B checkpoint, `python -m littlebit_mlx verify` compares against the official loader: perplexity
  17.89 against 17.85, the same top prediction at 94% of positions (the reference runs in 16-bit, so
  near-ties flip), and an identical 48-token greedy continuation.

## Is the model worth using?

No, not this checkpoint. `bench/compare.py` runs it and conventionally quantised Qwen3 models through the
same tests. Perplexity: lower is better. ARC-Easy chance level is 25%.

| Model | Memory | Tokens/s | WikiText-2 ppl | Code ppl | ARC-Easy | Chat questions |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B, 8-bit | 0.59 GB | 159 | 20.35 | 3.89 | 60.6% | 18/20 |
| Qwen3-1.7B, 4-bit | 0.90 GB | 111 | 18.95 | 3.97 | 65.8% | 19/20 |
| Qwen3-1.7B, 8-bit | 1.70 GB | 62 | 16.35 | 3.76 | 68.6% | 20/20 |
| **LittleBit Qwen3-8B, 0.55 bpw** | 1.76 GB | 50 | 22.84 | 35.89 | 46.8% | 0/20 |
| Qwen3-4B, 4-bit | 2.11 GB | 51 | 14.17 | 3.57 | 78.6% | 20/20 |
| Qwen3-8B, 4-bit | 4.29 GB | 28 | 10.00 | 3.09 | 81.8% | 20/20 |

The checkpoint is a half-epoch community run (the paper trains for five), so this is not the method's
ceiling. [FINDINGS.md](FINDINGS.md) covers the method, what more training might buy, and what it would cost.

To reproduce: `pip install -e ".[bench]"`, `sh bench/get_data.sh`, download the baselines from
`mlx-community` on Hugging Face, then run `python bench/compare.py <label> <model_dir>` per model (add
`--littlebit --embed-bits 8` for the LittleBit checkpoint) and `python bench/compare.py --summary`.

## The PyTorch reference

The scripts in `scripts/` run the official loader, for making test fixtures and reference outputs. They need
the SamsungLabs repository next to them and their own environment, because the official code pins older
library versions than MLX-LM uses:

```sh
git clone https://github.com/SamsungLabs/LittleBit
python3.12 -m venv .venv-ref
.venv-ref/bin/pip install torch==2.8.0 transformers==4.51.3 safetensors huggingface_hub accelerate \
    sentencepiece numpy==2.2.4 psutil
.venv-ref/bin/python -I scripts/dump_reference.py models/qwen3-8b-0.55bpw
```

With these versions, PyTorch's causal attention is wrong in half precision on the Mac GPU for prompts of 17
or more tokens (fixed in torch 2.13). The scripts avoid it by running token by token; see FINDINGS.md.

## Layout

- `littlebit_mlx/`: the runtime. `kernels.py` (Metal), `layers.py`, `loader.py`, `__main__.py` (command line).
- `tests/`: kernel tests, end-to-end tests, and the tiny fixtures.
- `bench/`: `compare.py` and its raw results, and `kernel_variants.py`, the one-layer comparison of kernel
  designs (walking the bits against 8-bit lookup tables) that the design was chosen from.
- `scripts/`: PyTorch-side helpers that use the official loader.
- `repro/`: minimal scripts for the two numerical surprises described in FINDINGS.md.

## Limits

- Only Qwen3 has been tested. Any architecture MLX-LM implements should load, since the loader swaps layers
  by name, but none other has been tried.
- Checkpoints must be in the packed safetensors format the official code saves. Layers with a bias are not
  supported.
- Inference only. Training a LittleBit model needs the official code and CUDA GPUs.
- When a whole prompt is processed in one pass, attention goes through MLX's float32 matrix multiply,
  which runs at reduced precision by default on M5-class chips. Logits move by up to about 0.02 on the tiny
  test models. Set `MLX_ENABLE_TF32=0` for full precision. The packed layers and token-by-token decoding are
  exact either way.
- Measured on one machine (M5, 24 GB, macOS 27.2, MLX 0.32.5). Other chips will differ.

## Credits and licences

- The LittleBit method and reference code are by Banseok Lee, Dongkyu Kim, Youngcheon You and Youngmin Kim at
  Samsung Research: [LittleBit](https://arxiv.org/abs/2506.13771) (NeurIPS 2025) and
  [LittleBit-2](https://arxiv.org/abs/2603.00042). Their code is licensed CC BY-NC 4.0 and is not included here.
- The checkpoint used is an independent community release, also CC BY-NC 4.0, and Qwen3's own licence
  applies to it too.
- The code in this repository is written from scratch and is MIT licensed (see `LICENSE`). That covers this
  code only. Check the licences above before using a LittleBit model for anything commercial.
- `bench/passage.txt` is adapted from the English Wikipedia article on Copenhagen (CC BY-SA 4.0).
