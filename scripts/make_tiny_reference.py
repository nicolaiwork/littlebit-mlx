"""Create tiny random LittleBit checkpoints with the official SamsungLabs code, plus float32 CPU reference logits.

They are the ground truth for tests/test_model.py. Run in the PyTorch environment:
    .venv/bin/python -I scripts/make_tiny_reference.py
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "LittleBit"))

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from quantization.hub import LittleBitModel
from quantization.utils import apply_littlebit_patch


def make(name, residual, eff_bit, seed):
    out = os.path.join(ROOT, "tests", "fixtures", name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=512,
                      tie_word_embeddings=False, rms_norm_eps=1e-6, rope_theta=1000000.0, initializer_range=0.2)
    model = Qwen3ForCausalLM(cfg).float()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n:
                p.add_(0.3 * torch.randn_like(p))
    quant = dict(quant_func="SmoothSign", quant_mod="LittleBitLinear", residual=residual, split_dim=1024,
                 eff_bit=eff_bit, kv_factor=1.0, min_split_dim=8, use_itq=True, itq_n_iter=10)
    model = apply_littlebit_patch(model, argparse.Namespace(model_id="tiny", **quant), do_train=True)

    state = {k: v.cpu() for k, v in model.state_dict().items()}
    for k, v in state.items():
        if "packed" not in k and "shape" not in k and v.dtype == torch.float32:
            state[k] = v.to(torch.bfloat16)
    with open(os.path.join(out, "littlebit_config.json"), "w") as f:
        json.dump(quant, f, indent=2)
    for k, v in quant.items():
        setattr(model.config, k, v)
    model.save_pretrained(out, state_dict=state, safe_serialization=True)

    ref = LittleBitModel.from_pretrained(out, torch_dtype=torch.float32, device="cpu", fold=False).model.eval()
    ids = torch.tensor([[(7 * i * i + 3 * i + 1) % 512 for i in range(24)]])
    with torch.no_grad():
        logits = ref(ids).logits[0].float().numpy()
    np.save(os.path.join(out, "input_ids.npy"), ids.numpy())
    np.save(os.path.join(out, "reference_logits.npy"), logits)
    ranks = sorted({m.split_dim for m in ref.modules() if hasattr(m, "split_dim")})
    print(f"{name}: residual={residual} eff_bit={eff_bit} ranks={ranks} logits std={logits.std():.3f}")


if __name__ == "__main__":
    make("tiny_residual", residual=True, eff_bit=2.0, seed=0)
    make("tiny_plain", residual=False, eff_bit=1.5, seed=1)
