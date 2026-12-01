"""Model / tokenizer loading and small tokenization helpers."""
import hashlib
import glob
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATHS = {
    "llama31-8b-inst": "/root/autodl-tmp/models/Llama-3.1-8B-Instruct",
    "qwen25-7b-inst": "/root/autodl-tmp/models/Qwen2.5-7B-Instruct",
    "llama31-8b-base": "/root/models_base/Llama-3.1-8B",
}


def load_model(tag, device="cuda"):
    path = MODEL_PATHS[tag]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def first_tok(tok, word):
    """First token id of ' ' + word (as it appears after 'Answer:')."""
    return tok(" " + word, add_special_tokens=False)["input_ids"][0]


def word_ids(tok, word):
    return tok(" " + word, add_special_tokens=False)["input_ids"]


def code_hash(code_dir):
    h = hashlib.sha256()
    files = sorted(glob.glob(os.path.join(code_dir, "upred", "*.py")) + glob.glob(os.path.join(code_dir, "run_*.py")))
    for f in files:
        with open(f, "rb") as fh:
            h.update(os.path.basename(f).encode())
            h.update(fh.read())
    return h.hexdigest()[:16]
