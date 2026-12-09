"""Quickest start: a ~3M-param story model trained on TinyStories from the Hugging Face Hub.

Runs in a few minutes on a Colab T4. Needs internet access to huggingface.co.
    python 01_tinystories_quick.py
"""
import torch

from pretrain import pretrain_text

if __name__ == "__main__":
    model, tok = pretrain_text(
        "hf:roneneldan/TinyStories",   # streamed from the Hub
        params="3M",                   # target size; the shape is designed for you
        tokenizer="bpe",               # trains a BPE tokenizer on the data
        bpe_vocab_size=4096,
        max_tokens=20_000_000,         # read only the first 20M tokens
        seq_len=256,
        max_steps=1500,
        batch_size=32,
        output_dir="runs/tinystories-3m",
    )

    device = next(model.parameters()).device
    ids = torch.tensor([tok.encode("Once upon a time", add_special_tokens=False)], device=device)
    out = model.generate(ids, max_new_tokens=120, eos_token_id=tok.eos_token_id)
    print(tok.decode(out[0].tolist()))

    # Standard Hugging Face (Llama) copy: loads in transformers, other tools, llama.cpp's converter
    model.save_hf("runs/tinystories-3m-hf", tokenizer=tok)
