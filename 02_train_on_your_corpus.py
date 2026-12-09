"""Train from scratch on your own text: a .txt/.md/.jsonl file or a folder of them.

    python 02_train_on_your_corpus.py my_corpus/
"""
import sys

import torch

from pretrain import pretrain_text

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "corpus.txt"

if __name__ == "__main__":
    model, tok = pretrain_text(
        CORPUS,
        preset="mini",          # tiny | mini | small | base | medium | large | 1b | 3b | 7b
        tokenizer="bpe",        # or "byte" (no tokenizer training, good for very small data)
        bpe_vocab_size=8000,
        seq_len=256,
        max_steps=2000,
        batch_size=32,
        lr=1e-3,
        eval_every=250,         # prints validation loss + a sample every 250 steps
        sample_prompt="The",
        output_dir="runs/my-corpus",
    )
    device = next(model.parameters()).device
    ids = torch.tensor([tok.encode("The", add_special_tokens=False)], device=device)
    print(tok.decode(model.generate(ids, max_new_tokens=100)[0].tolist()))
