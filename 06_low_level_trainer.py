"""Full control: build the tokenizer, dataset, model and Trainer yourself."""
import sys

from pretrain.data import TokenDataset, tokenize_corpus
from pretrain.models import PretrainLM
from pretrain.models.transformer import config_for_params
from pretrain.tokenizers import ByteTokenizer
from pretrain.training import Trainer, TrainConfig

DATA = sys.argv[1] if len(sys.argv) > 1 else "corpus.txt"

if __name__ == "__main__":
    tok = ByteTokenizer()                                   # or train_bpe_tokenizer(...) / load_tokenizer("gpt2")
    tokens = tokenize_corpus(DATA, tok, cache="runs/low-level/tokens.npy")
    train_ds, val_ds = TokenDataset(tokens, seq_len=256).split(val_fraction=0.02)

    model = PretrainLM(config_for_params("5M", vocab_size=tok.vocab_size, max_seq_len=256))
    print(f"{model.num_parameters():,} params")

    cfg = TrainConfig(
        output_dir="runs/low-level",
        max_steps=1500,
        batch_size=32,
        grad_accum=2,               # effective batch 64
        lr=1e-3,
        warmup_steps=100,
        schedule="cosine",
        precision="auto",
        gradient_checkpointing=False,
        compile=False,              # True for extra speed on CUDA (first steps are slow while compiling)
        optimizer="adamw",          # adamw | adamw8bit | adafactor | sgd
        eval_every=300,
        save_every=500,             # resumable checkpoints: TrainConfig(resume_from="runs/low-level/checkpoint-500")
        log_every=20,               # loss log in runs/low-level/log.jsonl
    )
    Trainer(model, train_ds, cfg, eval_dataset=val_ds,
            save_fn=lambda m, path: m.save_pretrained(path, tokenizer=tok)).train()
