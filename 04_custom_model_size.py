"""Three ways to choose the model size."""
from pretrain import pretrain_text, text_model_config

# 1) See what a config looks like before training (vocab 16000 here)
for kw in ({"preset": "small"}, {"params": "40M"}, {"dim": 512, "n_layers": 6, "n_heads": 8}):
    cfg = text_model_config(vocab_size=16000, **kw)
    print(f"{kw}: {cfg.num_params():,} params, dim={cfg.dim} layers={cfg.n_layers} "
          f"heads={cfg.n_heads}/{cfg.n_kv_heads} mlp={cfg.hidden_dim}")

if __name__ == "__main__":
    pretrain_text(
        "corpus.txt",
        # a) preset="small",
        # b) params="40M",
        # c) explicit shape (overrides the preset):
        dim=384,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,          # grouped-query attention (fewer key/value heads = smaller KV cache)
        hidden_dim=1024,       # MLP width
        model_overrides={"max_seq_len": 1024, "dropout": 0.0, "rope_theta": 10000.0},
        tokenizer="byte",
        seq_len=256,
        max_steps=1000,
        batch_size=16,
        output_dir="runs/custom-shape",
    )
