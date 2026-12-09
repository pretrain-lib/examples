import torch
from pretrain import pretrain_text
m, t = pretrain_text("hf:roneneldan/TinyStories", params="3M", tokenizer="bpe", bpe_vocab_size=4096, max_tokens=20_000_000, seq_len=256, max_steps=1500, batch_size=32, output_dir="runs/tinystories-3m")
x = torch.tensor([t.encode("Once upon a time", add_special_tokens=False)], device=next(m.parameters()).device)
print(t.decode(m.generate(x, max_new_tokens=120, eos_token_id=t.eos_token_id)[0].tolist()))
m.save_hf("runs/tinystories-3m-hf", tokenizer=t)
