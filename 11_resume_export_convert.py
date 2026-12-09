"""Resume an interrupted run, then export the model in several formats."""
from pretrain import convert, inspect, load_model, pretrain_text

if __name__ == "__main__":
    # 1) Train with checkpoints every 200 steps
    pretrain_text("corpus.txt", preset="tiny", tokenizer="byte", seq_len=128,
                  max_steps=400, batch_size=16, save_every=200, output_dir="runs/resumable")

    # 2) Continue the same run to 800 steps from its last checkpoint
    pretrain_text("corpus.txt", preset="tiny", tokenizer="byte", seq_len=128,
                  max_steps=800, batch_size=16, save_every=200, output_dir="runs/resumable",
                  resume_from="runs/resumable/checkpoint-400")

    # 3) Export
    model = load_model("runs/resumable/final")
    model.save_hf("runs/resumable-hf")                    # Hugging Face Llama folder
    convert("runs/resumable/final/model.safetensors", "runs/resumable.pt")
    convert("runs/resumable/final/model.safetensors", "runs/resumable.npz")
    convert("runs/resumable/final/model.safetensors", "runs/resumable-f16.gguf", quant="f16")
    inspect("runs/resumable-f16.gguf", max_rows=8)
    # For a GGUF that llama.cpp can run, use llama.cpp's convert_hf_to_gguf.py on runs/resumable-hf
