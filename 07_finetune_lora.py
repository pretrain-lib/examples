"""LoRA fine-tune an existing Hub model on prompt/response pairs.

Data records can be {"prompt","response"}, {"instruction","input","output"},
{"messages":[...]} (chat) or {"text"} — in .jsonl/.json/.csv, or a list of dicts.
"""
import json

from pretrain import finetune_text

if __name__ == "__main__":
    rows = [
        {"prompt": "Translate to Romanian: Good morning\n", "response": "Bună dimineața"},
        {"prompt": "Translate to Romanian: Thank you\n", "response": "Mulțumesc"},
        {"prompt": "Translate to Romanian: See you tomorrow\n", "response": "Ne vedem mâine"},
    ] * 40
    with open("sft.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))

    finetune_text(
        "Qwen/Qwen2.5-0.5B",        # any causal LM (or T5/BART for seq2seq)
        "sft.jsonl",
        method="lora",              # "lora" | "qlora" (4-bit, CUDA + bitsandbytes) | "full"
        lora_r=16,
        lora_alpha=32,
        max_length=512,
        max_steps=300,
        batch_size=8,
        gradient_checkpointing=True,
        merge=True,                 # also saves runs/qwen-lora/final/merged (a normal HF model)
        output_dir="runs/qwen-lora",
    )
