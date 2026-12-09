"""QLoRA chat fine-tune (4-bit base model). Needs an NVIDIA GPU and: pip install bitsandbytes"""
import json

from pretrain import finetune_text

if __name__ == "__main__":
    chats = [
        {"messages": [
            {"role": "user", "content": "What is the capital of Romania?"},
            {"role": "assistant", "content": "Bucharest."},
        ]},
        {"messages": [
            {"role": "user", "content": "Name a river in Romania."},
            {"role": "assistant", "content": "The Danube."},
        ]},
    ] * 50
    with open("chat.jsonl", "w") as f:
        f.write("\n".join(json.dumps(c) for c in chats))

    finetune_text(
        "Qwen/Qwen2.5-1.5B-Instruct",   # uses the model's own chat template
        "chat.jsonl",
        method="qlora",
        lora_r=16,
        max_steps=200,
        batch_size=4,
        grad_accum=4,
        gradient_checkpointing=True,
        output_dir="runs/chat-qlora",
    )
    # Merge later (in bf16) with:  pretrain merge-lora --base Qwen/Qwen2.5-1.5B-Instruct \
    #     --adapter runs/chat-qlora/final --out chat-merged
