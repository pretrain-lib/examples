"""LoRA fine-tune Stable Diffusion 1.5 on your images (style or subject). Needs a GPU (~8 GB+).

Folder: images plus captions (metadata.jsonl with file_name/text, or a .txt next to each image).
"""
import sys

import torch
from diffusers import StableDiffusionPipeline

from pretrain import finetune_text_to_image

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DATA = sys.argv[1] if len(sys.argv) > 1 else "my_style"

if __name__ == "__main__":
    finetune_text_to_image(
        BASE, DATA,
        method="lora",
        lora_r=16,
        resolution=512,
        max_steps=1500,
        batch_size=4,
        gradient_checkpointing=True,
        output_dir="runs/sd-lora",
        sample_prompts=["a portrait in my style"],
    )

    pipe = StableDiffusionPipeline.from_pretrained(BASE, torch_dtype=torch.float16).to("cuda")
    pipe.load_lora_weights("runs/sd-lora/final")
    pipe("a portrait in my style").images[0].save("lora_sample.png")
