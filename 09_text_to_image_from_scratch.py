"""Train a small text-to-image diffusion model from scratch.

With no folder given it first draws a synthetic dataset of colored shapes, so it runs
anywhere. Point it at your own folder (images + metadata.jsonl / .txt captions) for real use.
    python 09_text_to_image_from_scratch.py [images_folder]
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from pretrain import train_text_to_image

COLORS = {"red": (220, 40, 40), "green": (40, 180, 60), "blue": (40, 80, 220), "yellow": (230, 210, 40)}
SHAPES = ["circle", "square", "triangle"]


def make_shapes_dataset(folder: Path, n: int = 600, size: int = 64):
    folder.mkdir(parents=True, exist_ok=True)
    meta = []
    for i in range(n):
        color, shape = random.choice(list(COLORS)), random.choice(SHAPES)
        img = Image.new("RGB", (size, size), (245, 245, 245))
        d = ImageDraw.Draw(img)
        r = random.randint(12, 24)
        cx, cy = random.randint(r, size - r), random.randint(r, size - r)
        if shape == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=COLORS[color])
        elif shape == "square":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=COLORS[color])
        else:
            d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=COLORS[color])
        name = f"{i:05d}.png"
        img.save(folder / name)
        meta.append({"file_name": name, "text": f"a {color} {shape}"})
    (folder / "metadata.jsonl").write_text("\n".join(json.dumps(m) for m in meta))


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shapes")
    if not folder.exists():
        make_shapes_dataset(folder)

    model = train_text_to_image(
        str(folder),
        preset="small",              # tiny (32px) | small (64px) | base (64px) | latent-small | sd-like
        max_steps=4000,
        batch_size=64,
        lr=2e-4,
        eval_every=0,
        output_dir="runs/shapes-t2i",
        sample_prompts=["a red circle", "a blue square"],
    )
    for prompt in ("a red circle", "a green triangle", "a yellow square"):
        img = model.generate(prompt, num_inference_steps=50, guidance_scale=4.0, seed=0)[0]
        img.resize((256, 256), Image.NEAREST).save(f"{prompt.replace(' ', '_')}.png")
