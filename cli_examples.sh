#!/usr/bin/env bash
# The same things from the command line. Run `pretrain <command> -h` for every option.
set -e

pretrain gpu                                   # what can my GPU train?
pretrain gpu --probe                           # confirm with real training steps

# Is the data enough?
pretrain check-data --hf roneneldan/TinyStories --params 25M --max-tokens 500M

# From scratch: Hub dataset, target size
pretrain train-text --hf roneneldan/TinyStories --params 3M --tokenizer bpe --bpe-vocab 4096 \
    --max-tokens 20M --seq-len 256 --steps 1500 --batch-size 32 --out runs/tinystories-3m

# From scratch: your corpus + a Hub dataset, explicit shape, speed options
pretrain train-text --data my_corpus/ --hf "Salesforce/wikitext:wikitext-103-raw-v1" \
    --dim 512 --layers 8 --heads 8 --kv-heads 4 --tokenizer bpe --seq-len 512 \
    --steps 5000 --batch-size 32 --precision bf16 --compile --grad-ckpt --out runs/custom

pretrain generate --model runs/tinystories-3m/final --prompt "Once upon a time"
pretrain export-hf --model runs/tinystories-3m/final --out runs/tinystories-3m-hf

# Fine-tuning
pretrain finetune --model Qwen/Qwen2.5-0.5B --data sft.jsonl --method lora --steps 300 --merge --out runs/qwen-lora
pretrain finetune-image --model stable-diffusion-v1-5/stable-diffusion-v1-5 --data my_style/ \
    --method lora --resolution 512 --steps 1500 --batch-size 4 --grad-ckpt --out runs/sd-lora

# Images from scratch
pretrain train-image --data shapes/ --preset small --steps 4000 --batch-size 64 --out runs/shapes
pretrain generate --model runs/shapes/final --prompt "a red circle" --n 4

# Formats
pretrain convert runs/custom/final/model.safetensors model-q8.gguf --quant q8_0
pretrain inspect model-q8.gguf
