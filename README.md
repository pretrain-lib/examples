<img src="https://pretrain-lib.github.io/pretrain/logo_white.png" width="200px">

# Pretrain: training examples

Install the library first (`pip install pretrain-0.2.0-py3-none-any.whl`), then run any script with `python <file>`.

| file | what it shows | needs |
|---|---|---|
| `01_tinystories_quick.py` | fastest start: 3M story model from a Hub dataset, then a HF export | internet, any GPU (minutes on a T4) |
| `02_train_on_your_corpus.py` | train on your own .txt/.md/.jsonl file or folder | your text |
| `03_mix_hf_datasets.py` | combine several Hub datasets (+ local files) with a token cap | internet |
| `04_custom_model_size.py` | preset vs `params="40M"` vs explicit dim/layers/heads | `corpus.txt` |
| `05_check_data_first.py` | is my data enough for this model size? | your text |
| `06_low_level_trainer.py` | build tokenizer, dataset, model and `Trainer` yourself | your text |
| `07_finetune_lora.py` | LoRA fine-tune a Hub model on prompt/response pairs | internet, GPU |
| `08_finetune_chat_qlora.py` | 4-bit QLoRA on chat data | NVIDIA GPU, bitsandbytes |
| `09_text_to_image_from_scratch.py` | text-to-image from scratch (makes its own shapes dataset) | GPU recommended |
| `10_finetune_stable_diffusion_lora.py` | LoRA on Stable Diffusion 1.5 | GPU 8 GB+, internet |
| `11_resume_export_convert.py` | resume from a checkpoint, export to HF / .pt / .npz / .gguf | `corpus.txt` |
| `micro.py` | a script that trains a llama model in 6 lines / 594 characters | internet, any GPU (minutes on a T4) |
| `cli_examples.sh` | the same things as `pretrain ...` commands | |

Tips
- Out of GPU memory: lower `batch_size`, add `gradient_checkpointing=True`, or raise `grad_accum`.
- Faster on CUDA: `precision="bf16"` (Ampere+) and `compile=True`.
- Every run writes `output_dir/final` (the model), `log.jsonl` (losses) and `data_check.json`.
- Want a model other tools can load? `model.save_hf(...)` or `pretrain export-hf` writes a standard Llama folder.
