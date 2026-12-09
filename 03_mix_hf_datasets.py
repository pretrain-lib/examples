"""Mix several Hugging Face datasets (and optionally local files) into one training corpus.

Dataset strings: "hf:<repo>[:<config>][@<split>][#<text column>]".
Hub datasets are streamed; max_tokens caps how much is read in total.
"""
from pretrain import pretrain_text

SOURCES = [
    "hf:roneneldan/TinyStories",
    "hf:Salesforce/wikitext:wikitext-103-raw-v1",        # config after the colon
    # "hf:wikimedia/wikipedia:20231101.ro@train#text",   # Romanian Wikipedia
    # "my_corpus/",                                      # local folder, mixed in
    # {"dataset": "json", "data_files": "data.jsonl", "text_field": "body"},  # local JSONL via datasets
]

if __name__ == "__main__":
    pretrain_text(
        SOURCES,
        params="25M",
        tokenizer="bpe",
        bpe_vocab_size=16000,
        max_tokens=200_000_000,
        seq_len=512,
        max_steps=5000,
        batch_size=32,
        precision="auto",          # bf16 on Ampere+, fp16 on T4/V100
        output_dir="runs/mix-25m",
    )
