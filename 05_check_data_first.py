"""Check whether your data is enough for a model size before spending GPU time.

Rule of thumb: ~20 tokens per parameter. The check also warns when the planned
steps repeat the data more than ~4 times.
"""
import sys

from pretrain import check_corpus, check_data, pretrain_text

DATA = sys.argv[1] if len(sys.argv) > 1 else "corpus.txt"

if __name__ == "__main__":
    # Pure arithmetic, no data needed:
    print(check_data(tokens=300_000_000, params="50M").summary())

    # Count the real tokens in your data and judge it:
    res = check_corpus(DATA, params="10M", tokenizer="byte", seq_len=256,
                       max_steps=2000, batch_size=32)
    if res.ok:
        pretrain_text(DATA, params="10M", tokenizer="byte", seq_len=256,
                      max_steps=2000, batch_size=32, output_dir="runs/checked")
    else:
        size = f"{res.recommended_params:,}"
        print(f"Not enough data for 10M params. This data suits about {size} params.")
        # or refuse automatically: pretrain_text(..., data_check="error")
