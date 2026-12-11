"""Parameter-free baseline on the full dataset (no LSH, no training, no bootstraps).

Two listings from different shops are predicted duplicates if a model code in one title equals, or is the start
(>= 5 characters) of, a model code in the other title. Pair-based precision / recall / F1 over all pairs.

    python code_rule_baseline.py
"""
import argparse
import collections
import itertools

from dupdetect import data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(data.DEFAULT_PATH),
                   help="path to TVs-all-merged.json (default: data/TVs-all-merged.json)")
    args = p.parse_args()
    products = data.load_products(args.data)
    for mode in ("given", "cleaned"):
        ds = data.prepare(products, label_mode=mode)
        prefixes = [{c[:L] for c in s for L in range(ds.min_code_length, len(c) + 1)} for s in ds.codes]
        tp = n_pred = 0
        for i, j in itertools.combinations(range(ds.n), 2):
            if ds.shop[i] == ds.shop[j] or not ds.codes[i] or not ds.codes[j]:
                continue
            if (ds.codes[i] & prefixes[j]) or (ds.codes[j] & prefixes[i]):
                n_pred += 1
                tp += ds.labels[i] == ds.labels[j]
        n_true = sum(c * (c - 1) // 2 for c in collections.Counter(ds.labels).values())
        precision, recall = tp / n_pred, tp / n_true
        print(f"labels {mode:7s}: predicted {n_pred} pairs, TP {tp}, FP {n_pred - tp}, true pairs {n_true} -> "
              f"precision {precision:.3f}, recall {recall:.3f}, F1 {2 * precision * recall / (precision + recall):.3f}")


if __name__ == "__main__":
    main()
