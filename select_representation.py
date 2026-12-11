"""Choose the LSH representation inside each bootstrap, using only that bootstrap's training products.

For every candidate representation, the whole pipeline is run on inner splits of the training products (fit on 70%,
evaluate on the other 30%, several random splits). The score is the mean final F1 at 0.5%, 1%, 3% and 10% of
comparisons (all LSH candidates; interpolated on a log scale over r). The best-scoring representation is chosen per
bootstrap, and only then are the test sets looked at: the chosen representation's test results are reported next to
every candidate's. The test set is never used for the choice.

    python select_representation.py
"""
import argparse
import json
import time

import numpy as np

from dupdetect import data, evaluation

CANDIDATES = ["ours", "shingles", "codes+attrs", "codes+shingles"]
FRACTIONS = [0.005, 0.01, 0.03, 0.10]
ROWS = [1, 2, 3, 4, 5, 6, 8, 10]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(data.DEFAULT_PATH),
                   help="path to TVs-all-merged.json (default: data/TVs-all-merged.json)")
    p.add_argument("--labels", default="given", choices=["given", "cleaned"])
    p.add_argument("--bootstraps", type=int, default=5)
    p.add_argument("--inner-splits", type=int, default=3)
    p.add_argument("--out", default="selection_results.json")
    return p.parse_args()


def f1_at(results):
    """Final F1 at FRACTIONS of comparisons from one evaluate_split result (one row per r)."""
    return evaluation.pc_at([(r["frac_lsh"], r["F1"]) for r in results], FRACTIONS)


def main():
    args = parse_args()
    ds = data.prepare(data.load_products(args.data), label_mode=args.labels)
    report = {"fractions": FRACTIONS, "candidates": CANDIDATES, "bootstraps": []}
    start = time.time()

    for b in range(args.bootstraps):
        train, test = evaluation.bootstrap_split(ds.n, b)
        rng = np.random.default_rng([b, 2000])          # same inner splits as tune.py
        splits = []
        for _ in range(args.inner_splits):
            perm = rng.permutation(train)
            cut = int(0.7 * len(perm))
            splits.append((np.sort(perm[:cut]), np.sort(perm[cut:])))

        # ---- choice: training products only ----
        train_scores = {}
        for rep in CANDIDATES:
            cfg = evaluation.Config(representation=rep, rows=ROWS)
            per_split = [f1_at(evaluation.evaluate_split(ds, cfg, fit, val, stream=[b, 3000 + s]))
                         for s, (fit, val) in enumerate(splits)]
            train_scores[rep] = np.mean(per_split, axis=0).tolist()     # F1 at each fraction, mean over splits
        chosen = max(CANDIDATES, key=lambda rep: np.mean(train_scores[rep]))

        # ---- test sets: every candidate (same seeds as run_experiments.py), chosen one marked ----
        test_scores = {rep: f1_at(evaluation.evaluate_split(ds, evaluation.Config(representation=rep, rows=ROWS),
                                                            train, test, [b]))
                       for rep in CANDIDATES}
        report["bootstraps"].append({"bootstrap": b, "train_f1_at": train_scores, "chosen": chosen,
                                     "test_f1_at": test_scores})
        print(f"bootstrap {b}: chosen {chosen}  (training scores: "
              + ", ".join(f"{rep} {np.mean(v):.3f}" for rep, v in train_scores.items())
              + f")  {time.time() - start:.0f}s")

    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    B = report["bootstraps"]
    head = "  ".join(f"{x:>6.1%}" for x in FRACTIONS)
    print(f"\nFinal F1 at {', '.join(f'{x:.1%}' for x in FRACTIONS)} of comparisons, mean over {len(B)} bootstraps")
    print(f"{'':16s} training (inner splits): {head}   | test: {head}")
    for rep in CANDIDATES:
        tr = np.mean([bs["train_f1_at"][rep] for bs in B], axis=0)
        te = np.mean([bs["test_f1_at"][rep] for bs in B], axis=0)
        n = sum(bs["chosen"] == rep for bs in B)
        print(f"{rep:16s} {'  '.join(f'{x:6.3f}' for x in tr)}   chosen {n}/{len(B)} | "
              f"      {'  '.join(f'{x:6.3f}' for x in te)}")
    sel = np.mean([bs["test_f1_at"][bs["chosen"]] for bs in B], axis=0)
    print(f"{'selected':16s} {'':>{8 * len(FRACTIONS) + 12}s}| test: {'  '.join(f'{x:6.3f}' for x in sel)}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
