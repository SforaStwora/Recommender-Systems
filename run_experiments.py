"""Run the bootstrap evaluation for one configuration and print / save the results per LSH setting.

Example:
    python run_experiments.py
    python run_experiments.py --representation msmp --second-step pairwise
"""
import argparse
import csv
import time

import numpy as np

from dupdetect import data, evaluation, representations

METRICS = ["frac_lsh", "PC", "PQ", "F1star", "frac_scored", "PC_scored", "PQ_scored", "F1star_scored",
           "precision", "recall", "F1"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(data.DEFAULT_PATH),
                   help="path to TVs-all-merged.json (default: data/TVs-all-merged.json)")
    p.add_argument("--representation", default="ours",
                   choices=["ours", "msmp", "msmp+", "shingles", "codes+attrs", "codes+shingles"],
                   help="LSH input; shingles, codes+attrs and codes+shingles are the extensions")
    p.add_argument("--labels", default="given", choices=["given", "cleaned"],
                   help="gold labels: modelID as given, or lower-cased without punctuation")
    p.add_argument("--filters", default="shop", choices=["shop", "shop+brand", "shop+size", "shop+brand+size"])
    p.add_argument("--second-step", default="pairwise",
                   choices=["pairwise", "single", "average", "complete", "coderule"])
    p.add_argument("--n-hash", default="120", help="signature length, or 'half' (50%% of the vocabulary size)")
    p.add_argument("--rows", default="1,2,3,4,5,6,8,10", help="rows per band r (b = n_hash // r); integer n-hash only")
    p.add_argument("--shingle-k", type=int, default=3, help="character shingle size (our representation)")
    p.add_argument("--frequent-cutoff", type=float, default=0.20,
                   help="drop title words occurring in more than this share of training titles (>= 1: keep all)")
    p.add_argument("--no-attributes", action="store_true", help="leave the attribute tokens out of the representation")
    p.add_argument("--min-code-length", type=int, default=5, help="minimum length of a model code")
    p.add_argument("--C", type=float, default=1.0, help="logistic regression inverse regularisation strength")
    p.add_argument("--size-tolerance", type=float, default=1.0, help="size filter tolerance in inches")
    p.add_argument("--bootstraps", type=int, default=5)
    p.add_argument("--out", default="results.csv")
    return p.parse_args()


def main():
    args = parse_args()
    ds = data.prepare(data.load_products(args.data), label_mode=args.labels, min_code_length=args.min_code_length)
    n_hash = "half" if args.n_hash == "half" else int(args.n_hash)
    cfg = evaluation.Config(representation=args.representation, filters=args.filters, second_step=args.second_step,
                            n_hash=n_hash, rows=[int(r) for r in args.rows.split(",")], shingle_k=args.shingle_k,
                            frequent_cutoff=args.frequent_cutoff, use_attributes=not args.no_attributes,
                            size_tolerance=args.size_tolerance, C=args.C)
    msmp_plus = representations.MSMPPlus(ds) if args.representation == "msmp+" else None

    start = time.time()
    runs = [evaluation.run_bootstrap(ds, cfg, seed, msmp_plus) for seed in range(args.bootstraps)]
    print(f"{ds.n} products | representation={cfg.representation} labels={args.labels} filters={cfg.filters} "
          f"second step={cfg.second_step} n_hash={cfg.n_hash} k={cfg.shingle_k} cutoff={cfg.frequent_cutoff} "
          f"attributes={cfg.use_attributes} min_code={args.min_code_length} C={cfg.C} | {args.bootstraps} bootstraps, "
          f"{time.time() - start:.0f}s")
    print("Test-set means. frac = share of all pairs; '(scored)' = counted after the filters.")
    header = (f"{'r':>3} {'b':>4} {'t~':>5} | {'frac LSH':>8} {'PC':>5} {'PQ':>6} {'F1*':>6} | "
              f"{'frac (scored)':>13} {'PC':>5} {'PQ':>6} {'F1*':>6} | {'prec':>5} {'rec':>5} {'F1':>6} {'sd':>5}")
    print(header)

    rows_out = []
    for k in range(len(runs[0])):
        vals = {m: np.array([run[k][m] for run in runs], dtype=float) for m in METRICS}
        first = runs[0][k]
        row = {"t_target": first["t_target"], "r": first["r"], "b": first["b"], "t_approx": round(first["t_approx"], 3)}
        for m in METRICS:
            row[m] = vals[m].mean()
            row[m + "_sd"] = vals[m].std()
        if rows_out and all(rows_out[-1][m] == row[m] for m in METRICS):
            continue                     # two target thresholds mapped to the same (r, b) in every bootstrap
        rows_out.append(row)
        print(f"{row['r']:3d} {row['b']:4d} {row['t_approx']:5.2f} | {row['frac_lsh']:8.4f} {row['PC']:5.2f} "
              f"{row['PQ']:6.3f} {row['F1star']:6.3f} | {row['frac_scored']:13.5f} {row['PC_scored']:5.2f} "
              f"{row['PQ_scored']:6.3f} {row['F1star_scored']:6.3f} | {row['precision']:5.2f} {row['recall']:5.2f} "
              f"{row['F1']:6.3f} {row['F1_sd']:5.3f}")
    if n_hash == "half":
        print("(r, b) shown for bootstrap 0; with n_hash=half they can differ slightly between bootstraps.")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
