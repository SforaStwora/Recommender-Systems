"""Hyperparameter tuning inside each bootstrap, using only that bootstrap's training products.

Stage 1 - LSH representation (shingle size k, frequent-word cutoff, attribute tokens on/off):
    score = mean pair completeness at 1%, 3% and 10% of comparisons on the training products
    (LSH only; interpolated on the curve over r).
Stage 2 - second step (minimum model-code length, logistic regression C), with the stage-1 choice fixed:
    score = mean final F1 over r in {3, 4, 5} on inner splits of the training products
    (fit on 70% of the training products, evaluate on the other 30%; averaged over several random splits).
Stage 3 - the chosen settings and the defaults are both evaluated on the bootstrap's test set.
Cutoff only - the frequent-word cutoff chosen in stage 1 with every other setting at its default (k, attribute
    tokens, code length, C), evaluated on the test set: the nested estimate for the cutoff alone.

The test set is never used for any choice. Tuning on all bootstraps' training sets together would leak, because
one bootstrap's training products are another bootstrap's test products; hence the choice is made per bootstrap.

    python tune.py
"""
import argparse
import itertools
import json
import time

import numpy as np

from dupdetect import data, evaluation

K_GRID = [2, 3, 4, 5]
CUTOFF_GRID = [0.05, 0.10, 0.20, 0.30, 0.50, 1.0]       # 1.0 = keep all words
ATTR_GRID = [True, False]
CODE_LEN_GRID = [4, 5, 6]
C_GRID = [0.1, 1.0, 10.0]
PC_FRACTIONS = [0.01, 0.03, 0.10]
F1_FRACTIONS = [0.005, 0.01, 0.03, 0.10]
STAGE2_ROWS = [3, 4, 5]
TEST_ROWS = [1, 2, 3, 4, 5, 6, 8]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(data.DEFAULT_PATH),
                   help="path to TVs-all-merged.json (default: data/TVs-all-merged.json)")
    p.add_argument("--labels", default="given", choices=["given", "cleaned"])
    p.add_argument("--bootstraps", type=int, default=5)
    p.add_argument("--inner-splits", type=int, default=3)
    p.add_argument("--out", default="tuning_results.json")
    return p.parse_args()


def main():
    args = parse_args()
    products = data.load_products(args.data)
    datasets = {L: data.prepare(products, label_mode=args.labels, min_code_length=L) for L in CODE_LEN_GRID}
    ds_default = datasets[5]
    report = {"bootstraps": []}
    start = time.time()

    for b in range(args.bootstraps):
        train, test = evaluation.bootstrap_split(ds_default.n, b)

        # ---- stage 1: representation, LSH pair completeness on training products ----
        stage1 = []
        for k, cutoff, attrs in itertools.product(K_GRID, CUTOFF_GRID, ATTR_GRID):
            cfg = evaluation.Config(shingle_k=k, frequent_cutoff=cutoff, use_attributes=attrs,
                                    rows=[1, 2, 3, 4, 5, 6, 8, 10])
            curve = evaluation.pc_curve(ds_default, cfg, train, stream=[b, 1000])
            pcs = evaluation.pc_at(curve, PC_FRACTIONS)
            stage1.append({"k": k, "cutoff": cutoff, "attributes": attrs, "pc_at": pcs, "score": float(np.mean(pcs))})
        best1 = max(stage1, key=lambda s: s["score"])

        # ---- stage 2: second step, inner splits of the training products ----
        rng = np.random.default_rng([b, 2000])
        splits = []
        for _ in range(args.inner_splits):
            perm = rng.permutation(train)
            cut = int(0.7 * len(perm))
            splits.append((np.sort(perm[:cut]), np.sort(perm[cut:])))
        stage2 = []
        for code_len, C in itertools.product(CODE_LEN_GRID, C_GRID):
            cfg = evaluation.Config(shingle_k=best1["k"], frequent_cutoff=best1["cutoff"],
                                    use_attributes=best1["attributes"], C=C, rows=STAGE2_ROWS)
            f1s = []
            for s, (fit, val) in enumerate(splits):
                res = evaluation.evaluate_split(datasets[code_len], cfg, fit, val, stream=[b, 3000 + s])
                f1s.append(np.mean([r["F1"] for r in res]))
            stage2.append({"min_code_length": code_len, "C": C, "score": float(np.mean(f1s))})
        best2 = max(stage2, key=lambda s: s["score"])

        # ---- stage 3: test set, tuned vs default ----
        tuned_cfg = evaluation.Config(shingle_k=best1["k"], frequent_cutoff=best1["cutoff"],
                                      use_attributes=best1["attributes"], C=best2["C"], rows=TEST_ROWS)
        tuned = evaluation.evaluate_split(datasets[best2["min_code_length"]], tuned_cfg, train, test, [b])
        default = evaluation.evaluate_split(ds_default, evaluation.Config(rows=TEST_ROWS), train, test, [b])
        d = evaluation.Config()
        cutoff_rows = [s for s in stage1 if s["k"] == d.shingle_k and s["attributes"] == d.use_attributes]
        cutoff_only = max(cutoff_rows, key=lambda s: s["score"])["cutoff"]
        cutoff_cfg = evaluation.Config(frequent_cutoff=cutoff_only, rows=TEST_ROWS)
        cutoff_test = evaluation.evaluate_split(ds_default, cutoff_cfg, train, test, [b])
        tuned_curve = [(r["frac_lsh"], r["PC"]) for r in tuned]
        default_curve = [(r["frac_lsh"], r["PC"]) for r in default]
        report["bootstraps"].append({
            "bootstrap": b, "stage1": stage1, "stage2": stage2, "chosen": {**best1, **best2},
            "test_tuned": tuned, "test_default": default, "cutoff_only": cutoff_only, "test_cutoff_only": cutoff_test,
            "test_pc_at": {"tuned": evaluation.pc_at(tuned_curve, PC_FRACTIONS),
                           "default": evaluation.pc_at(default_curve, PC_FRACTIONS)}})
        print(f"bootstrap {b}: chosen k={best1['k']} cutoff={best1['cutoff']} attributes={best1['attributes']} "
              f"min_code_length={best2['min_code_length']} C={best2['C']}  ({time.time() - start:.0f}s)")

    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, default=float)

    # ---- summaries ----
    B = report["bootstraps"]
    print("\nStage 1 (training products): mean PC at 1% / 3% / 10% of comparisons, averaged over bootstraps")
    rows = {}
    for bs in B:
        for s in bs["stage1"]:
            rows.setdefault((s["k"], s["cutoff"], s["attributes"]), []).append(s["pc_at"])
    ranked = sorted(rows.items(), key=lambda kv: -np.mean(kv[1]))
    d = evaluation.Config()
    default_key = (d.shingle_k, d.frequent_cutoff, d.use_attributes)
    for (k, cutoff, attrs), pcs in ranked[:8] + [x for x in ranked if x[0] == default_key and x not in ranked[:8]]:
        m = np.mean(pcs, axis=0)
        print(f"  k={k} cutoff={cutoff:<4} attributes={str(attrs):5s}  PC {m[0]:.3f} / {m[1]:.3f} / {m[2]:.3f}  "
              f"mean {m.mean():.3f}")
    print("  (last line = current default if not already listed)")

    print("\nStage 2 (inner splits of training): mean F1 over r=3,4,5, averaged over bootstraps")
    rows2 = {}
    for bs in B:
        for s in bs["stage2"]:
            rows2.setdefault((s["min_code_length"], s["C"]), []).append(s["score"])
    for (L, C), v in sorted(rows2.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  min_code_length={L} C={C:<5}  F1 {np.mean(v):.3f}")

    print("\nTest sets: tuned vs default (mean over bootstraps; paired difference and how often tuned is better)")
    for i, r in enumerate(TEST_ROWS):
        t = np.array([bs["test_tuned"][i]["F1"] for bs in B])
        d = np.array([bs["test_default"][i]["F1"] for bs in B])
        ft = np.mean([bs["test_tuned"][i]["frac_lsh"] for bs in B])
        fd = np.mean([bs["test_default"][i]["frac_lsh"] for bs in B])
        print(f"  r={r}: F1 tuned {t.mean():.3f} ({ft:.2%} of pairs) | default {d.mean():.3f} ({fd:.2%}) | "
              f"diff {np.mean(t - d):+.3f}, tuned better in {(t > d).sum()}/{len(B)}")
    print("  (same r means a different fraction of comparisons for different representations; compare below instead)")
    pt = np.array([bs["test_pc_at"]["tuned"] for bs in B])
    pd_ = np.array([bs["test_pc_at"]["default"] for bs in B])
    print(f"\n  At equal fractions of comparisons {[f'{x:.1%}' for x in F1_FRACTIONS]} (interpolated on log scale):")
    print(f"  PC at {[f'{x:.0%}' for x in PC_FRACTIONS]}: tuned {np.round(pt.mean(0), 3).tolist()} | "
          f"default {np.round(pd_.mean(0), 3).tolist()} | tuned better in "
          f"{[int(x) for x in (pt > pd_).sum(0)]} of {len(B)}")
    ft = np.array([evaluation.pc_at([(r["frac_lsh"], r["F1"]) for r in bs["test_tuned"]], F1_FRACTIONS) for bs in B])
    fd = np.array([evaluation.pc_at([(r["frac_lsh"], r["F1"]) for r in bs["test_default"]], F1_FRACTIONS) for bs in B])
    print(f"  F1: tuned {np.round(ft.mean(0), 3).tolist()} | default {np.round(fd.mean(0), 3).tolist()} | "
          f"tuned better in {[int(x) for x in (ft > fd).sum(0)]} of {len(B)}")
    fc = np.array([evaluation.pc_at([(r["frac_lsh"], r["F1"]) for r in bs["test_cutoff_only"]], F1_FRACTIONS)
                   for bs in B])
    print(f"\n  Cutoff only (chosen per bootstrap: {[bs['cutoff_only'] for bs in B]}; other settings at defaults)")
    print(f"  F1: cutoff chosen per bootstrap {np.round(fc.mean(0), 3).tolist()} | fixed default "
          f"{np.round(fd.mean(0), 3).tolist()}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
