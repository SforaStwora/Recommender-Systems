"""Regenerate every result file and figure in this repository in one go (about 10 minutes).

    python run_all.py                                  # uses data/TVs-all-merged.json
    python run_all.py --data path/to/TVs-all-merged.json

Runs, in order: the experiments for our representation, the two baselines and the three extensions; our
representation with the brand and size filters; the code-rule baseline; the hyperparameter tuning; the
training-only choice of representation; and the plots. Results go to results/, figures to figures/, and the full
console output of every step to results/logs/<step>.txt.
"""
import argparse
import os
import subprocess
import sys
import time

from dupdetect import data

ROOT = os.path.dirname(os.path.abspath(__file__))

EXTENSION_LINES = ["Ours=results/ours.csv",
                   "Shingles only (no attribute tokens)=results/shingles.csv",
                   "Codes + attribute tokens=results/codes_attrs.csv",
                   "Codes + attributes, shingles where no code=results/codes_shingles.csv"]

# (step name, script, arguments); scripts that read the data also get --data
STEPS = [
    ("ours", "run_experiments.py", ["--representation", "ours", "--out", "results/ours.csv"]),
    ("msmp", "run_experiments.py", ["--representation", "msmp", "--out", "results/msmp.csv"]),
    ("msmp_plus", "run_experiments.py", ["--representation", "msmp+", "--out", "results/msmp_plus.csv"]),
    ("shingles", "run_experiments.py", ["--representation", "shingles", "--out", "results/shingles.csv"]),
    ("codes_attrs", "run_experiments.py", ["--representation", "codes+attrs", "--out", "results/codes_attrs.csv"]),
    ("codes_shingles", "run_experiments.py",
     ["--representation", "codes+shingles", "--out", "results/codes_shingles.csv"]),
    ("ours_brand_size", "run_experiments.py",
     ["--filters", "shop+brand+size", "--out", "results/ours_brand_size.csv"]),
    ("code_rule_baseline", "code_rule_baseline.py", []),
    ("tune", "tune.py", ["--out", "results/tune_results.json"]),
    ("select_representation", "select_representation.py", ["--out", "results/selection_results.json"]),
    ("plot_main", "plot_curves.py", []),
    ("plot_main_scored", "plot_curves.py", ["--count", "scored", "--out", "figures/curves_scored"]),
    ("plot_extensions", "plot_curves.py", ["--inputs", *EXTENSION_LINES, "--out", "figures/curves_extensions"]),
    ("plot_extensions_scored", "plot_curves.py",
     ["--count", "scored", "--inputs", *EXTENSION_LINES, "--out", "figures/curves_extensions_scored"]),
]
READS_DATA = {"run_experiments.py", "code_rule_baseline.py", "tune.py", "select_representation.py"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(data.DEFAULT_PATH),
                   help="path to TVs-all-merged.json (default: data/TVs-all-merged.json)")
    args = p.parse_args()
    data_path = os.path.abspath(args.data)          # the steps run from the repository folder
    if not os.path.exists(data_path):
        sys.exit(f"dataset not found: {data_path}")

    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    start = time.time()
    for n, (name, script, step_args) in enumerate(STEPS, 1):
        cmd = [sys.executable, script, *step_args] + (["--data", data_path] if script in READS_DATA else [])
        t = time.time()
        print(f"[{n:2d}/{len(STEPS)}] {name:24s}", end=" ", flush=True)
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        log = os.path.join(ROOT, "results", "logs", f"{name}.txt")
        with open(log, "w") as f:
            f.write("$ " + " ".join(cmd[1:]) + "\n\n" + run.stdout + run.stderr)
        if run.returncode != 0:
            print("FAILED")
            print((run.stdout + run.stderr)[-2000:])
            sys.exit(f"step '{name}' failed; full output in {log}")
        print(f"done in {time.time() - t:5.0f} s")
    print(f"all {len(STEPS)} steps done in {(time.time() - start) / 60:.1f} min; "
          f"results/ and figures/ are up to date, console output in results/logs/")


if __name__ == "__main__":
    main()
