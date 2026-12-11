# Scalable product duplicate detection with LSH

Finds duplicate TV listings across four web shops (Amazon, Newegg, Best Buy, TheNerds) in the
`TVs-all-merged.json` dataset (1,624 listings of 1,262 TVs, 399 true duplicate pairs). Locality-sensitive
hashing (own minhash + banding implementation) selects candidate pairs, so only a small fraction of all pairs
has to be compared; a second step then decides which candidates are duplicates.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py        # regenerates everything in results/ and figures/ (about 10 minutes)
```

The dataset is included as `data/TVs-all-merged.json`, which every script uses by default; pass `--data <path>` to
use another copy. `run_all.py` runs all experiments, the tuning, the representation choice and the plots, and
saves the console output of every step to `results/logs/`. The individual scripts are described under
[Usage](#usage).

## Pipeline

1. **Cleaning** (`dupdetect/data.py`): lower-case titles; remove shop boilerplate ("Newegg.com - ", "- Best Buy",
   TheNerds suffix), "Refurbished"/"Open Box", colours and "(2012 Model)"; write inch and Hz one way; drop
   punctuation. Five spec attributes (brand, screen size, refresh rate, resolution, panel type) are mapped by hand
   from each shop's own key names.
2. **Representation for LSH** (`dupdetect/representations.py`): character 3-shingles of the cleaned title after
   removing words that occur in more than 20% of training titles (a hyperparameter chosen by bootstrapped tuning,
   see below; in practice hdtv, 1080p, class, led, diag, 120hz, 3d, samsung, 60hz, tv, ledlcd and sometimes lg),
   plus one token per mapped attribute (e.g. `#size=55`, `#brand=samsung`, so the brand is kept). MSMP and MSMP+ representations are included as
   baselines.
3. **LSH** (`dupdetect/lsh.py`): minhash signatures with hash functions h(x) = (a·x + b) mod (2^31 − 1);
   b bands of r rows; two products are a candidate pair if they agree on all r rows of at least one band
   (similarity threshold t ≈ (1/b)^(1/r)).
4. **Filters** (`dupdetect/evaluation.py`): candidate pairs from the same shop are dropped (always). Optional:
   drop pairs with different brands, or screen sizes more than 1 inch apart.
5. **Second step** (`dupdetect/features.py`, `dupdetect/second_step.py`): logistic regression on 11 pair
   features (title-representation Jaccard, model-code match/conflict, brand/size/Hz/resolution/panel agreement);
   the probability cut-off is chosen to maximise F1 on the training products. Optional: hierarchical clustering
   (single/average/complete linkage) on distance 1 − probability, or a parameter-free model-code rule.
6. **Evaluation**: bootstraps as prescribed (training = unique sampled products, ≈63%; test = the rest); LSH runs
   separately on each set; everything is fitted on training and reported on test; averages over bootstraps.

The modelID is used **only** for the gold labels. Model codes come from titles only; the `url` field and
identifier fields such as TheNerds' "Product Model:" are not used.

## Code structure

```
data/TVs-all-merged.json  the dataset (1,624 listings)
dupdetect/
  data.py             loading, title cleaning, model codes, attribute mapping, brand/size for filters, labels
  lsh.py              shingles, minhash signatures, banding, threshold helpers
  representations.py  our LSH representation, the codes+attrs extension, MSMP and MSMP+ baselines
  features.py         pair features for the second step
  second_step.py      logistic regression, F1-optimal cut-off, hierarchical clustering
  evaluation.py       bootstrap loop and all measures
run_all.py            runs every step below and regenerates results/ and figures/ (about 10 minutes)
run_experiments.py    command-line runner: one configuration, results per LSH setting (+ CSV)
tune.py               hyperparameter tuning inside each bootstrap (training products only)
code_rule_baseline.py parameter-free model-code rule on the full dataset (no LSH, no training)
plot_curves.py        PQ, PC, F1* and final F1 against the fraction of comparisons, from run_experiments.py CSVs
select_representation.py  chooses the LSH representation per bootstrap on training products only
results/              CSVs of the main configuration for ours, MSMP, MSMP+ and the extensions; ours with the
                      brand and size filters (ours_brand_size.csv); selection_results.json, tune_results.json;
                      logs/ with the console output of every run_all.py step (incl. the code-rule baseline)
figures/              the plots drawn from them (curves* = all LSH candidates; *_scored = after the filters;
                      curves_extensions* = ours against the extensions)
```

## Usage

```bash
pip install -r requirements.txt

# main configuration: our representation, same-shop filter, pairwise classifier, 120 hash functions
python run_experiments.py

# options
python run_experiments.py --filters shop+brand+size     # brand and size filters too
python run_experiments.py --second-step average         # clustering after the classifier
python run_experiments.py --representation msmp         # baseline (also: msmp+)
python run_experiments.py --n-hash half                 # signature = 50% of vocabulary
python run_experiments.py --labels cleaned              # case/punctuation-insensitive labels
python run_experiments.py --rows 1,2,3,4,5 --bootstraps 10 --out my_results.csv

# hyperparameters (defaults shown)
python run_experiments.py --shingle-k 3 --frequent-cutoff 0.20 \
       --min-code-length 5 --C 1.0 --size-tolerance 1.0          # add --no-attributes to drop attribute tokens

# tune them inside each bootstrap (about 5 minutes)
python tune.py --out results/tune_results.json

python code_rule_baseline.py

# the four graphs: run all three representations, then plot
python run_experiments.py --representation ours  --out results/ours.csv
python run_experiments.py --representation msmp  --out results/msmp.csv
python run_experiments.py --representation msmp+ --out results/msmp_plus.csv
python plot_curves.py                                            # figures/curves.pdf and .png
python plot_curves.py --count scored --out figures/curves_scored # comparisons counted after the filters
python plot_curves.py --inputs "Ours=a.csv" "Ours, filters=b.csv"  # any CSVs (up to 4), label=path

# extensions (appendix)
python run_experiments.py --representation shingles       --out results/shingles.csv
python run_experiments.py --representation codes+attrs    --out results/codes_attrs.csv
python run_experiments.py --representation codes+shingles --out results/codes_shingles.csv
python plot_curves.py --inputs "Ours=results/ours.csv" "Shingles only (no attribute tokens)=results/shingles.csv" \
       "Codes + attribute tokens=results/codes_attrs.csv" \
       "Codes + attributes, shingles where no code=results/codes_shingles.csv" --out figures/curves_extensions

# choose the representation on training products only (about 2 minutes)
python select_representation.py --out results/selection_results.json
```

`plot_curves.py` options: `--count lsh|scored` (which comparisons count; final F1 is the same either way, only
its x-position moves), `--xscale log|linear` (default log), `--out` (path without extension).

A run of `run_experiments.py` takes 10–40 seconds. Results are deterministic for a given configuration (bootstrap `i` uses seed `i`).

### Output columns (test-set means; `_sd` columns in the CSV give the spread over bootstraps)

| Column | Meaning |
|---|---|
| `r`, `b`, `t~` | rows per band, bands, approximate LSH threshold (1/b)^(1/r) |
| `frac LSH`, `PC`, `PQ`, `F1*` | fraction of all pairs proposed by LSH; pair completeness, pair quality and F1* of those candidates |
| `frac (scored)`, `PC`, `PQ`, `F1*` | the same after the filters, i.e. counting only pairs that are actually compared |
| `prec`, `rec`, `F1` | final pair-based precision, recall and F1 (true duplicates never proposed by LSH count as false negatives) |

The assignment does not say whether pairs removed by the cheap filters count as comparisons. Both conventions are
reported; state the one you use in the paper.

## Results (labels as given, 5 bootstraps, test sets)

Main configuration (`python run_experiments.py --rows 1,2,3,4,5,6,8`; frequent-word cutoff 0.20):

| r | t≈ | Comparisons (LSH) | PC | Final F1 |
|---|---|---|---|---|
| 1 | 0.01 | 97.4% | 1.00 | 0.700 |
| 2 | 0.13 | 33.0% | 0.98 | 0.682 |
| 3 | 0.29 | 6.8% | 0.85 | 0.636 |
| 4 | 0.43 | 1.7% | 0.65 | 0.565 |
| 5 | 0.53 | 0.66% | 0.45 | 0.478 |
| 6 | 0.61 | 0.30% | 0.30 | 0.339 |
| 8 | 0.71 | 0.10% | 0.18 | 0.244 |

With `--filters shop+brand+size` (`results/ours_brand_size.csv`) and comparisons counted after the filters, F1* is 0.122 / 0.187 / 0.225 / 0.231
at r = 3 / 4 / 5 / 6 (final F1 0.624 / 0.538 / 0.469 / 0.346). Counting all LSH candidates, F1* stays below 0.1.

Baselines through the identical pipeline (120 hash functions, same-shop filter, pairwise second step; only the LSH
representation differs, so call these rows "MSMP / MSMP+ representation", not MSMP / MSMP+). Final F1, with the
fraction of comparisons (all LSH candidates) in brackets; `results/*.csv` hold all measures, `figures/` the plots:

| r | Ours (comparisons) | MSMP (comparisons) | MSMP+ (comparisons) |
|---|---|---|---|
| 1 | 0.700 (97.4%) | 0.688 (62.1%) | 0.686 (90.2%) |
| 2 | 0.682 (33.0%) | 0.699 (50.7%) | 0.693 (48.5%) |
| 3 | 0.636 (6.8%) | 0.650 (18.1%) | 0.602 (16.5%) |
| 4 | 0.565 (1.7%) | 0.607 (6.5%) | 0.454 (4.6%) |
| 5 | 0.478 (0.66%) | 0.540 (2.5%) | 0.269 (1.6%) |
| 6 | 0.339 (0.30%) | 0.469 (1.1%) | 0.179 (0.78%) |
| 8 | 0.244 (0.10%) | 0.338 (0.39%) | 0.050 (0.06%) |
| 10 | 0.183 (0.06%) | 0.263 (0.20%) | 0.007 (0.01%) |

Compare representations at equal fractions of comparisons, not equal r. Log-interpolated at 0.5 / 1 / 3 / 10% of
comparisons: ours PC 0.40 / 0.54 / 0.73 / 0.88 and final F1 0.43 / 0.51 / 0.59 / 0.65; MSMP representation PC
0.36 / 0.47 / 0.63 / 0.79 and F1 0.37 / 0.46 / 0.55 / 0.63; MSMP+ representation PC 0.13 / 0.18 / 0.37 / 0.64 and
F1 0.16 / 0.21 / 0.38 / 0.54. Ours is ahead of MSMP's representation on PC (+0.04 to +0.10) and on final F1 (+0.02
to +0.06); the F1 gaps are about the size of the spread between bootstraps (F1 sd 0.03–0.07 for ours).

### Extensions: other LSH inputs (`--representation shingles | codes+attrs | codes+shingles`)

Same pipeline and second step (including its features, which always use our representation); only the LSH input
changes.

- **shingles** — our representation without the attribute tokens: character 3-shingles of the cleaned title only.
  (Unlike `--no-attributes`, which also drops the tokens from the classifier's Jaccard feature.)
- **codes+attrs** — no title text at all: only the model codes found in the title (the same extraction as the
  code features: at least 5 characters, letters and digits, units excluded) plus the attribute tokens. 267 of the
  1,624 titles contain no code; they are represented by their attribute tokens alone.
- **codes+shingles** — two LSH runs with the same (r, b), candidates = union: codes+attrs for every listing, plus
  our shingle representation, of which only pairs with at least one listing without a code are kept. Comparisons
  are counted on the union. (Giving codeless listings shingles inside one set would not work: a code never equals a
  shingle, so a pair with one coded and one codeless listing could only match on attribute tokens, at Jaccard ≈ 0.1.)

Final F1 (fraction of comparisons, all LSH candidates); plots in `figures/curves_extensions*.pdf`:

| r | Ours | shingles | codes+attrs | codes+shingles |
|---|---|---|---|---|
| 1 | 0.700 (97.4%) | 0.674 (94.6%) | 0.682 (60.6%) | 0.684 (72.8%) |
| 2 | 0.682 (33.0%) | 0.677 (35.7%) | 0.686 (45.5%) | 0.686 (49.4%) |
| 3 | 0.636 (6.8%) | 0.607 (7.0%) | 0.680 (17.7%) | 0.684 (18.7%) |
| 4 | 0.565 (1.7%) | 0.542 (1.6%) | 0.670 (6.6%) | 0.676 (6.9%) |
| 5 | 0.478 (0.66%) | 0.487 (0.70%) | 0.660 (2.7%) | 0.682 (2.9%) |
| 6 | 0.339 (0.30%) | 0.402 (0.34%) | 0.591 (1.4%) | 0.602 (1.5%) |
| 8 | 0.244 (0.10%) | 0.247 (0.12%) | 0.427 (0.41%) | 0.443 (0.44%) |
| 10 | 0.183 (0.06%) | 0.178 (0.07%) | 0.331 (0.22%) | 0.334 (0.24%) |

At equal fractions of comparisons (log-interpolated) at 0.5 / 1 / 3 / 10%:

| | PC | Final F1 |
|---|---|---|
| ours | 0.40 / 0.54 / 0.73 / 0.88 | 0.43 / 0.51 / 0.59 / 0.65 |
| shingles | 0.42 / 0.54 / 0.70 / 0.85 | 0.45 / 0.51 / 0.57 / 0.62 |
| codes+attrs | 0.39 / 0.53 / 0.75 / 0.88 | 0.45 / 0.54 / 0.66 / 0.67 |
| codes+shingles | 0.43 / 0.56 / 0.80 / 0.91 | 0.46 / 0.55 / 0.68 / 0.68 |

With the 0.20 cutoff, shingles alone and ours are close: the attribute tokens help from about 3% of comparisons
(+0.03 PC, +0.02 to +0.03 F1) and not below. codes+attrs is higher than ours mainly around 3% of comparisons
(+0.07 F1; +0.02 to +0.03 elsewhere). codes+shingles is the highest throughout, by up to +0.09 F1 over ours at 3%.
Why was not checked. The code extraction these rely on was designed by inspecting the (unlabelled) titles.

### Choosing the representation on training products only (`select_representation.py`)

The comparison above uses the test sets, so picking the best line from it would be peeking.
`select_representation.py` makes the choice inside each bootstrap from the training products only: the whole
pipeline runs on three random 70/30 splits of the training products (the same splits as `tune.py`), the score is
the mean final F1 at 0.5%, 1%, 3% and 10% of comparisons, and the best representation is chosen; only then are the
test sets evaluated. Candidates: ours, shingles, codes+attrs, codes+shingles. Results (`results/selection_results.json`):

| | Training score (F1 at 0.5 / 1 / 3 / 10%) | Chosen | Test F1 at 0.5 / 1 / 3 / 10% |
|---|---|---|---|
| ours | 0.363 / 0.445 / 0.558 / 0.632 | 1 of 5 | 0.437 / 0.510 / 0.594 / 0.652 |
| shingles | 0.388 / 0.456 / 0.553 / 0.626 | 0 of 5 | 0.450 / 0.512 / 0.569 / 0.628 |
| codes+attrs | 0.460 / 0.513 / 0.589 / 0.652 | 1 of 5 | 0.463 / 0.546 / 0.656 / 0.670 |
| codes+shingles | 0.445 / 0.504 / 0.606 / 0.658 | 3 of 5 | 0.472 / 0.552 / 0.674 / 0.677 |
| selected per bootstrap | | | 0.466 / 0.542 / 0.652 / 0.661 |

(Test F1 here is the mean of per-bootstrap interpolations, so it differs slightly from the tables above, which
interpolate the mean curve.) The code-based representations win in 4 of 5 bootstraps. The "selected" row is the
honest test estimate of the whole procedure (choose on training, then test). Ours remains the main method for
reasons other than score: it is clearly different from MSMP/MSMP+ and does not depend on the hand-designed code
extractor.

Parameter-free model-code rule on the full dataset: precision 0.663, recall 0.652, F1 0.657 (labels as given);
F1 0.711 with cleaned labels.

## Hyperparameter tuning (`tune.py`)

Tuned separately inside each bootstrap, using only that bootstrap's training products (one bootstrap's training
products are another's test products, so a single choice over all bootstraps would leak):

1. **Representation** — shingle size k ∈ {2, 3, 4, 5}, frequent-word cutoff ∈ {0.05, 0.10, 0.20, 0.30, 0.50, keep
   all}, attribute tokens on/off. Score: mean pair completeness at 1%, 3% and 10% of comparisons (LSH only).
2. **Second step** — minimum model-code length ∈ {4, 5, 6}, logistic regression C ∈ {0.1, 1, 10}, with the stage-1
   choice fixed. Score: mean final F1 over r = 3, 4, 5 on three random 70/30 splits of the training products.
3. The chosen settings and the defaults are both evaluated on the test set.
4. **Cutoff only** — the cutoff chosen in stage 1 with every other setting at its default, evaluated on the test
   set: the nested estimate for the cutoff alone.

Results (labels as given, 5 bootstraps; `results/tune_results.json`):

- **The frequent-word cutoff is the only setting that matters.** 0.20 gives the best training score for every
  shingle size, with and without attribute tokens (best in 31 of 40 bootstrap × k × attribute combinations).
  Keeping all words is much worse (k = 3: mean PC 0.48 against 0.72 at cutoff 0.20).
- At cutoff 0.20, shingle size (2–5) and attribute tokens change the training score by at most about 0.03.
- Minimum code length and C change the inner-split F1 by at most 0.025; the defaults (5 and 1.0) score best on
  average.
- Chosen per bootstrap (all settings tuned): cutoff 0.20 in 4 of 5 bootstraps (0.10 once); k and attributes vary.
- With k = 3 and attribute tokens fixed (the defaults), the training score per cutoff, averaged over bootstraps, is
  0.674 / 0.698 / **0.723** / 0.657 / 0.634 / 0.477 for 0.05 / 0.10 / **0.20** / 0.30 / 0.50 / keep all; per
  bootstrap 0.20 wins 3 times, 0.05 and 0.10 once each.

**Final value: 0.20**, the most frequent choice and the best on average. It is the default of every script. Its
test performance against the per-bootstrap (nested) choices:

| Test sets, final F1 at equal fractions of comparisons | 0.5% | 1% | 3% | 10% |
|---|---|---|---|---|
| Cutoff chosen per bootstrap (other settings at defaults) | 0.450 | 0.530 | 0.592 | 0.646 |
| All settings chosen per bootstrap | 0.443 | 0.499 | 0.576 | 0.630 |
| Fixed final value 0.20 (defaults) | 0.437 | 0.510 | 0.594 | 0.652 |
| Earlier hand-picked value 0.30, for reference | 0.393 | 0.461 | 0.580 | 0.633 |

Fixing 0.20 for all bootstraps uses a choice made with training products that are test products in other
bootstraps, which could make its test results optimistic. The nested rows show it does not: choosing per bootstrap
gives the same results within about 0.02. Tuning k, attribute tokens, code length and C as well brings no gain; at small
fractions of comparisons the 0.20 cutoff is clearly better than 0.30 (+0.04 to +0.05 F1 at 0.5–1%).

**Inner splits (3).** Rerun with `--inner-splits 5`: stage 1 (and so the cutoff) does not use the inner splits and is
unchanged; in stage 2 one choice changed (code length 5 → 4 in one bootstrap), the top settings stay within 0.005
of each other, and the nested test F1 moved by at most 0.004. In `select_representation.py` a code-based
representation still wins in 4 of 5 bootstraps, but which of codes+attrs and codes+shingles wins flips (their
training scores differ by at most about 0.02); the "selected" test F1 changes by 0.01–0.02.

## Notes and known limitations

- **Gold labels.** 41 TVs appear under two modelID spellings that differ only in case or punctuation
  (e.g. `LC-70LE550U` / `LC70LE550U`); taken literally, 59 pairs of listings of the same TV count as
  non-duplicates. `--labels cleaned` merges them (458 instead of 399 true pairs). One Newegg listing of a 3D
  accessory kit carries a TV's modelID.
- **Same-shop filter** is always on; it loses 12 of the 399 true pairs (25 of 458 with cleaned labels).
- **Untuned choices:** the 1-inch size tolerance and the hand-made attribute mapping. Shingle size, frequent-word
  cutoff, attribute tokens, minimum code length and C are covered by `tune.py`; only the cutoff moved from its
  starting value.
- **Cleaning drops decimal points** together with punctuation (`54.6"` → `546inch` in the LSH representation).
  The size filter reads the raw title and is not affected.
- **Brand feature vs. brand filter:** the classifier's brand feature is the first word of the cleaned title; the
  brand filter uses that word unless it starts with a digit, otherwise the key-value brand.
- **r depends on the signature length.** With `--n-hash half` the same threshold needs a different r; report
  results against t or the fraction of comparisons.
- **MSMP / MSMP+ reproduction.** Model words use the regular expressions printed in the papers; MSMP uses the
  raw title (no cleaning is described). For MSMP+, value model words are matched per whitespace-separated token,
  and "title model word contained in a value" is taken as a token match — the papers leave both open. MSMP's
  reported pair completeness of 0.44 at 0.1% of comparisons is not reproduced here, and in this setup MSMP+
  scores below MSMP, unlike in the MSMP+ paper.
- **Clustering** (`--second-step average|complete`) gave no consistent gain over the pairwise classifier
  (+0.005 F1 on average, better in 14 of 25 bootstrap × setting comparisons); single linkage was worse.
- **Variability.** F1 varies by about 0.03–0.08 between bootstraps (each test set has only ~60 true pairs), and
  a different random minhash draw moves results by about 0.02.
