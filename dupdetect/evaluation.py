"""Bootstrap evaluation as the assignment prescribes.

Per bootstrap: draw N products with replacement; the unique drawn products are the training set (~63%), the
products never drawn are the test set. LSH runs separately on each set. The second step is fitted / tuned on the
training set and evaluated on the test set. All measures are pair-based.

`evaluate_split` runs the whole pipeline for any (fit set, evaluation set) pair, so the same code serves the
bootstrap evaluation and the inner splits used for hyperparameter tuning (see tune.py).
"""
from dataclasses import dataclass, field

import numpy as np

from . import features, lsh, representations, second_step

REP_STREAM = {"ours": 0, "msmp": 1, "msmp+": 2, "codes+attrs": 4, "shingles": 5}   # separate random streams
# Representations that combine several LSH runs: candidates = union over the parts. In "codes+shingles" the second
# part (our shingles) only contributes pairs in which at least one listing has no model code in its title.
COMBINED = {"codes+shingles": ["codes+attrs", "ours"]}


@dataclass
class Config:
    representation: str = "ours"               # ours | msmp | msmp+ | shingles | codes+attrs | codes+shingles
    filters: str = "shop"                      # shop | shop+brand | shop+size | shop+brand+size
    second_step: str = "pairwise"              # pairwise | single | average | complete | coderule
    n_hash: object = 120                       # int, or "half" (= 50% of the vocabulary size, as in the papers)
    rows: list = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 8, 10])    # used when n_hash is an int
    thresholds: list = field(default_factory=lambda: [round(x, 2) for x in np.arange(0.20, 0.951, 0.05)])  # "half"
    shingle_k: int = 3                         # our representation: character shingle size
    frequent_cutoff: float = 0.20              # our representation: drop title words in more than this share of titles
    use_attributes: bool = True                # our representation: add mapped attribute tokens
    size_tolerance: float = 1.0                # size filter: maximum size difference in inches
    C: float = 1.0                             # logistic regression inverse regularisation strength
    # (the minimum model-code length is a property of the prepared dataset: data.prepare(min_code_length=...))


def bootstrap_split(n, seed):
    rng = np.random.default_rng(seed)
    train = np.unique(rng.integers(0, n, n))
    return train, np.setdiff1d(np.arange(n), train)


def apply_filters(ds, idx, I, J, filters, size_tolerance=1.0):
    """Cheap rules on candidate pairs. The same-shop rule is always applied."""
    keep = ds.shop[idx][I] != ds.shop[idx][J]
    if "brand" in filters:
        bi, bj = ds.brand[idx][I], ds.brand[idx][J]
        keep &= (bi == "") | (bj == "") | (bi == bj)
    if "size" in filters:
        si, sj = ds.size[idx][I], ds.size[idx][J]
        keep &= (si < 0) | (sj < 0) | (np.abs(si - sj) <= size_tolerance)
    return keep


def _f1(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def _ours(ds, cfg, ref_idx):
    return representations.ours(ds, ref_idx, k=cfg.shingle_k, frequent_cutoff=cfg.frequent_cutoff,
                                use_attributes=cfg.use_attributes)


def _lsh_sets(ds, cfg, rep, ours_all, fit_idx, idx, msmp_plus):
    """The sets LSH hashes for representation `rep`, for the products in idx (in idx order)."""
    if rep == "ours":
        return [ours_all[i] for i in idx]
    if rep == "shingles":                       # ours without attribute tokens (LSH input only)
        shingles_all = representations.ours(ds, fit_idx, k=cfg.shingle_k, frequent_cutoff=cfg.frequent_cutoff,
                                            use_attributes=False)
        return [shingles_all[i] for i in idx]
    if rep == "codes+attrs":
        codes_all = representations.codes_attributes(ds)
        return [codes_all[i] for i in idx]
    if rep == "msmp":
        return [representations.title_model_words(ds.products[i]["title"]) for i in idx]
    return msmp_plus.sets_for(idx)


def _candidates(P, setting, combined):
    """Candidate pairs (I, J), I < J, of one set of products for one LSH setting; also (r, b) of the first part."""
    found, first_rb = None, None
    for part_no, (sig, n_hash) in enumerate(zip(P["sigs"], P["n_hashes"])):
        r, b = lsh.choose_rb(n_hash, setting["t"]) if "t" in setting else (setting["r"], setting["b"])
        first_rb = first_rb or (r, b)
        I, J = lsh.candidate_pairs(sig, r, b)
        if combined and part_no > 0:            # fallback part: only pairs with a listing that has no code
            no_code = ~P["has_code"]
            sel = no_code[I] | no_code[J]
            I, J = I[sel], J[sel]
        codes = I * P["m"] + J
        found = codes if found is None else np.union1d(found, codes)
    return found // P["m"], found % P["m"], first_rb


def _settings(cfg):
    if isinstance(cfg.n_hash, int):
        return [{"r": r, "b": cfg.n_hash // r} for r in cfg.rows]
    return [{"t": t} for t in cfg.thresholds]


def _signature(ds, cfg, lsh_sets, stream):
    n_hash = cfg.n_hash if isinstance(cfg.n_hash, int) else max(1, len(set().union(*lsh_sets)) // 2)
    sig = lsh.minhash_signatures(lsh_sets, n_hash, np.random.default_rng(stream))
    return sig, n_hash


def evaluate_split(ds, cfg, fit_idx, eval_idx, stream, msmp_plus=None):
    """Whole pipeline: LSH on each set, second step fitted on fit_idx, all measures reported on eval_idx.

    stream: list of ints seeding the minhash functions (extended with representation and set ids).
    Returns one dict per LSH setting.
    """
    ours_all = _ours(ds, cfg, fit_idx)          # frequent words from the fit set only
    parts = {}
    for part_id, (part, idx) in enumerate((("train", fit_idx), ("test", eval_idx))):
        m = len(idx)
        iu, ju = np.triu_indices(m, 1)
        lab = ds.labels[idx]
        y_all = lab[iu] == lab[ju]
        sigs, n_hashes = [], []
        for rep in COMBINED.get(cfg.representation, [cfg.representation]):
            sig, n_hash = _signature(ds, cfg, _lsh_sets(ds, cfg, rep, ours_all, fit_idx, idx, msmp_plus),
                                     list(stream) + [REP_STREAM[rep], part_id])
            sigs.append(sig)
            n_hashes.append(n_hash)
        parts[part] = {"idx": idx, "m": m, "total": len(iu), "y_all": y_all, "n_true": int(y_all.sum()),
                       "F": features.pair_features(ds, [ours_all[i] for i in idx], idx, iu, ju),
                       "lab": lab, "sigs": sigs, "n_hashes": n_hashes, "n_hash": n_hashes[0],
                       "has_code": np.array([len(ds.codes[i]) > 0 for i in idx])}

    results = []
    for setting in _settings(cfg):
        row, scored = {}, {}
        for part, P in parts.items():
            I, J, (r, b) = _candidates(P, setting, cfg.representation in COMBINED)
            k = I * P["m"] - I * (I + 1) // 2 + (J - I - 1)        # index of pair (I, J) in upper-triangle order
            y = P["y_all"][k]
            keep = apply_filters(ds, P["idx"], I, J, cfg.filters, cfg.size_tolerance)
            found, found_scored = int(y.sum()), int(y[keep].sum())
            n_true = max(P["n_true"], 1)
            pc, pq = found / n_true, (found / len(I) if len(I) else 0.0)
            pc_s, pq_s = found_scored / n_true, (found_scored / keep.sum() if keep.sum() else 0.0)
            row[part] = {"r": r, "b": b, "t_approx": lsh.approx_threshold(r, b), "t_target": setting.get("t"),
                         "n_hash": P["n_hash"],
                         "frac_lsh": len(I) / P["total"], "PC": pc, "PQ": pq, "F1star": _f1(pc, pq),
                         "frac_scored": keep.sum() / P["total"], "PC_scored": pc_s, "PQ_scored": pq_s,
                         "F1star_scored": _f1(pc_s, pq_s)}
            scored[part] = {"I": I[keep], "J": J[keep], "X": P["F"][k[keep]], "y": y[keep]}

        # ---- second step: fit on the fit set, apply to the evaluation set ----
        tr, te = scored["train"], scored["test"]
        method = cfg.second_step
        if method == "coderule":
            pred = te["X"][:, features.FEATURE_NAMES.index("code_prefix_match")] > 0
            counts = (int((pred & te["y"]).sum()), int(pred.sum()))
        elif tr["y"].sum() == 0 or tr["y"].all() or not len(te["y"]):
            counts = (0, 0)                                             # nothing to learn or nothing to score
        else:
            clf = second_step.fit_classifier(tr["X"], tr["y"], C=cfg.C)
            prob_tr = clf.predict_proba(tr["X"])[:, 1]
            prob_te = clf.predict_proba(te["X"])[:, 1]
            if method == "pairwise":
                th = second_step.tune_threshold(prob_tr, tr["y"], parts["train"]["n_true"])
                pred = prob_te >= th
                counts = (int((pred & te["y"]).sum()), int(pred.sum()))
            else:
                Z_tr = second_step.linkage_tree(parts["train"]["m"], tr["I"], tr["J"], prob_tr, method)
                lab_tr = list(parts["train"]["lab"])
                scores = []
                for tau in second_step.TAU_GRID:
                    tp, n_pred = second_step.cluster_pair_counts(second_step.clusters_at(Z_tr, tau), lab_tr)
                    scores.append(second_step.f1_from_counts(tp, n_pred, parts["train"]["n_true"])[2])
                tau = second_step.TAU_GRID[int(np.argmax(scores))]
                Z_te = second_step.linkage_tree(parts["test"]["m"], te["I"], te["J"], prob_te, method)
                counts = second_step.cluster_pair_counts(second_step.clusters_at(Z_te, tau), list(parts["test"]["lab"]))
        precision, recall, f1 = second_step.f1_from_counts(counts[0], counts[1], parts["test"]["n_true"])
        row["test"].update({"precision": precision, "recall": recall, "F1": f1, "n_true": parts["test"]["n_true"]})
        results.append(row["test"])
    return results


def run_bootstrap(ds, cfg, seed, msmp_plus=None):
    train, test = bootstrap_split(ds.n, seed)
    return evaluate_split(ds, cfg, train, test, [seed], msmp_plus)


def pc_curve(ds, cfg, idx, stream):
    """LSH only (our representation): (fraction of comparisons, pair completeness) for each r in cfg.rows on idx.

    Frequent words are taken from idx itself; used to tune the representation on training products.
    """
    ours_all = _ours(ds, cfg, idx)
    m = len(idx)
    iu, ju = np.triu_indices(m, 1)
    lab = ds.labels[idx]
    y_all = lab[iu] == lab[ju]
    sig, n_hash = _signature(ds, cfg, [ours_all[i] for i in idx], list(stream))
    curve = []
    for setting in _settings(cfg):
        r, b = (setting["r"], setting["b"]) if "r" in setting else lsh.choose_rb(n_hash, setting["t"])
        I, J = lsh.candidate_pairs(sig, r, b)
        k = I * m - I * (I + 1) // 2 + (J - I - 1)
        curve.append((len(I) / len(iu), y_all[k].sum() / max(y_all.sum(), 1)))
    return curve


def pc_at(curve, fractions):
    """Pair completeness at given fractions of comparisons, interpolated on a log-fraction scale."""
    pts = sorted((f, pc) for f, pc in curve if f > 0)
    lf = np.log10([f for f, _ in pts])
    pcs = [pc for _, pc in pts]
    return [float(np.interp(np.log10(x), lf, pcs)) for x in fractions]
