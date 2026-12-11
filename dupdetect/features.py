"""Pair features for the second step (computed from titles and key-value attributes only, never from modelID)."""
import numpy as np
from scipy import sparse

from .lsh import shingles

FEATURE_NAMES = [
    "jaccard_representation",   # Jaccard similarity of our LSH representation (title shingles + attribute tokens)
    "jaccard_model_codes",      # Jaccard of 3-shingles of the model codes (0 if either has no code)
    "code_exact_match",         # a model code appears in both titles
    "code_prefix_match",        # a whole code of one title equals or starts the other's code; includes exact
    "code_conflict",            # both titles have codes but none match
    "code_missing",             # at least one title has no code
    "brand_agree",              # +1 agree / -1 differ / 0 unknown (first word of the cleaned title)
    "size_agree",               # +1 / -1 / 0, key-value attributes
    "hz_agree",
    "res_agree",
    "type_agree",
]


def _incidence(sets):
    vocab, rows, cols = {}, [], []
    for r, s in enumerate(sets):
        for e in s:
            rows.append(r)
            cols.append(vocab.setdefault(e, len(vocab)))
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sets), max(len(vocab), 1)))


def _jaccard_matrix(sets):
    X = _incidence(sets)
    inter = (X @ X.T).toarray()
    size = np.asarray(X.sum(1)).ravel()
    return inter, size


def pair_features(ds, rep_sets, idx, I, J):
    """Feature matrix for pairs (I[k], J[k]) of positions within `idx`.

    rep_sets: our representation's set per product in idx (same order as idx).
    """
    idx = np.asarray(idx)
    inter, size = _jaccard_matrix(rep_sets)
    jac = inter[I, J] / np.maximum(size[I] + size[J] - inter[I, J], 1)

    codes = [ds.codes[i] for i in idx]
    L0 = ds.min_code_length
    prefixes = [{c[:L] for c in s for L in range(L0, len(c) + 1)} for s in codes]
    vocab = {}

    def as_matrix(list_of_sets):
        rows, cols = [], []
        for r, s in enumerate(list_of_sets):
            for e in s:
                rows.append(r)
                cols.append(vocab.setdefault(e, len(vocab)))
        return rows, cols

    rw, cw = as_matrix(codes)
    rp, cp = as_matrix(prefixes)
    V = max(len(vocab), 1)
    W = sparse.csr_matrix((np.ones(len(rw)), (rw, cw)), shape=(len(idx), V))
    P = sparse.csr_matrix((np.ones(len(rp)), (rp, cp)), shape=(len(idx), V))
    exact = (W @ W.T).toarray()[I, J] > 0
    WP = (W @ P.T).toarray()
    prefix = (WP[I, J] + WP[J, I]) > 0
    has_code = np.array([len(s) > 0 for s in codes])
    both = has_code[I] & has_code[J]
    conflict = both & ~prefix
    qi, qs = _jaccard_matrix([set().union(*[shingles(c) for c in s]) if s else set() for s in codes])
    code_jac = np.where(both, qi[I, J] / np.maximum(qs[I] + qs[J] - qi[I, J], 1), 0.0)

    def agree(values):
        v = np.array(values, dtype=object)
        a, b = v[I], v[J]
        known = (a != None) & (b != None)  # noqa: E711 (element-wise comparison on object arrays)
        return np.where(known & (a == b), 1.0, np.where(known, -1.0, 0.0))

    feats = [jac, code_jac, exact, prefix, conflict, ~both, agree([ds.first_word[i] or None for i in idx])]
    for key in ("size", "hz", "res", "type"):
        feats.append(agree([ds.attrs[i].get(key) for i in idx]))
    return np.column_stack([f.astype(float) for f in feats])
