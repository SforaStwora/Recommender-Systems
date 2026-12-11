"""Minhashing and banding (own implementation, as the assignment requires)."""
import numpy as np

PRIME = 2_147_483_647  # 2^31 - 1


def shingles(s, k=3):
    """Character k-shingles of a string."""
    if len(s) < k:
        return {s} if s else set()
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def minhash_signatures(sets, n_hash, rng):
    """Signature matrix M (n_hash x len(sets)), as in the lecture's pseudocode.

    Rows of the product-by-element matrix are the distinct elements; each gets an integer id r (in order of first
    appearance, elements of each set sorted so the result does not depend on Python's string hashing). Every hash
    function h_i(r) = (a_i * r + b_i) mod PRIME is evaluated once per row, standing in for a random permutation of the
    rows. M(i, c) is the smallest h_i(r) over the rows r in which column c has a 1. Memory: one n_hash x rows table.
    """
    a = rng.integers(1, PRIME, n_hash, dtype=np.int64)
    b = rng.integers(0, PRIME, n_hash, dtype=np.int64)
    vocab = {}
    columns = [np.array([vocab.setdefault(e, len(vocab)) for e in sorted(s)], dtype=np.int64) for s in sets]
    rows = np.arange(len(vocab), dtype=np.int64)
    h = (a[:, None] * rows[None, :] + b[:, None]) % PRIME        # h[i, r] = h_i(r), each computed once
    sig = np.full((n_hash, len(sets)), np.iinfo(np.int64).max, dtype=np.int64)
    for c, r_ids in enumerate(columns):
        if len(r_ids):
            sig[:, c] = h[:, r_ids].min(axis=1)                  # smallest h_i(r) over the rows with a 1
    return sig


def candidate_pairs(sig, r, b):
    """Banding: b bands of r rows. Two columns are a candidate pair if they agree on all r rows of at least one band.

    Returns arrays (I, J) with I < J, sorted. Uses the first r*b rows of the signature matrix.
    """
    if r * b > sig.shape[0]:
        raise ValueError("r * b exceeds the signature length")
    m = sig.shape[1]
    found = np.zeros(0, dtype=np.int64)
    buffer, buffered = [], 0
    for band in range(b):
        block = np.ascontiguousarray(sig[band * r:(band + 1) * r, :].T)
        keys = block.view(np.dtype((np.void, 8 * r))).ravel()          # one key per column = its r values
        _, bucket, counts = np.unique(keys, return_inverse=True, return_counts=True)
        members = np.where(counts[bucket] > 1)[0]
        if not len(members):
            continue
        groups = bucket[members]
        order = np.argsort(groups, kind="stable")
        members, groups = members[order], groups[order]
        for grp in np.split(members, np.flatnonzero(np.diff(groups)) + 1):
            i, j = np.triu_indices(len(grp), 1)
            codes = grp[i] * m + grp[j]
            buffer.append(codes)
            buffered += len(codes)
        if buffered > 5_000_000:
            found = np.union1d(found, np.concatenate(buffer))
            buffer, buffered = [], 0
    if buffer:
        found = np.union1d(found, np.concatenate(buffer))
    return found // m, found % m


def approx_threshold(r, b):
    """Similarity at which a pair becomes a candidate with probability about 1/2: t ~ (1/b)^(1/r)."""
    return (1.0 / b) ** (1.0 / r)


def choose_rb(n_hash, t):
    """(r, b) with b = floor(n_hash / r) whose approximate threshold is closest to t."""
    best = None
    for r in range(1, n_hash + 1):
        b = n_hash // r
        if b < 1:
            break
        err = abs(approx_threshold(r, b) - t)
        if best is None or err < best[0]:
            best = (err, r, b)
    return best[1], best[2]
