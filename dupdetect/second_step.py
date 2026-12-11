"""Second step: decide which scored candidate pairs are duplicates (classification, optionally followed by clustering)."""
import collections
import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

BIG_DISTANCE = 10.0                      # for pairs that were never scored (not proposed by LSH, or filtered out)
TAU_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def fit_classifier(X, y, C=1.0):
    """Standardised features + logistic regression (C = inverse regularisation strength)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, y)


def f1_from_counts(tp, n_pred, n_true):
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def tune_threshold(prob, y, n_true):
    """Probability cut-off maximising pair F1 (n_true includes duplicates that were never scored)."""
    order = np.argsort(-prob)
    tp = np.cumsum(y[order])
    n_pred = np.arange(1, len(order) + 1)
    f1 = 2 * tp / (n_pred + n_true)
    return prob[order][int(np.argmax(f1))]


def linkage_tree(m, I, J, prob, method):
    """Agglomerative clustering tree on distance 1 - prob for scored pairs, BIG_DISTANCE for all other pairs.

    With 'complete' linkage, a single unscored pair between two groups blocks their merge for any cut-off below 1.
    With 'average' linkage it does so only while the two groups have at most 10 pairs between them (one distance of
    10 averaged over more pairs can fall below 1). 'single' linkage can chain through scored pairs.
    """
    D = np.full((m, m), BIG_DISTANCE)
    np.fill_diagonal(D, 0.0)
    D[I, J] = 1.0 - prob
    D[J, I] = 1.0 - prob
    return linkage(squareform(D, checks=False), method=method)


def clusters_at(Z, tau):
    """Cluster id per product when the tree is cut at distance tau."""
    return fcluster(Z, t=tau, criterion="distance")


def cluster_pair_counts(cluster_ids, labels):
    """(true positives, predicted pairs): every pair inside a cluster counts as a predicted duplicate."""
    n_pred = sum(c * (c - 1) // 2 for c in collections.Counter(cluster_ids).values())
    tp = sum(c * (c - 1) // 2 for c in collections.Counter(zip(cluster_ids, labels)).values())
    return tp, n_pred
