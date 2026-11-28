from collections import defaultdict
from itertools import combinations

import numpy as np

from .metrics import macro_f1_senses


def mann_whitney_exact(x, y):
    """Exact one-sided Mann-Whitney test that x tends to be larger than y.
    Returns U and P(U >= observed) over all assignments of the pooled values."""
    pooled = list(x) + list(y)
    n = len(x)

    def U(a, b):
        return sum((ai > bj) + 0.5 * (ai == bj) for ai in a for bj in b)

    obs = U(x, y)
    idx = range(len(pooled))
    count = total = 0
    for c in combinations(idx, n):
        a = [pooled[i] for i in c]
        b = [pooled[i] for i in idx if i not in c]
        total += 1
        count += U(a, b) >= obs - 1e-9
    return obs, count / total


def sentence_bootstrap(test, A, B, n=5000, seed=13):
    """Paired bootstrap over test sentences of the difference A - B in accuracy and macro-F1,
    each averaged over seeds. A and B: lists (one per seed) of predictions aligned with test."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, x in enumerate(test):
        groups[x["ctx"]].append(i)
    G = list(groups.values())
    gold_ids = [x["cids"][x["gold"]] for x in test]

    def stat(idx):
        def acc(P):
            return np.mean([np.mean([p[i] == test[i]["gold"] for i in idx]) for p in P])

        def mf1(P):
            return np.mean([macro_f1_senses([gold_ids[i] for i in idx], [test[i]["cids"][p[i]] for i in idx]) for p in P])

        return 100 * (acc(A) - acc(B)), mf1(A) - mf1(B)

    full = stat(list(range(len(test))))
    da, dm = [], []
    for _ in range(n):
        pick = rng.integers(0, len(G), len(G))
        s = stat([i for g in pick for i in G[g]])
        da.append(s[0])
        dm.append(s[1])
    da, dm = np.array(da), np.array(dm)

    def p_value(d, observed):
        return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if observed != 0 else 1.0

    return {"d_acc": full[0], "ci_acc": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
            "p_acc": p_value(da, full[0]),
            "d_mf1": full[1], "ci_mf1": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
            "p_mf1": p_value(dm, full[1])}
