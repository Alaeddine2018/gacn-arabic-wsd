from collections import Counter

from .data import KMAX


def macro_f1_senses(gold_ids, pred_ids):
    """Macro-F1 over the sense identifiers that occur as gold labels in the evaluated set."""
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in zip(gold_ids, pred_ids):
        if g == p:
            tp[g] += 1
        else:
            fn[g] += 1
            fp[p] += 1
    f1s = []
    for s in set(gold_ids):
        pr = tp[s] / (tp[s] + fp[s]) if tp[s] + fp[s] else 0.0
        rc = tp[s] / (tp[s] + fn[s])
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return 100 * sum(f1s) / len(f1s)


def metrics(test, pred, train_lemmas):
    """pred: index of the chosen candidate for each test instance."""
    correct = [int(p == x["gold"]) for x, p in zip(test, pred)]
    gold_ids = [x["cids"][x["gold"]] for x in test]
    pred_ids = [x["cids"][p] for x, p in zip(test, pred)]
    seen = [x["lemma_id"] in train_lemmas for x in test]
    m = {
        "acc": 100 * sum(correct) / len(test),
        "macro_f1": macro_f1_senses(gold_ids, pred_ids),
        "acc_seen": 100 * sum(c for c, s in zip(correct, seen) if s) / max(1, sum(seen)),
        "acc_unseen": 100 * sum(c for c, s in zip(correct, seen) if not s) / max(1, len(seen) - sum(seen)),
        # soft accuracy: the predicted sense was scored at least 80 by the annotators
        "soft_acc80": 100 * sum(x["scores"][p] >= 80 for x, p in zip(test, pred)) / len(test),
    }
    for k in range(2, KMAX + 1):
        idx = [i for i, x in enumerate(test) if len(x["cids"]) == k]
        m[f"acc_K{k}"] = 100 * sum(correct[i] for i in idx) / max(1, len(idx))
    return m
