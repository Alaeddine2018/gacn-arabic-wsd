import json
from collections import Counter, defaultdict

from .metrics import metrics


def heuristics(inst, part, out):
    """Expected random accuracy, first sense of the inventory, and most frequent training sense
    of the lemma (first candidate when the lemma is unseen)."""
    train = [x for x in inst if part[x["iid"]] == "train"]
    test = [x for x in inst if part[x["iid"]] == "test"]
    freq = defaultdict(Counter)
    for x in train:
        freq[x["lemma_id"]][x["cids"][x["gold"]]] += 1
    preds = {"first_sense": [], "mfs": []}
    for x in test:
        preds["first_sense"].append(0)
        f = freq.get(x["lemma_id"])
        if f:
            preds["mfs"].append(max(range(len(x["cids"])), key=lambda i: (f.get(x["cids"][i], 0), -i)))
        else:
            preds["mfs"].append(0)
    res = {"random_expected_acc": 100 * sum(1 / len(x["cids"]) for x in test) / len(test)}
    train_lemmas = {x["lemma_id"] for x in train}
    for k, p in preds.items():
        res[k] = metrics(test, p, train_lemmas)
        json.dump({"system": k, "seed": 0, "split": "grouped", "test_pred": p,
                   "test_iids": [x["iid"] for x in test]}, open(f"{out}/heur_{k}.json", "w"))
    json.dump(res, open(f"{out}/heuristics.json", "w"), indent=1)
    return res
