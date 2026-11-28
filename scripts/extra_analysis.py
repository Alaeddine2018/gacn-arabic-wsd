"""Further analyses used in the paper: accuracy by part of speech, error rates on frequent
function words, tie-aware accuracy, the subset whose gold score is 100, disagreements between
GACN and the bi-encoder, and the epochs selected on the validation set.

    python scripts/extra_analysis.py --out out
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gacn.data import SEEDS

GROUP = {}
for p in ["PREP", "CONJ", "SUB_CONJ", "DEM_PRON", "REL_PRON", "NEG_PART", "PSEUDO_VERB", "VERB_PART",
          "RESTRIC_PART", "INTERROG_PART", "PRON"]:
    GROUP[p] = "function"
for p in ["NOUN", "NOUN_PROP", "NOUN_QUANT", "NOUN_NUM"]:
    GROUP[p] = "noun"
for p in ["ADJ", "ADJ_NUM", "ADJ_COMP"]:
    GROUP[p] = "adj"
for p in ["IV", "PV", "PV_PASS", "IV_PASS"]:
    GROUP[p] = "verb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--min_occ", type=int, default=40, help="function-word lemmas with at least this many test occurrences")
    a = ap.parse_args()

    inst = json.load(open(f"{a.out}/instances.json", encoding="utf8"))
    byid = {x["iid"]: x for x in inst}
    R = defaultdict(dict)
    for f in glob.glob(f"{a.out}/jobs/*.json"):
        r = json.load(open(f))
        if r["split"] == "grouped":
            R[(r["system"], r["enc"])][r["seed"]] = r
    for f in glob.glob(f"{a.out}/heur_*.json") + glob.glob(f"{a.out}/llm_*.json"):
        r = json.load(open(f))
        R[(r["system"], r.get("enc", "-"))][0] = r
    keys = sorted(R)
    runs = {k: [R[k][s] for s in sorted(R[k])] for k in keys}
    test = [byid[i] for i in runs[("gacn", "arabert")][0]["test_iids"]]
    group_of = lambda x: GROUP.get(x["pos"], "other")

    def acc_where(rs, cond):
        return np.mean([100 * np.mean([p == byid[i]["gold"] for i, p in zip(r["test_iids"], r["test_pred"]) if cond(byid[i])])
                        for r in rs])

    groups = ["noun", "adj", "verb", "function", "other"]
    print("group sizes", dict(Counter(group_of(x) for x in test)))
    print("== accuracy by part of speech (mean over seeds)")
    for k in keys:
        print(*k, {g: round(float(acc_where(runs[k], lambda x, g=g: group_of(x) == g)), 2) for g in groups})

    occ = Counter(x["lemma"] for x in test if group_of(x) == "function")
    print(f"== function-word lemmas with at least {a.min_occ} test occurrences: error rate %")
    for lemma, n in occ.most_common():
        if n < a.min_occ:
            break
        rates = [f"{k[0]}-{k[1]}:{100 - acc_where(runs[k], lambda x: x['lemma'] == lemma):.1f}" for k in keys]
        print(lemma, n, rates)

    print("== tie-aware accuracy (a prediction with the same score as the gold sense counts as correct)")
    for k in keys:
        print(*k, round(np.mean([100 * np.mean([byid[i]["scores"][p] == byid[i]["scores"][byid[i]["gold"]]
                                               for i, p in zip(r["test_iids"], r["test_pred"])]) for r in runs[k]]), 2))

    print("== accuracy on instances whose gold score is 100")
    print("n", sum(x["scores"][x["gold"]] == 100 for x in test))
    for k in keys:
        print(*k, round(acc_where(runs[k], lambda x: x["scores"][x["gold"]] == 100), 2))

    print("== GACN against the bi-encoder, same seed: instances only one of them gets right")
    for s in SEEDS:
        g, b = R[("gacn", "arabert")][s], R[("biencoder", "arabert")][s]
        ok_g = [p == byid[i]["gold"] for i, p in zip(g["test_iids"], g["test_pred"])]
        ok_b = [p == byid[i]["gold"] for i, p in zip(b["test_iids"], b["test_pred"])]
        print(s, "GACN only", sum(u and not v for u, v in zip(ok_g, ok_b)), "bi-encoder only", sum(v and not u for u, v in zip(ok_g, ok_b)))

    print("== best epoch and validation accuracy")
    J = defaultdict(dict)
    for f in glob.glob(f"{a.out}/jobs/*.json"):
        r = json.load(open(f))
        J[(r["system"], r["enc"], r["split"])][r["seed"]] = r
    for k in sorted(J):
        rs = [J[k][s] for s in sorted(J[k])]
        best_epochs = [max(r["log"], key=lambda e: e["dev_acc"])["epoch"] for r in rs]
        print(k, "best epochs", best_epochs, "dev", round(np.mean([r["best_dev_acc"] for r in rs]), 2))


if __name__ == "__main__":
    main()
