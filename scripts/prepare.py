"""Build the instances, the two splits and the heuristic baselines from the SALMA distribution.

    python scripts/prepare.py --salma SALMA/ --out out
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gacn.data import load_instances, split_sentence_grouped, split_instance_level, load_split
from gacn.baselines import heuristics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salma", required=True, help="folder containing SALMA_SingleWord_Annotations.json")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    inst, n_truncated, n_entries = load_instances(a.salma)
    os.makedirs(a.out, exist_ok=True)
    json.dump(inst, open(f"{a.out}/instances.json", "w", encoding="utf8"), ensure_ascii=False)
    stats = {"entries": n_entries, "sentence_ids": len({x["sid"] for x in inst}),
             "distinct_contexts": len({x["ctx"] for x in inst}), "instances": len(inst),
             "truncated_to_6": n_truncated, "gold_below_100": sum(x["scores"][x["gold"]] < 100 for x in inst),
             "gold_ties": sum(x["n_ties"] > 1 for x in inst)}
    for name, split in [("grouped", split_sentence_grouped), ("instance", split_instance_level)]:
        part = split(inst)
        json.dump(part, open(f"{a.out}/split_{name}.json", "w"))
        train_ctx = {x["ctx"] for x in inst if part[x["iid"]] == "train"}
        train_lemmas = {x["lemma_id"] for x in inst if part[x["iid"]] == "train"}
        test = [x for x in inst if part[x["iid"]] == "test"]
        stats[name] = {p: sum(1 for v in part.values() if v == p) for p in ["train", "dev", "test"]}
        stats[name]["test_context_in_train"] = sum(x["ctx"] in train_ctx for x in test)
        stats[name]["test_unseen_lemma"] = sum(x["lemma_id"] not in train_lemmas for x in test)
        stats[name]["test_K"] = dict(sorted(Counter(len(x["cids"]) for x in test).items()))
    json.dump(stats, open(f"{a.out}/data_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))

    res = heuristics(inst, load_split(a.out, "grouped"), a.out)
    for k in ("first_sense", "mfs"):
        print(k, {m: round(res[k][m], 2) for m in ("acc", "macro_f1", "acc_seen", "acc_unseen")})


if __name__ == "__main__":
    main()
