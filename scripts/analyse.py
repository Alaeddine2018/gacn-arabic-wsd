"""Collect all finished runs and write results.md (tables of the paper) and tests.json. CPU only.

    python scripts/analyse.py --out out --boot 5000
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gacn.data import SEEDS, load_split
from gacn.metrics import metrics
from gacn.stats import mann_whitney_exact, sentence_bootstrap

REF = ("gacn", "arabert", "grouped")
BETAS = [0, 0.25, 0.5, 1, 2, 4, 8]


def load_runs(out, byid, train_lemmas):
    R = defaultdict(dict)
    for f in glob.glob(f"{out}/jobs/*.json"):
        r = json.load(open(f))
        R[(r["system"], r["enc"], r["split"])][r["seed"]] = r
    # single-run reference systems: heuristics and the zero-shot LLM
    for f in glob.glob(f"{out}/heur_*.json") + glob.glob(f"{out}/llm_*.json"):
        r = json.load(open(f))
        r.setdefault("test", metrics([byid[i] for i in r["test_iids"]], r["test_pred"], train_lemmas))
        r.setdefault("train_seconds", 0)
        r.setdefault("test_infer_seconds", 0)
        R[(r["system"], r.get("enc", "-"), "grouped")][0] = r
    return R


def name(k):
    return f"{k[0]}-{k[1]}"


def mean_sd(values):
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1) if len(values) > 1 else 0:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()

    inst = json.load(open(f"{a.out}/instances.json", encoding="utf8"))
    byid = {x["iid"]: x for x in inst}
    part = load_split(a.out, "grouped")
    train_lemmas = {x["lemma_id"] for x in inst if part[x["iid"]] == "train"}
    R = load_runs(a.out, byid, train_lemmas)
    keys = sorted(R)

    T = ["# Results\n"]
    stats = json.load(open(f"{a.out}/data_stats.json"))
    heur = json.load(open(f"{a.out}/heuristics.json"))
    T.append("## Data\n```\n" + json.dumps(stats, indent=1) + "\n```\n")
    T.append(f"Random (expected) accuracy: {heur['random_expected_acc']:.2f}\n")
    for k in ["first_sense", "mfs"]:
        T.append(f"{k}: " + ", ".join(f"{m} {v:.2f}" for m, v in heur[k].items()) + "\n")

    # ---- mean and SD over seeds
    T.append("\n## Mean ± SD over seeds (test)\n| system | split | n | acc | macro-F1 (senses) | seen | unseen | soft≥80 | K=6 | train min | infer s |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        rs = [R[k][s] for s in sorted(R[k])]
        col = lambda m: mean_sd([r["test"][m] for r in rs])
        T.append(f"| {name(k)} | {k[2]} | {len(rs)} | {col('acc')} | {col('macro_f1')} | {col('acc_seen')} | {col('acc_unseen')} | "
                 f"{col('soft_acc80')} | {col('acc_K6')} | {np.mean([r['train_seconds'] for r in rs]) / 60:.1f} | "
                 f"{np.mean([r['test_infer_seconds'] for r in rs]):.1f} |")
    T.append("\n## Per seed: acc (macro-F1)\n| system | " + " | ".join(map(str, SEEDS)) + " |\n|---|" + "---|" * len(SEEDS))
    for k in keys:
        T.append(f"| {name(k)} {k[2]} | " + " | ".join(
            f"{R[k][s]['test']['acc']:.2f} ({R[k][s]['test']['macro_f1']:.2f})" if s in R[k] else "n/a" for s in SEEDS) + " |")

    # ---- significance of GACN-AraBERT against every other system on the grouped split
    tests = {"tests": {}}
    test = [byid[i] for i in R[REF][SEEDS[0]]["test_iids"]]
    T.append("\n## GACN-AraBERT vs others (grouped split)\n| other | MWU acc U, p | MWU mF1 U, p | Δacc [95% CI] p | ΔmF1 [95% CI] p |\n|---|---|---|---|---|")
    for k in keys:
        if k == REF or k[2] != "grouped" or not R[k]:
            continue
        xa = [R[REF][s]["test"]["acc"] for s in sorted(R[REF])]
        ya = [R[k][s]["test"]["acc"] for s in sorted(R[k])]
        xm = [R[REF][s]["test"]["macro_f1"] for s in sorted(R[REF])]
        ym = [R[k][s]["test"]["macro_f1"] for s in sorted(R[k])]
        ua, pa = mann_whitney_exact(xa, ya)
        um, pm = mann_whitney_exact(xm, ym)
        bt = sentence_bootstrap(test, [R[REF][s]["test_pred"] for s in sorted(R[REF])],
                                [R[k][s]["test_pred"] for s in sorted(R[k])], n=a.boot)
        tests["tests"][name(k)] = dict(mwu_acc=[ua, pa], mwu_mf1=[um, pm], boot=bt)
        T.append(f"| {name(k)} | {ua:g}/{len(xa) * len(ya)}, {pa:.3f} | {um:g}/{len(xm) * len(ym)}, {pm:.3f} | "
                 f"{bt['d_acc']:+.2f} [{bt['ci_acc'][0]:+.2f}, {bt['ci_acc'][1]:+.2f}] {bt['p_acc']:.3f} | "
                 f"{bt['d_mf1']:+.2f} [{bt['ci_mf1'][0]:+.2f}, {bt['ci_mf1'][1]:+.2f}] {bt['p_mf1']:.3f} |")

    # ---- how wrong are the errors: annotation score of the predicted sense, all seeds pooled
    T.append("\n## Error severity (share of errors by annotation score of the predicted sense, all seeds pooled)\n| system | errors | 80 | 60 | 40 | 20 | 1 | other |\n|---|---|---|---|---|---|---|---|")
    for k in keys:
        if k[2] != "grouped":
            continue
        c, n = Counter(), 0
        for r in R[k].values():
            for i, p in zip(r["test_iids"], r["test_pred"]):
                x = byid[i]
                if p != x["gold"]:
                    n += 1
                    sc = x["scores"][p]
                    c[sc if sc in (80, 60, 40, 20, 1) else "other"] += 1
        T.append(f"| {name(k)} | {n} | " + " | ".join(f"{100 * c[v] / max(1, n):.1f}" for v in (80, 60, 40, 20, 1, "other")) + " |")

    # ---- lemmas with most errors and top confusions of GACN-AraBERT
    err, occ, conf = Counter(), Counter(), Counter()
    for r in R[REF].values():
        for i, p in zip(r["test_iids"], r["test_pred"]):
            x = byid[i]
            occ[x["lemma"]] += 1
            if p != x["gold"]:
                err[x["lemma"]] += 1
                conf[(x["lemma"], x["gold"], p)] += 1
    ns = len(R[REF])
    T.append("\n## GACN-AraBERT: lemmas with most errors (mean per seed)\n| lemma | occurrences | errors | error rate |\n|---|---|---|---|")
    for lemma, e in err.most_common(15):
        T.append(f"| {lemma.replace('|', '/')} | {occ[lemma] // ns} | {e / ns:.1f} | {100 * e / occ[lemma]:.1f}% |")
    T.append("\n## GACN-AraBERT: most frequent confusions (lemma, gold idx -> predicted idx), summed over seeds\n")
    T += [f"- {lemma} {g}->{p}: {c}" for (lemma, g, p), c in conf.most_common(10)]

    # ---- agreement between seeds and majority vote
    P = [R[REF][s]["test_pred"] for s in sorted(R[REF])]
    dis = [100 * np.mean([u != v for u, v in zip(P[i], P[j])]) for i in range(len(P)) for j in range(i + 1, len(P))]
    vote = [Counter(col).most_common(1)[0][0] for col in zip(*P)]
    T.append(f"\nPairwise disagreement between GACN seeds: {min(dis):.1f} to {max(dis):.1f}%, "
             f"majority vote of {len(P)} seeds: {100 * np.mean([v == x['gold'] for v, x in zip(vote, test)]):.2f}\n")

    # ---- neural score + log training frequency of each candidate sense (beta chosen on dev, per run)
    freq = defaultdict(Counter)
    for x in inst:
        if part[x["iid"]] == "train":
            freq[x["lemma_id"]][x["cids"][x["gold"]]] += 1

    def with_prior(iids, scores, beta):
        out = []
        for i, sc in zip(iids, scores):
            x = byid[i]
            f = freq.get(x["lemma_id"], Counter())
            total = sum(f.values())
            prior = [math.log((f.get(c, 0) + 0.1) / (total + 0.1 * len(x["cids"]))) for c in x["cids"]]
            out.append(int(np.argmax([s + beta * p for s, p in zip(sc, prior)])))
        return out

    rows = []
    for k in keys:
        if k[2] != "grouped" or not R[k] or not all("dev_scores" in r for r in R[k].values()):
            continue
        accs, mf1s, betas = [], [], []
        for s in sorted(R[k]):
            r = R[k][s]
            dev = [byid[i] for i in r["dev_iids"]]
            beta = max(BETAS, key=lambda b: np.mean([p == x["gold"] for p, x in zip(with_prior(r["dev_iids"], r["dev_scores"], b), dev)]))
            m = metrics([byid[i] for i in r["test_iids"]], with_prior(r["test_iids"], r["test_scores"], beta), train_lemmas)
            accs.append(m["acc"])
            mf1s.append(m["macro_f1"])
            betas.append(beta)
        rows.append(f"| {name(k)} + prior | {mean_sd(accs)} | {mean_sd(mf1s)} | {betas} |")
    if rows:
        T.append("\n## Neural score + sense-frequency prior (beta chosen on dev)\n| system | acc | macro-F1 | beta per seed |\n|---|---|---|---|")
        T += rows

    # ---- leakage: instance-level against sentence-grouped split, same seeds
    inst_keys = [k for k in keys if k[2] == "instance"]
    if inst_keys:
        T.append("\n## Leakage: instance-level vs sentence-grouped split (same seeds)\n| system | instance split | grouped split | gap |\n|---|---|---|---|")
        for k in inst_keys:
            g = (k[0], k[1], "grouped")
            ss = sorted(set(R[k]) & set(R.get(g, {})))
            if ss:
                vi = np.mean([R[k][s]["test"]["acc"] for s in ss])
                vg = np.mean([R[g][s]["test"]["acc"] for s in ss])
                T.append(f"| {name(k)} (seeds {ss}) | {vi:.2f} | {vg:.2f} | {vi - vg:+.2f} |")

    open(f"{a.out}/results.md", "w", encoding="utf8").write("\n".join(T))
    json.dump(tests, open(f"{a.out}/tests.json", "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
