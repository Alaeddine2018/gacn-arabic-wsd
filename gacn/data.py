import glob
import html
import json
import os
import random
import re

KMAX = 6                    # at most six candidate senses per instance
SEEDS = [42, 43, 44, 45, 46]
ENCODERS = {"arabert": "aubmindlab/bert-base-arabertv02", "marbert": "UBC-NLP/MARBERT"}


def clean_gloss(g):
    return re.sub(r"\s+", " ", html.unescape(g or "")).strip()


def load_instances(salma_dir):
    """One instance per token with at least two candidate senses.

    The gold sense is the candidate with the highest score (the first one on ties). When a token
    has more than KMAX candidates we keep the gold sense and KMAX - 1 others drawn at random, in
    inventory order, so the position of the gold sense says nothing about it.
    """
    path = glob.glob(os.path.join(salma_dir, "**", "SALMA_SingleWord_Annotations.json"), recursive=True)[0]
    data = json.load(open(path, encoding="utf8"))
    out, n_truncated = [], 0
    for e, s in enumerate(data):
        words = [t["token"] for t in s["tokens"]]
        ctx = " ".join(words)
        for t in s["tokens"]:
            cs = t.get("concepts") or []
            if len(cs) < 2:
                continue
            scores = [c["score"] for c in cs]
            gold = max(range(len(cs)), key=lambda i: (scores[i], -i))
            keep = list(range(len(cs)))
            if len(cs) > KMAX:
                n_truncated += 1
                rng = random.Random(f"{s['sentence_id']}-{t['word_position']}")
                others = rng.sample([i for i in keep if i != gold], KMAX - 1)
                keep = sorted(others + [gold])
            out.append({
                "iid": len(out), "sid": s["sentence_id"], "entry": e, "ctx": ctx, "words": words,
                "tpos": t["word_position"] - 1, "token": t["token"], "lemma_id": str(t["lemma_id"]),
                "lemma": t["lemma"], "pos": t["pos"],
                "cids": [str(cs[i]["concept_id"]) for i in keep],
                "glosses": [clean_gloss(cs[i]["gloss"]) for i in keep],
                "scores": [cs[i]["score"] for i in keep],
                "gold": keep.index(gold), "k_orig": len(cs),
                "n_ties": sum(1 for x in scores if x == scores[gold]),
            })
    for x in out:
        assert x["words"][x["tpos"]] == x["token"], (x["sid"], x["tpos"])
    return out, n_truncated, len(data)


def split_sentence_grouped(inst, seed=42):
    """80/10/10 by sentence text, so all targets of a sentence (and identical sentences) share a part."""
    keys = sorted({x["ctx"] for x in inst})
    random.Random(seed).shuffle(keys)
    n = len(keys)
    a, b = int(0.8 * n), int(0.9 * n)
    part = {k: "train" for k in keys[:a]}
    part.update({k: "dev" for k in keys[a:b]})
    part.update({k: "test" for k in keys[b:]})
    return {x["iid"]: part[x["ctx"]] for x in inst}


def split_instance_level(inst, seed=42):
    """80/10/10 by instance, as in earlier work. The context of a test target is then seen in training."""
    ids = [x["iid"] for x in inst]
    random.Random(seed).shuffle(ids)
    n = len(ids)
    a, b = int(0.8 * n), int(0.9 * n)
    part = {i: "train" for i in ids[:a]}
    part.update({i: "dev" for i in ids[a:b]})
    part.update({i: "test" for i in ids[b:]})
    return part


def load_split(out, name):
    return {int(k): v for k, v in json.load(open(f"{out}/split_{name}.json")).items()}
