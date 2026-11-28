import json
import math
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from .data import SEEDS, load_split
from .features import Featurizer
from .metrics import metrics
from .models import build_model

EPOCHS = 6
EFFECTIVE_BATCH = 32


def job_list():
    """All runs of the paper, in the order they were scheduled."""
    J = []
    for s in SEEDS:
        for system, enc in [("gacn", "arabert"), ("concat", "arabert"), ("concat", "marbert"),
                            ("gacn", "marbert"), ("biencoder", "arabert")]:
            J.append((1, s, system, enc, "grouped"))
    for s in SEEDS[:3]:                       # leakage check on the instance-level split
        for system in ["gacn", "concat"]:
            J.append((2, s, system, "arabert", "instance"))
    for s in SEEDS[:3]:                       # ablation of the GACN heads
        for system in ["gacn-cnn", "gacn-lstm", "gacn-attn"]:
            J.append((3, s, system, "arabert", "grouped"))
    J.sort(key=lambda j: (j[0], j[1]))
    return [dict(name=f"{sy}__{en}__{sp}__s{s}", system=sy, enc=en, split=sp, seed=s) for _, s, sy, en, sp in J]


def run_job(job, out, device):
    """Train one system with one seed, keep the epoch with the best validation accuracy and save
    its test and validation predictions and scores to out/jobs/<name>.json."""
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])
    torch.cuda.manual_seed_all(job["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    inst = json.load(open(f"{out}/instances.json", encoding="utf8"))
    part = load_split(out, job["split"])
    P = {p: [x for x in inst if part[x["iid"]] == p] for p in ["train", "dev", "test"]}
    pair = job["system"] == "concat"
    fz = Featurizer(job["enc"])
    model = build_model(job["system"], job["enc"]).to(device)

    batch = 8 if pair else 16
    accum = EFFECTIVE_BATCH // batch
    enc_params = [p for n, p in model.named_parameters() if n.startswith("enc.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": 2e-5}, {"params": head_params, "lr": 1e-4}], weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(P["train"]) / EFFECTIVE_BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.cuda.amp.GradScaler()
    rng = random.Random(job["seed"])

    def scores_for(xs):
        b = fz.pairs(xs, device) if pair else fz.separate(xs, device)
        with torch.autocast("cuda", dtype=torch.float16):
            s = model(b)
        return s.float(), b["g_owner"]

    def predict(xs):
        model.eval()
        preds, all_scores = [], []
        step = 8 if pair else 32
        with torch.no_grad():
            for i in range(0, len(xs), step):
                chunk = xs[i:i + step]
                s, owner = scores_for(chunk)
                per = defaultdict(list)
                for v, j in zip(s.cpu().tolist(), owner.cpu().tolist()):
                    per[j].append(v)
                for j in range(len(chunk)):
                    preds.append(int(np.argmax(per[j])))
                    all_scores.append([round(v, 4) for v in per[j]])
        return preds, all_scores

    log, best, best_state, t0 = [], -1, None, time.time()
    for ep in range(EPOCHS):
        model.train()
        order = list(range(len(P["train"])))
        rng.shuffle(order)
        total, nb = 0.0, 0
        for bi, i in enumerate(range(0, len(order), batch)):
            xs = [P["train"][j] for j in order[i:i + batch]]
            s, owner = scores_for(xs)
            if pair:
                # concatenation: each (context, gloss) pair is a binary decision
                y = torch.tensor([float(k == x["gold"]) for x in xs for k in range(len(x["glosses"]))], device=device)
                loss = F.binary_cross_entropy_with_logits(s, y)
            else:
                # GACN and bi-encoder: softmax over the candidates of each instance
                K = max(len(x["glosses"]) for x in xs)
                M = torch.full((len(xs), K), -1e4, device=device)
                pos = torch.tensor([k for x in xs for k in range(len(x["glosses"]))], device=device)
                M[owner, pos] = s
                loss = F.cross_entropy(M, torch.tensor([x["gold"] for x in xs], device=device))
            scaler.scale(loss / accum).backward()
            total += loss.item()
            nb += 1
            if (bi + 1) % accum == 0 or i + batch >= len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        dev_pred, _ = predict(P["dev"])
        dev_acc = 100 * sum(p == x["gold"] for p, x in zip(dev_pred, P["dev"])) / len(P["dev"])
        log.append({"epoch": ep + 1, "train_loss": total / nb, "dev_acc": dev_acc, "elapsed_s": time.time() - t0})
        print(job["name"], log[-1], flush=True)
        if dev_acc > best:
            best = dev_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.time() - t0

    model.load_state_dict(best_state)
    t1 = time.time()
    test_pred, test_scores = predict(P["test"])
    infer_seconds = time.time() - t1
    dev_pred, dev_scores = predict(P["dev"])
    train_lemmas = {x["lemma_id"] for x in P["train"]}
    res = dict(job, log=log, best_dev_acc=best, train_seconds=train_seconds, test_infer_seconds=infer_seconds,
               n_params=sum(p.numel() for p in model.parameters()),
               test=metrics(P["test"], test_pred, train_lemmas), test_iids=[x["iid"] for x in P["test"]],
               test_pred=test_pred, test_scores=test_scores,
               dev_pred=dev_pred, dev_scores=dev_scores, dev_iids=[x["iid"] for x in P["dev"]])
    json.dump(res, open(f"{out}/jobs/{job['name']}.json", "w"))
    print("DONE", job["name"], {k: round(v, 2) for k, v in res["test"].items() if k in ("acc", "macro_f1")}, flush=True)
    del model
    torch.cuda.empty_cache()
