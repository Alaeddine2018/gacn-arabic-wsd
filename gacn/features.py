import torch
from transformers import AutoTokenizer

from .data import ENCODERS


class Featurizer:
    """Turns instances into model inputs. Context, gloss and pair lengths are in sub-word tokens."""

    def __init__(self, encoder, context_len=128, gloss_len=64, pair_len=256):
        self.tok = AutoTokenizer.from_pretrained(ENCODERS[encoder], use_fast=True)
        self.lc, self.lg, self.lp = context_len, gloss_len, pair_len
        self.cache = {}

    def window(self, words, tpos, budget):
        """Largest window of words around the target that fits in the sub-word budget,
        grown one word at a time to the right and to the left."""
        lens = [max(1, len(self.tok.tokenize(w))) for w in words]
        lo, hi, total = tpos, tpos + 1, lens[tpos]
        while True:
            grown = False
            if hi < len(words) and total + lens[hi] <= budget:
                total += lens[hi]
                hi += 1
                grown = True
            if lo > 0 and total + lens[lo - 1] <= budget:
                lo -= 1
                total += lens[lo]
                grown = True
            if not grown:
                return lo, hi

    def context(self, x, budget):
        key = (x["iid"], budget)
        if key not in self.cache:
            lo, hi = self.window(x["words"], x["tpos"], budget)
            self.cache[key] = (x["words"][lo:hi], x["tpos"] - lo)
        return self.cache[key]

    def separate(self, xs, device):
        """Context and glosses encoded separately (GACN and bi-encoder)."""
        ctx, tix = zip(*[self.context(x, self.lc - 2) for x in xs])
        enc = self.tok(list(ctx), is_split_into_words=True, truncation=True, max_length=self.lc,
                       padding=True, return_tensors="pt")
        t_idx = [enc.word_ids(i).index(t) for i, t in enumerate(tix)]   # first sub-word of the target
        glosses = [g for x in xs for g in x["glosses"]]
        owner = [i for i, x in enumerate(xs) for _ in x["glosses"]]
        ge = self.tok(glosses, truncation=True, max_length=self.lg, padding=True, return_tensors="pt")
        return {"c_ids": enc["input_ids"].to(device), "c_mask": enc["attention_mask"].to(device),
                "t_idx": torch.tensor(t_idx, device=device),
                "g_ids": ge["input_ids"].to(device), "g_mask": ge["attention_mask"].to(device),
                "g_owner": torch.tensor(owner, device=device)}

    def pairs(self, xs, device):
        """Context with the target between quotes, paired with each gloss (concatenation)."""
        firsts, seconds, owner = [], [], []
        for i, x in enumerate(xs):
            w, t = self.context(x, self.lp - self.lg - 5)
            marked = " ".join(w[:t] + ['"', w[t], '"'] + w[t + 1:])
            for g in x["glosses"]:
                firsts.append(marked)
                seconds.append(g)
                owner.append(i)
        e = self.tok(firsts, seconds, truncation="only_second", max_length=self.lp, padding=True, return_tensors="pt")
        tt = e.get("token_type_ids")
        return {"p_ids": e["input_ids"].to(device), "p_mask": e["attention_mask"].to(device),
                "p_tt": (tt if tt is not None else torch.zeros_like(e["input_ids"])).to(device),
                "g_owner": torch.tensor(owner, device=device)}
