"""Zero-shot baseline with Qwen2.5-7B-Instruct.

The model sees the sentence, the target word and the numbered glosses (in Arabic), and the
prediction is the option number with the highest next-token probability.

    python scripts/llm_baseline.py --out out
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gacn.data import KMAX, load_split
from gacn.metrics import metrics

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    inst = json.load(open(f"{a.out}/instances.json", encoding="utf8"))
    part = load_split(a.out, "grouped")
    test = [x for x in inst if part[x["iid"]] == "test"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto").eval()
    digits = [tok.encode(str(i + 1), add_special_tokens=False)[0] for i in range(KMAX)]

    preds = []
    for n, x in enumerate(test):
        options = "\n".join(f"{i + 1}. {g[:300]}" for i, g in enumerate(x["glosses"]))
        msg = (f"الجملة: {' '.join(x['words'])}\nالكلمة: {x['token']}\n"
               f"ما معنى هذه الكلمة في الجملة؟ اختر رقم التعريف المناسب فقط.\n{options}\nالجواب:")
        text = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0, -1]
        preds.append(int(torch.argmax(logits[digits[:len(x["glosses"])]])))
        if n % 200 == 0:
            print(n, flush=True)

    train_lemmas = {x["lemma_id"] for x in inst if part[x["iid"]] == "train"}
    res = {"system": "llm-qwen2.5-7b", "enc": "zero-shot", "split": "grouped", "seed": 0,
           "test": metrics(test, preds, train_lemmas), "test_iids": [x["iid"] for x in test], "test_pred": preds}
    json.dump(res, open(f"{a.out}/llm_qwen.json", "w"))
    print(res["test"])


if __name__ == "__main__":
    main()
