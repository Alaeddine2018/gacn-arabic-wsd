# GACN: gloss aware cross attention for Arabic word sense disambiguation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24634559.svg)](https://doi.org/10.5281/zenodo.24634559)

Code, splits and results for the paper

> M. A. Abderrahim. *Gloss-Aware Cross-Attention for Arabic Word Sense Disambiguation:
> A Leakage-Free, Multi-Seed Evaluation on SALMA*. Submitted to KSII Transactions on Internet
> and Information Systems.

In GACN, the contextual vector of the target word attends over each candidate gloss. A CNN and a
BiLSTM then read the token-level interaction between the target and the gloss, and an MLP gives
one score per candidate. We compare it with context and gloss concatenation (the ArabGlossBERT
recipe), a gloss bi-encoder, the most frequent sense heuristic and a zero-shot LLM.

Every content token of a SALMA sentence is an annotation target, so a split by instance puts the
context of every test instance in the training data. We therefore split by sentence: all targets
of a sentence go to the same part.

## Main results

Sentence-grouped test set (2,167 instances), mean ± SD over five seeds:

| System | Accuracy | Macro-F1 over senses |
|---|---|---|
| GACN, AraBERT | 95.06 ± 0.31 | 90.30 ± 0.53 |
| GACN, MARBERT | 94.42 ± 0.36 | 89.40 ± 0.46 |
| Bi-encoder, AraBERT | 94.39 ± 0.21 | 89.63 ± 0.56 |
| Concatenation, MARBERT | 93.03 ± 0.26 | 87.59 ± 0.58 |
| Concatenation, AraBERT | 92.05 ± 0.19 | 86.09 ± 0.50 |
| Most frequent sense | 92.06 | 84.88 |
| Qwen2.5 7B, zero shot | 65.44 | 69.18 |

The full tables, significance tests, ablation and leakage check are in `results/results.md`.

## Layout

```
gacn/
  data.py        reading SALMA, instances, sentence-grouped and instance-level splits
  baselines.py   first sense and most frequent sense
  metrics.py     accuracy, macro-F1 over senses, seen and unseen lemmas, soft accuracy
  models.py      GACN (and its ablations), bi-encoder, concatenation
  features.py    context windows and model inputs
  train.py       the list of runs and the training of one run
  stats.py       exact Mann-Whitney test and sentence bootstrap
scripts/
  prepare.py         instances, splits and heuristic baselines
  train.py           runs the jobs, one process per GPU
  llm_baseline.py    zero-shot Qwen2.5 7B
  analyse.py         results.md and tests.json
  extra_analysis.py  part of speech, function words, tie-aware accuracy and other checks
results/
  jobs/              one file per run: training log, test and validation predictions and scores
  split_*.json       partition of every instance
  results.md, tests.json, extra_analysis.txt
```

## Data

SALMA is not included. Download it from https://sina.birzeit.edu/salma/ and pass the folder that
contains `SALMA_SingleWord_Annotations.json`.

## Running

```bash
pip install -r requirements.txt

python scripts/prepare.py --salma SALMA/ --out out

# two GPUs: start one process per GPU, they share the job list
python scripts/train.py --out out --gpu 0 &
python scripts/train.py --out out --gpu 1

python scripts/llm_baseline.py --out out
python scripts/analyse.py --out out --boot 5000
python scripts/extra_analysis.py --out out
```

We trained on Kaggle with two NVIDIA T4 GPUs, in several sessions. A run whose result is already
in `out/jobs` is skipped, so you can copy earlier results there and continue. `--only` limits a
session to some jobs, for example `--only gacn__arabert__grouped__,concat__arabert__grouped__`.

To check the tables without training, run `prepare.py` and then copy `results/jobs` into
`out/jobs` before `analyse.py`. `prepare.py` rebuilds exactly the instances and splits we used,
and `analyse.py` then gives the numbers of `results/results.md`. The prediction file of the
zero-shot LLM is not in this repository; its scores are in `results/llm_qwen_summary.json`.

## Settings

All trained systems: six epochs, effective batch 32, AdamW with learning rate 2e-5 for the
encoder and 1e-4 for the other layers, linear warmup over 10% of the steps, mixed precision,
the epoch with the best validation accuracy kept. Contexts are cut to 128 sub-words around the
target, glosses to 64, and concatenated pairs to 256. Instances with more than six candidate
senses keep the gold sense and five others drawn at random.

## License

Code: MIT. SALMA keeps its own license.
