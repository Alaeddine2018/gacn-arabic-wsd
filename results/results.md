# Results

## Data
```
{
 "entries": 715,
 "sentence_ids": 708,
 "distinct_contexts": 708,
 "instances": 22924,
 "truncated_to_6": 7377,
 "gold_below_100": 2445,
 "gold_ties": 464,
 "grouped": {
  "train": 18315,
  "dev": 2442,
  "test": 2167,
  "test_context_in_train": 0,
  "test_unseen_lemma": 103,
  "test_K": {
   "2": 479,
   "3": 368,
   "4": 314,
   "5": 203,
   "6": 803
  }
 },
 "instance": {
  "train": 18339,
  "dev": 2292,
  "test": 2293,
  "test_context_in_train": 2293,
  "test_unseen_lemma": 110,
  "test_K": {
   "2": 501,
   "3": 386,
   "4": 356,
   "5": 200,
   "6": 850
  }
 }
}
```

Random (expected) accuracy: 28.38

first_sense: acc 47.49, macro_f1 38.40, acc_seen 48.16, acc_unseen 33.98, soft_acc80 55.75, acc_K2 59.92, acc_K3 45.92, acc_K4 45.86, acc_K5 21.18, acc_K6 48.07

mfs: acc 92.06, macro_f1 84.88, acc_seen 94.96, acc_unseen 33.98, soft_acc80 91.74, acc_K2 92.48, acc_K3 93.75, acc_K4 93.95, acc_K5 90.15, acc_K6 90.78


## Mean ± SD over seeds (test)
| system | split | n | acc | macro-F1 (senses) | seen | unseen | soft≥80 | K=6 | train min | infer s |
|---|---|---|---|---|---|---|---|---|---|---|
| biencoder-arabert | grouped | 5 | 94.39 ± 0.21 | 89.63 ± 0.56 | 95.86 ± 0.15 | 64.85 ± 4.25 | 94.60 ± 0.25 | 94.50 ± 0.39 | 37.6 | 18.3 |
| concat-arabert | grouped | 5 | 92.05 ± 0.19 | 86.09 ± 0.50 | 93.66 ± 0.23 | 59.81 ± 1.30 | 92.73 ± 0.11 | 91.66 ± 0.20 | 91.6 | 34.3 |
| concat-arabert | instance | 3 | 92.72 ± 0.35 | 87.03 ± 0.38 | 94.08 ± 0.24 | 65.76 ± 2.92 | 92.63 ± 0.31 | 91.45 ± 0.60 | 93.0 | 43.9 |
| concat-marbert | grouped | 5 | 93.03 ± 0.26 | 87.59 ± 0.58 | 94.53 ± 0.21 | 63.11 ± 2.57 | 93.20 ± 0.20 | 91.48 ± 0.24 | 94.8 | 35.7 |
| first_sense-- | grouped | 1 | 47.49 ± 0.00 | 38.40 ± 0.00 | 48.16 ± 0.00 | 33.98 ± 0.00 | 55.75 ± 0.00 | 48.07 ± 0.00 | 0.0 | 0.0 |
| gacn-arabert | grouped | 5 | 95.06 ± 0.31 | 90.30 ± 0.53 | 96.69 ± 0.32 | 62.52 ± 3.04 | 95.09 ± 0.24 | 95.17 ± 0.60 | 38.0 | 17.7 |
| gacn-arabert | instance | 3 | 95.20 ± 0.08 | 91.29 ± 0.14 | 96.47 ± 0.20 | 70.00 ± 2.41 | 94.81 ± 0.16 | 94.82 ± 0.24 | 39.8 | 27.7 |
| gacn-marbert | grouped | 5 | 94.42 ± 0.36 | 89.40 ± 0.46 | 96.07 ± 0.36 | 61.36 ± 1.27 | 94.32 ± 0.37 | 93.33 ± 0.56 | 40.3 | 18.8 |
| gacn-attn-arabert | grouped | 3 | 94.02 ± 0.07 | 88.53 ± 0.31 | 95.83 ± 0.05 | 57.61 ± 1.48 | 94.05 ± 0.20 | 94.15 ± 0.33 | 36.9 | 16.9 |
| gacn-cnn-arabert | grouped | 3 | 95.09 ± 0.30 | 90.60 ± 0.61 | 96.61 ± 0.13 | 64.72 ± 4.59 | 95.14 ± 0.21 | 95.06 ± 0.47 | 38.0 | 17.7 |
| gacn-lstm-arabert | grouped | 3 | 93.80 ± 0.19 | 88.21 ± 0.30 | 95.77 ± 0.25 | 54.37 ± 1.68 | 94.00 ± 0.08 | 93.98 ± 0.63 | 37.9 | 17.8 |
| mfs-- | grouped | 1 | 92.06 ± 0.00 | 84.88 ± 0.00 | 94.96 ± 0.00 | 33.98 ± 0.00 | 91.74 ± 0.00 | 90.78 ± 0.00 | 0.0 | 0.0 |

## Per seed: acc (macro-F1)
| system | 42 | 43 | 44 | 45 | 46 |
|---|---|---|---|---|---|
| biencoder-arabert grouped | 94.42 (89.40) | 94.55 (90.25) | 94.60 (89.86) | 94.09 (88.77) | 94.28 (89.85) |
| concat-arabert grouped | 92.16 (86.17) | 91.74 (85.28) | 92.20 (86.63) | 92.16 (86.04) | 92.02 (86.32) |
| concat-arabert instance | 92.72 (86.97) | 92.37 (86.68) | 93.07 (87.43) | n/a | n/a |
| concat-marbert grouped | 92.89 (87.47) | 92.89 (87.67) | 92.89 (86.93) | 93.49 (88.51) | 92.99 (87.37) |
| first_sense-- grouped | n/a | n/a | n/a | n/a | n/a |
| gacn-arabert grouped | 94.60 (89.41) | 94.97 (90.54) | 95.39 (90.60) | 95.29 (90.70) | 95.06 (90.27) |
| gacn-arabert instance | 95.25 (91.32) | 95.12 (91.14) | 95.25 (91.42) | n/a | n/a |
| gacn-marbert grouped | 94.28 (89.15) | 93.95 (88.93) | 94.28 (89.12) | 94.83 (89.91) | 94.74 (89.88) |
| gacn-attn-arabert grouped | 94.09 (88.89) | 93.95 (88.40) | 94.00 (88.31) | n/a | n/a |
| gacn-cnn-arabert grouped | 94.97 (90.08) | 95.43 (91.26) | 94.88 (90.46) | n/a | n/a |
| gacn-lstm-arabert grouped | 93.91 (88.37) | 93.59 (87.87) | 93.91 (88.39) | n/a | n/a |
| mfs-- grouped | n/a | n/a | n/a | n/a | n/a |

## GACN-AraBERT vs others (grouped split)
| other | MWU acc U, p | MWU mF1 U, p | Δacc [95% CI] p | ΔmF1 [95% CI] p |
|---|---|---|---|---|
| biencoder-arabert | 24.5/25, 0.008 | 22/25, 0.028 | +0.67 [+0.17, +1.22] 0.009 | +0.68 [+0.07, +1.49] 0.032 |
| concat-arabert | 25/25, 0.004 | 25/25, 0.004 | +3.01 [+2.13, +3.82] 0.000 | +4.22 [+3.03, +5.21] 0.000 |
| concat-marbert | 25/25, 0.004 | 25/25, 0.004 | +2.03 [+1.19, +2.94] 0.000 | +2.71 [+1.75, +4.11] 0.000 |
| first_sense-- | 5/5, 0.167 | 5/5, 0.167 | +47.58 [+45.27, +49.97] 0.000 | +51.90 [+50.35, +54.74] 0.000 |
| gacn-marbert | 23/25, 0.016 | 23/25, 0.016 | +0.65 [+0.08, +1.27] 0.028 | +0.90 [+0.07, +1.74] 0.034 |
| gacn-attn-arabert | 15/15, 0.018 | 15/15, 0.018 | +1.05 [+0.55, +1.63] 0.000 | +1.77 [+0.96, +2.47] 0.000 |
| gacn-cnn-arabert | 7.5/15, 0.518 | 7/15, 0.607 | -0.03 [-0.35, +0.27] 0.835 | -0.30 [-0.65, +0.18] 0.251 |
| gacn-lstm-arabert | 15/15, 0.018 | 15/15, 0.018 | +1.26 [+0.82, +1.74] 0.000 | +2.09 [+1.30, +2.63] 0.000 |
| mfs-- | 5/5, 0.167 | 5/5, 0.167 | +3.00 [+1.94, +4.16] 0.000 | +5.43 [+3.76, +6.69] 0.000 |

## Error severity (share of errors by annotation score of the predicted sense, all seeds pooled)
| system | errors | 80 | 60 | 40 | 20 | 1 | other |
|---|---|---|---|---|---|---|---|
| biencoder-arabert | 608 | 22.2 | 4.8 | 39.3 | 15.5 | 16.6 | 1.6 |
| concat-arabert | 861 | 21.4 | 7.0 | 34.7 | 15.6 | 20.4 | 0.9 |
| concat-marbert | 755 | 20.4 | 2.9 | 38.9 | 15.2 | 21.5 | 1.1 |
| first_sense-- | 1138 | 17.3 | 47.3 | 15.6 | 9.4 | 10.5 | 0.0 |
| gacn-arabert | 535 | 22.6 | 3.4 | 40.0 | 15.3 | 16.8 | 1.9 |
| gacn-marbert | 605 | 20.2 | 2.0 | 40.8 | 17.5 | 17.9 | 1.7 |
| gacn-attn-arabert | 389 | 20.1 | 4.4 | 41.1 | 17.0 | 15.9 | 1.5 |
| gacn-cnn-arabert | 319 | 23.8 | 4.1 | 38.6 | 15.7 | 16.0 | 1.9 |
| gacn-lstm-arabert | 403 | 19.9 | 6.0 | 36.5 | 18.4 | 17.9 | 1.5 |
| mfs-- | 172 | 12.8 | 18.6 | 30.2 | 17.4 | 20.9 | 0.0 |

## GACN-AraBERT: lemmas with most errors (mean per seed)
| lemma | occurrences | errors | error rate |
|---|---|---|---|
| مِنْ | 67 | 4.4 | 6.6% |
| إِلَى | 41 | 3.0 | 7.3% |
| إِعْفَاءٌ | 3 | 2.4 | 80.0% |
| اِسْتَخْدَمَ | 3 | 2.2 | 73.3% |
| مَنْظُورٌ | 2 | 2.0 | 100.0% |
| سَنَوِيٌّ | 2 | 2.0 | 100.0% |
| فِئَةٌ | 2 | 2.0 | 100.0% |
| عُمْرٌ2 / عُمُرٌ | 2 | 2.0 | 100.0% |
| قَرَارٌ | 5 | 2.0 | 40.0% |
| مُقَابِلٌ | 2 | 1.6 | 80.0% |
| مَا | 13 | 1.6 | 12.3% |
| أَخِيرٌ | 6 | 1.6 | 26.7% |
| إِزَالَةٌ | 2 | 1.4 | 70.0% |
| أَوْ | 11 | 1.2 | 10.9% |
| غَيْرُ | 7 | 1.2 | 17.1% |

## GACN-AraBERT: most frequent confusions (lemma, gold idx -> predicted idx), summed over seeds

- مِنْ 1->0: 13
- إِعْفَاءٌ 1->0: 12
- اِسْتَخْدَمَ 1->4: 11
- إِلَى 4->0: 10
- سَنَوِيٌّ 0->1: 10
- عُمْرٌ2 | عُمُرٌ 1->0: 10
- قَرَارٌ 3->5: 10
- فِئَةٌ 3->0: 9
- أَخِيرٌ 1->0: 8
- إِزَالَةٌ 0->1: 7

Pairwise disagreement between GACN seeds: 2.2 to 2.8%, majority vote of 5 seeds: 95.02


## Neural score + sense-frequency prior (beta chosen on dev)
| system | acc | macro-F1 | beta per seed |
|---|---|---|---|
| biencoder-arabert + prior | 95.29 ± 0.22 | 90.87 ± 0.58 | [1, 2, 2, 2, 2] |
| concat-arabert + prior | 94.16 ± 0.06 | 89.10 ± 0.26 | [2, 2, 2, 2, 2] |
| concat-marbert + prior | 93.59 ± 0.19 | 88.43 ± 0.24 | [2, 4, 8, 4, 4] |
| gacn-arabert + prior | 95.19 ± 0.35 | 90.52 ± 0.63 | [0, 0.5, 0.25, 0, 1] |
| gacn-marbert + prior | 94.44 ± 0.27 | 89.48 ± 0.43 | [0.25, 0.5, 0.5, 0.25, 0.5] |
| gacn-attn-arabert + prior | 94.65 ± 0.17 | 89.32 ± 0.23 | [1, 1, 1] |
| gacn-cnn-arabert + prior | 95.32 ± 0.40 | 91.08 ± 0.70 | [1, 1, 0] |
| gacn-lstm-arabert + prior | 94.62 ± 0.15 | 89.34 ± 0.38 | [0.5, 2, 0.5] |

## Leakage: instance-level vs sentence-grouped split (same seeds)
| system | instance split | grouped split | gap |
|---|---|---|---|
| concat-arabert (seeds [42, 43, 44]) | 92.72 | 92.03 | +0.68 |
| gacn-arabert (seeds [42, 43, 44]) | 95.20 | 94.99 | +0.22 |