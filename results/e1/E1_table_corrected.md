# E1 results (21 Nov 2026): 3 seeds, mean ± std macro-F1
Recomputed from the Colab log, with macro-F1 averaged over classes present in each test set (corrected metric).

| Model | val | test_syn (synthetic academic, n=174) | test_seed (author-written, n=50) | test_go (GoEmotions, n=1364) | ECE test_syn raw → T-scaled |
|---|---|---|---|---|---|
| **RoBERTa-base** | 0.706 ± 0.008 | **0.901 ± 0.012** | **0.847 ± 0.027** | 0.651 ± 0.003 | 0.097 → 0.128 |
| BERT-base | 0.679 ± 0.012 | 0.836 ± 0.008 | 0.799 ± 0.057 | 0.652 ± 0.009 | 0.090 → 0.120 |
| DistilBERT | 0.678 ± 0.005 | 0.816 ± 0.010 | 0.761 ± 0.001 | 0.632 ± 0.006 | 0.105 → 0.114 |
| Hybrid (BERT + BiLSTM-Att) | 0.679 ± 0.007 | 0.796 ± 0.023 | 0.781 ± 0.011 | 0.636 ± 0.017 | 0.097 → 0.085 |
| BiLSTM-Att | 0.575 ± 0.002 | 0.503 ± 0.029 | 0.549 ± 0.032 | 0.559 ± 0.004 | 0.065 → 0.094 |
| TF-IDF + LR (1 run) | — | 0.62 | 0.39 | 0.59 | — |

Notes:
- RoBERTa is the best detector, so use it for E3.
- The Hybrid does NOT beat plain BERT. Report this honestly; the detector architecture is not the paper's contribution.
- Temperature fitted on the full val set (mostly GoEmotions) makes test_syn calibration WORSE (domain shift). Fix: fit T on academic val rows only (`fit_temperature_in_domain`, now used in E3 and sensitivity). This is itself a small finding for the paper.
