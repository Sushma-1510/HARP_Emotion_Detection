# HARP: Harm-Aware Response Policy for Emotion-Aware LLM Tutoring

Research code for *"Don't Guess How I Feel: Harm-Aware Response Selection Under Affect Uncertainty for LLM Tutors"* (working title).
Author: Venkata Sushma Perla, SRM University-AP.

**Idea:** detect a student's academic emotion from their text, calibrate the detector's confidence, then pick the tutoring strategy with the **lowest expected harm**, using a harm table measured from blind human ratings. If every strategy is risky, the tutor **asks** a short check-in question.

## Emotions and actions
- **7 emotions:** Bored, Confident, Confused, Curious, Frustrated, Anxious, Neutral (`src/harp_edu/labels.py`).
- **8 actions:** one matched strategy per emotion, plus `ask`. A safety filter (`src/harp_edu/safety.py`) runs first and never tutors crisis messages.

## Repository map
| Path | What |
|---|---|
| `src/harp_edu/labels.py` | Classes, GoEmotions mapping, strategy prompts |
| `src/harp_edu/data/build.py` | Builds train/val/test splits (GoEmotions, seed, AcadEmo-Text) |
| `src/harp_edu/models/` | TF-IDF baselines; BiLSTM, BERT-family and **Hybrid** models (PyTorch) |
| `src/harp_edu/eval/metrics.py` | Macro-F1, ECE, temperature scaling, Fleiss κ, Krippendorff α, bootstrap |
| `src/harp_edu/harp/policy.py` | **HARP** and all baselines (no-emotion, argmax, valence/MathBuddy-style, threshold, conformal, LLM self-report, oracle), risk–coverage |
| `src/harp_edu/harp/harm_table.py` | Harm table from ratings, bootstrap CIs, sensitivity perturbation |
| `src/harp_edu/harp/generate.py` | Reply generation, **blinded** rating sheets, rating collection |
| `src/harp_edu/llm/` | Gemini and OpenAI-compatible clients (cached), prompts |
| `scripts/` | One script per experiment step (below) |
| `tests/simulate_raters.py` | Simulated raters for pipeline testing only. **Never report these numbers.** |
| `docs/` | Annotation guideline, data-collection form, consent and ethics drafts |

## SOLO workflow (no helpers, no MOOCPosts): use this one
Real data is **CS1QA** (Lee et al., NAACL 2022; MIT licence), 2,774 real student questions. You are the single human annotator and rater. LLM annotators and an LLM judge panel do the rest, validated against your blind labels. The full day-by-day plan with every command is in the **HARP Project Guide** page.
```bash
pip install -r requirements.txt
python scripts/get_data.py                     # GoEmotions + CS1QA (skip if data/raw already filled)
python scripts/build_data.py
python scripts/cs1qa_sample.py --n 300
python scripts/annotate.py llm   --csv data/raw/cs1qa/cs1qa_sample.csv --provider gemini
python scripts/annotate.py llm   --csv data/raw/cs1qa/cs1qa_sample.csv --provider openai_compat
python scripts/annotate.py sheet --csv data/raw/cs1qa/cs1qa_sample.csv          # YOU label 300
python scripts/annotate.py merge --csv data/raw/cs1qa/cs1qa_sample.csv --out data/raw/cs1qa/cs1qa_annotated.csv
python scripts/build_data.py --real-test data/raw/cs1qa/cs1qa_annotated.csv
python scripts/e2_build_harm_items.py --source data/processed/test_syn.csv --per-class 10 \
       --setb-source data/processed/test_real.csv --max-b 150 --dry-run            # fixes sets A and B
# Colab: train detectors with --extra-eval setA=results/e2/setA_messages.csv setB=results/e2/setB_messages.csv
python scripts/synthetic_validation.py make --n 105 --annotators author          # YOU label 105, then: score
python scripts/run_llm_classifier.py --provider gemini --split test_real --shots 0   # also --shots 5, and test_syn
python scripts/e2_build_harm_items.py --source data/processed/test_syn.csv --per-class 10 \
       --setb-source data/processed/test_real.csv --max-b 150 --providers gemini --raters none
python scripts/llm_judge.py judge --replies results/e2/replies.csv --provider openai_compat
python scripts/llm_judge.py judge --replies results/e2/replies.csv --provider gemini
python scripts/llm_judge.py human-sheet --replies results/e2/replies.csv --n 120   # YOU rate 120
python scripts/llm_judge.py validate --replies results/e2/replies.csv
python scripts/fit_harm_table.py --ratings results/e2/ratings_llm.csv
python scripts/e3_policies.py plan --detector results/e1/<best_model_dir>
python scripts/e3_policies.py generate --providers gemini --raters none
python scripts/llm_judge.py judge --replies results/e3/replies.csv --provider openai_compat
python scripts/llm_judge.py judge --replies results/e3/replies.csv --provider gemini
python scripts/e3_policies.py score --ratings results/e3/ratings_llm.csv
python scripts/sensitivity.py --detector results/e1/<best_model_dir>
```

## Experiment workflow (original, with human helpers)
```bash
pip install -r requirements.txt

# 0. Data (add --academo once the real student data is annotated)
python scripts/build_data.py [--academo data/raw/academo_annotated.csv]

# 1. Fix message sets A (harm table) and B (policy evaluation), drawn from real student text
python scripts/e2_build_harm_items.py --source data/processed/test_real.csv --per-class 15 --dry-run

# 2. E1 detection (CPU baselines, then GPU models on Colab; 5 seeds each)
python scripts/run_e1_classical.py --extra-eval setA=results/e2/setA_messages.csv setB=results/e2/setB_messages.csv
python scripts/train_neural.py --model hybrid --pretrained bert-base-uncased --seed 1 \
       --extra-eval setA=results/e2/setA_messages.csv setB=results/e2/setB_messages.csv
python scripts/run_llm_classifier.py --provider gemini --split test_real --shots 0   # and --shots 5

# 3. E2 harm table: generate replies for every action, rate blind, fit C
export GEMINI_API_KEY=...            # plus OPENAI_COMPAT_* for the open model
python scripts/e2_build_harm_items.py --source data/processed/test_real.csv --per-class 15 \
       --providers gemini openai_compat --raters r1 r2 r3
#   → raters fill results/e2/rating_sheets/rating_sheet_r*.xlsx
python scripts/fit_harm_table.py

# 4. E3 policies on set B
python scripts/e3_policies.py plan --detector results/e1/hybrid_bert-base-uncased_s1
python scripts/e3_policies.py generate --providers gemini openai_compat
#   → raters fill results/e3/rating_sheets
python scripts/e3_policies.py score
```

## Rules that protect the paper
1. **The test set is real student text only.** Synthetic or paraphrased text is allowed in training only.
2. **Set A builds the harm table; set B evaluates policies.** They never overlap.
3. Temperature, conformal threshold and HARP's ask cost are tuned on **validation** data only.
4. Raters never see the condition, model or detected emotion. `KEY_do_not_share.csv` stays with you.
5. Report HARP at a **fixed coverage** (e.g. 80% answered without asking) and show the full risk–coverage curve.
6. Use **calibrated detector probabilities**, never the LLM's self-reported confidence, as HARP's input.

## Data sources
See `docs/06_data_card.md`. **AcadEmo-Syn** (700 AI-written academic sentences) must be validated with `scripts/synthetic_validation.py` and disclosed as synthetic. The primary real test set is an annotated subset of Stanford MOOCPosts.

## Preliminary result (GoEmotions + 250 seed sentences, TF-IDF + LR)
| Test set | Macro-F1 |
|---|---|
| GoEmotions test (Reddit) | 0.59 |
| Seed academic sentences | 0.39 |

The domain gap motivates collecting real student text (AcadEmo-Text).
| AcadEmo-Syn test (synthetic, n=174) | 0.62 |

## License

Copyright (c) 2026 Venkata Sushma Perla. All rights reserved.

This repository and its contents are proprietary. Unauthorized copying, modification,
distribution, publication, or use of this work, in whole or in part, is prohibited
without prior written permission from the copyright holder.
