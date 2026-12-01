# Data card: sources and how to describe them in the paper

| Source | Size | Real or synthetic | Used for | How to describe it in the paper |
|---|---|---|---|---|
| GoEmotions (Demszky et al., 2020), mapped to 7 classes | ~10k train | Real (Reddit, general domain) | Training (+ general-domain test) | "General-domain emotion data, relabelled" |
| Seed sentences (author-written) | 250 | Author-written | Train / val / small test | "Author-curated seed examples" |
| **AcadEmo-Syn** (`data/raw/synthetic/`) | 700 (100 per class) | **Synthetic: written by an AI model (Claude), reviewed by the author** | Train / val / **test_syn** (in-domain synthetic test) | "LLM-generated academic sentences, human-validated (agreement X%, κ = Y)". **Never call this student data.** |
| **CS1QA** (Lee et al., NAACL 2022, MIT licence): 300 sampled student questions, labelled by the author + 2 LLM annotators | 300 | **Real student questions** (intro programming course; mostly Korean, machine-translated to English by the dataset authors) | **Primary real test**; E3 set B (150) | "Real student help-seeking questions (CS1QA), annotated for 7 academic emotions by one human annotator and two LLM annotators (κ reported)" |
| Stanford MOOCPosts subset (NOT AVAILABLE, not used) (Agrawal et al., 2015), annotated by 3 annotators | 400–600 | **Real student forum posts** | **Primary real test**, sets A/B for E2/E3 | "Real MOOC forum posts, annotated for 7 academic emotions" |

## Required steps before submission
1. **Validate AcadEmo-Syn:** `python scripts/synthetic_validation.py make`. Three annotators label 210 sentences without seeing the intended labels. Report agreement and κ, then drop or relabel sentences where the majority disagrees.
2. **Request MOOCPosts access now.** It is the only real student text you will have. If it doesn't arrive in time, state clearly in the paper that all academic-domain evaluation is on synthetic data, and weaken the claims accordingly.
3. **Acknowledge in the paper:** "Synthetic sentences were generated with an LLM (Claude) and validated by human annotators." Most venues require AI-use disclosure; check your venue's policy.

## Solo-researcher disclosure (write this in the paper)
- One human annotator (the author) plus 2 LLM annotators produced the CS1QA labels. Report Cohen's κ (human vs each LLM) and Fleiss' κ.
- Reply quality was rated by an **LLM judge panel** (2 different models, blind to condition). It was validated against the author's blind ratings on 120 replies (Krippendorff's α, κ on "harmful").
- **Limitations to state:** a single human rater; LLM judges may share biases with the LLM generator; CS1QA is translated and limited to programming, and has few Bored or Confident messages, so those classes are evaluated mainly on synthetic data.
