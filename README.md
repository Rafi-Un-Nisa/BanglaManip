# BanglaManip: Context-Aware Manipulation Detection in Bangla Conversations

**Authors:** Rafi Unnecha, Tasnia Amin Samia, Hrishika Dhar Tisha, Antu Chowdhury  
**Affiliation:** Department of Computer Science and Engineering, East Delta University, Chattogram, Bangladesh  
**Status:** Phases 0 – 6 Complete (`1,293` Conversations / `7,910` Labeled Turns) — Overleaf LaTeX Package & Viva Guide Ready

---

## 1. Overview

**BanglaManip** is an audited, source-aware benchmark and two-level detection framework for identifying observable manipulative patterns in multi-turn written Bangla dialogues:

1. **Conversation-Level Detection (`conversation`):** Predicts whether an entire dialogue contains manipulation (`YES` / `NO`).
2. **Turn Target-only (`turn_target`, Causal):** Classifies an isolated utterance without future replies (suited for real-time filtering).
3. **Turn+RetroContext (`turn_target_context`, Retrospective):** Classifies an utterance alongside its surrounding conversation context using target-preserving pair truncation (suited for offline auditing).
4. **End-to-End Gated Pipeline (`turn_e2e`):** Gates Stage-2 `Turn+RetroContext` predictions using **predicted** Stage-1 conversation labels (never ground-truth labels).

---

## 2. Repository Structure (`Research/`)

> **Note:** Legacy `400`-conversation baseline files in the parent directory remain untouched as historical reference. All expanded `1,293`-conversation deliverables live cleanly inside `Research/`.

| Folder | Key Files & Artifacts | Provenance |
| --- | --- | --- |
| [`01_Dataset/`](01_Dataset/) | `BanglaManip_Dataset_New_Original.xlsx` (raw original), `banglamanip_1293_conversations_clean.csv` (`1,293` convs), `banglamanip_1293_turns_all.csv` (`8,376` parsed turns), `banglamanip_1293_turns_labeled.csv` (`7,910` labeled turns) | Original + Cleaned (Phase 1) |
| [`02_Data_Audit/`](02_Data_Audit/) | `audit_script.py`, `audit_issues.csv`, `dataset_audit_report.md`, `run_final_verification_audit.py` | Phase 0 & Pre-Phase 5 Audit |
| [`03_Preprocessing/`](03_Preprocessing/) | `clean_and_split.py`, `cleaning_log.csv` (`117` fixes), [`split_summary.md`](03_Preprocessing/split_summary.md) | Phase 1 |
| [`04_Experiments/`](04_Experiments/) | `metrics_utils.py`, `01_tfidf_baseline.py`, `02_frozen_banglabert_baselines.py`, `03_kaggle_banglabert_finetune_1293.ipynb`, `04_evaluate_and_visualize_1293.py` | Phases 2–4 |
| [`05_Results/`](05_Results/) | [`consolidated_comparison_1293.csv`](05_Results/consolidated_comparison_1293.csv), [`historical_400_vs_expanded_1293.csv`](05_Results/historical_400_vs_expanded_1293.csv), [`error_analysis_1293.md`](05_Results/error_analysis_1293.md), baseline/fine-tuning CSVs, saved models & embeddings | Phases 2–4 |
| [`06_Visualizations/`](06_Visualizations/) | `model_comparison_macro_f1_1293.png`, `loss_and_f1_curves_1293.png`, `confusion_matrices_1293.png`, `dev_vs_test_generalization_1293.png` | Phase 4 |
| [`07_Paper/`](07_Paper/) | [`main.tex`](07_Paper/main.tex), [`custom.bib`](07_Paper/custom.bib), `IEEEtran.cls`, `figures/*.png`, [`final_research_audit_report.md`](07_Paper/final_research_audit_report.md), [`README.md`](07_Paper/README.md) *(compile `BanglaManip_1293_Overleaf.zip` on Overleaf)* | Phase 5 |
| [`08_Viva_Preparation/`](08_Viva_Preparation/) | [`01_Concept_Guide_Simple_English.md`](08_Viva_Preparation/01_Concept_Guide_Simple_English.md), [`02_Viva_35_Questions_and_Honest_Answers.md`](08_Viva_Preparation/02_Viva_35_Questions_and_Honest_Answers.md), [`03_Presentation_Script_and_Cheat_Sheet.md`](08_Viva_Preparation/03_Presentation_Script_and_Cheat_Sheet.md) | Phase 6 |

---

## 3. Dataset & Source-Aware Split Summary

- **Total Corpus:** `1,293` unique Bangla dialogues (`795` YES / `498` NO), `8,376` parsed turns (`4–26` turns/dialogue; `1,149` 2-speaker, `125` 3-speaker, `17` 4-speaker, `2` 5-speaker).
- **Uncertain Turns:** `466` uncertain turns (`425` dialogues) are excluded from supervised turn targets (`7,910` labeled turns remain: `2,162` manipulative / `5,748` non-manipulative) while kept inside conversation context.
- **Disjoint Named-Source Splits (`70 / 15 / 15`):**
  - **Train:** `895` convs (`533` YES / `362` NO; `5,574` labeled turns) — *Judwaa/02*, *Badla*, *Dar-e-Nijaat*, *Aitraaz* + stratified broad sources (`280`).
  - **Dev:** `212` convs (`140` YES / `72` NO; `1,233` labeled turns) — completely unseen *Drishyam*, *Gone Girl*, *Dangal* + broad sources (`60`).
  - **Test:** `186` convs (`122` YES / `64` NO; `1,103` labeled turns) — completely unseen *Darlings*, *Haseen Dillruba*, *Andhadhun* + broad sources (`60`).

---

## 4. Expanded Benchmark Results (`1,293` Convs / `7,910` Labeled Turns)

Class convention: `0 = Non-Manipulative / NO`, `1 = Manipulative / YES`. All tuning and checkpoint selection used `dev` Macro-F1 only.

| Task | Model | Dev Macro-F1 | Test Accuracy | Test Macro-F1 | Test `(TN, FP, FN, TP)` |
| --- | --- | :---: | :---: | :---: | --- |
| Conversation | TF-IDF + LR (`C=1.0`) | `0.6720` | `73.66%` | `0.7202` | `(46, 18, 31, 91)` |
| Conversation | **Frozen BanglaBERT + LR (`C=0.01`)** | **`0.7305`** | **`80.11%`** | **`0.7788`** | **`(45, 19, 18, 104)`** |
| Conversation | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.7305` | `79.03%` | `0.7702` | `(46, 18, 21, 101)` |
| Conversation | Fine-Tuned BanglaBERT (`ep=4`) | `0.7247` | `77.42%` | `0.7534` | `(45, 19, 23, 99)` |
| Turn Target-only | TF-IDF + LR (`C=1.0`) | `0.6876` | `71.71%` | `0.6844` | `(573, 168, 144, 218)` |
| Turn Target-only | Frozen BanglaBERT + LR (`C=0.01`) | `0.7078` | `74.16%` | `0.7262` | `(540, 201, 84, 278)` |
| Turn Target-only | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.7050` | `73.62%` | `0.7216` | `(532, 209, 82, 280)` |
| Turn Target-only | **Fine-Tuned BanglaBERT (`ep=2`)** | **`0.7355`** | **`78.33%`** | **`0.7642`** | **`(589, 152, 87, 275)`** |
| Turn+RetroContext | TF-IDF + LR (`C=1.0`) | `0.6893` | `73.89%` | `0.6939` | `(619, 122, 166, 196)` |
| Turn+RetroContext | Frozen BanglaBERT + LR (`C=0.01`) | `0.7261` | `74.71%` | `0.7319` | `(543, 198, 81, 281)` |
| Turn+RetroContext | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.7270` | `73.35%` | `0.7206` | `(523, 218, 76, 286)` |
| Turn+RetroContext | **Fine-Tuned BanglaBERT (`ep=2`)** | **`0.7394`** | **`77.97%`** | **`0.7467`** | **`(629, 112, 131, 231)`** |
| Turn E2E Gated | TF-IDF + LR (Pred. Gate) | `0.6838` | `74.61%` | `0.6924` | `(642, 99, 181, 181)` |
| Turn E2E Gated | **Frozen BanglaBERT + LR (`C=0.01`, Pred. Gate)** | `0.7238` | `77.88%` | **`0.7542`** | **`(604, 137, 107, 255)`** |
| Turn E2E Gated | Frozen BanglaBERT + `LinearSVC` (`C=0.001`, Pred. Gate) | `0.7254` | `76.88%` | `0.7436` | `(597, 144, 111, 251)` |
| Turn E2E Gated | Fine-Tuned BanglaBERT (`ep=4+2`, Pred. Gate) | **`0.7324`** | **`78.60%`** | `0.7435` | `(658, 83, 153, 209)` |
| Turn E2E Gated | Hybrid E2E (Frozen LR Gate + FT Context `ep=2`) | `0.7232` | `78.51%` | `0.7427` | `(657, 84, 153, 209)` |

### Historical `400`-Conversation Reference (Different Split Conditions)

| Experiment | Historical Best Model (`400` Convs) | Historical Test Macro-F1 |
| --- | --- | :---: |
| Conversation-level | Frozen BanglaBERT + Logistic Regression | `1.0000` (`0.9859 ± 0.0132` 5-fold CV) |
| Turn Target-only *(Causal)* | Fine-tuned `csebuetnlp/banglabert` | `0.9289` (`94.56%` acc) |
| Turn+RetroContext *(Retrospective)* | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.9125` |
| Turn E2E Gated *(Retrospective)* | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.9236` (`94.04%` acc) |

*Note:* The expanded `1,293`-conversation evaluation holds out completely unseen movie scripts across `dev` and `test`; therefore, absolute scores from the historical `400`-dialogue split are not directly comparable to the expanded benchmark.

---

## 5. Key Findings

1. **Deployment-Dependent Complementarity:** **Fine-Tuned BanglaBERT** leads turn-level classification (`0.7642` Target-only; `0.7467` `Turn+RetroContext`), outperforming frozen baselines (`0.7319` Frozen+LR, `0.7206` Frozen+`LinearSVC`) within the expanded source-grouped setting. For `Turn+RetroContext`, `dev` (`0.7394`) and `test` (`0.7467`) Macro-F1 are similar, with test slightly higher (`+0.0073`). Conversely, **Frozen BanglaBERT + LR** leads Conversation screening (`0.7788`) and predicted-gate E2E localization (`0.7542`).
2. **Overfitting Prevention via Dev Checkpointing:** Turn fine-tuning `dev_loss` climbed sharply after Epoch 2 (`1.016` Target-only; `1.232` `Turn+RetroContext` at Epoch 4), confirming why dev-only checkpoint selection (`ep=2`) was essential.
3. **Predicted-Gate Trade-Off:** Stage-1 gating cuts false positives (`112 → 83` Fine-Tuned; `198 → 137` Frozen+LR) but propagates Stage-1 misses (`fn=23` Fine-Tuned; `fn=18` Frozen+LR) as Stage-2 false negatives. Oracle ground-truth gating (`0.8069`) is never reported as deployable E2E performance.
4. **Domain Shift Across Unseen Movie Scripts:** Held-out movies (*Darlings*, *Haseen Dillruba*, *Andhadhun*; `67.7%` of test convs / `62.5%` of test turns) yielded `0.575–0.785` Macro-F1 and generated `88.5%–97.6%` of test errors, highlighting cross-domain style shift.

---

## 6. How to Reproduce

```bash
# 1. Audit raw Excel dataset (Phases 0 & Pre-Phase 5)
python Research/02_Data_Audit/audit_script.py
python Research/03_Preprocessing/clean_and_split.py

# 2. Run CPU baselines (TF-IDF + Frozen csebuetnlp/banglabert LR / LinearSVC)
python Research/04_Experiments/01_tfidf_baseline.py
python Research/04_Experiments/02_frozen_banglabert_baselines.py

# 3. Run GPU fine-tuning on Kaggle T4 (upload clean CSVs + notebook)
#    Research/04_Experiments/03_kaggle_banglabert_finetune_1293.ipynb
#    Extract outputs into Research/05_Results/

# 4. Consolidate results, error analysis, 300-DPI figures & 8-check audit
python Research/04_Experiments/04_evaluate_and_visualize_1293.py
python Research/02_Data_Audit/run_final_verification_audit.py
```

For the IEEE manuscript, upload `Research/07_Paper/BanglaManip_1293_Overleaf.zip` (or the contents of `Research/07_Paper/`) to Overleaf with **Compiler = `pdfLaTeX`** and **Main document = `main.tex`**. *(Note: `.gitignore` ignores `*.zip`; `main.tex`, `custom.bib`, `IEEEtran.cls`, and `figures/*.png` are tracked directly for Git.)*

---

## 7. Limitations & Ethical Scope

- **Annotation Reliability:** The source workbook logs human and multi-LLM check flags, but lacks raw per-annotator labels, formal inter-annotator agreement statistics (Cohen's or Fleiss' $\kappa$), or formal adjudication logs.
- **Conservative Cleaning & Broad-Source Caveats:** `9` overlapping turn IDs and `3` invalid `T07` IDs were resolved deterministically; additionally, the `400` broad-source dialogues (`synthetic`, `crossp`, `facebook post`, `news article`, `youtube comment`) lack author/prompt IDs, so tiny slices such as `news article` (`n = 2`) must not be interpreted as strong generalization evidence.
- **Task Boundaries & Related Benchmarks:** BanglaManip classifies observable conversational text patterns annotated as manipulative; it does not infer speaker psychological intent, diagnose victims, or classify specific manipulation tactics. Direct numerical superiority over English benchmarks such as **MentalManip** (2024) or **MultiManip / SELF-PERCEPT** (2025) cannot be claimed due to differing languages, label schemas, and evaluation protocols.
