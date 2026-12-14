# BanglaManip Expanded Research Workspace (`Research/`)

**Project Title:** BanglaManip: Context-Aware Manipulation Detection in Bangla Conversations  
**Current Phase:** Phases 0–6 Complete (`07_Paper/` Overleaf ZIP + `08_Viva_Preparation/` Ready $\rightarrow$ Compile PDF on Overleaf & Inspect Visually)

---

## 1. Workspace Structure & File Provenance

All original project files in the parent folder (`c:\Users\Rafu\Downloads\manipulation_research`) remain **completely untouched** as historical references (`400`-conversation baseline, historical `outputs/`, original IEEE paper `BanglaManip__Context_Aware_Manipulation_Detectionin_Bangla_Conversations.pdf`, etc.).

| Folder / File | Contents & Status | Provenance Tag |
| --- | --- | --- |
| `01_Dataset/` | `BanglaManip_Dataset_New_Original.xlsx` (**Original**), `banglamanip_1293_conversations_clean.csv` (**Cleaned**, `1,293` convs), `banglamanip_1293_turns_all.csv` (**Cleaned**, `8,376` turns), `banglamanip_1293_turns_labeled.csv` (**Cleaned**, `7,910` labeled turns) | **Original + Cleaned (Phase 1)** |
| `02_Data_Audit/` | `audit_script.py`, `audit_issues.csv`, `dataset_audit_report.md`, `run_final_verification_audit.py` | **Newly Generated (Phase 0 & Pre-Phase 5 Audit)** |
| `03_Preprocessing/` | `clean_and_split.py`, `cleaning_log.csv` (`117` logged fixes), `split_summary.md` | **Newly Generated (Phase 1)** |
| `04_Experiments/` | `metrics_utils.py`, `01_tfidf_baseline.py`, `02_frozen_banglabert_baselines.py`, `03_kaggle_banglabert_finetune_1293.ipynb`, `04_evaluate_and_visualize_1293.py` | **Newly Generated (Phases 2–4)** |
| `05_Results/` | `tfidf_baseline_1293.csv`, `frozen_banglabert_baselines_1293.csv`, `frozen_banglabert_models_1293.joblib`, `finetuned_banglabert_*.{csv,npz}`, **`consolidated_comparison_1293.csv`**, **`historical_400_vs_expanded_1293.csv`**, **`error_analysis_1293.md`**, `embeddings/` | **Newly Generated (Phases 2–4)** |
| `06_Visualizations/` | `loss_and_f1_curves_1293.png`, `model_comparison_macro_f1_1293.png`, `confusion_matrices_1293.png`, `dev_vs_test_generalization_1293.png` | **Newly Generated (Phase 4)** |
| `07_Paper/` | `main.tex`, `custom.bib`, `IEEEtran.cls`, `figures/*.png`, `BanglaManip_1293_Overleaf.zip`, `final_research_audit_report.md`, `README.md` *(compile PDF on Overleaf)* | **Newly Generated (Phase 5)** |
| `08_Viva_Preparation/` | `01_Concept_Guide_Simple_English.md`, `02_Viva_35_Questions_and_Honest_Answers.md`, `03_Presentation_Script_and_Cheat_Sheet.md` | **Newly Generated (Phase 6)** |

---

## 2. Historical Benchmark (400-Conversation Dataset — Preserved Separately)

| Experiment | Historical Best Model (400 Convs) | Historical Test Macro-F1 |
| --- | --- | :---: |
| Conversation-level | Frozen BanglaBERT + Logistic Regression | `1.0000` (`0.9859 ± 0.0132` 5-fold CV) |
| Turn Target-only *(Causal)* | Fine-tuned `csebuetnlp/banglabert` | `0.9289` (`94.56%` acc) |
| Turn+RetroContext *(Retrospective)* | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.9125` |
| Turn E2E Gated *(Retrospective)* | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.9236` (`94.04%` acc) |

*Why absolute scores differ from the expanded dataset:* The expanded `1,293`-conversation split holds out completely unseen movie scripts in `dev` (`Dangal`, `Drishyam`, `Gone Girl`) and `test` (`Andhadhun`, `Darlings`, `Haseen Dillruba`), making generalization substantially harder and eliminating title leakage.

---

## 3. Expanded Dataset Results (`1,293` Convs / `7,910` Labeled Turns, Source-Grouped)

| Task | Model | Dev Macro-F1 | Test Accuracy | Test Macro-F1 | Test Confusion `(TN, FP, FN, TP)` |
| --- | --- | :---: | :---: | :---: | --- |
| Conversation | TF-IDF + LR | `0.6720` | `73.66%` | `0.7202` | `(46, 18, 31, 91)` |
| Conversation | **Frozen BanglaBERT + LR (`C=0.01`)** | **`0.7305`** | **`80.11%`** | **`0.7788`** | **`(45, 19, 18, 104)`** |
| Conversation | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.7305` | `79.03%` | `0.7702` | `(46, 18, 21, 101)` |
| Conversation | Fine-Tuned BanglaBERT (`ep=4`) | `0.7247` | `77.42%` | `0.7534` | `(45, 19, 23, 99)` |
| Turn Target-only | TF-IDF + LR | `0.6876` | `71.71%` | `0.6844` | `(573, 168, 144, 218)` |
| Turn Target-only | Frozen BanglaBERT + LR (`C=0.01`) | `0.7078` | `74.16%` | `0.7262` | `(540, 201, 84, 278)` |
| Turn Target-only | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.7050` | `73.62%` | `0.7216` | `(532, 209, 82, 280)` |
| Turn Target-only | **Fine-Tuned BanglaBERT (`ep=2`)** | **`0.7355`** | **`78.33%`** | **`0.7642`** | **`(589, 152, 87, 275)`** |
| Turn+RetroContext | TF-IDF + LR | `0.6893` | `73.89%` | `0.6939` | `(619, 122, 166, 196)` |
| Turn+RetroContext | Frozen BanglaBERT + LR (`C=0.01`) | `0.7261` | `74.71%` | `0.7319` | `(543, 198, 81, 281)` |
| Turn+RetroContext | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.7270` | `73.35%` | `0.7206` | `(523, 218, 76, 286)` |
| Turn+RetroContext | **Fine-Tuned BanglaBERT (`ep=2`)** | **`0.7394`** | **`77.97%`** | **`0.7467`** | **`(629, 112, 131, 231)`** |
| Turn E2E Gated | TF-IDF + LR | `0.6838` | `74.61%` | `0.6924` | `(642, 99, 181, 181)` |
| Turn E2E Gated | **Frozen BanglaBERT + LR (`C=0.01`)** | `0.7238` | `77.88%` | **`0.7542`** | **`(604, 137, 107, 255)`** |
| Turn E2E Gated | Frozen BanglaBERT + `LinearSVC` (`C=0.001`) | `0.7254` | `76.88%` | `0.7436` | `(597, 144, 111, 251)` |
| Turn E2E Gated | Fine-Tuned BanglaBERT (`ep=4+2`) | **`0.7324`** | **`78.60%`** | `0.7435` | `(658, 83, 153, 209)` |
| Turn E2E Gated | Hybrid E2E (Frozen LR gate + FT Context) | `0.7232` | `78.51%` | `0.7427` | `(657, 84, 153, 209)` |

---

## 4. Key Research Findings (Phases 0–4)

1. **Turn+RetroContext Relative Performance (Rule A & B):** Fine-tuned BanglaBERT (`Turn+RetroContext`) achieved stronger performance relative to the frozen baselines in the expanded source-grouped setting (`0.7467` vs. `0.7319` Frozen+LR and `0.7206` Frozen+`LinearSVC`), reversing the historical `400`-dialogue ordering (`0.8801` vs. `0.8981` Frozen+LR) under different split conditions, unseen movie domains, and target-preserving pair truncation. Development (`0.7394`) and held-out test (`0.7467`) Macro-F1 scores are similar, with test performance slightly higher (`+0.0073`); a single split pair does not prove universal generalization.
2. **Early Checkpoint Selection Prevents Late-Epoch Overfitting:** On both turn tasks, `train_loss` dropped monotonically across Epochs `1–4` (`turn_target_context`: `0.630` $\rightarrow$ `0.247`) while `dev_loss` diverged after Epoch `2` (`0.682` $\rightarrow$ `1.082` $\rightarrow$ `1.232`). Selecting checkpoints strictly by `dev` Macro-F1 stopped turn training at `epoch=2`.
3. **Why Frozen+LR Still Wins Conversation (`0.7788`) & E2E Gated (`0.7542`):** Frozen pooled embeddings resist overfitting to training dialogue topics at the conversation level (`n = 895` train samples), whereas Fine-Tuned `Turn+RetroContext` trades higher precision (`0.6735` vs. `0.5866`) for lower recall (`63.8%` vs. `77.6%`), so **predicted** Stage-1 gating slightly amplifies false negatives (`131` $\rightarrow$ `153`) while cutting false positives (`112` $\rightarrow$ `83`). An oracle ground-truth gate would score `0.8069` and is never reported as E2E performance.
4. **Domain Shift Diagnosis (Rule D):** Held-out unseen movie scripts (`Darlings`, `Haseen Dillruba`, `Andhadhun`, making up `67.7%` of test conversations and `62.5%` of test turns) achieved `0.575–0.785` Macro-F1 and generated `88.5%–97.6%` of test errors, demonstrating cross-domain difficulty. Broad categories (`crossp`, `facebook post`, `synthetic`, `news article`) scored higher (`0.85–1.00`), though small slices such as `news article` (`n = 2`) reflect sample size rather than robust generalization.

---

## 5. Phased Execution Roadmap

1. **Phase 0 (Completed):** Independent audit of `BanglaManip Dataset New.xlsx` (`02_Data_Audit/`).
2. **Phase 1 (Completed):** Unicode turn parsing (`8,376` turns, `0` skipped) and source-aware `70/15/15` split (`895/212/186` convs; `5,574/1,233/1,103` labeled turns).
3. **Phase 2 (Completed):** CPU TF-IDF and Frozen `csebuetnlp/banglabert` + LR/`LinearSVC` baselines (`05_Results/`).
4. **Phase 3 (Completed):** Kaggle T4 GPU fine-tuning across Experiments 1–4 (`03_kaggle_banglabert_finetune_1293.ipynb`).
5. **Phase 4 (Completed):** Consolidated evaluation, `400` vs. `1,293` comparison, overfitting & source-error analysis, and 4 publication figures (`05_Results/` + `06_Visualizations/`).
6. **Pre-Phase 5 Audit (Completed):** 8-point verification (`final_research_audit_report.md`: `5 PASS`, `3 WARNING`, `0 FAIL`).
7. **Phase 5 (LaTeX & Overleaf ZIP Complete — Compile PDF on Overleaf):** Final IEEE paper in `Research/07_Paper/` (`BanglaManip_1293_Overleaf.zip`).
8. **Phase 6 (Completed):** Beginner-friendly Viva Preparation guide (`Research/08_Viva_Preparation/`).
