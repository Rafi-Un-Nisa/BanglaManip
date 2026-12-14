# BanglaManip — Final Research Audit Report and Phase 5 Decision Gate

**Project:** BanglaManip: Context-Aware Manipulation Detection in Bangla Conversations (`1,293` Expanded Dataset)  
**Audit Date:** 2026-12-14  
**Final Decision:** **`WARNING — Proceed to Phase 5`** *(0 Critical Failures; 5 Technical Checks `PASS`, 3 Interpretive/Documentation Checks `WARNING` — all transparently addressable in writing without retraining or altering splits)*

---

## 1. Verification Method

Rather than relying on `Research/README.md` or earlier summaries, we audited the actual source code, raw Excel workbook XML metadata, cleaned CSV datasets, cached frozen embeddings, saved `scikit-learn` models, Kaggle fine-tuning prediction archives (`.npz`), metric CSVs, and generated PNG figures:

1. **Static Code Inspection:** Reviewed preprocessing, train/dev/test isolation, class-weight fitting, hyperparameter/checkpoint selection, target-preserving pair truncation, and Stage-1 gating logic across all experiment scripts and the Kaggle notebook.
2. **Programmatic Audit Script ([`run_final_verification_audit.py`](file:///c:/Users/Rafu/Downloads/manipulation_research/Research/02_Data_Audit/run_final_verification_audit.py)):** Executed read-only verification of Checks 1–7, including pairwise TF-IDF cosine similarity duplicate detection across all $1{,}293$ conversations ($835{,}278$ pairs), full metric/confusion-matrix recalculation from saved predictions, predicted-vs-oracle gate verification, and per-source error attribution.
3. **Workbook & Log Inspection:** Extracted the `details`, `implementation_guide`, and `conversation data` annotation columns directly from [`BanglaManip_Dataset_New_Original.xlsx`](file:///c:/Users/Rafu/Downloads/manipulation_research/Research/01_Dataset/BanglaManip_Dataset_New_Original.xlsx) and verified [`cleaning_log.csv`](file:///c:/Users/Rafu/Downloads/manipulation_research/Research/03_Preprocessing/cleaning_log.csv).
4. **Visual & Scientific-Rule Audit:** Checked all four PNGs in `Research/06_Visualizations/` and audited existing prose against Scientific Interpretation Rules A–E.

---

## 2. Files Inspected

| Folder | Actual Files Inspected |
| --- | --- |
| `01_Dataset/` | `BanglaManip_Dataset_New_Original.xlsx`, `banglamanip_1293_conversations_clean.csv`, `banglamanip_1293_turns_all.csv`, `banglamanip_1293_turns_labeled.csv` |
| `02_Data_Audit/` | `dataset_audit_report.md`, `audit_issues.csv`, `run_final_verification_audit.py` |
| `03_Preprocessing/` | `cleaning_log.csv`, `split_summary.md` |
| `04_Experiments/` | `metrics_utils.py`, `01_tfidf_baseline.py`, `02_frozen_banglabert_baselines.py`, `03_kaggle_banglabert_finetune_1293.ipynb`, `04_evaluate_and_visualize_1293.py` |
| `05_Results/` | `tfidf_baseline_1293.csv`, `frozen_banglabert_baselines_1293.csv`, `frozen_banglabert_models_1293.joblib`, `finetuned_banglabert_results_1293.csv`, `finetuned_banglabert_epoch_history_1293.csv`, `finetuned_banglabert_predictions_1293.npz`, `consolidated_comparison_1293.csv`, `historical_400_vs_expanded_1293.csv`, `error_analysis_1293.md`, `embeddings/frozen_banglabert_conv_1293.npy`, `embeddings/frozen_banglabert_turns_8376.npy` |
| `06_Visualizations/` | `loss_and_f1_curves_1293.png`, `model_comparison_macro_f1_1293.png`, `confusion_matrices_1293.png`, `dev_vs_test_generalization_1293.png` |
| `Research/` | `README.md` |

---

## 3. Eight Verification Checklist Results

| Check | Area Audited | Status | Key Evidence |
| --- | --- | :---: | --- |
| **1** | Conversation & Source-Level Split Independence | **PASS** | `0` ID overlap; `0` turn/conv split mismatches; all 10 movie/drama source groups (`893` convs) 100% disjoint across `train/dev/test`; broad categories (`400` convs) stratified across splits. |
| **2** | Duplicate & Near-Duplicate Detection | **PASS** | `1,293/1,293` unique normalized texts; `0` pairs with char/word TF-IDF cosine $\ge 0.80$; `0` cross-split pairs $\ge 0.65$; only `1` common 5-word question overlaps splits at turn level. |
| **3** | Class Distributions & Sample Counts | **PASS** | Exact agreement across all CSVs, `split_summary.md`, `README.md`, and result tables (`1,293` convs: `895/212/186`; `8,376` parsed turns; `466` uncertain; `7,910` labeled turns: `5,574/1,233/1,103`). |
| **4** | Model Selection & Test Isolation | **PASS** | TF-IDF, `StandardScaler`, and class weights fitted strictly on `train`; `C` (`0.01` LR / `0.001` SVC) and fine-tune epochs (`4, 2, 2`) match `argmax(dev_macro_f1)`; test evaluated once only. |
| **5** | Metrics & Confusion Matrices | **PASS** | Exact recalculation from `.npz` & `.joblib` yields `0.00e+00` max diff across all 30 Frozen/Fine-Tuned rows; all 34 rows satisfy `TN+FP+FN+TP == N`; predicted Stage-1 gate confirmed (`!=` oracle gate). |
| **6** | Domain-Shift Results & Sample Counts | **WARNING** | Unseen movie scripts are genuinely held out, but `1.0000` scores on `news article` (`n=2`), `crossp` (`n=15`), and `facebook post` (`n=17`) reflect small/broad-source slices and must not be overclaimed. |
| **7** | Annotation Methodology & Quality | **WARNING** | Workbook documents `human & multi LLM (gemini,claude) check` (`1,282 done, 10 "1.0", 1 "0.0"`), plus `117` cleaning fixes; however, formal IAA ($\kappa$), independent label sets, and adjudication logs are absent. |
| **8** | Figures, Tables & Scientific Rules A–E | **WARNING** | All 4 PNGs and CSVs match underlying numbers accurately; however, prose in `README.md` / `error_analysis_1293.md` requires wording revisions under Rules A, B, and D before Paper Phase 5. |

---

## 4. Confirmed Metrics and Sample Counts

### 4.1 Verified Dataset Split Counts
- **Conversations (`1,293` total; `795` YES / `498` NO):**
  - `train`: `895` (`533` YES / `362` NO, `69.2%`) — `drama (Judwaa/Judwaa 02)` (`542`), `drama (dar-e-nijaat)` (`11`), `movie (Badla)` (`59`), `movie (Aitraaz)` (`3`), plus `280` broad-source convs (`synthetic=124`, `crossp=94`, `facebook post=51`, `youtube comment=7`, `news article=4`).
  - `dev`: `212` (`140` YES / `72` NO, `16.4%`) — `movie (Dangal)` (`44`), `movie (Drishyam)` (`54`), `movie (Gone Girl)` (`54`), plus `60` broad-source convs (`synthetic=30`, `crossp=16`, `facebook post=13`, `youtube comment=1`).
  - `test`: `186` (`122` YES / `64` NO, `14.4%`) — `movie (Andhadhun)` (`14`), `movie (Darlings)` (`56`), `movie (Haseen Dillruba)` (`56`), plus `60` broad-source convs (`synthetic=26`, `facebook post=17`, `crossp=15`, `news article=2`).
- **Turns (`8,376` parsed total; `466` uncertain excluded from supervised labels, retained in context; `7,910` labeled):**
  - `train`: `5,805` parsed (`231` uncertain, `5,574` labeled: `1,389` Pos / `4,185` Neg).
  - `dev`: `1,361` parsed (`128` uncertain, `1,233` labeled: `411` Pos / `822` Neg).
  - `test`: `1,210` parsed (`107` uncertain, `1,103` labeled: `362` Pos / `741` Neg).

### 4.2 Confusion Matrix Convention & Recalculated Held-Out Test Metrics
**Class Order & Matrix Convention:** Label `0` = Non-Manipulative / `NO` conversation; Label `1` = Manipulative / `YES` conversation. Confusion tuple `(TN, FP, FN, TP)` follows scikit-learn `labels=[0, 1]`. Every row verified against predictions with `0.00e+00` discrepancy:

| Task | Model | Best Ep / Hyperparam | Dev Macro-F1 | Test Acc | Test Macro-F1 | Pos F1 / Neg F1 | Test `(TN, FP, FN, TP)` (`N`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `conversation` | `tfidf_logreg` | `C=1.0` | `0.6720` | `0.7366` | `0.7202` | `0.7879 / 0.6525` | `(46, 18, 31, 91)` (`186`) |
| `conversation` | **`frozen_banglabert_logreg`** | `C=0.01` | **`0.7305`** | **`0.8011`** | **`0.7788`** | **`0.8490 / 0.7087`** | **`(45, 19, 18, 104)`** (`186`) |
| `conversation` | `frozen_banglabert_linearsvc` | `C=0.001` | `0.7305` | `0.7903` | `0.7702` | `0.8382 / 0.7023` | `(46, 18, 21, 101)` (`186`) |
| `conversation` | `finetuned_banglabert` | `ep=4` | `0.7247` | `0.7742` | `0.7534` | `0.8250 / 0.6818` | `(45, 19, 23, 99)` (`186`) |
| `turn_target` | `tfidf_logreg` | `C=1.0` | `0.6876` | `0.7171` | `0.6844` | `0.5829 / 0.7860` | `(573, 168, 144, 218)` (`1,103`) |
| `turn_target` | `frozen_banglabert_logreg` | `C=0.01` | `0.7078` | `0.7416` | `0.7262` | `0.6611 / 0.7912` | `(540, 201, 84, 278)` (`1,103`) |
| `turn_target` | `frozen_banglabert_linearsvc` | `C=0.001` | `0.7050` | `0.7362` | `0.7216` | `0.6580 / 0.7852` | `(532, 209, 82, 280)` (`1,103`) |
| `turn_target` | **`finetuned_banglabert`** | `ep=2` | **`0.7355`** | **`0.7833`** | **`0.7642`** | **`0.6971 / 0.8313`** | **`(589, 152, 87, 275)`** (`1,103`) |
| `turn_target_context` | `tfidf_logreg` | `C=1.0` | `0.6893` | `0.7389` | `0.6939` | `0.5765 / 0.8113` | `(619, 122, 166, 196)` (`1,103`) |
| `turn_target_context` | `frozen_banglabert_logreg` | `C=0.01` | `0.7261` | `0.7471` | `0.7319` | `0.6683 / 0.7956` | `(543, 198, 81, 281)` (`1,103`) |
| `turn_target_context` | `frozen_banglabert_linearsvc` | `C=0.001` | `0.7270` | `0.7335` | `0.7206` | `0.6605 / 0.7806` | `(523, 218, 76, 286)` (`1,103`) |
| `turn_target_context` | **`finetuned_banglabert`** | `ep=2` | **`0.7394`** | **`0.7797`** | **`0.7467`** | **`0.6553 / 0.8381`** | **`(629, 112, 131, 231)`** (`1,103`) |
| `turn_e2e` | `tfidf_logreg` | `C=1.0` | `0.6838` | `0.7461` | `0.6924` | `0.5639 / 0.8210` | `(642, 99, 181, 181)` (`1,103`) |
| `turn_e2e` | **`frozen_banglabert_logreg`** | `C=0.01` | `0.7238` | `0.7788` | **`0.7542`** | **`0.6764 / 0.8320`** | `(604, 137, 107, 255)` (`1,103`) |
| `turn_e2e` | `frozen_banglabert_linearsvc` | `C=0.001` | `0.7254` | `0.7688` | `0.7436` | `0.6631 / 0.8240` | `(597, 144, 111, 251)` (`1,103`) |
| `turn_e2e` | `finetuned_banglabert` | `ep=4+2` | **`0.7324`** | **`0.7860`** | `0.7435` | `0.6391 / 0.8479` | `(658, 83, 153, 209)` (`1,103`) |
| `turn_e2e` | `hybrid_e2e_frozen_lr_plus_ft_ctx` | `LR+ep2` | `0.7232` | `0.7851` | `0.7427` | `0.6382 / 0.8472` | `(657, 84, 153, 209)` (`1,103`) |

*Gate check confirmation:* An oracle gate using ground-truth conversation labels would inflate Fine-Tuned `turn_e2e` Macro-F1 to `0.8020` (dev) and `0.8069` (test); the verified `.npz` predictions (`0.7324` dev / `0.7435` test) strictly use **predicted** Stage-1 conversation labels.

### 4.3 Source-Specific Held-Out Test Breakdown (`n = 186` Convs, `1,103` Labeled Turns)

| Held-Out `source_type` | Convs `(YES/NO)` | Turns `(1/0)` | Conv Frozen+LR Acc / F1 (Errs) | Conv FT Acc / F1 (Errs) | Turn Target FT Acc / F1 (Errs) | Turn+Context FT Acc / F1 (Errs) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `movie (Andhadhun)` | `14 (9/5)` | `85 (28/57)` | `0.7857 / 0.7754 (3)` | `0.7857 / 0.7846 (3)` | `0.6471 / 0.6006 (30)` | `0.6353 / 0.5751 (31)` |
| `movie (Darlings)` | `56 (36/20)` | `304 (109/195)` | `0.7321 / 0.6778 (15)` | `0.6429 / 0.5906 (20)` | `0.6711 / 0.6611 (100)` | `0.6579 / 0.6296 (104)` |
| `movie (Haseen Dillruba)` | `56 (36/20)` | `300 (108/192)` | `0.6964 / 0.6884 (17)` | `0.6786 / 0.6680 (18)` | `0.7233 / 0.7170 (83)` | `0.7333 / 0.7095 (80)` |
| `synthetic` | `26 (21/5)` | `166 (51/115)` | `0.9231 / 0.8523 (2)` | `0.9615 / 0.9328 (1)` | `0.9458 / 0.9360 (9)` | `0.9157 / 0.8987 (14)` |
| `facebook post` | `17 (14/3)` | `130 (47/83)` | `1.0000 / 1.0000 (0)` | `1.0000 / 1.0000 (0)` | `0.9154 / 0.9039 (11)` | `0.9077 / 0.8945 (12)` |
| `crossp` | `15 (4/11)` | `101 (11/90)` | `1.0000 / 1.0000 (0)` | `1.0000 / 1.0000 (0)` | `0.9406 / 0.8581 (6)` | `0.9802 / 0.9445 (2)` |
| `news article` | `2 (2/0)` | `17 (8/9)` | `1.0000 / 1.0000 (0)` | `1.0000 / 1.0000 (0)` | `1.0000 / 1.0000 (0)` | `1.0000 / 1.0000 (0)` |

---

## 5. Detected Inconsistencies

No mathematical, leakage, or split inconsistencies were found. Three minor **documentation/prose inconsistencies** were detected:
1. **Stale workbook sheets in original `.xlsx`:** The `details` and `implementation_guide` sheets inside `BanglaManip_Dataset_New_Original.xlsx` still describe the old `400`-conversation dataset (`280/60/60`, `278 yes / 122 no`), leaving the expanded `1,293`-conversation provenance undocumented inside Excel itself.
2. **Stale phrasing in `error_analysis_1293.md` / `README.md` regarding domain-error share vs. slice size:** The 3 unseen movie groups generate `94.6%` (`35/37` Conv Frozen+LR), `97.6%` (`41/42` Conv FT), `89.1%` (`213/239` Turn Target FT), and `88.5%` (`215/243` Turn+RetroContext FT) of total test errors — **however**, they also constitute `67.7%` (`126/186`) of test conversations and `62.5%` (`689/1,103`) of labeled test turns. Prose should note both error share and domain proportion.
3. **Minor context-pooling formula difference in helper code (fixed in audit):** `04_evaluate_and_visualize_1293.py`'s unused `compute_frozen_predictions` helper originally normalized averaged turn embeddings unlike Phase 2 (`02_frozen_banglabert_baselines.py`). Aligned during audit; `hybrid_e2e` and all Phase 2 CSV/joblib artifacts were completely unaffected.

---

## 6. Possible Leakage Concerns

1. **Zero Conversation / Specific-Title Leakage (Verified):** All `10` named drama/movie groups (`893` convs) are strictly disjoint across `train`, `dev`, and `test`, with `0` exact duplicates and `0` cross-split pairs above `0.65` word or character TF-IDF cosine similarity. Only `1` common 5-word utterance (`তুমি কি আমাকে হুমকি দিচ্ছ`) appeared across splits (`conv_600` train vs. `conv_054` test).
2. **Remaining Structural Caveat — Broad Source Categories Spanning Splits:** The remaining `400` conversations carry broad platform tags (`synthetic=180`, `crossp=125`, `facebook post=81`, `youtube comment=8`, `news article=6`) without author, thread, or prompt-template IDs. Therefore, shared stylistic patterns across synthetic or social-media conversations remain possible across splits even though lexical similarity is below `0.65`.

---

## 7. Annotation Limitations

Verified directly from `BanglaManip_Dataset_New_Original.xlsx`, `audit_issues.csv`, and `cleaning_log.csv`:
- **No Formal Inter-Annotator Agreement ($\kappa$) or Adjudication Log:** Column `human & multi LLM (gemini,claude) check` records `1,282` `"done"` entries, `10` `"1.0"` entries, and `1` `"0.0"` entry, while `error_analysis` is blank (`0/1,400`). No independent per-annotator label columns, disagreement rates, Cohen's/Fleiss' $\kappa$, or formal human adjudication records exist in the dataset package.
- **No Disagreement Resolution Audit Trail:** `9` conversations had overlapping manipulative and uncertain turn IDs (`conv_757/759/762/764/766/768/770/785/1281`), and `3` had non-existent turn ID `T07` (`conv_455/457/479`). These were resolved deterministically via conservative rules in Phase 1 rather than re-annotation.
- **Implication for Paper:** Phase 5 must **not** claim multi-annotator $\kappa$, independent double-annotation, or clinical/expert psychological validation; lack of formal IAA must be listed explicitly as a limitation.

---

## 8. Claims Requiring Revision (Mapped to Scientific Interpretation Rules A–E)

| Rule | Current Overstated / Loose Wording Found | Verified Revision Required for Final Paper & Docs |
| --- | --- | --- |
| **Rule A** | `README.md` §4 Finding 1 claims expanding `400 -> 1,293` *enabled* `Turn+RetroContext` fine-tuning to beat Frozen baselines (implying sample size alone caused it). | State: *"Fine-tuned BanglaBERT (`Turn+RetroContext`) achieved stronger performance relative to the frozen baselines in the expanded source-grouped setting (`+0.0148` over Frozen+LR vs. `-0.0180` historically), under different split conditions, unseen movie domains, and target-preserving truncation."* |
| **Rule B** | `README.md` & `error_analysis_1293.md` state `dev 0.7394 -> test 0.7467` shows *"zero dev-to-test drop"* / *"retains peak generalization"*. | State: *"Development (`0.7394`) and test (`0.7467`) Macro-F1 scores were similar, with test performance slightly higher (`+0.0073`); we do not treat a single split comparison as standalone proof of generalization."* |
| **Rule C** | Keep strict separation between Conversation-level (`N=186` dialogues) and Turn-level (`N=1,103` utterances) Macro-F1. | Discuss performance strictly **within** each task across models; never compare Conv `0.7788` against Turn `0.7642` as task difficulty claims. |
| **Rule D** | Broad statements about `1.0000` on `news article` / `crossp` / `facebook post` vs. movie errors. | Present exact `n` and error counts per source (`news article` has only `n=2` convs); report movie error share (`88.5%–97.6%`) alongside their test share (`62.5%–67.7%`) as evidence of domain-shift difficulty across unseen scripts. |
| **Rule E** | Ensure scope clarity throughout paper. | Explicitly state BanglaManip detects observable conversational patterns labeled as manipulative—it does **not** infer speaker psychological intent, assign diagnoses, or classify manipulation tactics. |

---

## 9. Recommended Corrections

1. **No retraining, re-splitting, or plot regeneration needed** — all numerical outputs in `Research/05_Results/` and all 4 PNGs in `Research/06_Visualizations/` are mathematically verified (`0.00e+00` error).
2. **Apply Rules A–E prose tightening** cleanly when updating `Research/README.md` (during/alongside Phase 5), `Research/07_Paper/` LaTeX manuscript, and Presentation Slides 5–6.
3. **Document `n_sources`, broad-source caveat, and missing IAA** transparently inside the Dataset and Limitations sections of the Phase 5 IEEE paper.

---

## 10. Final Recommendation

**Decision: `WARNING — Proceed to Phase 5`**

All critical integrity checks (**split independence, duplicate/leakage absence, exact class/turn counts, strict train/dev/test isolation, `0.00e+00` metric & confusion-matrix reproduction, and predicted Stage-1 gating**) **PASS** cleanly. The three **WARNING** items (`small broad-source test slices`, `absence of formal IAA statistics in raw records`, and `scientific wording caveats under Rules A–E`) are reporting and interpretation requirements—not data or training defects—and can be handled rigorously in **Phase 5 (`Research/07_Paper/`)**.
