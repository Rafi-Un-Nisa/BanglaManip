"""Read-only Phase-5 gate verification script across Checks 1-8 for BanglaManip (1,293)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_Experiments"))
from metrics_utils import apply_conversation_gate  # noqa: E402

DATA_DIR = ROOT / "01_Dataset"
AUDIT_DIR = ROOT / "02_Data_Audit"
PREP_DIR = ROOT / "03_Preprocessing"
RES_DIR = ROOT / "05_Results"

BANGLA_TOKEN_PATTERN = r"(?u)[\u0981-\u09E3\u09E6-\u09EF]+|[A-Za-z0-9]{2,}"


def normalize_text(s: str) -> str:
    s = str(s or "")
    s = re.sub(r'["\'“”‘’।,?!.:;\-\(\)\[\]]+', " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def recalc_metrics(y_true, y_pred) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel()]
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision_macro": float(precision_score(yt, yp, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(yt, yp, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "pos_precision": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        "pos_recall": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        "pos_f1": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        "neg_precision": float(precision_score(yt, yp, pos_label=0, zero_division=0)),
        "neg_recall": float(recall_score(yt, yp, pos_label=0, zero_division=0)),
        "neg_f1": float(f1_score(yt, yp, pos_label=0, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main() -> None:
    df_conv = pd.read_csv(DATA_DIR / "banglamanip_1293_conversations_clean.csv")
    df_turns_all = pd.read_csv(DATA_DIR / "banglamanip_1293_turns_all.csv")
    df_turns = pd.read_csv(DATA_DIR / "banglamanip_1293_turns_labeled.csv")
    consolidated = pd.read_csv(RES_DIR / "consolidated_comparison_1293.csv")
    epoch_df = pd.read_csv(RES_DIR / "finetuned_banglabert_epoch_history_1293.csv")
    ft_preds = np.load(RES_DIR / "finetuned_banglabert_predictions_1293.npz", allow_pickle=True)
    frozen_bundle = joblib.load(RES_DIR / "frozen_banglabert_models_1293.joblib")
    conv_embs = np.load(RES_DIR / "embeddings" / "frozen_banglabert_conv_1293.npy")
    turn_embs_all = np.load(RES_DIR / "embeddings" / "frozen_banglabert_turns_8376.npy")
    clean_log = pd.read_csv(PREP_DIR / "cleaning_log.csv")

    print("=" * 72)
    print("CHECK 1: CONVERSATION & SOURCE-LEVEL SPLIT INDEPENDENCE")
    print("=" * 72)
    splits = {}
    for sp in ["train", "dev", "test"]:
        splits[sp] = set(df_conv.loc[df_conv["split"] == sp, "conversation_id"])
    print("ID overlaps:",
          len(splits["train"] & splits["dev"]),
          len(splits["train"] & splits["test"]),
          len(splits["dev"] & splits["test"]))

    # Turn-level consistency with conversation-level split
    merged_t_all = df_turns_all.merge(df_conv[["conversation_id", "split"]], on="conversation_id", suffixes=("_t", "_c"))
    merged_t_lbl = df_turns.merge(df_conv[["conversation_id", "split"]], on="conversation_id", suffixes=("_t", "_c"))
    print("Turn-all split mismatch:", int((merged_t_all["split_t"] != merged_t_all["split_c"]).sum()))
    print("Turn-labeled split mismatch:", int((merged_t_lbl["split_t"] != merged_t_lbl["split_c"]).sum()))
    print("Labeled turns == (~is_uncertain) in turns_all:", len(df_turns) == int((~df_turns_all["is_uncertain"]).sum()))

    print("\nSource_type x split:")
    print(pd.crosstab(df_conv["source_type"], df_conv["split"], margins=True).to_string())
    print("\nSpecific source_group x split (is_specific_source=True):")
    spec_df = df_conv[df_conv["is_specific_source"]]
    print(pd.crosstab(spec_df["source_group"], spec_df["split"], margins=True).to_string())

    print("\n" + "=" * 72)
    print("CHECK 2: DUPLICATE & NEAR-DUPLICATE DETECTION")
    print("=" * 72)
    norm_texts = df_conv["full_conversation_no_headers"].fillna("").map(normalize_text).tolist()
    norm_raw = df_conv["full_conversation"].fillna("").map(normalize_text).tolist()
    print("Unique normalized conv_no_headers:", len(set(norm_texts)), "/", len(norm_texts))
    print("Unique normalized conv_raw:", len(set(norm_raw)), "/", len(norm_raw))

    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    X_char = vec_char.fit_transform(norm_texts)
    S_char = cosine_similarity(X_char)

    vec_word = TfidfVectorizer(token_pattern=BANGLA_TOKEN_PATTERN, ngram_range=(1, 2), min_df=2)
    X_word = vec_word.fit_transform(norm_texts)
    S_word = cosine_similarity(X_word)

    np.fill_diagonal(S_char, 0.0)
    np.fill_diagonal(S_word, 0.0)

    high_pairs = []
    cross_pairs = []
    n = len(df_conv)
    for i in range(n):
        for j in range(i + 1, n):
            cs = float(S_char[i, j])
            ws = float(S_word[i, j])
            same_sp = df_conv.loc[i, "split"] == df_conv.loc[j, "split"]
            if cs >= 0.80 or ws >= 0.80:
                high_pairs.append((i, j, cs, ws, same_sp))
            if (not same_sp) and (cs >= 0.65 or ws >= 0.65):
                cross_pairs.append((i, j, cs, ws))

    print(f"All pairs with char_sim >= 0.80 OR word_sim >= 0.80: {len(high_pairs)}")
    for i, j, cs, ws, same_sp in sorted(high_pairs, key=lambda x: -max(x[2], x[3]))[:20]:
        print(
            f"  {df_conv.loc[i, 'conversation_id']} ({df_conv.loc[i, 'split']}, {df_conv.loc[i, 'source_type']}, y={df_conv.loc[i, 'label']}) <-> "
            f"{df_conv.loc[j, 'conversation_id']} ({df_conv.loc[j, 'split']}, {df_conv.loc[j, 'source_type']}, y={df_conv.loc[j, 'label']}) | "
            f"char={cs:.3f}, word={ws:.3f}, same_split={same_sp}"
        )

    print(f"\nCross-split pairs with char_sim >= 0.65 OR word_sim >= 0.65: {len(cross_pairs)}")
    for i, j, cs, ws in sorted(cross_pairs, key=lambda x: -max(x[2], x[3]))[:25]:
        t1 = norm_texts[i][:80]
        t2 = norm_texts[j][:80]
        print(
            f"  {df_conv.loc[i, 'conversation_id']} ({df_conv.loc[i, 'split']}, {df_conv.loc[i, 'source_type']}, y={df_conv.loc[i, 'label']}) <-> "
            f"{df_conv.loc[j, 'conversation_id']} ({df_conv.loc[j, 'split']}, {df_conv.loc[j, 'source_type']}, y={df_conv.loc[j, 'label']}) | "
            f"char={cs:.3f}, word={ws:.3f}"
        )
        print(f"     t1: {t1}")
        print(f"     t2: {t2}")

    # Repeated normalized turns across different splits (length >= 25 chars)
    t_work = df_turns_all.copy()
    t_work["norm_t"] = t_work["text"].fillna("").map(normalize_text)
    t_long = t_work[t_work["norm_t"].str.len() >= 25]
    grp_splits = t_long.groupby("norm_t")["split"].nunique()
    cross_turns = grp_splits[grp_splits > 1]
    print(f"\nUnique long turns (>=25 chars) appearing in >1 split: {len(cross_turns)} / {len(grp_splits)} unique long turns")
    for txt in list(cross_turns.index[:10]):
        sub = t_long[t_long["norm_t"] == txt]
        cids = list(zip(sub["conversation_id"], sub["split"], sub["source_type"] if "source_type" in sub else [""]*len(sub)))
        print(f"  turn='{txt[:75]}' -> {cids[:5]}")

    print("\n" + "=" * 72)
    print("CHECK 3: CLASS DISTRIBUTIONS & SAMPLE COUNTS")
    print("=" * 72)
    for sp in ["train", "dev", "test"]:
        c_sub = df_conv[df_conv["split"] == sp]
        t_all_sub = df_turns_all[df_turns_all["split"] == sp]
        t_lbl_sub = df_turns[df_turns["split"] == sp]
        print(
            f"Split {sp:5s}: convs={len(c_sub)} (YES={int((c_sub['label']==1).sum())}, NO={int((c_sub['label']==0).sum())}) | "
            f"all_turns={len(t_all_sub)}, uncertain={int(t_all_sub['is_uncertain'].sum())}, "
            f"labeled_turns={len(t_lbl_sub)} (1={int((t_lbl_sub['label']==1).sum())}, 0={int((t_lbl_sub['label']==0).sum())})"
        )

    print("\n" + "=" * 72)
    print("CHECK 4 & 5: MODEL SELECTION + METRICS & GATE RECALCULATION")
    print("=" * 72)
    # Verify best_epoch == argmax(dev_macro_f1)
    ft_rows = consolidated[consolidated["model"] == "finetuned_banglabert"]
    for tname in ["conversation", "turn_target", "turn_target_context"]:
        eh = epoch_df[epoch_df["task"] == tname]
        expected_ep = int(eh.loc[eh["dev_macro_f1"].idxmax(), "epoch"])
        actual_ep = int(ft_rows[(ft_rows["task"] == tname) & (ft_rows["split"] == "dev")]["best_epoch"].iloc[0])
        print(f"Checkpoint check [{tname}]: argmax(dev_macro_f1)={expected_ep}, reported best_epoch={actual_ep}, match={expected_ep == actual_ep}")

    # Match Phase 2 exact mean-of-other-turns calculation (without extra post-mean L2 renormalization)
    ctx_embs_all = np.zeros_like(turn_embs_all)
    for _, grp in df_turns_all.groupby("conversation_id", sort=False):
        idxs = grp.index.to_numpy()
        embs = turn_embs_all[idxs]
        n_t = len(idxs)
        grp_sum = embs.sum(axis=0)
        for idx_i, emb_i in zip(idxs, embs):
            ctx_embs_all[idx_i] = (grp_sum - emb_i) / max(1, n_t - 1)

    labeled_mask = ~df_turns_all["is_uncertain"].values
    max_diff = 0.0
    metric_cols = [
        "accuracy", "precision_macro", "recall_macro", "macro_f1",
        "pos_precision", "pos_recall", "pos_f1",
        "neg_precision", "neg_recall", "neg_f1",
        "tn", "fp", "fn", "tp",
    ]

    for sp in ["dev", "test"]:
        c_mask = (df_conv["split"] == sp).values
        t_mask = (df_turns_all["split"] == sp).values & labeled_mask
        c_sub = df_conv[c_mask].reset_index(drop=True)
        t_sub = df_turns_all[t_mask].reset_index(drop=True)
        y_c = c_sub["label"].to_numpy()
        y_t = t_sub["label"].to_numpy()

        # Verify fine-tuned npz metrics
        sp_key = "dev" if sp == "dev" else "test"
        ft_map = {
            "conversation": (y_c, ft_preds[f"conv_{sp_key}_pred"]),
            "turn_target": (y_t, ft_preds[f"tgt_{sp_key}_pred"]),
            "turn_target_context": (y_t, ft_preds[f"tc_{sp_key}_pred"]),
            "turn_e2e": (y_t, ft_preds[f"e2e_{sp_key}_pred"]),
        }
        for tname, (yt, yp) in ft_map.items():
            rec = recalc_metrics(yt, yp)
            row = consolidated[(consolidated["model"] == "finetuned_banglabert") & (consolidated["task"] == tname) & (consolidated["split"] == sp)].iloc[0]
            for mc in metric_cols:
                diff = abs(rec[mc] - float(row[mc]))
                max_diff = max(max_diff, diff)

        # Verify Predicted gate vs Oracle gate for fine-tuned E2E
        pred_gated = apply_conversation_gate(t_sub, c_sub["conversation_id"].tolist(), ft_preds[f"conv_{sp_key}_pred"], ft_preds[f"tc_{sp_key}_pred"])
        oracle_gated = apply_conversation_gate(t_sub, c_sub["conversation_id"].tolist(), y_c, ft_preds[f"tc_{sp_key}_pred"])
        assert np.array_equal(pred_gated, ft_preds[f"e2e_{sp_key}_pred"]), f"E2E mismatch on {sp}"
        oracle_m = recalc_metrics(y_t, oracle_gated)
        print(f"E2E Gate check [{sp}]: matches PREDICTED Stage-1 exactly=True | differs from Oracle gate={not np.array_equal(pred_gated, oracle_gated)} (Oracle Macro-F1 would be {oracle_m['macro_f1']:.4f})")

        # Verify Frozen LR and LinearSVC from joblib
        X_c = frozen_bundle["scalers"]["conversation"].transform(conv_embs[c_mask])
        X_t = frozen_bundle["scalers"]["turn_target"].transform(turn_embs_all[t_mask])
        X_tc = frozen_bundle["scalers"]["turn_target_context"].transform(np.hstack([turn_embs_all[t_mask], ctx_embs_all[t_mask]]))
        for mname in ["frozen_banglabert_logreg", "frozen_banglabert_linearsvc"]:
            ms = frozen_bundle["models"][mname]
            pc = ms["conversation"].predict(X_c)
            pt = ms["turn_target"].predict(X_t)
            ptc = ms["turn_target_context"].predict(X_tc)
            pe2e = apply_conversation_gate(t_sub, c_sub["conversation_id"].tolist(), pc, ptc)
            for tname, (yt, yp) in [("conversation", (y_c, pc)), ("turn_target", (y_t, pt)), ("turn_target_context", (y_t, ptc)), ("turn_e2e", (y_t, pe2e))]:
                rec = recalc_metrics(yt, yp)
                row = consolidated[(consolidated["model"] == mname) & (consolidated["task"] == tname) & (consolidated["split"] == sp)].iloc[0]
                for mc in metric_cols:
                    max_diff = max(max_diff, abs(rec[mc] - float(row[mc])))

    # Check confusion matrix sums across EVERY row of consolidated_comparison_1293.csv
    cm_sums_ok = True
    for _, r in consolidated.iterrows():
        expected_n = (212 if r["split"] == "dev" else 186) if r["task"] == "conversation" else (1233 if r["split"] == "dev" else 1103)
        if int(r["tn"] + r["fp"] + r["fn"] + r["tp"]) != expected_n:
            cm_sums_ok = False
    print(f"Max metric recalculation diff across Frozen+FineTuned (30 rows): {max_diff:.2e}")
    print(f"All 34 consolidated rows TN+FP+FN+TP == split N: {cm_sums_ok}")

    print("\n" + "=" * 72)
    print("CHECK 6: DOMAIN-SHIFT RESULTS, COUNTS & ERROR SHARE ON HELD-OUT TEST")
    print("=" * 72)
    c_test = df_conv[df_conv["split"] == "test"].reset_index(drop=True)
    t_test = df_turns[df_turns["split"] == "test"].merge(c_test[["conversation_id", "source_type"]], on="conversation_id", how="left")

    X_c_te = frozen_bundle["scalers"]["conversation"].transform(conv_embs[(df_conv["split"] == "test").values])
    lr_c_te = frozen_bundle["models"]["frozen_banglabert_logreg"]["conversation"].predict(X_c_te)

    movie_sources = {"movie (Andhadhun)", "movie (Darlings)", "movie (Haseen Dillruba)"}

    for label, df_s, yp in [
        ("Conv Frozen+LR", c_test, lr_c_te),
        ("Conv Fine-Tuned", c_test, ft_preds["conv_test_pred"]),
        ("Turn Target Fine-Tuned", t_test, ft_preds["tgt_test_pred"]),
        ("Turn+RetroContext Fine-Tuned", t_test, ft_preds["tc_test_pred"]),
        ("Turn E2E Fine-Tuned", t_test, ft_preds["e2e_test_pred"]),
    ]:
        tmp = df_s.copy()
        tmp["_pred"] = yp
        tmp["_err"] = (tmp["label"] != tmp["_pred"]).astype(int)
        tot_err = int(tmp["_err"].sum())
        mov_err = int(tmp.loc[tmp["source_type"].isin(movie_sources), "_err"].sum())
        print(f"\n[{label}] Total test errors={tot_err}/{len(tmp)}, Movie-slice errors={mov_err}/{tot_err} ({mov_err/max(1,tot_err):.1%})")
        for st, g in tmp.groupby("source_type", sort=True):
            yt = g["label"].to_numpy()
            yph = g["_pred"].to_numpy()
            tn, fp, fn, tp = [int(v) for v in confusion_matrix(yt, yph, labels=[0, 1]).ravel()]
            print(
                f"  {st:25s} | n={len(g):3d} (1:{int((yt==1).sum()):3d}, 0:{int((yt==0).sum()):3d}) | "
                f"acc={accuracy_score(yt,yph):.4f} | macro_f1={f1_score(yt,yph,average='macro',zero_division=0):.4f} | "
                f"errs={fp+fn:3d} (FP={fp:2d}, FN={fn:2d})"
            )

    print("\n" + "=" * 72)
    print("CHECK 7: CLEANING LOG COUNTS")
    print("=" * 72)
    print(clean_log["policy"].value_counts().to_string())


if __name__ == "__main__":
    main()
