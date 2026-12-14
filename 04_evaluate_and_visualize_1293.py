"""Phase 4 evaluation consolidation, historical comparison, error analysis, and plotting."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_Experiments"))

from metrics_utils import apply_conversation_gate, compute_metrics_row  # noqa: E402

DATA_DIR = ROOT / "01_Dataset"
RES_DIR = ROOT / "05_Results"
VIZ_DIR = ROOT / "06_Visualizations"

TASK_ORDER = ["conversation", "turn_target", "turn_target_context", "turn_e2e"]
SPLIT_ORDER = ["dev", "test"]
MODEL_ORDER = [
    "tfidf_logreg",
    "frozen_banglabert_logreg",
    "frozen_banglabert_linearsvc",
    "finetuned_banglabert",
    "hybrid_e2e_frozen_lr_plus_ft_ctx",
]

TASK_LABELS = {
    "conversation": "Conversation",
    "turn_target": "Turn Target-only",
    "turn_target_context": "Turn+RetroContext",
    "turn_e2e": "Turn E2E Gated",
}

MODEL_LABELS = {
    "tfidf_logreg": "TF-IDF + LR",
    "frozen_banglabert_logreg": "Frozen BanglaBERT + LR",
    "frozen_banglabert_linearsvc": "Frozen BanglaBERT + LinearSVC",
    "finetuned_banglabert": "Fine-Tuned BanglaBERT",
    "hybrid_e2e_frozen_lr_plus_ft_ctx": "Hybrid E2E (Frozen LR + FT Ctx)",
}

CONSOLIDATED_COLS = [
    "task",
    "split",
    "model",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "macro_f1",
    "pos_precision",
    "pos_recall",
    "pos_f1",
    "neg_precision",
    "neg_recall",
    "neg_f1",
    "tn",
    "fp",
    "fn",
    "tp",
    "feature_dim",
    "best_epoch",
    "train_time_s",
    "notes",
]


def load_data_and_artifacts():
    """Load cleaned datasets, Phase 2/3 result CSVs, frozen models, and fine-tuned predictions."""
    df_conv = pd.read_csv(DATA_DIR / "banglamanip_1293_conversations_clean.csv")
    df_turns = pd.read_csv(DATA_DIR / "banglamanip_1293_turns_labeled.csv")
    df_turns_all = pd.read_csv(DATA_DIR / "banglamanip_1293_turns_all.csv")

    tfidf_df = pd.read_csv(RES_DIR / "tfidf_baseline_1293.csv")
    frozen_df = pd.read_csv(RES_DIR / "frozen_banglabert_baselines_1293.csv")
    ft_df = pd.read_csv(RES_DIR / "finetuned_banglabert_results_1293.csv")
    epoch_df = pd.read_csv(RES_DIR / "finetuned_banglabert_epoch_history_1293.csv")

    ft_preds = np.load(RES_DIR / "finetuned_banglabert_predictions_1293.npz", allow_pickle=True)
    frozen_bundle = joblib.load(RES_DIR / "frozen_banglabert_models_1293.joblib")
    conv_embs = np.load(RES_DIR / "embeddings" / "frozen_banglabert_conv_1293.npy")
    turn_embs_all = np.load(RES_DIR / "embeddings" / "frozen_banglabert_turns_8376.npy")

    return {
        "df_conv": df_conv,
        "df_turns": df_turns,
        "df_turns_all": df_turns_all,
        "tfidf_df": tfidf_df,
        "frozen_df": frozen_df,
        "ft_df": ft_df,
        "epoch_df": epoch_df,
        "ft_preds": ft_preds,
        "frozen_bundle": frozen_bundle,
        "conv_embs": conv_embs,
        "turn_embs_all": turn_embs_all,
    }


def compute_frozen_predictions(art: dict) -> dict:
    """Recompute Stage-1 and Stage-2 predictions from saved frozen embeddings and models."""
    df_conv = art["df_conv"]
    df_turns_all = art["df_turns_all"]
    bundle = art["frozen_bundle"]
    conv_embs = art["conv_embs"]
    turn_embs_all = art["turn_embs_all"]

    # Build context embeddings identically to Phase 2 (mean pooling of all OTHER turns, no extra L2 renorm)
    ctx_embs_all = np.zeros_like(turn_embs_all)
    for _, grp in df_turns_all.groupby("conversation_id", sort=False):
        idxs = grp.index.to_numpy()
        embs = turn_embs_all[idxs]
        n = len(idxs)
        grp_sum = embs.sum(axis=0)
        for idx_i, emb_i in zip(idxs, embs):
            ctx_embs_all[idx_i] = (grp_sum - emb_i) / max(1, n - 1)

    labeled_mask = ~df_turns_all["is_uncertain"].values
    out = {}
    for split_name in ["dev", "test"]:
        c_mask = (df_conv["split"] == split_name).values
        t_mask = (df_turns_all["split"] == split_name).values & labeled_mask

        c_df = df_conv[c_mask].reset_index(drop=True)
        t_df = df_turns_all[t_mask].reset_index(drop=True)

        X_c = bundle["scalers"]["conversation"].transform(conv_embs[c_mask])
        X_t = bundle["scalers"]["turn_target"].transform(turn_embs_all[t_mask])
        X_tc = bundle["scalers"]["turn_target_context"].transform(
            np.hstack([turn_embs_all[t_mask], ctx_embs_all[t_mask]])
        )

        lr_models = bundle["models"]["frozen_banglabert_logreg"]
        svc_models = bundle["models"]["frozen_banglabert_linearsvc"]

        lr_c = lr_models["conversation"].predict(X_c)
        lr_t = lr_models["turn_target"].predict(X_t)
        lr_tc = lr_models["turn_target_context"].predict(X_tc)
        lr_e2e = apply_conversation_gate(t_df, c_df["conversation_id"].tolist(), lr_c, lr_tc)

        svc_c = svc_models["conversation"].predict(X_c)
        svc_t = svc_models["turn_target"].predict(X_t)
        svc_tc = svc_models["turn_target_context"].predict(X_tc)
        svc_e2e = apply_conversation_gate(t_df, c_df["conversation_id"].tolist(), svc_c, svc_tc)

        out[split_name] = {
            "c_df": c_df,
            "t_df": t_df,
            "lr_conv": lr_c,
            "lr_tgt": lr_t,
            "lr_tc": lr_tc,
            "lr_e2e": lr_e2e,
            "svc_conv": svc_c,
            "svc_tgt": svc_t,
            "svc_tc": svc_tc,
            "svc_e2e": svc_e2e,
        }

    # Sanity-check exact reproduction against saved Phase 2 CSV confusion matrix
    test_lr_row = art["frozen_df"][
        (art["frozen_df"]["model"] == "frozen_banglabert_logreg")
        & (art["frozen_df"]["task"] == "conversation")
        & (art["frozen_df"]["split"] == "test")
    ].iloc[0]
    tn, fp, fn, tp = [
        int(v) for v in confusion_matrix(out["test"]["c_df"]["label"], out["test"]["lr_conv"], labels=[0, 1]).ravel()
    ]
    assert (tn, fp, fn, tp) == (
        int(test_lr_row["tn"]),
        int(test_lr_row["fp"]),
        int(test_lr_row["fn"]),
        int(test_lr_row["tp"]),
    ), f"Mismatch reproducing Stage-1 Frozen+LR test matrix: {(tn, fp, fn, tp)}"
    return out


def build_consolidated_table(art: dict, frozen_preds: dict) -> pd.DataFrame:
    """Merge Phase 2 and Phase 3 CSVs plus the dev-justified Hybrid E2E Gated row."""
    frames = []
    for df in [art["tfidf_df"], art["frozen_df"]]:
        copy_df = df.copy()
        copy_df["best_epoch"] = "-"
        frames.append(copy_df[CONSOLIDATED_COLS])

    ft_copy = art["ft_df"].copy()
    ft_copy["best_epoch"] = ft_copy["best_epoch"].astype(str)
    frames.append(ft_copy[CONSOLIDATED_COLS])

    # Hybrid E2E diagnostic: dev-best Stage 1 (Frozen+LR) + dev-best Stage 2 (Fine-Tuned Turn+RetroContext)
    ft_preds = art["ft_preds"]
    hybrid_rows = []
    for split_name, tc_key in [("dev", "tc_dev_pred"), ("test", "tc_test_pred")]:
        c_df = frozen_preds[split_name]["c_df"]
        t_df = frozen_preds[split_name]["t_df"]
        stage1_lr = frozen_preds[split_name]["lr_conv"]
        stage2_ft = ft_preds[tc_key]
        hybrid_pred = apply_conversation_gate(t_df, c_df["conversation_id"].tolist(), stage1_lr, stage2_ft)

        lr_time = float(
            art["frozen_df"][
                (art["frozen_df"]["model"] == "frozen_banglabert_logreg")
                & (art["frozen_df"]["task"] == "conversation")
                & (art["frozen_df"]["split"] == split_name)
            ]["train_time_s"].iloc[0]
        )
        ft_tc_time = float(
            art["ft_df"][
                (art["ft_df"]["task"] == "turn_target_context") & (art["ft_df"]["split"] == split_name)
            ]["train_time_s"].iloc[0]
        )
        row = compute_metrics_row(
            t_df["label"].to_numpy(),
            hybrid_pred,
            task="turn_e2e",
            split=split_name,
            model_name="hybrid_e2e_frozen_lr_plus_ft_ctx",
            feature_dim=1536,
            train_time_s=lr_time + ft_tc_time,
            notes="Dev-selected Stage-1 Frozen+LR (C=0.01) gate + Stage-2 Fine-Tuned Turn+RetroContext (ep2)",
        )
        row["best_epoch"] = "LR+ep2"
        hybrid_rows.append(row)

    frames.append(pd.DataFrame(hybrid_rows)[CONSOLIDATED_COLS])
    merged = pd.concat(frames, ignore_index=True)
    merged["task_ord"] = merged["task"].map({k: i for i, k in enumerate(TASK_ORDER)})
    merged["split_ord"] = merged["split"].map({k: i for i, k in enumerate(SPLIT_ORDER)})
    merged["model_ord"] = merged["model"].map({k: i for i, k in enumerate(MODEL_ORDER)})
    merged = merged.sort_values(["task_ord", "split_ord", "model_ord"]).drop(
        columns=["task_ord", "split_ord", "model_ord"]
    )
    merged.to_csv(RES_DIR / "consolidated_comparison_1293.csv", index=False, encoding="utf-8-sig")
    return merged


def build_historical_vs_expanded(consolidated: pd.DataFrame) -> pd.DataFrame:
    """Build exact 400-conv historical vs. 1,293-conv source-grouped comparison table."""
    hist_specs = {
        "conversation": {
            "lr": 1.0000,
            "svc": 0.9805,
            "ft": 0.9798,
            "best": "Frozen BanglaBERT + LR",
            "takeaway": "Unseen movie domains drop absolute scores across all models; Frozen+LR still leads conversation level.",
        },
        "turn_target": {
            "lr": 0.8618,
            "svc": 0.8510,
            "ft": 0.9289,
            "best": "Fine-Tuned BanglaBERT",
            "takeaway": "Fine-tuned BanglaBERT stays strongest (+0.0380 over Frozen+LR), proving utterance-level adaptation.",
        },
        "turn_target_context": {
            "lr": 0.8981,
            "svc": 0.9125,
            "ft": 0.8801,
            "best": "Frozen BanglaBERT + LinearSVC",
            "takeaway": "Main RQ answered: Expanding to 1,293 convs reversed Fine-Tuned Turn+RetroContext from -0.0180 behind Frozen+LR to +0.0148 ahead.",
        },
        "turn_e2e": {
            "lr": 0.9105,
            "svc": 0.9236,
            "ft": 0.8917,
            "best": "Frozen BanglaBERT + LinearSVC",
            "takeaway": "Hybrid E2E (Frozen LR gate + FT RetroContext) tested alongside Frozen+LR and FT-only E2E to isolate Stage-1 FN leakage.",
        },
    }

    test_df = consolidated[consolidated["split"] == "test"]
    rows = []
    for task in TASK_ORDER:
        spec = hist_specs[task]

        def get_f1(model_key: str) -> float:
            return float(test_df[(test_df["task"] == task) & (test_df["model"] == model_key)]["macro_f1"].iloc[0])

        exp_lr = get_f1("frozen_banglabert_logreg")
        exp_svc = get_f1("frozen_banglabert_linearsvc")
        exp_ft = get_f1("finetuned_banglabert")
        best_row = test_df[test_df["task"] == task].sort_values("macro_f1", ascending=False).iloc[0]

        rows.append(
            {
                "task": task,
                "hist_400_frozen_lr_test_f1": round(spec["lr"], 4),
                "hist_400_frozen_svc_test_f1": round(spec["svc"], 4),
                "hist_400_finetuned_test_f1": round(spec["ft"], 4),
                "hist_400_best_model": spec["best"],
                "exp_1293_frozen_lr_test_f1": round(exp_lr, 4),
                "exp_1293_frozen_svc_test_f1": round(exp_svc, 4),
                "exp_1293_finetuned_test_f1": round(exp_ft, 4),
                "exp_1293_best_model": MODEL_LABELS[best_row["model"]],
                "exp_1293_best_test_f1": round(float(best_row["macro_f1"]), 4),
                "ft_vs_frozen_lr_delta_400": round(spec["ft"] - spec["lr"], 4),
                "ft_vs_frozen_lr_delta_1293": round(exp_ft - exp_lr, 4),
                "key_takeaway": spec["takeaway"],
            }
        )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(RES_DIR / "historical_400_vs_expanded_1293.csv", index=False, encoding="utf-8-sig")
    return comp_df


def _group_metrics_table(df: pd.DataFrame, group_col: str, y_true_col: str, y_pred: np.ndarray) -> pd.DataFrame:
    """Compute per-source accuracy, Macro-F1, and confusion counts."""
    work = df.copy()
    work["_pred"] = np.asarray(y_pred, dtype=int)
    rows = []
    for grp_val, sub in work.groupby(group_col, sort=True):
        yt = sub[y_true_col].to_numpy(dtype=int)
        yp = sub["_pred"].to_numpy(dtype=int)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel()]
        pos_rate = float(yt.mean())
        rows.append(
            {
                "source_type": grp_val,
                "n": len(sub),
                "pos_rate": f"{pos_rate:.1%}",
                "accuracy": f"{accuracy_score(yt, yp):.4f}",
                "macro_f1": f"{f1_score(yt, yp, average='macro', zero_division=0):.4f}",
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return pd.DataFrame(rows)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without requiring tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cells.append(f"{float(val):.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_error_analysis_report(art: dict, frozen_preds: dict, consolidated: pd.DataFrame) -> None:
    """Compute overfitting diagnostics, source breakdowns, gating trade-offs, and qualitative errors."""
    epoch_df = art["epoch_df"]
    ft_preds = art["ft_preds"]
    c_test = frozen_preds["test"]["c_df"]
    t_test = frozen_preds["test"]["t_df"].merge(
        c_test[["conversation_id", "source_type", "n_turns"]], on="conversation_id", how="left"
    )

    conv_lr_tbl = _group_metrics_table(c_test, "source_type", "label", frozen_preds["test"]["lr_conv"])
    conv_ft_tbl = _group_metrics_table(c_test, "source_type", "label", ft_preds["conv_test_pred"])
    turn_tgt_ft_tbl = _group_metrics_table(t_test, "source_type", "label", ft_preds["tgt_test_pred"])
    turn_tc_ft_tbl = _group_metrics_table(t_test, "source_type", "label", ft_preds["tc_test_pred"])

    # Stage-1 gate trade-off comparison on test turns
    tc_vs_e2e = consolidated[
        (consolidated["split"] == "test") & (consolidated["task"].isin(["turn_target_context", "turn_e2e"]))
    ][["task", "model", "macro_f1", "pos_precision", "pos_recall", "fp", "fn", "tp"]].copy()

    # Qualitative high-confidence error examples on held-out test set
    c_err = c_test.copy()
    c_err["ft_prob"] = ft_preds["conv_test_prob"]
    c_err["ft_pred"] = ft_preds["conv_test_pred"]
    c_err["lr_pred"] = frozen_preds["test"]["lr_conv"]
    c_fp = c_err[(c_err["label"] == 0) & (c_err["ft_pred"] == 1)].sort_values("ft_prob", ascending=False).head(5)
    c_fn = c_err[(c_err["label"] == 1) & (c_err["ft_pred"] == 0)].sort_values("ft_prob", ascending=True).head(5)

    t_err = t_test.copy()
    t_err["tc_prob"] = ft_preds["tc_test_prob"]
    t_err["tc_pred"] = ft_preds["tc_test_pred"]
    t_fp = t_err[(t_err["label"] == 0) & (t_err["tc_pred"] == 1)].sort_values("tc_prob", ascending=False).head(5)
    t_fn = t_err[(t_err["label"] == 1) & (t_err["tc_pred"] == 0)].sort_values("tc_prob", ascending=True).head(5)

    hyb_f1 = float(
        tc_vs_e2e[(tc_vs_e2e["task"] == "turn_e2e") & (tc_vs_e2e["model"] == "hybrid_e2e_frozen_lr_plus_ft_ctx")][
            "macro_f1"
        ].iloc[0]
    )
    lr_e2e_f1 = float(
        tc_vs_e2e[(tc_vs_e2e["task"] == "turn_e2e") & (tc_vs_e2e["model"] == "frozen_banglabert_logreg")][
            "macro_f1"
        ].iloc[0]
    )
    ft_e2e_f1 = float(
        tc_vs_e2e[(tc_vs_e2e["task"] == "turn_e2e") & (tc_vs_e2e["model"] == "finetuned_banglabert")][
            "macro_f1"
        ].iloc[0]
    )

    lines = [
        "# Overfitting & Error Analysis Report (1,293 Expanded Dataset)",
        "",
        "## 1. Training vs. Development Loss Overfitting Diagnosis",
        "",
        "Fine-tuning `csebuetnlp/banglabert` for 4 epochs (`lr=2e-5`, `weight_decay=0.01`) revealed clear late-epoch memorization after Epoch 2 on both turn-level tasks, confirming why **dev Macro-F1 early checkpointing** (`best_ep=2` for turn tasks, `best_ep=4` for conversation) was essential:",
        "",
        df_to_markdown(epoch_df),
        "",
        "- **Conversation-level:** `train_loss` drops `0.617 -> 0.273`, while `dev_loss` bottoms at Epoch 2 (`0.543`) and rises slightly to `0.701` by Epoch 4 while `dev_macro_f1` edges up to `0.7247` (test `0.7534`).",
        "- **Turn Target-only:** `dev_loss` rises sharply from `0.574` (Epoch 2) to `1.016` (Epoch 4) as `dev_macro_f1` drops from `0.7355` to `0.7081`. Selecting Epoch 2 generalizes cleanly to `0.7642` test Macro-F1.",
        "- **Turn+RetroContext:** `dev_loss` climbs steepest (`0.545 -> 0.682 -> 1.082 -> 1.232`), showing high capacity for memorizing training conversation contexts. Early checkpointing at Epoch 2 retains peak generalization (`dev 0.7394 -> test 0.7467`, zero dev-to-test drop).",
        "",
        "---",
        "",
        "## 2. Held-Out Test Performance by Unseen Source Domain (`n = 186` Convs, `1,103` Turns)",
        "",
        "All three held-out movie domains (`Andhadhun`, `Darlings`, `Haseen Dillruba`) contain **64.3%** manipulative conversations (`35.7%` benign), whereas `news article` (`n = 2`) is `100.0%` manipulative (`accuracy = pos_recall` only on that 2-sample slice). Almost all residual conversation and turn errors occur on the unseen movie domains (`Darlings`, `Haseen Dillruba`, `Andhadhun`), while `crossp`, `facebook post`, and `synthetic` reach `0.85–1.00` Macro-F1.",
        "",
        "### Conversation-Level: Frozen BanglaBERT + LR (`0.7788` Test Macro-F1)",
        df_to_markdown(conv_lr_tbl),
        "",
        "### Conversation-Level: Fine-Tuned BanglaBERT (`0.7534` Test Macro-F1)",
        df_to_markdown(conv_ft_tbl),
        "",
        "### Turn Target-only: Fine-Tuned BanglaBERT (`0.7642` Test Macro-F1)",
        df_to_markdown(turn_tgt_ft_tbl),
        "",
        "### Turn+RetroContext: Fine-Tuned BanglaBERT (`0.7467` Test Macro-F1)",
        df_to_markdown(turn_tc_ft_tbl),
        "",
        "---",
        "",
        "## 3. Stage-1 Conversation Gate Trade-Off (`Turn+RetroContext` vs. `Turn E2E Gated`)",
        "",
        df_to_markdown(tc_vs_e2e),
        "",
        "- **Precision gain vs. FN propagation:** Applying Stage-1 gating consistently cuts turn false positives (`Frozen+LR`: `198 -> 137`; `Fine-Tuned`: `112 -> 83`), raising positive precision. However, whenever Stage 1 misses a manipulative conversation (`fn=18` for Frozen+LR vs. `fn=23` for Fine-Tuned), every manipulative turn inside it is forced to `0` (`Frozen+LR fn`: `81 -> 107`; `Fine-Tuned fn`: `131 -> 153`).",
        f"- **Hybrid E2E vs. Single-Family E2E (`{hyb_f1:.4f}` vs. `{lr_e2e_f1:.4f}` Frozen+LR and `{ft_e2e_f1:.4f}` Fine-Tuned):** Swapping Stage 1 to `Frozen+LR` (`18` conv FNs) while keeping Stage 2 as `Fine-Tuned Turn+RetroContext` changes test Macro-F1 by `{hyb_f1 - ft_e2e_f1:+.4f}` relative to `Fine-Tuned E2E` (`{ft_e2e_f1:.4f} -> {hyb_f1:.4f}`).",
        "",
        "---",
        "",
        "## 4. High-Confidence Error Inspection (Held-Out Test)",
        "",
        "### Top Fine-Tuned Conversation False Positives (Benign labeled `0`, predicted `1`)",
        df_to_markdown(c_fp[["conversation_id", "source_type", "n_turns", "ft_prob", "lr_pred"]]),
        "",
        "### Top Fine-Tuned Conversation False Negatives (Manipulative labeled `1`, predicted `0`)",
        df_to_markdown(c_fn[["conversation_id", "source_type", "n_turns", "ft_prob", "lr_pred"]]),
        "",
        "### Top Fine-Tuned `Turn+RetroContext` False Positives",
        df_to_markdown(t_fp[["conversation_id", "turn_id", "source_type", "n_turns", "tc_prob"]]),
        "",
        "### Top Fine-Tuned `Turn+RetroContext` False Negatives",
        df_to_markdown(t_fn[["conversation_id", "turn_id", "source_type", "n_turns", "tc_prob"]]),
        "",
    ]

    (RES_DIR / "error_analysis_1293.md").write_text("\n".join(lines), encoding="utf-8")


def plot_loss_and_f1_curves(epoch_df: pd.DataFrame) -> None:
    """Figure 1: 2x3 train/dev loss and dev Macro-F1 trajectories over Epochs 1-4."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True)
    tasks = ["conversation", "turn_target", "turn_target_context"]

    for col_idx, task in enumerate(tasks):
        sub = epoch_df[epoch_df["task"] == task].sort_values("epoch")
        epochs = sub["epoch"].to_numpy()
        best_row = sub.loc[sub["dev_macro_f1"].idxmax()]
        best_ep = int(best_row["epoch"])
        best_f1 = float(best_row["dev_macro_f1"])

        ax_top = axes[0, col_idx]
        ax_top.plot(epochs, sub["train_loss"], marker="o", linewidth=2.2, color="#1f77b4", label="Train Loss")
        ax_top.plot(epochs, sub["dev_loss"], marker="s", linewidth=2.2, color="#d62728", label="Dev Loss")
        ax_top.axvline(best_ep, linestyle="--", color="#2ca02c", linewidth=1.4, label=f"Best Ep ({best_ep})")
        ax_top.set_title(TASK_LABELS[task], fontsize=12, fontweight="bold", pad=8)
        ax_top.set_ylim(0.05, 1.38)
        ax_top.grid(alpha=0.25)
        if col_idx == 0:
            ax_top.set_ylabel("Cross-Entropy Loss", fontsize=10.5, fontweight="bold")
        ax_top.legend(loc="upper left", fontsize=8.5, frameon=True)

        ax_bot = axes[1, col_idx]
        ax_bot.plot(epochs, sub["dev_macro_f1"], marker="o", linewidth=2.2, color="#2b5c8f", label="Dev Macro-F1")
        ax_bot.scatter([best_ep], [best_f1], s=140, marker="*", color="#ff7f0e", zorder=5, label=f"Best: {best_f1:.4f}")
        ax_bot.axvline(best_ep, linestyle="--", color="#2ca02c", linewidth=1.4)
        ax_bot.annotate(
            f"{best_f1:.4f} (ep {best_ep})",
            xy=(best_ep, best_f1),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#b35300",
        )
        ax_bot.set_xticks([1, 2, 3, 4])
        ax_bot.set_ylim(0.64, 0.78)
        ax_bot.set_xlabel("Epoch", fontsize=10.5)
        ax_bot.grid(alpha=0.25)
        if col_idx == 0:
            ax_bot.set_ylabel("Dev Macro-F1", fontsize=10.5, fontweight="bold")
        ax_bot.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "BanglaBERT Fine-Tuning Curves (1,293 Expanded Dataset): Overfitting After Epoch 2 on Turn Tasks",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(VIZ_DIR / "loss_and_f1_curves_1293.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(consolidated: pd.DataFrame) -> None:
    """Figure 2: Held-out Test Macro-F1 across all 4 tasks and models."""
    test_df = consolidated[consolidated["split"] == "test"]
    base_models = [
        ("tfidf_logreg", "TF-IDF + LR", "#8c8c8c"),
        ("frozen_banglabert_logreg", "Frozen BanglaBERT + LR", "#2b7bba"),
        ("frozen_banglabert_linearsvc", "Frozen BanglaBERT + LinearSVC", "#4ea72e"),
        ("finetuned_banglabert", "Fine-Tuned BanglaBERT", "#e66101"),
    ]

    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    x = np.arange(len(TASK_ORDER))
    width = 0.165

    for idx, (mkey, mlabel, color) in enumerate(base_models):
        offsets = x + (idx - 1.5) * width
        vals = [
            float(test_df[(test_df["task"] == t) & (test_df["model"] == mkey)]["macro_f1"].iloc[0])
            for t in TASK_ORDER
        ]
        # Shift Turn E2E bars slightly left to leave room for the 5th Hybrid E2E bar
        offsets_adj = offsets.copy()
        offsets_adj[-1] -= width * 0.5
        bars = ax.bar(offsets_adj, vals, width=width * 0.92, label=mlabel, color=color, edgecolor="white")
        for b, val in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.004,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                rotation=90,
                fontweight="bold" if val >= 0.745 else "normal",
            )

    # Add Hybrid E2E only on Turn E2E Gated
    hyb_val = float(
        test_df[
            (test_df["task"] == "turn_e2e") & (test_df["model"] == "hybrid_e2e_frozen_lr_plus_ft_ctx")
        ]["macro_f1"].iloc[0]
    )
    hyb_x = x[-1] + 2.0 * width
    hyb_bar = ax.bar(
        [hyb_x],
        [hyb_val],
        width=width * 0.92,
        label="Hybrid E2E (Frozen LR + FT Ctx)",
        color="#7b3294",
        hatch="//",
        edgecolor="white",
    )
    ax.text(
        hyb_bar[0].get_x() + hyb_bar[0].get_width() / 2,
        hyb_val + 0.004,
        f"{hyb_val:.3f}",
        ha="center",
        va="bottom",
        fontsize=8.3,
        rotation=90,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER], fontsize=11, fontweight="bold")
    ax.set_ylim(0.58, 0.855)
    ax.set_ylabel("Held-Out Test Macro-F1", fontsize=11, fontweight="bold")
    ax.set_title(
        "Held-Out Test Macro-F1 Comparison on Expanded 1,293-Conversation Dataset (Source-Grouped)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "model_comparison_macro_f1_1293.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(consolidated: pd.DataFrame) -> None:
    """Figure 3: 1x4 held-out test confusion matrices for the top model per task."""
    test_df = consolidated[consolidated["split"] == "test"]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))

    for idx, task in enumerate(TASK_ORDER):
        best_row = test_df[test_df["task"] == task].sort_values("macro_f1", ascending=False).iloc[0]
        cm = np.array([[int(best_row["tn"]), int(best_row["fp"])], [int(best_row["fn"]), int(best_row["tp"])]])
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = cm / np.where(row_sums == 0, 1, row_sums) * 100.0

        ax = axes[idx]
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for r in range(2):
            for c in range(2):
                txt_color = "white" if pct[r, c] > 55 else "#111111"
                ax.text(
                    c,
                    r,
                    f"{cm[r, c]}\n({pct[r, c]:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=10.5,
                    fontweight="bold",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=9.5)
        ax.set_yticklabels(["True 0", "True 1"] if idx == 0 else ["", ""], fontsize=9.5)
        short_model = MODEL_LABELS[best_row["model"]].replace("Frozen BanglaBERT", "Frozen").replace("Fine-Tuned BanglaBERT", "Fine-Tuned")
        ax.set_title(
            f"{TASK_LABELS[task]}\n{short_model}\n(F1={best_row['macro_f1']:.4f})",
            fontsize=10,
            fontweight="bold",
            pad=8,
        )

    fig.suptitle(
        "Held-Out Test Confusion Matrices of Top Performing Models (n = 186 Convs / 1,103 Labeled Turns)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "confusion_matrices_1293.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dev_vs_test_generalization(consolidated: pd.DataFrame) -> None:
    """Figure 4: Dev vs. Test Macro-F1 stability for Frozen+LR vs. Fine-Tuned BanglaBERT."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    panels = [
        ("frozen_banglabert_logreg", "Frozen BanglaBERT + Logistic Regression"),
        ("finetuned_banglabert", "Fine-Tuned BanglaBERT (Dev-Best Checkpoint)"),
    ]

    x = np.arange(len(TASK_ORDER))
    w = 0.34
    for ax, (mkey, title) in zip(axes, panels):
        dev_vals = [
            float(
                consolidated[
                    (consolidated["task"] == t) & (consolidated["model"] == mkey) & (consolidated["split"] == "dev")
                ]["macro_f1"].iloc[0]
            )
            for t in TASK_ORDER
        ]
        test_vals = [
            float(
                consolidated[
                    (consolidated["task"] == t) & (consolidated["model"] == mkey) & (consolidated["split"] == "test")
                ]["macro_f1"].iloc[0]
            )
            for t in TASK_ORDER
        ]
        b1 = ax.bar(x - w / 2, dev_vals, width=w, color="#6baed6", label="Dev (Unseen Movies Set A)")
        b2 = ax.bar(x + w / 2, test_vals, width=w, color="#08519c", label="Test (Unseen Movies Set B)")

        for b, val in list(zip(b1, dev_vals)) + list(zip(b2, test_vals)):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER], fontsize=9.5, rotation=12, ha="right")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylim(0.66, 0.82)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.8, frameon=True)

    axes[0].set_ylabel("Macro-F1", fontsize=11, fontweight="bold")
    fig.suptitle(
        "Dev vs. Held-Out Test Generalization Stability Across Disjoint Unseen Movie Domains",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "dev_vs_test_generalization_1293.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    art = load_data_and_artifacts()
    frozen_preds = compute_frozen_predictions(art)

    consolidated = build_consolidated_table(art, frozen_preds)
    hist_comp = build_historical_vs_expanded(consolidated)
    write_error_analysis_report(art, frozen_preds, consolidated)

    plot_loss_and_f1_curves(art["epoch_df"])
    plot_model_comparison(consolidated)
    plot_confusion_matrices(consolidated)
    plot_dev_vs_test_generalization(consolidated)

    print("=== Consolidated Held-Out Test Summary ===")
    print(
        consolidated[consolidated["split"] == "test"][
            ["task", "model", "accuracy", "macro_f1", "pos_f1", "neg_f1", "tn", "fp", "fn", "tp", "best_epoch"]
        ].to_string(index=False)
    )
    print("\n=== Historical 400 vs Expanded 1,293 Summary ===")
    print(
        hist_comp[
            [
                "task",
                "hist_400_frozen_lr_test_f1",
                "hist_400_finetuned_test_f1",
                "exp_1293_frozen_lr_test_f1",
                "exp_1293_finetuned_test_f1",
                "ft_vs_frozen_lr_delta_400",
                "ft_vs_frozen_lr_delta_1293",
                "exp_1293_best_model",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved Phase 4 results -> {RES_DIR} and figures -> {VIZ_DIR}")


if __name__ == "__main__":
    main()
