"""Shared evaluation and conversation-gating helpers for Phase 2–4 experiments."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def compute_metrics_row(
    y_true,
    y_pred,
    *,
    task: str,
    split: str,
    model_name: str,
    feature_dim: int,
    train_time_s: float,
    notes: str = "",
) -> dict:
    """Compute full binary + macro metrics matching PART 9 evaluation requirements."""
    yt = np.asarray(list(y_true), dtype=int)
    yp = np.asarray(list(y_pred), dtype=int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel()]
    return {
        "task": task,
        "split": split,
        "model": model_name,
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
        "feature_dim": int(feature_dim),
        "train_time_s": round(float(train_time_s), 4),
        "notes": notes,
    }


def apply_conversation_gate(turn_df, conv_ids, conv_preds, turn_preds) -> np.ndarray:
    """Suppress positive turn predictions when Stage-1 conversation prediction is 0."""
    gate_map = dict(zip(conv_ids, np.asarray(conv_preds, dtype=int)))
    gated = np.asarray(turn_preds, dtype=int).copy()
    for idx, cid in enumerate(turn_df["conversation_id"].tolist()):
        if gate_map[cid] == 0:
            gated[idx] = 0
    return gated
