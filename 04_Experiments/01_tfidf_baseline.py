"""Phase 2 (Step 1): Lightweight Corrected Bangla Word TF-IDF + Logistic Regression Baseline.

Evaluates the expanded 1,293-conversation dataset across all 4 tasks:
  1. conversation
  2. turn_target
  3. turn_target_context (target + rest-of-conversation context, no speaker headers)
  4. turn_e2e (gated using Stage-1 predicted conversation labels)

Outputs:
  - Research/05_Results/tfidf_baseline_1293.csv
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from metrics_utils import apply_conversation_gate, compute_metrics_row

SEED = 42
# Preserves Unicode Bangla dependent vowel signs (kar), hasanta, and Bengali digits
BANGLA_TOKEN_PATTERN = r"(?u)[\u0981-\u09E3\u09E6-\u09EF]+|[A-Za-z0-9]{2,}"

EXP_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = EXP_DIR.parent
DATA_DIR = RESEARCH_DIR / "01_Dataset"
RESULTS_DIR = RESEARCH_DIR / "05_Results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        token_pattern=BANGLA_TOKEN_PATTERN,
        ngram_range=(1, 2),
        max_features=10000,
        min_df=2,
        sublinear_tf=True,
    )


def fit_eval_lr(X_tr, y_tr, X_dv, y_dv, X_te, y_te, task: str, note: str):
    t0 = time.perf_counter()
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf.fit(X_tr, y_tr)
    elapsed = time.perf_counter() - t0
    dv_pred = clf.predict(X_dv)
    te_pred = clf.predict(X_te)
    rows = [
        compute_metrics_row(y_dv, dv_pred, task=task, split="dev", model_name="tfidf_logreg", feature_dim=X_tr.shape[1], train_time_s=elapsed, notes=note),
        compute_metrics_row(y_te, te_pred, task=task, split="test", model_name="tfidf_logreg", feature_dim=X_tr.shape[1], train_time_s=elapsed, notes=note),
    ]
    return rows, dv_pred, te_pred


def main() -> None:
    df_conv = pd.read_csv(DATA_DIR / "banglamanip_1293_conversations_clean.csv")
    df_turns = pd.read_csv(DATA_DIR / "banglamanip_1293_turns_labeled.csv")

    tr_c = df_conv[df_conv["split"] == "train"].reset_index(drop=True)
    dv_c = df_conv[df_conv["split"] == "dev"].reset_index(drop=True)
    te_c = df_conv[df_conv["split"] == "test"].reset_index(drop=True)

    tr_t = df_turns[df_turns["split"] == "train"].reset_index(drop=True)
    dv_t = df_turns[df_turns["split"] == "dev"].reset_index(drop=True)
    te_t = df_turns[df_turns["split"] == "test"].reset_index(drop=True)

    # Assert zero conversation overlap across splits
    assert not (set(tr_c["conversation_id"]) & set(dv_c["conversation_id"]))
    assert not (set(tr_c["conversation_id"]) & set(te_c["conversation_id"]))
    assert not (set(dv_c["conversation_id"]) & set(te_c["conversation_id"]))

    records = []

    # 1. Conversation-level TF-IDF (fit strictly on train)
    vec_c = make_tfidf()
    X_tr_c = vec_c.fit_transform(tr_c["full_conversation_no_headers"].fillna(""))
    X_dv_c = vec_c.transform(dv_c["full_conversation_no_headers"].fillna(""))
    X_te_c = vec_c.transform(te_c["full_conversation_no_headers"].fillna(""))
    r_c, dv_c_pred, te_c_pred = fit_eval_lr(
        X_tr_c, tr_c["label"], X_dv_c, dv_c["label"], X_te_c, te_c["label"],
        task="conversation", note="Corrected Bangla Word TF-IDF + Balanced LR (C=1.0)",
    )
    records.extend(r_c)

    # 2. Turn Target-only TF-IDF (fit strictly on train)
    vec_t = make_tfidf()
    X_tr_t = vec_t.fit_transform(tr_t["text"].fillna(""))
    X_dv_t = vec_t.transform(dv_t["text"].fillna(""))
    X_te_t = vec_t.transform(te_t["text"].fillna(""))
    r_t, _, _ = fit_eval_lr(
        X_tr_t, tr_t["label"], X_dv_t, dv_t["label"], X_te_t, te_t["label"],
        task="turn_target", note="Corrected Bangla Word TF-IDF + Balanced LR (C=1.0)",
    )
    records.extend(r_t)

    # 3. Turn + Retrospective Context TF-IDF (fit strictly on train)
    vec_ctx = make_tfidf()
    X_tr_ctx = vec_ctx.fit_transform(tr_t["context_no_headers"].fillna(""))
    X_dv_ctx = vec_ctx.transform(dv_t["context_no_headers"].fillna(""))
    X_te_ctx = vec_ctx.transform(te_t["context_no_headers"].fillna(""))

    X_tr_tc = hstack([X_tr_t, X_tr_ctx])
    X_dv_tc = hstack([X_dv_t, X_dv_ctx])
    X_te_tc = hstack([X_te_t, X_te_ctx])
    r_tc, dv_tc_pred, te_tc_pred = fit_eval_lr(
        X_tr_tc, tr_t["label"], X_dv_tc, dv_t["label"], X_te_tc, te_t["label"],
        task="turn_target_context", note="Corrected Bangla Word TF-IDF [target + retro context] + Balanced LR",
    )
    records.extend(r_tc)

    # 4. End-to-End Gated (uses PREDICTED Stage-1 conversation labels)
    dv_e2e_pred = apply_conversation_gate(dv_t, dv_c["conversation_id"].tolist(), dv_c_pred, dv_tc_pred)
    te_e2e_pred = apply_conversation_gate(te_t, te_c["conversation_id"].tolist(), te_c_pred, te_tc_pred)
    t_total = r_c[0]["train_time_s"] + r_tc[0]["train_time_s"]
    records.append(
        compute_metrics_row(
            dv_t["label"], dv_e2e_pred, task="turn_e2e", split="dev",
            model_name="tfidf_logreg", feature_dim=X_tr_tc.shape[1], train_time_s=t_total,
            notes="Stage-1 predicted TF-IDF gate + Turn+RetroContext TF-IDF",
        )
    )
    records.append(
        compute_metrics_row(
            te_t["label"], te_e2e_pred, task="turn_e2e", split="test",
            model_name="tfidf_logreg", feature_dim=X_tr_tc.shape[1], train_time_s=t_total,
            notes="Stage-1 predicted TF-IDF gate + Turn+RetroContext TF-IDF",
        )
    )

    out_df = pd.DataFrame(records)
    out_path = RESULTS_DIR / "tfidf_baseline_1293.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved TF-IDF baseline -> {out_path}")
    print(out_df[["task", "split", "accuracy", "macro_f1", "pos_f1", "neg_f1", "tn", "fp", "fn", "tp", "feature_dim"]].to_string(index=False))


if __name__ == "__main__":
    main()
