"""Phase 2 (Step 2): Frozen csebuetnlp/banglabert + Logistic Regression & LinearSVC Baselines.

Extracts 768-d L2-normalized mean-pooled frozen embeddings from `csebuetnlp/banglabert`
(caching to Research/05_Results/embeddings/ for reuse), builds [target, retro_context]
1,536-d turn features (preserving uncertain turns in dialogue context), tunes C strictly
on `dev` Macro-F1, and evaluates across all 4 tasks:
  1. conversation
  2. turn_target (causal)
  3. turn_target_context (retrospective)
  4. turn_e2e (Stage-1 predicted conversation gate + Stage-2 Turn+RetroContext)

Outputs:
  - Research/05_Results/embeddings/frozen_banglabert_conv_1293.npy
  - Research/05_Results/embeddings/frozen_banglabert_turns_8376.npy
  - Research/05_Results/frozen_banglabert_baselines_1293.csv
  - Research/05_Results/frozen_banglabert_models_1293.joblib
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

from metrics_utils import apply_conversation_gate, compute_metrics_row

SEED = 42
MODEL_ID = "csebuetnlp/banglabert"

EXP_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = EXP_DIR.parent
DATA_DIR = RESEARCH_DIR / "01_Dataset"
RESULTS_DIR = RESEARCH_DIR / "05_Results"
EMB_DIR = RESULTS_DIR / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

CONV_EMB_PATH = EMB_DIR / "frozen_banglabert_conv_1293.npy"
TURN_EMB_PATH = EMB_DIR / "frozen_banglabert_turns_8376.npy"
OUT_CSV = RESULTS_DIR / "frozen_banglabert_baselines_1293.csv"
OUT_JOBLIB = RESULTS_DIR / "frozen_banglabert_models_1293.joblib"


@torch.no_grad()
def extract_frozen_embeddings(
    texts: list[str],
    tokenizer,
    model,
    device: torch.device,
    max_length: int,
    batch_size: int = 48,
    label: str = "texts",
) -> np.ndarray:
    """Extract L2-normalized mean-pooled frozen embeddings with length-sorted batching."""
    n = len(texts)
    lengths = [len(str(t)) for t in texts]
    order = np.argsort(lengths)
    sorted_texts = [str(texts[i]) for i in order]

    embs_sorted = np.zeros((n, 768), dtype=np.float32)
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_txt = sorted_texts[start:end]
        enc = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        hidden = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs_sorted[start:end] = pooled.cpu().numpy()

        if ((start // batch_size) + 1) % 25 == 0 or end == n:
            elapsed = time.perf_counter() - t0
            print(f"  [{label}] {end}/{n} embedded ({elapsed:.1f}s)", flush=True)

    embs = np.zeros_like(embs_sorted)
    embs[order] = embs_sorted
    return embs


def tune_classifier_on_dev(
    X_tr, y_tr, X_dv, y_dv, candidates, build_fn
):
    best = None
    for idx, c_val in enumerate(candidates):
        clf = build_fn(c_val)
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0
        dv_pred = clf.predict(X_dv)
        dv_f1 = float(f1_score(y_dv, dv_pred, average="macro", zero_division=0))
        dv_acc = float(accuracy_score(y_dv, dv_pred))
        # Prefer higher dev Macro-F1, then dev Acc, then stronger regularization (smaller C)
        key = (round(dv_f1, 12), round(dv_acc, 12), -c_val, -idx)
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "clf": clf,
                "C": c_val,
                "train_time_s": train_s,
                "dev_f1": dv_f1,
            }
    return best


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, min(os.cpu_count() or 4, 8)))

    df_conv = pd.read_csv(DATA_DIR / "banglamanip_1293_conversations_clean.csv")
    df_turns_all = pd.read_csv(DATA_DIR / "banglamanip_1293_turns_all.csv")

    assert len(df_conv) == 1293
    assert len(df_turns_all) == 8376

    if CONV_EMB_PATH.exists() and TURN_EMB_PATH.exists():
        print("Loading cached frozen BanglaBERT embeddings from disk...", flush=True)
        conv_embs = np.load(CONV_EMB_PATH)
        all_turn_embs = np.load(TURN_EMB_PATH)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {MODEL_ID} on {device} for frozen feature extraction...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModel.from_pretrained(MODEL_ID).to(device)
        model.eval()

        conv_embs = extract_frozen_embeddings(
            df_conv["full_conversation_no_headers"].fillna("").tolist(),
            tokenizer, model, device, max_length=384, batch_size=32, label="conv_1293",
        )
        np.save(CONV_EMB_PATH, conv_embs)

        all_turn_embs = extract_frozen_embeddings(
            df_turns_all["text"].fillna("").tolist(),
            tokenizer, model, device, max_length=128, batch_size=64, label="turns_8376",
        )
        np.save(TURN_EMB_PATH, all_turn_embs)
        print(f"Cached embeddings -> {CONV_EMB_PATH.name}, {TURN_EMB_PATH.name}", flush=True)

    assert conv_embs.shape == (1293, 768)
    assert all_turn_embs.shape == (8376, 768)

    # Reconstruct retrospective context embedding for each turn (mean of other turns in same conv,
    # preserving uncertain turns in conversation context).
    ctx_embs_all = np.zeros_like(all_turn_embs)
    for _, idxs in df_turns_all.groupby("conversation_id").indices.items():
        grp = all_turn_embs[idxs]
        grp_sum = grp.sum(axis=0)
        n_t = len(idxs)
        for i in idxs:
            ctx_embs_all[i] = (grp_sum - all_turn_embs[i]) / max(1, n_t - 1)

    # Split masks (exact split alignment preserved)
    tr_c_df = df_conv[df_conv["split"] == "train"].reset_index(drop=True)
    dv_c_df = df_conv[df_conv["split"] == "dev"].reset_index(drop=True)
    te_c_df = df_conv[df_conv["split"] == "test"].reset_index(drop=True)

    X_tr_c_raw = conv_embs[(df_conv["split"] == "train").values]
    X_dv_c_raw = conv_embs[(df_conv["split"] == "dev").values]
    X_te_c_raw = conv_embs[(df_conv["split"] == "test").values]

    labeled_mask = ~df_turns_all["is_uncertain"].values
    tr_t_mask = (df_turns_all["split"] == "train").values & labeled_mask
    dv_t_mask = (df_turns_all["split"] == "dev").values & labeled_mask
    te_t_mask = (df_turns_all["split"] == "test").values & labeled_mask

    dv_t_df = df_turns_all[dv_t_mask].reset_index(drop=True)
    te_t_df = df_turns_all[te_t_mask].reset_index(drop=True)

    X_tr_t_raw = all_turn_embs[tr_t_mask]
    X_dv_t_raw = all_turn_embs[dv_t_mask]
    X_te_t_raw = all_turn_embs[te_t_mask]

    X_tr_tc_raw = np.hstack([X_tr_t_raw, ctx_embs_all[tr_t_mask]])
    X_dv_tc_raw = np.hstack([X_dv_t_raw, ctx_embs_all[dv_t_mask]])
    X_te_tc_raw = np.hstack([X_te_t_raw, ctx_embs_all[te_t_mask]])

    y_tr_c = tr_c_df["label"].to_numpy()
    y_dv_c = dv_c_df["label"].to_numpy()
    y_te_c = te_c_df["label"].to_numpy()

    y_tr_t = df_turns_all.loc[tr_t_mask, "label"].to_numpy()
    y_dv_t = dv_t_df["label"].to_numpy()
    y_te_t = te_t_df["label"].to_numpy()

    # Fit StandardScaler strictly on train
    scalers = {}
    task_mats = {}
    for tname, (Xtr, Xdv, Xte, ytr, ydv, yte) in [
        ("conversation", (X_tr_c_raw, X_dv_c_raw, X_te_c_raw, y_tr_c, y_dv_c, y_te_c)),
        ("turn_target", (X_tr_t_raw, X_dv_t_raw, X_te_t_raw, y_tr_t, y_dv_t, y_te_t)),
        ("turn_target_context", (X_tr_tc_raw, X_dv_tc_raw, X_te_tc_raw, y_tr_t, y_dv_t, y_te_t)),
    ]:
        sc = StandardScaler()
        task_mats[tname] = {
            "X_tr": sc.fit_transform(Xtr),
            "X_dv": sc.transform(Xdv),
            "X_te": sc.transform(Xte),
            "y_tr": ytr,
            "y_dv": ydv,
            "y_te": yte,
        }
        scalers[tname] = sc

    records = []
    trained_models = {}

    specs = [
        (
            "frozen_banglabert_logreg",
            [0.01, 0.1, 1.0, 10.0],
            lambda c: LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=SEED),
        ),
        (
            "frozen_banglabert_linearsvc",
            [0.001, 0.01, 0.1, 1.0, 10.0],
            lambda c: LinearSVC(C=c, loss="squared_hinge", class_weight="balanced", dual="auto", max_iter=5000, random_state=SEED),
        ),
    ]

    for mname, c_grid, builder in specs:
        trained_models[mname] = {}
        preds_cache = {}
        times_cache = {}
        c_cache = {}

        for tname in ["conversation", "turn_target", "turn_target_context"]:
            td = task_mats[tname]
            best = tune_classifier_on_dev(td["X_tr"], td["y_tr"], td["X_dv"], td["y_dv"], c_grid, builder)
            clf = best["clf"]
            trained_models[mname][tname] = clf
            c_cache[tname] = best["C"]
            times_cache[tname] = best["train_time_s"]

            dv_pred = clf.predict(td["X_dv"])
            te_pred = clf.predict(td["X_te"])
            preds_cache[tname] = (dv_pred, te_pred)
            note = f"Frozen {MODEL_ID} + {mname} (dev-selected C={best['C']})"

            records.append(compute_metrics_row(td["y_dv"], dv_pred, task=tname, split="dev", model_name=mname, feature_dim=td["X_tr"].shape[1], train_time_s=best["train_time_s"], notes=note))
            records.append(compute_metrics_row(td["y_te"], te_pred, task=tname, split="test", model_name=mname, feature_dim=td["X_tr"].shape[1], train_time_s=best["train_time_s"], notes=note))

        # E2E Gated using Stage-1 PREDICTED conversation labels
        dv_e2e = apply_conversation_gate(dv_t_df, dv_c_df["conversation_id"].tolist(), preds_cache["conversation"][0], preds_cache["turn_target_context"][0])
        te_e2e = apply_conversation_gate(te_t_df, te_c_df["conversation_id"].tolist(), preds_cache["conversation"][1], preds_cache["turn_target_context"][1])
        e2e_note = f"Stage-1 pred gate (C={c_cache['conversation']}) + Stage-2 Turn+RetroContext (C={c_cache['turn_target_context']})"
        e2e_time = times_cache["conversation"] + times_cache["turn_target_context"]

        records.append(compute_metrics_row(y_dv_t, dv_e2e, task="turn_e2e", split="dev", model_name=mname, feature_dim=1536, train_time_s=e2e_time, notes=e2e_note))
        records.append(compute_metrics_row(y_te_t, te_e2e, task="turn_e2e", split="test", model_name=mname, feature_dim=1536, train_time_s=e2e_time, notes=e2e_note))

    res_df = pd.DataFrame(records)
    res_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    joblib.dump({"scalers": scalers, "models": trained_models}, OUT_JOBLIB)

    print(f"\nSaved Frozen BanglaBERT baselines -> {OUT_CSV}")
    print(res_df[["model", "task", "split", "accuracy", "macro_f1", "pos_f1", "neg_f1", "tn", "fp", "fn", "tp", "notes"]].to_string(index=False))


if __name__ == "__main__":
    main()
