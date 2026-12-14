"""Phase 1: Data cleaning, Unicode turn parsing, and source-aware 70/15/15 splitting.

Reads the archival copy of the expanded workbook:
  Research/01_Dataset/BanglaManip_Dataset_New_Original.xlsx

Applies user-approved Phase 1 policies (with full row-level traceability):
  1. Upgraded Unicode speaker turn parser (recovering Bangla & alphanumeric tags).
  2. Invalid manipulative/uncertain turn IDs not present in parsed turns dropped + logged.
  3. Overlapping manipulative & uncertain turn IDs resolved conservatively to uncertain + logged.
  4. Source-aware 70/15/15 split keeping whole specific movie/drama titles together
     (no title leakage across train/dev/test) and stratifying broad categories.

Outputs:
  - Research/01_Dataset/banglamanip_1293_conversations_clean.csv
  - Research/01_Dataset/banglamanip_1293_turns_all.csv
  - Research/01_Dataset/banglamanip_1293_turns_labeled.csv
  - Research/03_Preprocessing/cleaning_log.csv
  - Research/03_Preprocessing/split_summary.md
"""

import itertools
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

PREP_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = PREP_DIR.parent
DATA_DIR = RESEARCH_DIR / "01_Dataset"

XLSX_PATH = DATA_DIR / "BanglaManip_Dataset_New_Original.xlsx"
OUT_CONV_CSV = DATA_DIR / "banglamanip_1293_conversations_clean.csv"
OUT_TURNS_ALL_CSV = DATA_DIR / "banglamanip_1293_turns_all.csv"
OUT_TURNS_LABELED_CSV = DATA_DIR / "banglamanip_1293_turns_labeled.csv"
OUT_LOG_CSV = PREP_DIR / "cleaning_log.csv"
OUT_SPLIT_MD = PREP_DIR / "split_summary.md"

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

# Upgraded Unicode-safe speaker regex with DOTALL for multi-line Bangla utterances
UNICODE_TURN_PATTERN = re.compile(
    r"(?m)^[ \t]*(T\d+)-\s*([^\n:]{1,40})[ \t]*:[ \t]*(.*?)"
    r"(?=^[ \t]*T\d+-\s*[^\n:]{1,40}[ \t]*:|\Z)",
    re.DOTALL,
)
HEADER_PREFIX_PATTERN = re.compile(
    r"(?m)^[ \t]*T\d+-\s*[^\n:]{1,40}[ \t]*:[ \t]*"
)


def _col_to_idx(ref: str) -> int:
    idx = 0
    for ch in ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def read_conversation_sheet(xlsx_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(xlsx_path) as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        target = None
        for sh in wb_root.findall(".//m:sheet", NS):
            if "conversation" in sh.attrib["name"].lower():
                rid = sh.attrib[
                    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                ]
                target = rid_map[rid]
                break
        if target is None:
            raise ValueError("Could not find 'conversation data' sheet.")

        xml_p = target if target.startswith("xl/") else f"xl/{target.lstrip('/')}"
        s_root = ET.fromstring(zf.read(xml_p))

        rows, max_c = [], 0
        for row in s_root.findall(".//m:sheetData/m:row", NS):
            rv = {}
            for c in row.findall("m:c", NS):
                ci = _col_to_idx(c.attrib["r"])
                t = c.attrib.get("t")
                v = c.find("m:v", NS)
                is_el = c.find("m:is", NS)
                if t == "s" and v is not None and v.text is not None:
                    val = shared[int(v.text)]
                elif t == "inlineStr" and is_el is not None:
                    val = "".join(el.text or "" for el in is_el.findall(".//m:t", NS))
                elif v is not None:
                    val = v.text
                else:
                    val = None
                rv[ci] = val
                max_c = max(max_c, ci + 1)
            if rv:
                rows.append([rv.get(i) for i in range(max_c)])
        rows = [r + [None] * (max_c - len(r)) for r in rows]

    header = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
    df = pd.DataFrame(rows[1:], columns=header).dropna(how="all").reset_index(drop=True)
    keep_cols = [c for c in df.columns if not (re.fullmatch(r"col_\d+", c) and df[c].isna().all())]
    return df[keep_cols].copy()


def normalize_source_type(val: str) -> str:
    s = re.sub(r"\s+", " ", str(val).strip())
    s = re.sub(r"\s*\(", " (", s)
    if s.lower() == "crossp":
        return "crossp"
    return s


def assign_source_group(clean_src: str) -> tuple[str, bool]:
    """Return (group_key, is_specific_title) for source-aware grouping."""
    low = clean_src.lower()
    if low in ("synthetic", "crossp", "facebook post", "youtube comment", "news article"):
        return f"broad:{low}", False
    if "judwaa" in low:
        return "franchise:judwaa", True
    if "dar-e-nijaat" in low:
        return "franchise:dar-e-nijaat", True
    return f"title:{clean_src}", True


def parse_turns_unicode(text: str) -> list[dict]:
    return [
        {"turn_id": m.group(1), "speaker_id": m.group(2).strip(), "text": m.group(3).strip()}
        for m in UNICODE_TURN_PATTERN.finditer(str(text or ""))
    ]


def strip_turn_headers(text: str) -> str:
    return HEADER_PREFIX_PATTERN.sub("", str(text or "")).strip()


def parse_id_list(val) -> list[str]:
    if val is None or pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "n/a", "-", "[]"):
        return []
    seen, out = set(), []
    for x in s.split(","):
        tok = x.strip()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def sort_turn_ids(ids: set[str] | list[str]) -> str:
    def key_fn(tid: str):
        m = re.search(r"(\d+)", tid)
        return (int(m.group(1)) if m else 9999, tid)

    return ", ".join(sorted(set(ids), key=key_fn))


def main():
    df_raw = read_conversation_sheet(XLSX_PATH)
    assert len(df_raw) == 1293, f"Expected 1293 conversations, got {len(df_raw)}"
    assert df_raw["conversation_id"].nunique() == 1293, "Duplicate conversation_id detected"

    log_records = []
    cleaned_rows = []
    all_turn_rows = []

    for _, row in df_raw.iterrows():
        cid = str(row["conversation_id"]).strip()
        lbl_str = str(row["manipulation_1"]).strip().lower()
        assert lbl_str in ("yes", "no"), f"Invalid label {lbl_str} in {cid}"
        label = 1 if lbl_str == "yes" else 0

        orig_src = str(row["source_type"]).strip()
        clean_src = normalize_source_type(orig_src)
        src_group, is_specific = assign_source_group(clean_src)

        orig_split = str(row["split"]).strip().lower()
        orig_nt = int(float(row["n_turns"]))
        orig_ns = int(float(row["n_speakers"]))
        orig_m_raw = "" if pd.isna(row["manipulative_turn_ids"]) else str(row["manipulative_turn_ids"]).strip()
        orig_u_raw = "" if pd.isna(row["uncertain_turn_ids"]) else str(row["uncertain_turn_ids"]).strip()

        full_text = str(row["full_conversation"]).strip()
        no_headers_text = strip_turn_headers(full_text)
        turns = parse_turns_unicode(full_text)
        assert len(turns) > 0, f"Zero parsed turns in {cid}"

        valid_turn_ids = {t["turn_id"] for t in turns}
        parsed_speakers = sorted({t["speaker_id"] for t in turns})

        m_list = parse_id_list(row["manipulative_turn_ids"])
        u_list = parse_id_list(row["uncertain_turn_ids"])

        # Policy 1: Drop turn IDs absent from parsed conversation text
        bad_m = [x for x in m_list if x not in valid_turn_ids]
        bad_u = [x for x in u_list if x not in valid_turn_ids]
        if bad_m:
            log_records.append(
                {
                    "conversation_id": cid,
                    "policy": "drop_invalid_manip_turn_id",
                    "before": orig_m_raw,
                    "after": sort_turn_ids([x for x in m_list if x in valid_turn_ids]),
                    "reason": f"Removed turn IDs not found in parsed text ({sorted(valid_turn_ids)}): {bad_m}",
                }
            )
        if bad_u:
            log_records.append(
                {
                    "conversation_id": cid,
                    "policy": "drop_invalid_uncertain_turn_id",
                    "before": orig_u_raw,
                    "after": sort_turn_ids([x for x in u_list if x in valid_turn_ids]),
                    "reason": f"Removed uncertain IDs not found in parsed text: {bad_u}",
                }
            )

        m_valid = {x for x in m_list if x in valid_turn_ids}
        u_valid = {x for x in u_list if x in valid_turn_ids}

        # Policy 2: Overlap between manipulative & uncertain -> keep conservatively in uncertain
        overlap = sorted(m_valid & u_valid)
        if overlap:
            before_m = sort_turn_ids(m_valid)
            m_valid = m_valid - u_valid
            log_records.append(
                {
                    "conversation_id": cid,
                    "policy": "overlap_resolved_to_uncertain",
                    "before": before_m,
                    "after": sort_turn_ids(m_valid),
                    "reason": f"Turn IDs {overlap} appeared in both manipulative and uncertain; retained strictly in uncertain_turn_ids.",
                }
            )

        if label == 1:
            assert len(m_valid) >= 1, f"YES conversation {cid} lost all manipulative turns!"
        else:
            assert len(m_valid) == 0, f"NO conversation {cid} unexpectedly has manipulative turns: {m_valid}"

        if orig_nt != len(turns):
            log_records.append(
                {
                    "conversation_id": cid,
                    "policy": "fix_n_turns_to_parsed",
                    "before": str(orig_nt),
                    "after": str(len(turns)),
                    "reason": "Stored n_turns did not match actual parsed turn count.",
                }
            )
        if orig_ns != len(parsed_speakers):
            log_records.append(
                {
                    "conversation_id": cid,
                    "policy": "fix_n_speakers_to_parsed",
                    "before": str(orig_ns),
                    "after": str(len(parsed_speakers)),
                    "reason": f"Stored n_speakers did not match parsed speakers {parsed_speakers}.",
                }
            )

        cleaned_rows.append(
            {
                "conversation_id": cid,
                "label": label,
                "manipulation_1": lbl_str,
                "n_speakers": len(parsed_speakers),
                "n_turns": len(turns),
                "source_type": clean_src,
                "source_group": src_group,
                "is_specific_source": is_specific,
                "manipulative_turn_ids": sort_turn_ids(m_valid),
                "uncertain_turn_ids": sort_turn_ids(u_valid),
                "full_conversation": full_text,
                "full_conversation_no_headers": no_headers_text,
                # Traceability metadata (excluded from model inputs)
                "original_source_type": orig_src,
                "original_split": orig_split,
                "original_n_turns": orig_nt,
                "original_n_speakers": orig_ns,
                "original_manipulative_turn_ids": orig_m_raw,
                "original_uncertain_turn_ids": orig_u_raw,
                "topic": str(row["topic"]).strip(),
                "relation": str(row["relation"]).strip(),
                "manipulator_1": "" if pd.isna(row["manipulator_1"]) else str(row["manipulator_1"]).strip(),
                "victim_1": "" if pd.isna(row["victim_1"]) else str(row["victim_1"]).strip(),
            }
        )

    df_clean = pd.DataFrame(cleaned_rows)

    # Policy 3: Source-Aware 70/15/15 Split
    # Part A: Split broad categories (400 convs) into 280 train / 60 dev / 60 test stratified by label
    broad_mask = ~df_clean["is_specific_source"]
    df_broad = df_clean[broad_mask].copy()
    b_train_idx, b_temp_idx = train_test_split(
        df_broad.index.to_numpy(),
        test_size=120,
        random_state=SEED,
        stratify=df_broad["label"],
    )
    b_dev_idx, b_test_idx = train_test_split(
        b_temp_idx,
        test_size=60,
        random_state=SEED,
        stratify=df_broad.loc[b_temp_idx, "label"],
    )

    split_assign = {}
    for i in b_train_idx:
        split_assign[i] = "train"
    for i in b_dev_idx:
        split_assign[i] = "dev"
    for i in b_test_idx:
        split_assign[i] = "test"

    # Part B: Keep franchise:judwaa (542 convs) in train, and assign remaining 9 specific title groups
    # whole across train/dev/test via global optimal search matching ~70/15/15 and overall YES rate.
    df_spec = df_clean[df_clean["is_specific_source"]].copy()
    judwaa_idx = df_spec[df_spec["source_group"] == "franchise:judwaa"].index
    for i in judwaa_idx:
        split_assign[i] = "train"

    other_groups = sorted(
        g for g in df_spec["source_group"].unique() if g != "franchise:judwaa"
    )
    grp_stats = []
    for g in other_groups:
        sub = df_spec[df_spec["source_group"] == g]
        grp_stats.append((g, len(sub), int(sub["label"].sum())))

    # Baseline counts already committed to train/dev/test
    base_tot = {
        "train": len(b_train_idx) + len(judwaa_idx),
        "dev": len(b_dev_idx),
        "test": len(b_test_idx),
    }
    base_yes = {
        "train": int(df_clean.loc[b_train_idx, "label"].sum() + df_clean.loc[judwaa_idx, "label"].sum()),
        "dev": int(df_clean.loc[b_dev_idx, "label"].sum()),
        "test": int(df_clean.loc[b_test_idx, "label"].sum()),
    }

    target_tot = {"train": round(0.70 * len(df_clean)), "dev": round(0.15 * len(df_clean)), "test": len(df_clean) - round(0.70 * len(df_clean)) - round(0.15 * len(df_clean))}
    overall_yes_rate = df_clean["label"].mean()

    best_score = None
    best_assign = None
    split_names = ["train", "dev", "test"]
    for combo in itertools.product(range(3), repeat=len(grp_stats)):
        tot = dict(base_tot)
        yes = dict(base_yes)
        for (_, cnt, ycnt), s_idx in zip(grp_stats, combo):
            sp = split_names[s_idx]
            tot[sp] += cnt
            yes[sp] += ycnt
        if tot["dev"] == 0 or tot["test"] == 0:
            continue
        size_err = sum((tot[s] - target_tot[s]) ** 2 for s in split_names)
        rate_err = sum((((yes[s] / tot[s]) - overall_yes_rate) * 100.0) ** 2 for s in split_names)
        # Balance size accuracy + YES/NO class ratio closeness
        score = size_err + 12.0 * rate_err
        if best_score is None or score < best_score:
            best_score = score
            best_assign = combo

    for (g, _, _), s_idx in zip(grp_stats, best_assign):
        sp = split_names[s_idx]
        for i in df_spec[df_spec["source_group"] == g].index:
            split_assign[i] = sp

    df_clean["split"] = [split_assign[i] for i in df_clean.index]

    # Verify split invariants
    tr_ids = set(df_clean[df_clean["split"] == "train"]["conversation_id"])
    dv_ids = set(df_clean[df_clean["split"] == "dev"]["conversation_id"])
    te_ids = set(df_clean[df_clean["split"] == "test"]["conversation_id"])
    assert not (tr_ids & dv_ids) and not (tr_ids & te_ids) and not (dv_ids & te_ids)

    spec_df = df_clean[df_clean["is_specific_source"]]
    tr_sg = set(spec_df[spec_df["split"] == "train"]["source_group"])
    dv_sg = set(spec_df[spec_df["split"] == "dev"]["source_group"])
    te_sg = set(spec_df[spec_df["split"] == "test"]["source_group"])
    assert not (tr_sg & dv_sg) and not (tr_sg & te_sg) and not (dv_sg & te_sg), "Specific source leaked across splits!"

    # Build turn-level datasets inheriting parent conversation split
    for _, row in df_clean.iterrows():
        cid = row["conversation_id"]
        sp = row["split"]
        conv_lbl = int(row["label"])
        turns = parse_turns_unicode(row["full_conversation"])
        m_set = set(parse_id_list(row["manipulative_turn_ids"]))
        u_set = set(parse_id_list(row["uncertain_turn_ids"]))
        assert not (m_set & u_set), f"Overlap slipped through in {cid}"

        for pos, t in enumerate(turns):
            tid = t["turn_id"]
            is_unc = tid in u_set
            t_lbl = -1 if is_unc else (1 if tid in m_set else 0)
            ctx = "\n".join(o["text"] for o in turns if o["turn_id"] != tid)
            all_turn_rows.append(
                {
                    "conversation_id": cid,
                    "split": sp,
                    "turn_index": pos,
                    "turn_id": tid,
                    "speaker_id": t["speaker_id"],
                    "text": t["text"],
                    "context_no_headers": ctx,
                    "conversation_label": conv_lbl,
                    "is_uncertain": is_unc,
                    "label": t_lbl,
                }
            )

    df_turns_all = pd.DataFrame(all_turn_rows)
    df_turns_labeled = df_turns_all[~df_turns_all["is_uncertain"]].copy()
    assert (df_turns_labeled["label"].isin([0, 1])).all()

    # Save CSV outputs
    df_clean.to_csv(OUT_CONV_CSV, index=False, encoding="utf-8-sig")
    df_turns_all.to_csv(OUT_TURNS_ALL_CSV, index=False, encoding="utf-8-sig")
    df_turns_labeled.to_csv(OUT_TURNS_LABELED_CSV, index=False, encoding="utf-8-sig")
    log_df = pd.DataFrame(log_records)
    log_df.to_csv(OUT_LOG_CSV, index=False, encoding="utf-8-sig")

    # Write concise human-readable split summary
    lines = [
        "# Cleaned Expanded Dataset & Source-Aware Split Summary (`1,293` Conversations)",
        "",
        "## 1. Conversation-Level Splits (`70/15/15` Target, Zero Specific-Title Overlap)",
        "| Split | Conversations | % of Total | YES (`1`) | NO (`0`) | YES Rate | Specific Show/Movie Groups Assigned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for sp in ["train", "dev", "test"]:
        sub = df_clean[df_clean["split"] == sp]
        s_grps = sorted(sub[sub["is_specific_source"]]["source_group"].unique())
        s_str = ", ".join(f"{g.split(':',1)[1]} ({int((sub['source_group']==g).sum())})" for g in s_grps)
        y_cnt = int((sub["label"] == 1).sum())
        n_cnt = int((sub["label"] == 0).sum())
        lines.append(
            f"| `{sp}` | {len(sub)} | {100*len(sub)/len(df_clean):.1f}% | {y_cnt} | {n_cnt} | {100*y_cnt/len(sub):.1f}% | {s_str} |"
        )

    lines += [
        "",
        "## 2. Turn-Level Splits (Uncertain Turns Excluded From Supervised Labels, Preserved in Context)",
        f"- **Total parsed turns:** `{len(df_turns_all)}` across `1,293` conversations",
        f"- **Excluded uncertain turns (`is_uncertain=True`):** `{int(df_turns_all['is_uncertain'].sum())}`",
        f"- **Clean labeled turns (`is_uncertain=False`):** `{len(df_turns_labeled)}` (`{int((df_turns_labeled['label']==1).sum())}` manipulative, `{int((df_turns_labeled['label']==0).sum())}` non-manipulative)",
        "",
        "| Split | All Parsed Turns | Uncertain Excluded | Labeled Turns | Manipulative (`1`) | Non-Manipulative (`0`) | Manip. Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sp in ["train", "dev", "test"]:
        sa = df_turns_all[df_turns_all["split"] == sp]
        sl = df_turns_labeled[df_turns_labeled["split"] == sp]
        m_cnt = int((sl["label"] == 1).sum())
        nm_cnt = int((sl["label"] == 0).sum())
        lines.append(
            f"| `{sp}` | {len(sa)} | {int(sa['is_uncertain'].sum())} | {len(sl)} | {m_cnt} | {nm_cnt} | {100*m_cnt/len(sl):.1f}% |"
        )

    lines += [
        "",
        "## 3. Broad-Source Stratification Across Splits",
        "| Broad `source_type` | `train` | `dev` | `test` | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    broad_ct = pd.crosstab(df_broad["source_type"], [df_clean.loc[df_broad.index, "split"]])
    for src in sorted(broad_ct.index):
        tr_c = int(broad_ct.loc[src].get("train", 0))
        dv_c = int(broad_ct.loc[src].get("dev", 0))
        te_c = int(broad_ct.loc[src].get("test", 0))
        lines.append(f"| `{src}` | {tr_c} | {dv_c} | {te_c} | {tr_c + dv_c + te_c} |")

    lines += [
        "",
        "## 4. Applied Cleaning Summary (`cleaning_log.csv`)",
    ]
    for pol, cnt in log_df["policy"].value_counts().items():
        lines.append(f"- `{pol}`: `{cnt}` logged changes")

    OUT_SPLIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Phase 1 complete -> {OUT_CONV_CSV.name} ({len(df_clean)} rows), {OUT_TURNS_LABELED_CSV.name} ({len(df_turns_labeled)} labeled turns), {OUT_LOG_CSV.name} ({len(log_df)} entries)")


if __name__ == "__main__":
    main()
