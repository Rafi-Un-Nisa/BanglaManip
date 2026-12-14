# Independent Dataset Audit Report (`BanglaManip Dataset New.xlsx`)

## 1. Workbook & Sheet Summary
- **Source Workbook:** `BanglaManip Dataset New.xlsx` (archived read-only at `Research/01_Dataset/BanglaManip_Dataset_New_Original.xlsx`)
- **Sheets Present:** `details`, `conversation data`, `implementation_guide`
- **Documentation Mismatch:** Both `details` and `implementation_guide` still describe the old `400`-conversation dataset (`280/60/60`, `278 YES / 122 NO`) rather than the expanded `1,293`-conversation sheet.
- **`conversation data` Dimensions:** `1293` rows x `16` real columns (`10` completely empty trailing Excel columns `col_16..col_25`).
- **Comparison vs. Historical 400-Conversation CSV (`BanglaManip_Cleaned.csv`):** `398` shared conversation IDs, `895` newly added IDs, `2` historical IDs absent from the new workbook (`conv_001, conv_002`).

## 2. Core Integrity Checks (10-Point Verification)
- **Duplicate `conversation_id`:** `0`
- **Duplicate `full_conversation` (whitespace-normalized):** `0`
- **Invalid/Missing Conversation Labels (`manipulation_1`):** `0` invalid (`yes=795`, `no=498`)
- **Missing Values in Real Columns:** `manipulative_turn_ids=371`, `uncertain_turn_ids=738`, `manipulator_1=260`, `victim_1=260`, `record=1283`, `error_analysis=1293`.
- **YES conversations with 0 `manipulative_turn_ids`:** `0` | **NO conversations with >0 `manipulative_turn_ids`:** `0`

## 3. Critical Turn-Parsing Discovery (Legacy ASCII vs. Unicode Speaker Regex)
- **Legacy `[A-Za-z]+` speaker regex:** `8313` parsed turns, failing completely (`0` turns) on **`7` conversations** (`conv_555, conv_565, conv_566, conv_699, conv_1286, conv_1287, conv_1288`).
- **Reason:** `conv_1286`, `conv_1287`, and `conv_1288` use valid **Bangla speaker labels** (e.g., `T01-বাবা:`, `T02-জারিয়াব:`, `T01-ছেলে:`, `T02-মা:`).
- **Upgraded Unicode speaker regex (`[^\n:]{1,40}` + `re.DOTALL`):** **`8376`** parsed turns with **`0` zero-turn conversations** (`+63` turns recovered across those `7` conversations!).

## 4. Turn Count, Invalid Turn ID & Overlap Findings (Using Unicode Parser)
- **`n_turns` mismatches vs. parsed turns:** `11` conversations:
  - `conv_033`: stored `n_turns=7`, actual parsed=`8`
  - `conv_451`: stored `n_turns=6`, actual parsed=`5`
  - `conv_455`: stored `n_turns=8`, actual parsed=`6`
  - `conv_457`: stored `n_turns=8`, actual parsed=`6`
  - `conv_460`: stored `n_turns=6`, actual parsed=`5`
  - `conv_462`: stored `n_turns=6`, actual parsed=`4`
  - `conv_463`: stored `n_turns=8`, actual parsed=`5`
  - `conv_479`: stored `n_turns=8`, actual parsed=`6`
  - `conv_1287`: stored `n_turns=8`, actual parsed=`11`
  - `conv_1292`: stored `n_turns=14`, actual parsed=`13`
  - `conv_1293`: stored `n_turns=17`, actual parsed=`13`
- **`n_speakers` mismatches vs. parsed speakers:** `94` conversations (stored `n_speakers` counts `2.0` vs. `3–5` actual speaker tags in dialogue).
- **Invalid `manipulative_turn_ids` (not present in parsed text):** **`3` conversations**:
  - `conv_455`: `['T07']` missing (parsed turns: `T01..T06`)
  - `conv_457`: `['T07']` missing (parsed turns: `T01..T06`)
  - `conv_479`: `['T07']` missing (parsed turns: `T01..T06`)
- **Invalid `uncertain_turn_ids`:** `0` conversations (0 invalid once Unicode speakers are parsed!).
- **Overlapping `manipulative_turn_ids` and `uncertain_turn_ids`:** **`9` conversations** (all labeled `yes`):
  - `conv_757` (`yes`): overlap `['T04']`, other valid manip turns=`['T02', 'T06']`
  - `conv_759` (`yes`): overlap `['T06']`, other valid manip turns=`['T02', 'T04']`
  - `conv_762` (`yes`): overlap `['T03']`, other valid manip turns=`['T05']`
  - `conv_764` (`yes`): overlap `['T03']`, other valid manip turns=`['T01', 'T05']`
  - `conv_766` (`yes`): overlap `['T02']`, other valid manip turns=`['T04', 'T06']`
  - `conv_768` (`yes`): overlap `['T02']`, other valid manip turns=`['T04', 'T06']`
  - `conv_770` (`yes`): overlap `['T02']`, other valid manip turns=`['T04', 'T06']`
  - `conv_785` (`yes`): overlap `['T06']`, other valid manip turns=`['T02', 'T04']`
  - `conv_1281` (`yes`): overlap `['T05']`, other valid manip turns=`['T03']`
- **Speaker-role field inconsistencies (`manipulator_1`/`victim_1` not matching single speaker ID):** `128` occurrences (compound strings like `'A, B(T06)'`, `'B,C'`; must exclude from model features).

## 5. Provenance, Splits & Leakage Audit
- **Raw `source_type` variants (`20` raw strings -> `18` after whitespace/case normalization):**
  - `drama (Judwaa)`: `486`
  - `synthetic`: `180`
  - `crossp`: `125`
  - `facebook post`: `81`
  - `movie (Badla)`: `59`
  - `movie (Darlings)`: `56`
  - `movie (Haseen Dillruba)`: `56`
  - `drama (Judwaa 02)`: `56`
  - `movie (Drishyam)`: `54`
  - `movie (Gone Girl)`: `54`
  - `movie (Dangal)`: `44`
  - `movie (Andhadhun)`: `14`
  - `youtube comment`: `8`
  - `drama (dar-e-nijaat ep 09)`: `7`
  - `news article`: `6`
  - `movie (Aitraaz)`: `3`
  - `drama (dar-e-nijaat ep 05)`: `2`
  - `drama (dar-e-nijaat ep 08)`: `2`

- **Existing `split` x `manipulation_1` counts (`train=885`, `test=211`, `dev=197` — inconsistent ~`68.4% / 15.2% / 16.3%`):**
  - `dev`: yes=`112`, no=`85`
  - `test`: yes=`131`, no=`80`
  - `train`: yes=`552`, no=`333`
- **Source Overlap Across Existing Splits (`source_type` x `split`):** Specific drama/movie titles (`drama (Judwaa)`, `drama (Judwaa 02)`, `movie (Badla)`, `movie (Darlings)`, etc.) are currently scattered across `train`, `dev`, and `test` without source-aware grouping, creating style/title leakage risk unless grouped cleanly.
- **Columns Carrying Leakage / Non-Input Metadata (Must Exclude From All Models):** `conversation_id`, `topic`, `relation`, `source_type`, `split`, `manipulation_1` (for turn models), `manipulative_turn_ids`, `uncertain_turn_ids`, `manipulator_1`, `victim_1`, `record` (10 English draft transcripts), `error_analysis`, `human & multi LLM check`.

*(Generated automatically by `Research/02_Data_Audit/audit_script.py`; row-level log saved to `Research/02_Data_Audit/audit_issues.csv` with `134` logged items.)*
