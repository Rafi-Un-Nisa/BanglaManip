# BanglaManip Final IEEE Paper (`Research/07_Paper/`)

This folder contains the complete, Overleaf-ready LaTeX source package and pre-Phase-5 verification audit for:

> **BanglaManip: Context-Aware Manipulation Detection in Bangla Conversations**  
> *(Expanded 1,293-Conversation / 7,910-Labeled-Turn Source-Grouped Benchmark)*

---

## 1. File Inventory

| File | Purpose |
| --- | --- |
| `main.tex` | Complete IEEE two-column conference manuscript (`IEEEtran`) updated with verified 1,293-conversation methodology, results, Rules A–E discussion, and honest limitations. |
| `custom.bib` | Complete BibTeX bibliography (12 verified references, 100% 1-to-1 matched with `main.tex` citations, zero uncited or missing keys). |
| `IEEEtran.cls` | Official IEEEtran LaTeX document class. |
| `figures/` | 4 high-resolution (300 DPI) generated plots (`model_comparison_macro_f1_1293.png`, `loss_and_f1_curves_1293.png`, `confusion_matrices_1293.png`, `dev_vs_test_generalization_1293.png`). |
| `BanglaManip_1293_Overleaf.zip` | Clean Overleaf upload bundle containing ONLY `main.tex`, `custom.bib`, `IEEEtran.cls`, and `figures/*.png` (no checkpoints, datasets, or build logs). |
| `final_research_audit_report.md` | Pre-Phase-5 8-point research audit report (`5 PASS`, `3 WARNING`, `0 FAIL`). |

---

## 2. Compilation Instructions (Overleaf)

Local LaTeX binaries (`pdflatex`, `xelatex`, `lualatex`, `bibtex`, `tectonic`) are **not installed** on the local Windows machine, so PDF compilation must be run on Overleaf:

1. Open [Overleaf](https://www.overleaf.com/) $\rightarrow$ **New Project** $\rightarrow$ **Upload Project**.
2. Upload **`BanglaManip_1293_Overleaf.zip`**.
3. Ensure **Menu $\rightarrow$ Compiler = `pdfLaTeX`** and **Main document = `main.tex`**.
4. Click **Recompile**.
5. Download the compiled PDF (and place a copy in `Research/07_Paper/` if submitting locally) and visually inspect every page for table widths, figure alignment, and bibliography formatting.
