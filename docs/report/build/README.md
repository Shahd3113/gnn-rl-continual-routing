# Building the Phase 3 report and slides

The Word report and the slide deck are generated from analysis results. No number is typed by hand.

```bash
python docs/report/build/collect.py --analysis results/analysis_phase3/<run_id>   # writes report_data.json, copies figures
node docs/report/build/build_docx.js    # -> docs/report/FEW_PartA_Phase3_report.docx
node docs/report/build/build_pptx.js    # -> docs/report/FEW_PartA_Phase3_slides.pptx
```

Requirements: Node.js with the `docx` and `pptxgenjs` packages (`npm install docx pptxgenjs`).
The deck's theme colours are written by the pptx skill's `apply_theme.js` when `PPTX_SKILL` points to it. Without it, the deck still builds, with Office's stock theme palette.

The prose states conclusions (significant or not, which method is lower) that are derived from the numbers in `report_data.json`.
