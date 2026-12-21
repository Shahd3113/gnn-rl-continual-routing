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

## Final report and slides (Project 7 submission)

```bash
python scripts/analyze_final.py --pr results/continual/<pr_run>                 # final baseline comparison
python docs/report/build/collect_final.py --final results/analysis_final/<run> \
    --natural results/analysis_natural_pr/<run>                                   # optional exploratory extension
                                                                                 # writes final_data.json + figures
NODE_PATH=$(npm root -g) node docs/report/build/build_final_docx.js             # -> docs/report/Project7_final_report.docx
NODE_PATH=$(npm root -g) PPTX_SKILL=<pptx skill dir> node docs/report/build/build_final_pptx.js   # -> Project7_final_slides.pptx
```

`collect_final.py` also reads `report_data.json` (Phase 3, written by `collect.py`), the Phase 4 Gate B file and the D1 test results. Team names and IDs come from `team.json`.
