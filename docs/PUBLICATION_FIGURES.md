# Publication figures

The core plotting step (`--through M14`) produces nine figures from the model results. **Use the [final manuscript workflow](FINAL_MANUSCRIPT.md) for the paper.** In the final layout, Figure 1 includes paired bronchodilator responses, Figure 2 shows trajectories, Figure S4 shows shared-score associations and Figure S5 illustrates the joint model.

## Core figure numbering

[The plotting configuration](../config/publication_figures.json) specifies 17 panels with 56 forest plot estimates, 808 trajectory predictions, 44 visit-by-modality cells, 28 counts across 20 flow diagram nodes and 12 caption counts. It defines the order, scales, units and interval labels for each series.

| Figure | Results shown |
|---|---|
| 1 | Four native/GLI pre-bronchodilator FEV₁/FVC trajectory models, two groups and a 101-point exact-age 5–10 grid per model; predicted means with confidence bands |
| 2 | Eight joint-model posterior mean contrasts with credible intervals and eight binary adjusted risk ratios with confidence intervals; pre/post stages and infancy/before-five comparisons remain separate |
| 3 | Three primary standardized scheduled-wheeze probability ratios, summarized by posterior medians and credible intervals, plus five main FeNO geometric mean ratios and confidence intervals |
| S1 | Computed woman/child flow ledgers and overlapping outcome-specific samples; four upstream antenatal counts unavailable |
| S2 | Four modalities by eleven nominal visits; observed availability comes from the ledger, not a hardcoded testing schedule |
| S3 | Seventeen adverse-oriented hazard ratios with the corrected robust confidence intervals, retaining exact children/event counts |
| S4 | Six supplementary FeNO geometric mean ratios: future TB at the earliest visit, then TB before/on measurement at later visits, each against no recorded TB |
| S5 | Six shared-factor associations, expressed as posterior mean GLI z-score differences per model-defined SD poorer mechanics |
| S6 | Three primary conditional recurrent-wheeze incidence rate ratios, summarized by posterior medians and credible intervals |

Ratio plots use logarithmic axes with a null value of one. Difference plots use linear axes with a null value of zero. Trajectory bands show uncertainty in the mean. Full-precision values determine positions and interval endpoints. Only labels use decimal half-up rounding. Axis limits include complete intervals.

Wheeze risk ratios, conditional odds ratios and recurrent-event rate ratios describe different outcomes or scales. The two FeNO analyses use different samples. No interpolation bridges the age gap in FeNO measurements. Shared-factor associations describe differences in mechanics. The infancy group is a subset of children with TB before age five. Separate available-case models at each bronchodilator stage cannot test paired changes.

## Figure S3 uncertainty

Figure S3 uses the original Efron coefficients, hazard ratios, inverse observed information and study sample. The code recalculates the robust covariance without refitting the Cox models. A child contributes to a score only while in the risk set (`start <= event age <= stop`). Intervals outside every event-time risk set contribute zero. The calculation retains Breslow-style weighted means and martingale increments, sums scores by child and applies the finite-sample multiplier `G/(G-1) * (N-1)/(N-3)`.

The output includes 17 estimates, 51 coefficients and 306 model and robust covariance entries. The revised robust covariance determines the standard errors, normal-Wald confidence intervals and p-values. Benjamini–Hochberg q-values use the same 17 lung-function tests. The model covariance and all point estimates stay unchanged.

Figure S3 uses `pretb_corrected/estimates`. The core table registry retains the original results. See [pre-TB methods](PRETB_MODELS.md) for details of the Efron fit, Breslow scores and inclusive interval boundaries. The correction alone cannot establish coverage in small samples.

## Command and local configuration

Use the same analysis and [reporting settings](MANUSCRIPT_REPORTING.md) as for the tables. Save the following fields in `../dchs-config/figures.local.json`.

```json
{
  "schema_version": 1,
  "pdf_fonts_tool": "REPLACE_WITH_PDFFONTS_EXECUTABLE",
  "pretb_uncertainty": "corrected_actual_risk_membership"
}
```

Supply the path to the `pdffonts` executable. Relative paths resolve from the configuration directory. Supply Arial and Arial Bold in the private paths file.

```sh
../dchs-runtime/bin/python run.py --through M14 --config ../dchs-config/paths.local.json --analysis ../dchs-config/analysis.local.json --reporting ../dchs-config/reporting.local.json --figures ../dchs-config/figures.local.json --resume
```

Both `--reporting` and `--figures` are required. Omit `--targets` for this step. The command verifies the earlier model and table outputs before calculating intervals and rendering figures. It requires no new model fits. See [release instructions](RELEASE.md) for full reconstruction and rendering from saved results.

The program records the Python and plotting environment, FreeType, zlib, fonts and `pdffonts` version and checksum. Each PDF must embed both Arial faces with Unicode mapping. Fallback and Type 3 fonts fail the check.

## Output files

The directory `publication_figures/<fingerprint>/` contains 30 files plus `receipt.json`.

- Nine individual vector PDFs, nine 600-dpi PNGs and the combined nine-page
  `publication_figures.pdf`.
- `corrected_pretb_estimates.csv`, `corrected_pretb_coefficients.csv`,
  `corrected_pretb_covariance.csv` and `corrected_pretb_metadata.json`.
- `plot_data.json`, `plot_points.csv` and `figure_captions.txt`, with full-precision values, sources and caption counts.
- `font_validation.json`, `render_metadata.json`, `metadata.json` and
  `summary.json`, with font, layout and software details.

The program updates `figures_current.json` in the work directory only after all files pass verification. On resume, it recalculates the corrected intervals, regenerates the figures and compares the file lists and checksums. Inspect the rendered pages for label placement, panel ordering, intervals and captions. Keep generated figures and data outside the source tree.
