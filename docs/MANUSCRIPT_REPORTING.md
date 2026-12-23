# Core tables and numerical summaries

The reporting step (`--through M13`) assembles the model results for Tables 1–2 and S1–S6. The [final manuscript workflow](FINAL_MANUSCRIPT.md) uses these results to produce the revised tables and supplementary analyses. Use the final workflow for the layout and numbering in the paper.

## How the tables are calculated

[The reporting configuration](../config/manuscript_reporting.json) maps table cells and sentences to the corresponding results. It uses one-based positions in the original document with tracked changes accepted. Merged cells retain their spans. The eight numbered tables have ten layouts because Table S4 separates scheduled and recurrent wheeze and Table S6 separates pre- and post-bronchodilator results.

The registry records each result's source, units, estimator, interval definition, sample and full-precision value. It checks that repeated estimates refer to the same model and agree exactly. Only aggregate fields enter the registry.

- **Tables 2 and S6.** The joint models report posterior means and equal-tailed credible intervals. The weighted contrast for TB before age five includes children with TB in infancy.
- **Tables S1 and S3.** Attenuation compares absolute, unrounded posterior means. No posterior interval is calculated for this percentage. Table S3 distinguishes the early-TB model, the all-age model and the restricted follow-up analyses. See [Table S1](FINAL_MANUSCRIPT.md#table-s1) for the original and refitted estimates.
- **Table S2.** Paired pre- and post-bronchodilator estimates have joint-model credible intervals. The paired change has a cluster-robust confidence interval. The MMEF result in the text uses the separate available-case model.
- **Table S4.** Scheduled wheeze uses conditional odds ratios and recurrent wheeze uses incidence rate ratios. Figure 3A reports ratios of standardised probabilities of current wheeze. All three use posterior medians and credible intervals.
- **Table S5.** The model output already gives compliance in mL/cmH₂O with the direction of association set for reporting.
- **Trajectories.** The text gives unadjusted three-degree-of-freedom interaction Wald tests and parallel differences from the reduced models. X6 uses its own age window and model family.
- **FeNO.** The five main geometric mean ratios follow the measurement-time definitions, including the nominal 12-month exception. The future-TB comparisons are supplementary.

The renderer rounds only for display, using decimal half-up rounding and outcome-specific precision. It removes negative zero and distinguishes confidence and credible intervals. Counts, including small counts, appear exactly. Missing and non-estimable results have separate labels.

The accompanying text identifies the estimates behind each numerical or qualitative statement. Check the wording if an interval changes whether it includes zero for differences or one for ratios. The generated text leaves the manuscript files unchanged.

## Command and local configuration

Use the [analysis environment and input files](RELEASE.md) from the model fits. Specify the interpreter for the document renderer in `../dchs-config/reporting.local.json`.

```json
{
  "schema_version": 1,
  "document_python": "REPLACE_WITH_DOCUMENT_PYTHON"
}
```

The interpreter can be the same one used for analysis. The renderer runs separately using the Python standard library. It verifies the identity and embedding permissions of the supplied Arial and Arial Bold files and embeds the fonts in the editable DOCX.

```sh
../dchs-runtime/bin/python run.py --through M13 --config ../dchs-config/paths.local.json --analysis ../dchs-config/analysis.local.json --reporting ../dchs-config/reporting.local.json --resume
```

Use the same sampling options as in the earlier steps. The command checks the model files before assembling the tables. With `--resume`, it regenerates the tables and text for comparison and reuses verified posterior draws.

### Optional comparison with the original document

To compare the output with the original tables and text, supply both `reference_cells` and `reference_sentences` in the reporting configuration. Each points to a private JSON array containing exactly the original location IDs. The comparison covers 304 cells (186 estimates, 75 counts, 26 numeric headers and 17 contextual labels) and 42 sentences. The templates link 95 numerical entries and 52 qualitative statements to their sources. The comparison flags differences for review without substituting reference values. Bayesian sampling can change rounded estimates.

## Files

The directory `manuscript_reporting/<fingerprint>/` under the output directory contains the following files.

- `registry.json` and `tables.json` record the sources and table layouts.
- `manuscript_tables.docx`, `manuscript_tables.html` and ten CSVs contain the tables.
- `numerical_text.json` and `numerical_text.txt` contain the sentences and their supporting results.
- `reference_comparison.json` records the comparison or indicates that no reference was supplied.
- `metadata.json`, `summary.json` and `receipt.json` identify the inputs, code, configuration, software and output files.

After a successful run, `reporting_current.json` in the work directory points to the results. Check page layout in the rendered document. Keep private references, local configurations and generated outputs outside the repository.

## Interpretation

The child records lack four counts for antenatal enrolment, antenatal loss to follow-up, pregnancy loss and exclusion before the child cohort. The corresponding combined count is also missing. The [final Figure S1](FINAL_MANUSCRIPT.md) uses counts transcribed from the manuscript.

The registry retains the original [pre-TB model](PRETB_MODELS.md) results. [Figure S3](PUBLICATION_FIGURES.md#figure-s3-uncertainty) uses robust intervals recalculated from actual risk-set membership, with unchanged hazard ratios.
