# Input configuration

[The input specification](../config/input_contract.json) defines each source file and its role in the analysis. Keep local paths and study records private.

| Role | Purpose | Required for full reconstruction |
|---|---|---|
| `baseline` | Baseline characteristics, covariates and censoring | Yes |
| `tb_events` | Dated TB events used in longitudinal linkage | Yes |
| `pulmonary_function` | Original longitudinal pulmonary-function measurements | Yes |
| `respiratory_tb_dates` | Diagnosis-date linkage for wheeze and aligned FeNO | Yes |
| `wheeze_assessments` | Scheduled assessments and illness-triggered contacts | Yes |
| `gli_lookup` | Selected reference-score coefficients and lookup | Yes (rspiro 0.5 lookup) |
| `pft_dictionary` | Source variable definitions | Optional file-level check |
| `wheeze_dictionary` | Source variable definitions | Optional file-level check |
| `wheeze_csv_check` | Companion representation for import comparison | Optional |

## Local file format

Copy `config/paths.example.json` to `../dchs-config/paths.local.json`. Relative paths resolve from the configuration directory. Keep input files outside the repository. Git ignores `*.local.json`.

Use this format for each file.

```json
{
  "path": "../authorized-inputs/source.dta",
  "sha256": "optional 64-character hexadecimal file checksum"
}
```

Replace the placeholder with the expected checksum or omit `sha256`. Each run computes a checksum for every input and rechecks it at completion and on resume.

The configuration contains `schema_version`, `inputs`, `directories` and `fonts`. All required roles must be present. The program rejects unknown fields and applies the same checks to optional files when specified.

Set `directories.work` and `directories.outputs` to separate private locations outside the repository. Keep code, inputs, fonts and configuration files outside both directories. The initial file check does not create directories. Set `fonts.arial` and `fonts.arial_bold` to readable font files. The rendering steps check font identity and embedding.

## Preparing the data

The program links pulmonary function tests, calculates reference scores, pairs measurements and adds covariates from the input files. No previously linked datasets are needed.

The wheeze Stata and CSV files agreed across 255 fields for 1,082 children under the study import rules. When a companion CSV is supplied, the preparation step repeats this comparison after the file checks.

Supply `R/sysdata.rda` from rspiro 0.5 with the `GLIgl_lookup` object. The package lists GPL (>= 2) in its DESCRIPTION file. Preparation checks the sex-specific tables and coefficient structure. The lookup and font files are distributed separately.

Four antenatal recruitment and disposition counts cannot be derived from the child records. The core flow diagram marks them as unavailable. The [final Figure S1](FINAL_MANUSCRIPT.md) uses the counts transcribed from the manuscript.

## Analysis configuration and checks

Copy `config/analysis.example.json` and set `event_end` and `respiratory_end` to the administrative dates in ISO `YYYY-MM-DD` form. These dates are part of the private analysis settings. Respiratory observations must occur strictly before censoring.

`--check-config` validates file readability, optional checksums and safe directory separation. `--through M01` additionally checks source format, encoding, required fields, dates, identifier uniqueness, missingness and row preservation. `--through M02` adds linkage, reference scoring and descriptive outputs. `--through M03` adds model-specific samples, designs and follow-up arrays. Participant-level comparisons and intermediate files stay local. The console shows aggregate summaries and input roles.
