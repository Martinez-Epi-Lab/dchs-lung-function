# Early-childhood tuberculosis and school-age lung function

This repository contains the Python analyses for the Drakenstein Child Health Study (DCHS), a prospective birth cohort in South Africa. The analyses examine lung function and respiratory symptoms in relation to age at first tuberculosis (TB) diagnosis.

- [Find a manuscript table or figure](docs/IMPLEMENTATION_PLAN.md) and the code that produces it.
- [Run the full analysis](#requirements) with authorised access to the study data.
- [Check the code](#checks-and-outputs) with synthetic data.

Participant records, local configuration files and posterior draws are excluded from this repository.

## Reproduce Table S1 without participant data

Run `python3 tools/manuscript_s1.py` to print Table S1 from the original aggregate posterior means and credible limits. This requires only Python. The script calculates attenuation before rounding. Adjusting for maternal HIV, maternal smoking and birthweight reduced the absolute FEV₁/FVC difference by **12.5%** for first TB before age 5 and **11.2%** for first TB in infancy. The [tables step](docs/FINAL_MANUSCRIPT.md#table-s1) saves this table alongside the estimates from a fresh model fit.

## Requirements

The original analysis used Python 3.12.14 on macOS ARM64. The [dependency file](requirements-models.lock.txt) lists the package versions. Bayesian sampling requires a C++ compiler. For the figures, install `pdffonts` and provide the Arial and Arial Bold font files.

Run the following commands from the repository root. Keep the Python environment, study data and local settings outside this directory.

```sh
python3.12 -m venv ../dchs-runtime
../dchs-runtime/bin/python -m pip install -r requirements-models.lock.txt
```

Create a private directory called `../dchs-config/` and save these four files there.

| File | Contents |
|---|---|
| `paths.local.json` | Copy [paths.example.json](config/paths.example.json). Enter paths to the [study extracts and reference data](docs/INPUTS.md), fonts, work directory and output directory. |
| `analysis.local.json` | Copy [analysis.example.json](config/analysis.example.json). Enter the end dates for TB ascertainment and respiratory follow-up. |
| `reporting.local.json` | Set `schema_version` to 1 and `document_python` to the Python executable used to generate the [tables](docs/MANUSCRIPT_REPORTING.md). |
| `figures.local.json` | Set `schema_version` to 1, `pdf_fonts_tool` to the path to `pdffonts` and `pretb_uncertainty` to `"corrected_actual_risk_membership"` for [Figure S3](docs/PRETB_MODELS.md). |

Use separate, empty work and output directories. The program can create them if they do not exist. Keep both separate from the source code, input files and software environment.

## Step 1. Run the core analyses

```sh
../dchs-runtime/bin/python run.py --full \
  --config ../dchs-config/paths.local.json \
  --analysis ../dchs-config/analysis.local.json \
  --sampling config/primary_sampling.json \
  --mechanics-sampling config/mechanics_sampling.json \
  --supporting-sampling config/supporting_sampling.json \
  --wheeze-sampling config/wheeze_sampling.json \
  --sensitivity-sampling config/sensitivity_sampling.json \
  --reporting ../dchs-config/reporting.local.json \
  --figures ../dchs-config/figures.local.json \
  --jobs 3
```

The command prepares the data, fits the regression models and runs 37 Bayesian joint models covering spirometry (12), mechanics (6), supporting outcomes (7), wheeze (2) and sensitivity analyses (10). The five sampling files shown above are the defaults. Use `--jobs` to run one to three joint models at a time.

To continue an interrupted run, repeat the command with `--resume`. The program checks both copies of `full_run_origin.json`. If the source, inputs, configuration, software environment or destination paths have changed, start in new directories.

For a partial analysis, use `--through` with a [module ID](docs/IMPLEMENTATION_PLAN.md) from M01 to M14. The final manuscript step requires a completed `--full` run. See [running and verifying the analyses](docs/RELEASE.md).

## Step 2. Generate the final manuscript results

```sh
../dchs-runtime/bin/python -B tools/final_manuscript.py \
  --config ../dchs-config/paths.local.json \
  --figures-config ../dchs-config/figures.local.json \
  --destination ../dchs-final
```

Use the results in `../dchs-final` for the paper. This step reads the completed core analysis, fits 11 paired bronchodilator response models and one additional mechanics model, and applies the final table and figure numbering. The [manuscript guide](docs/FINAL_MANUSCRIPT.md) explains how to rerun individual steps and why posterior summaries can vary slightly between fits.

## Regenerate the core tables and figures

To reproduce the earlier core layout from saved aggregate results, copy [render.example.json](config/render.example.json) to `../dchs-config/render.local.json`. Specify the reporting and figure directories, SHA-256 hashes of their `receipt.json` files, separate output and work directories, Python executable, `pdffonts` and Arial files.

```sh
../dchs-runtime/bin/python run.py --render --render-config ../dchs-config/render.local.json
```

This command regenerates the editable tables, text, nine figures (PDF and 600 dpi PNG) and combined PDF without reading participant data or refitting models. Use `--resume` to check an existing rendering. Inspect the page layout and embedded fonts after changing the graphics software.

## Checks and outputs

```sh
../dchs-runtime/bin/python run.py --check-plan
../dchs-runtime/bin/python run.py --check-config ../dchs-config/paths.local.json
../dchs-runtime/bin/python -B tests/run_tests.py
```

The first command checks the analysis sequence. The second checks your local paths. The test suite runs on synthetic data and requires no participant records. To test only data preparation, install [the preparation dependencies](requirements-preparation.lock.txt) and add `--preparation-only` to the last command.

Keep the work directory private. It contains participant-level files and posterior draws. The output directory contains aggregate results. The full run records its inputs and output checks in `full_reconstruction/<fingerprint>/receipt.json`. Separate renderings appear under `render_only/<fingerprint>/`.

## Scientific methods

| Analysis | Documentation |
|---|---|
| Inputs, linkage, cohorts and model-specific samples | [Inputs](docs/INPUTS.md), [preparation](docs/PREPARATION.md) |
| Continuous primary spirometry | [Primary models](docs/PRIMARY_MODELS.md) |
| Binary spirometry and patterns | [Binary models](docs/BINARY_MODELS.md) |
| School-age ratio trajectories | [Trajectory models](docs/TRAJECTORY_MODELS.md) |
| Mechanics and shared-factor associations | [Mechanics models](docs/MECHANICS_MODELS.md) |
| MMEF and X6 supporting analyses | [Supporting models](docs/SUPPORTING_MODELS.md) |
| Pre-TB survival and confidence intervals | [Pre-TB models](docs/PRETB_MODELS.md) |
| Wheeze and standardized probability ratios | [Wheeze models](docs/WHEEZE_MODELS.md) |
| Visit-specific FeNO | [FeNO models](docs/FENO_MODELS.md) |
| Sensitivity analyses | [Sensitivity models](docs/SENSITIVITY_MODELS.md) |
| Tables, text and figures | [Reporting](docs/MANUSCRIPT_REPORTING.md), [figures](docs/PUBLICATION_FIGURES.md) |

### Notes on the figures

The child records do not contain four antenatal recruitment and exclusion counts. Figure S1 uses the counts reported in the manuscript. Figure S3 uses the corrected risk sets for the confidence intervals. The correction leaves the hazard ratios and study samples unchanged. See [pre-TB models](docs/PRETB_MODELS.md) for the covariance calculation.

## Export the source code

[The source file list](config/source_allowlist.json) specifies which files to include. Use the SHA-256 hash from the reviewed source manifest to verify the archive.

```sh
python3 tools/export_source.py export --root . --output ../dchs-lung-function-source.zip
python3 tools/export_source.py verify ../dchs-lung-function-source.zip \
  --manifest-sha256 REPLACE_WITH_REVIEWED_MANIFEST_SHA256
```

See [source verification](docs/RELEASE.md) for extraction and testing instructions. The archive excludes study extracts, private outputs, reference lookup data and fonts.
