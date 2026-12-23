# Reconstruction, rendering and source release

Use `--full` to fit the core models from study data or `--render` to regenerate the core tables and figures from saved aggregate results. Follow the [final manuscript instructions](FINAL_MANUSCRIPT.md) for the revised tables and figures. The source export command packages the code separately.

## Environment and external dependencies

The scientific reference environment uses Python 3.12.14 on macOS ARM64. `requirements-models.lock.txt` contains 41 exact dependency pins, including the plotting stack. Install it into a local environment and run the synthetic tests.

```sh
python3.12 -m venv ../dchs-runtime
../dchs-runtime/bin/python -m pip install -r requirements-models.lock.txt
../dchs-runtime/bin/python -B tests/run_tests.py
../dchs-runtime/bin/python run.py --check-plan
```

Check the interpreter version before fitting models. Bayesian sampling requires a C++ compiler. Install `pdffonts` separately and provide its path. Supply licensed Arial and Arial Bold files with permission for embedding. The repository excludes the fonts. The DOCX renderer uses the Python standard library. Its `document_python` setting can point to the analysis interpreter. LibreOffice and PDF viewing tools are optional for inspecting pages.

The smaller `requirements-preparation.lock.txt` covers preparation only. GitHub Actions tests the code and source archive with synthetic data on macOS and Linux. It has no study data or proprietary fonts.

## Clean full reconstruction

Prepare the [input files](INPUTS.md), [reporting settings](MANUSCRIPT_REPORTING.md) and [figure settings](PUBLICATION_FIGURES.md). Store the four private configuration files outside the repository, for example in `../dchs-config/`. The five sampling configurations below are the defaults.

Use separate work and output directories. Both must be absent or completely empty, including hidden files. Keep the repository, input files, settings, interpreters, fonts and `pdffonts` outside both directories. Begin with the following command.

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

The five sampling flags are optional. `--jobs` allows one to three concurrent joint fits. A full run does not accept `--targets`. It prepares the data, runs the deterministic analyses and fits 37 joint models (12 primary, six mechanics, seven supporting, two wheeze and ten sensitivity models). The sensitivity tables also reuse four fits from the same run. Figure S3 uses [corrected risk-set intervals](PUBLICATION_FIGURES.md#figure-s3-uncertainty).

Each directory receives a matching `full_run_origin.json` before the analysis starts. These records identify the source, nine configurations, study inputs, reference files, software, fonts and destinations. After checking the posterior files, tables, figures and dependencies, the runner writes `output_directory/full_reconstruction/<fingerprint>/receipt.json` and `work_directory/full_current.json`.

To resume, repeat the command with `--resume`. Both original records must match. Changes to the source, inputs, settings, software or destinations require new empty directories. The separate `--through M14 --resume` command checks an existing analysis without verifying that it started in empty directories.

## Comparing runs

For runs with the same seeds and settings, compare posterior draws and sampler statistics, excluding timings. If they differ, check the software and model definitions. The [final manuscript instructions](FINAL_MANUSCRIPT.md#interpreting-a-reconstruction) explain differences between new samples and the paper.

Check all posterior quantities, including child effects and deterministic variables. R-hat must be at most 1.01 and bulk and tail effective sample sizes at least 400. Each chain must have a Bayesian fraction of missing information (BFMI) of at least 0.3. There must be no divergences or maximum tree-depth hits.

The core code validation compared 924 posterior summaries (means, medians and interval limits) with the original fits. Each absolute difference had to be within four combined Monte Carlo standard errors, using quantile-specific errors for quantiles. A combined error of zero required exact agreement. Membership, counts, classifications, designs and lists of fitted models had to agree exactly. Deterministic numerical comparisons used scale-specific tolerances.

## Render accepted aggregates without refitting

Copy `config/render.example.json` to `../dchs-config/render.local.json`. Supply the complete table and figure directories from the same analysis and the SHA-256 checksums of both `receipt.json` files from a trusted record. Specify separate work and output directories, `document_python`, `pdf_fonts_tool`, Arial and Arial Bold. No participant data or posterior draws are needed.

```sh
../dchs-runtime/bin/python run.py --render --render-config ../dchs-config/render.local.json
```

The only additional flag is `--resume`. The command verifies file inventories and checksums and requires exact agreement with the saved tables, numerical text and figure data. It retains the corrected Figure S3 intervals. Changes to layout or software require a new rendering directory. Changes to methods or data definitions require new analytical results.

The directory `output_directory/render_only/<fingerprint>/` contains 19 table files, 30 figure files and records of the settings and outputs. A successful run writes `work_directory/render_current.json`. On resume the command regenerates and compares all files. Check page layout and font embedding after rendering.

## Export and verify the source package

[The file list](../config/source_allowlist.json) specifies the code, tests, documentation, example configurations, dependency versions and workflow files to export. The source includes the [Table S1 aggregate summaries](FINAL_MANUSCRIPT.md#table-s1). Keep study extracts, derived records, reference lookup files, local settings, posterior draws, private results, manuscripts and fonts outside the archive. Inspect the listed files for sensitive material before sharing.

The archive and extraction destination must be new paths in existing directories. Replace the manifest placeholder with the SHA-256 value recorded for the reviewed export.

```sh
python3 tools/export_source.py export --root . --output ../dchs-lung-function-source.zip
python3 tools/export_source.py verify ../dchs-lung-function-source.zip \
  --manifest-sha256 REPLACE_WITH_REVIEWED_MANIFEST_SHA256
python3 tools/export_source.py extract ../dchs-lung-function-source.zip ../dchs-lung-function-extracted \
  --manifest-sha256 REPLACE_WITH_REVIEWED_MANIFEST_SHA256
python3 tools/export_source.py verify-tree ../dchs-lung-function-extracted \
  --manifest-sha256 REPLACE_WITH_REVIEWED_MANIFEST_SHA256
```

The archive contains the listed files and `SOURCE_MANIFEST.json`, which records sizes and SHA-256 checksums. Use an independently recorded manifest checksum to identify the reviewed release. The exporter rejects unsafe paths, unexpected files, links, special files and changed contents. It checks the archive before extracting it. Exporting creates a local file without uploading it or assigning a licence.

Verify the extracted files and run the synthetic tests in the pinned environment before using the extracted code. Keep generated files and private configuration outside the extracted directory.
