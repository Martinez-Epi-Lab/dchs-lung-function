# Guide to the manuscript analyses

Run the [two commands in the README](../README.md#step-1-run-the-core-analyses) in order. The first prepares the study data and fits the core models. The second writes the tables and figures listed below to the directory specified by `--destination`. The numbering here follows the final manuscript.

## Main paper

| Output | Analysis | Where to look |
|---|---|---|
| Table 1 | Cohort characteristics and denominators | [Descriptive statistics](../src/dchs_lung_function/descriptive.py) |
| Table 2 | Pre- and post-bronchodilator spirometry, in original units and GLI z-scores | [Primary models](PRIMARY_MODELS.md) |
| Figure 1 | Spirometry and paired bronchodilator response | [Primary models](PRIMARY_MODELS.md), [paired analysis](../tools/paired_response.py) |
| Figure 2 | Predicted pre-bronchodilator FEV₁/FVC from ages 5 to 10 years | [Trajectories](TRAJECTORY_MODELS.md) |
| Figure 3 | Wheeze and fractional exhaled nitric oxide after TB in infancy | [Wheeze](WHEEZE_MODELS.md), [FeNO](FENO_MODELS.md) |

See [supporting analyses](SUPPORTING_MODELS.md) for the additional mid-expiratory flow and reactance estimates in the text.

## Appendix tables

The [manuscript script](../tools/final_manuscript.py) creates four subdirectories. The first three contain the tables below. The fourth, `figures/`, contains the publication graphics and supporting files.

| Table | Analysis | Output folder |
|---|---|---|
| S1 | [Adjustment for baseline covariates](FINAL_MANUSCRIPT.md#table-s1) | `tables/` |
| S2 | [Paired FEF₂₅–₇₅ measurements](SUPPORTING_MODELS.md) | `tables/` |
| S3 | [Age at first TB and duration of follow-up](SENSITIVITY_MODELS.md) | `tables/` |
| S4 | [Additional adjustment for wheeze](WHEEZE_MODELS.md) | `tables/` |
| S5 | [Respiratory mechanics by age at first TB](MECHANICS_MODELS.md) | `tables/` |
| S6 | [Additional spirometry contrasts](PRIMARY_MODELS.md) | `tables/` |
| S7–S8 | [Bronchodilator response and sensitivity analyses](../tools/paired_response.py) | `paired/` |
| S9 | [Spirometric abnormalities](../tools/appendix_tables.py) | `tables/` |
| S10 | [Priors for the joint models](../src/dchs_lung_function/models/spirometry.py) | `tables/` |
| S11 | [Infant respiratory mechanics and school-age spirometry](../tools/infant_mechanics.py) | `tables/` |
| S12 | [Observed and simulated FEV₁/FVC](../tools/predictive_checks.py) | `tables/` |
| S13–S14 | [Correlations by age and measure-specific changes after TB](../tools/mechanics_extension.py) | `mechanics/` |

For S1, `manuscript_s1.csv` uses the original aggregate summaries. Use `appendix_table_s1.csv` to compare a fresh fit with S3 from the same run.

## Appendix figures

[The figure script](../tools/final_figures.py) assembles the main and appendix figures. Figures S1 and S2 describe [cohort selection and visit coverage](PREPARATION.md). Figure S3 shows [pre-TB oscillometry and subsequent TB risk](PRETB_MODELS.md). Figures S4 and S5 describe the [shared mechanics factor](MECHANICS_MODELS.md) and the [joint model](PRIMARY_MODELS.md). Figure S6 shows [recurrent wheeze](WHEEZE_MODELS.md).

## Running part of the core analysis

The `--through` option runs all steps up to the specified module. Use the codes below to interpret filenames and execution logs. [The workflow configuration](../config/workflow.json) lists the dependencies and checks for each module. Its table and figure identifiers refer to the core layout.

| Module | Calculation |
|---|---|
| M01–M03 | Import study files, define cohorts and prepare model inputs |
| M04–M06 | Fit continuous spirometry, binary spirometry and trajectory models, respectively |
| M07–M09 | Estimate respiratory mechanics, supporting outcomes and pre-TB hazards, respectively |
| M10–M12 | Estimate wheeze, FeNO and sensitivity models, respectively |
| M13–M14 | Generate the core tables, text and figures |

For the full run, rendering options and source archive checks (M15), see [reproduction instructions](RELEASE.md).
