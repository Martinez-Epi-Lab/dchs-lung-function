# Final manuscript analyses

Run the two commands in the [README](../README.md) in order. The first fits 37 joint models and runs the deterministic analyses. The second produces the tables and figures in the paper using the prepared data, two primary posterior samples and the core table and figure inputs. Use the second command’s outputs for the final figure numbering and table layout. Neither command requires Word documents or historical posterior files.

## Running individual steps

Use a new private destination outside the repository and the two core run folders. Omit `--step` for all four steps, or add it with one of the names below. The paired analyses are computationally intensive. Each completed step has a file inventory in `completion.json`. Rerun with the same arguments to reuse intact steps. A failed step must be run again. Use a new destination after changing the analysis, source or settings.

| Step | Files and interpretation |
| --- | --- |
| `tables` | Main Tables 1 and 2, S1–S6 in CSV, S9–S12 in TSV and supporting aggregate CSVs. S3 omits baseline-only rows already in S1. S6 omits the infancy and pooled early contrasts in Table 2. |
| `paired` | Tables S7 and S8, pooled diagnostics by model and `paired_response.csv` with ages, observed support and estimates for Figure 1 and text. |
| `mechanics` | Tables S13 and S14, pair counts, the matched two-visit comparison, sensitivity diagnostics and pairwise differences in post-TB departures. |
| `figures` | Requires the completed paired step. See `figures/figures` for individual PDFs and PNGs, combined PDF, captions, plot points and embedded-font checks. |

## Table S1

The tables step writes two files for different uses.

- `tables/manuscript_s1.csv` reproduces the appendix from the ten aggregate summaries in [manuscript_s1.py](../tools/manuscript_s1.py). Each summary contains a posterior mean and the limits of its 95% credible interval. Run `python3 tools/manuscript_s1.py` to inspect this table without fitting models.
- `tables/appendix_table_s1.csv` uses the current run’s posterior draws. Use this file when comparing the core model with the same fit in Table S3. The original summaries never enter the model fits.

For each age contrast, attenuation is `100 × (1 − |adjusted mean| / |core mean|)`. Use the unrounded means. For first TB before age 5, the original means were −1.087294 and −0.951127 percentage points (12.5% attenuation). For first TB in infancy they were −1.557853 and −1.383230 (11.2%). The core model included spirometry from 856 children. Models including birthweight had 855 because one child lacked birthweight. Small sampling differences in either mean can shift the percentage in a fresh fit.

## Statistical details

For Tables S7–S8, both formulas require positive pre-bronchodilator, post-bronchodilator and GLI-predicted volumes for the same outcome at the same visit. Negative changes remain eligible. Divide 100 times the paired change by the baseline or predicted volume. Each response replaces the spirometry endpoint while retaining the shared mechanics, independent lung clearance process and first-TB hazard. The Student-t sensitivity adds both population and child intercepts. The Gaussian GEE comparison uses child-clustered robust intervals and a separate future-TB indicator.

The FEV₁ binary endpoints use ≥12% of baseline, ≥12% of predicted and strictly >10% of predicted. Logistic models integrate over both child effects and average over observed covariates. The pooled risk ratio combines age-specific probabilities with exposed-child weights before division by the reference probability. Continuous contrasts use posterior means and risk ratios use medians. Intervals use the 2.5th and 97.5th percentiles. The Gaussian and logistic fits each pool three four-chain runs and Student-t fits pool two. Each chain retains 1200 draws. See `sampling_plan` in [paired_response.py](../tools/paired_response.py) for seeds and warm-up.

Table S9 refits the six abnormality definitions at both stages using modified Poisson GEE, including post-bronchodilator possible restriction and any abnormality. Table S10 describes the priors in [spirometry.py](../src/dchs_lung_function/models/spirometry.py).

Table S11 standardizes each eligible 6–10-week measure before linkage to spirometry, with poorer mechanics positive. The two additional regressions use identical complete cases.

Table S12 draws conditional child scores and replicates observed visits using every third draw from each of four 1200-draw chains. The Gaussian predictions can exceed 100%. The companion `ratio_components.csv` reports the score–TB rate ratio and the two terms of the weighted ratio contrast. The terms have no causal interpretation.

Table S13 pairs same-day measurements before first TB or in children without recorded TB. Both resistance measures are reversed so higher values indicate better function. Table S14 adds three orthogonal contrasts per TB term. The four measure-specific departures sum to zero. The primary model remains the common-shift model.

Figure 1 includes stage-specific spirometry and paired responses. Figure 2 shows trajectories and Figure 3 combines wheeze and FeNO. Figure S1 includes four antenatal counts transcribed from the manuscript because they cannot be derived from the child extracts. S2 shows the visit schedule. S3 uses the corrected risk-set covariance described in [pre-TB models](PRETB_MODELS.md). S4 shows shared-score associations, S5 illustrates the joint model and S6 shows recurrent wheeze.

## Interpreting a reconstruction

The core analysis adds 104729 to the sampling seeds. The manuscript used the original draws. New fits and predictive simulations can therefore differ at displayed precision. Compare samples, estimands and Monte Carlo uncertainty before interpreting differences. The pipeline does not replace refitted estimates with reported numbers. As described in [sensitivity models](SENSITIVITY_MODELS.md), the early-TB sensitivity risk period ends at first TB or age five without applying the all-age study-exit rule. The oldest wheeze band extends to 10.5 years.
