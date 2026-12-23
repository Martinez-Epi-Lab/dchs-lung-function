# Visit-specific FeNO models

Five regressions compare FeNO after infancy TB with FeNO before TB or in
children without TB (Figure 3B). Six additional regressions examine the
timing of TB relative to measurement. These appear in the earlier Figure S4.
[Final Figure S4](FINAL_MANUSCRIPT.md) shows respiratory mechanics.

## Samples and comparisons

| Family | Nominal assessments | Selected exposure | Reference |
|---|---|---|---|
| Main Figure 3B | 12 months, 24 months, 8 years, 9 years, 10 years | First TB before age one, with measurement on or after diagnosis | Pre/no-prior-TB state at measurement |
| Additional analysis, earliest visit | 6–10 weeks | First TB after measurement | No recorded TB |
| Additional analysis, later visits | 12 months, 24 months, 8 years, 9 years, 10 years | First TB on or before measurement, at any diagnosis age | No recorded TB |

The source visit codes `96 months` and `FeNO` display as 8 years and 9 years,
respectively. Visit labels refer to nominal assessment ages. The main and
supplementary analyses use different samples and reference groups.

All samples require positive FeNO and a dated test. Duplicate child/test-date
records are resolved before fitting, favoring an explicitly labelled FeNO
visit. The model uses natural-log FeNO and requires complete data on exposure,
sex, exact age and current height.

The main analysis joins eligible measurements to the fixed respiratory cohort.
First TB before age one defines infancy TB. A measurement on the diagnosis
date is post-TB. A separate indicator identifies observations after later-onset
TB. Measurements before later TB remain in the pre/no-prior-TB reference
group. At the four later visits, exact age is at least
one and below 10.5 years, and measurement precedes the child's censor date.

The 12-month analysis (`nominal12_sex_age_height`) includes visits before the
first birthday if they precede censoring. It excludes measurements before
diagnosis among children with infancy TB. The other four main analyses use
`sex_age_height`.

The supplementary analysis uses its own validated PFT visit samples without
adding the main respiratory-cohort, exact-age or censor restrictions. It
classifies each measurement as on/after first TB, before a later first TB,
or from a child with no recorded TB. Both observed TB categories enter the
model as separate terms when present. At 6–10 weeks, all first diagnoses
occurred after measurement, so the comparison is future TB versus no recorded
TB. Later visits use the post-TB coefficient regardless of age at diagnosis
and adjust separately for future TB.

## Regression and uncertainty

Each visit uses a separate Gaussian generalized estimating equation with an
identity link for natural-log FeNO, an independence working correlation and
child-level clustering. The mean model contains an intercept, the selected
exposure indicators, sex, exact assessment age and current height. Main
age/height columns are centered and divided by their sample standard
deviations after complete-case selection. Supplementary age/height scaling
occurs within each nominal visit before complete-case selection.

For design matrix X, response y and fitted coefficients beta, let
A = X'X and let s_g = X_g'(y_g − X_g beta) be the score summed within child g.
The robust covariance is

`inverse(A) × sum_g(s_g s_g') × inverse(A)`.

The sandwich uses no finite-sample correction. Residual scale is
`sum((y − X beta)^2) / (n − p)`, where p is the number of design columns.
The naive covariance equals that scale times `inverse(A)`. The fitted
coefficients also agree with ordinary least squares.

The main analyses allow 60 iterations and supplementary analyses allow 250.
Both use a convergence tolerance of 1e-6. Exponentiated coefficients give
adjusted geometric mean ratios (GMRs). Percentage differences equal
`100 × (GMR − 1)`. The 95% confidence limits are
`exp(beta ± 1.96 × robust SE)`. Two-sided p-values use a standard normal
Wald test without multiplicity adjustment.

Interpret estimates from small exposure groups cautiously. The normal
approximation and uncorrected sandwich may give imprecise coverage. The
outputs include exact counts for every group, including zero counts.

## Outputs, checks and execution

The output contains eleven estimate rows, 63 coefficient rows,
726 full robust/naive covariance cells and 33 exposure-support rows. Three
exposure categories are retained for every fit. Labels retain the family, visit, nominal age,
exposure term and comparison. Non-estimable contrasts retain their counts.
Numerical failures stop the run.

Independent validation reconstructs coefficients using QR, accumulates the
child score covariance directly, and checks both complete covariance matrices,
standard errors, transforms, intervals, p-values, model counts and source
selections. Floating-point comparisons use relative and absolute tolerances
of 1e-10 fixed before results were inspected. Rank, sample membership, term
order and counts are checked exactly. Unscaled estimating-equation score
norms must be below 1e-6. The archive contains selected contrasts. Independent
calculations check complete matrices for new fits.

Run `../dchs-runtime/bin/python run.py --through M11` with the private input and analysis configurations.
Sampling flags apply only to preceding Bayesian models. The directory
`feno_models/<fingerprint>/` contains `estimates.csv`, `coefficients.csv`,
`covariance.csv`, `counts.csv`, diagnostics, a summary and a run record.
Resuming recomputes the fits and checks the saved files against the current
inputs, code and runtime. Successful runs write `feno_current.json`.

Infant and school-age FeNO were measured in
different testing contexts, with no selected assessments between approximately
ages two and eight. These visit-specific associations do not describe a
continuous FeNO trajectory or establish a shared mechanism with wheeze.
