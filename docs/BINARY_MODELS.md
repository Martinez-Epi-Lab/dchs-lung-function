# Binary spirometry models

Each analysis uses the available measurements for one outcome through study exit.
Pre- and post-bronchodilator analyses use separate samples, without requiring
paired measurements or imposing an additional age restriction.

## Outcomes and exposure

Below the lower limit of normal (LLN) means a GLI z score strictly less than
−1.645. A value equal to −1.645 is not below LLN. The ratio, FEV1 and FVC binary
outcomes each require their own observed score. Patterns require both the
ratio and FVC scores at the same bronchodilator stage.

| Pattern | FEV1/FVC | FVC |
|---|---|---|
| Normal | At or above LLN | At or above LLN |
| Obstructive | Below LLN | At or above LLN |
| Possible restriction | At or above LLN | Below LLN |
| Mixed | Below LLN | Below LLN |

Any abnormal pattern is the union of obstructive, possible restriction and
mixed patterns. Missing values remain missing. The counts include the mixed
category, which has no separate regression model.

The regression reference is children with no recorded TB. Measurements from
future cases before their diagnosis enter a separate indicator. Measurements
on the diagnosis date are post-TB. Diagnosis-age boundaries are less than one,
one to less than five, and five years or older. The pooled-before-five model
contains a distinct later-TB term. The age-group model contains disjoint
infancy, one-to-less-than-five and later-TB terms. The all-age model contains
one post-TB term. Each model also retains the future-TB indicator.

## Estimation and selected fits

The model is modified-Poisson GEE with a log link, independence working
correlation and child-cluster robust sandwich covariance. There are no
observation weights or offsets and no finite-cluster covariance multiplier.
The maximum iteration count is 250. Covariates are standardized height
(sample SD, calculated within the outcome-specific sample), male sex and
planned-visit indicators in chronological order. The model records constant
or redundant nuisance columns and preserves the exposure definitions.

Risk ratios are `exp(beta)` with two-sided normal intervals
`exp(beta ± 1.96 × robust SE)`.

Covariance is evaluated by solving the Poisson information system for each
child's score and summing the outer products of the resulting influence
vectors. Diagonal rescaling improves numerical conditioning before the solve
and is reversed afterwards. This computes the same robust sandwich without
changing coefficients, weighting or covariance scale. It avoids numerical
asymmetry from multiplying ill-conditioned inverse matrices in zero-event
categories. The original library covariance and the numerical differences
are retained as aggregate diagnostics.

The core analysis fits 28 models.

- For the ratio below LLN, FEV1 below LLN, FVC below LLN and obstruction,
  the three exposure definitions apply before and after bronchodilation (24 fits).
- For any abnormal pattern and possible restriction, the pooled-before-five
  and age-group definitions apply before bronchodilation (4 fits).

The 46 contrasts use outcome-specific samples. Full coefficient and covariance
files include the later-TB terms. The `selected_for_figure2` field marks eight
rows in the earlier figure layout. The [final manuscript workflow](FINAL_MANUSCRIPT.md)
fits all six outcomes before and after bronchodilation for Table S9.

## Non-estimability and validation

Every contrast retains its exact observation, child and event counts,
including zero and counts below ten. Zero or all-positive exposed outcomes,
absent exposure terms and unsuccessful numerical fits receive explicit
statuses. A missing estimate is not replaced with a risk ratio of one or
zero. Numerical failures stop the analysis. Boundary estimates are flagged
separately.

Validation checks the outcome classification, exposure state, model matrix,
cluster membership and counts before comparing results. Independent
Poisson score equations and a separately calculated cluster sandwich check
the coefficients, full covariance matrices, standard errors and intervals.
Boundary coefficients that approach an infinite limit cannot be treated as
stable finite maximum-likelihood estimates. Their event support and limiting
behavior are checked separately. Additional checks compare estimates with the
archived results, including the eight rows from the earlier figure.

## Execution and outputs

```sh
../dchs-runtime/bin/python run.py --through M05 --config ../dchs-config/paths.local.json --analysis ../dchs-config/analysis.local.json --resume
```

This command requires all twelve primary models to pass diagnostics. Sampling
options apply to those models. Omit `--targets` to include all outcomes.
The binary models use deterministic estimation.

The aggregate directory contains `binary_models/<fingerprint>/` with
`estimates.csv`, `coefficients.csv`, `covariance.csv`, `pattern_counts.csv`,
`diagnostics.json`, `summary.json` and a record of the completed run.
The estimates file identifies reportable contrasts. Pattern counts include
all four categories in each exposure state, including zero cells.

The run identifier depends on the prepared samples, code, dependency versions
and runtime. Locks and atomic file replacement protect the results. The
`--resume` option checks saved files and diagnostics. Missing or changed files
stop the run. Successful runs write `binary_current.json` in the private work
directory.
