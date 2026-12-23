# Sensitivity analyses

Tables S1, S3 and S4 draw on ten additional joint fits, the two primary
FEV1/FVC models and both wheeze models. The analysis verifies existing
fits before reusing them.

## Models

| Family | New fits | Selected definition |
|---|---:|---|
| Early-TB, full lung-function follow-up | 7 | Core, each baseline covariate separately (maternal HIV, prenatal maternal smoking or birthweight), all three together, ever-recorded LRTI, and all three plus LRTI |
| Early-TB, restricted lung-function follow-up | 1 | Core model with observations on or before the configured endpoint |
| All-age TB, restricted lung-function follow-up | 2 | Pre- and post-bronchodilator native FEV1/FVC |
| Primary spirometry models | 0 | Full-follow-up pre- and post-bronchodilator native FEV1/FVC |
| Wheeze models | 0 | Sex-only and sex, prenatal smoking and birthweight wheeze scenarios |

The seven full-follow-up early models concern pre-bronchodilator FEV1/FVC in the
early-TB family. They are not additional covariate fits for the all-age model,
post-bronchodilator ratio, FEV1, FVC or reference z-scores. The two model families differ in likelihood, eligibility and first-TB follow-up.

## Eligibility and covariates

The early family excludes every process measurement on or after first TB
diagnosed at age five or older. Measurements before a future diagnosis remain
in the pre/no-TB state. Same-day measurements are post-TB. A diagnosis exactly
at age one is in the age 1–<5 group, and one exactly at five is outside the
early-TB exposure. The first-TB process ends at first TB before five or at
age five. It uses three hazard intervals with boundaries 0, 1, 3 and 5 years.
The early models do not censor at study exit.

The all-age family retains measurements after later-onset TB and includes
separate later-TB shifts and direct effects. Its first-TB process
uses interval boundaries 0, 1, 3, 5, 8, 10 and 20 years, with event follow-up
limited by the configured event endpoint and study exit. Full-follow-up ratio
comparisons reuse the primary fits. The two new window fits additionally require each
measurement to be on or before the endpoint and on or before study exit.

The restricted early core and the all-age window fits use the configurable
`event_end` in the private analysis configuration as their lung-function
observation endpoint. Equality is included. This restriction changes observed
follow-up, process-specific nuisance fits, residual scales and exposed-child
weights. It does not add a covariate or replace the selected first-TB family.

Each process requires its outcome, test date, height, sex and selected
covariates. Maternal HIV, prenatal smoking and birthweight enter both the
process-specific nuisance regressions and the first-TB hazard when selected.
Birthweight is standardized using the nonmissing baseline population before
the joint-model complete-case restriction. Missing birthweight changes the
joint and outcome-specific samples. Counts are computed for each model.
Table S3 children/tests refer to FEV1/FVC contributors, not the entire joint
cohort. The reused adjusted wheeze scenario retains its own
birthweight standardization and sample definition.

Ever-recorded lower respiratory tract infection (LRTI) enters the nuisance
regressions only. Its episode timing is unavailable and it may follow TB or
mediate an association. The LRTI analysis is exploratory.
No ever-LRTI coefficient is added to the first-TB hazard.

## Joint likelihood and estimands

Each early model retains six Gaussian observation processes covering resistance,
compliance, expiratory resistance, expiratory reactance, LCI and FEV1/FVC.
Resistance and expiratory resistance are reversed in the mechanics factor.
Compliance and expiratory reactance retain their native orientation. LCI is
reversed and has its own child effect. Native FEV1/FVC is multiplied by 100
before residualization. Outcome summaries are therefore in percentage points,
with no second multiplication by 100.

For each process, the nuisance model includes scheduled visit, standardized
height, sex and the selected covariates. Height uses the complete process
sample mean and sample SD. Least squares is fitted to pre/no-TB observations,
then applied to the whole eligible process sample. The residual SD is
calculated on the training residuals, with degrees of freedom equal to the
number of nuisance-design columns.

The shared mechanics child effect is standard normal. Its four positive
indicator loadings and residual SDs have HalfNormal(1) priors. LCI uses an
independent standard-normal child effect multiplied by a HalfNormal(1) scale,
a loading fixed at one and a HalfNormal(1) residual SD. The FEV1/FVC mechanics
loading is Normal(0, 1). Its residual SD is HalfNormal(1). Post-early-TB and
additional infancy shifts, direct target effects and hazard coefficients have
Normal(0, 0.75) priors. The early log-baseline hazard prior has mean
log(0.045, 0.018, 0.006) and SD 1.25. The first-TB piecewise-exponential
likelihood links to the mechanics effect and selected baseline covariates.
The retained LCI process does not enter the FEV1/FVC mean or the hazard.
The all-age window fits use the unchanged [primary model](PRIMARY_MODELS.md).

Let s be the target residual scale, l its mechanics loading, m the early
mechanics shift, m1 the additional infancy shift, d the direct early effect
and d1 the additional direct infancy effect. The following calculations apply to each posterior draw.

- Age 1–<5 effect = s × (d + l × m).
- Infancy effect = s × (d + d1 + l × (m + m1)).
- Before-five effect = the weighted average of these effects using distinct
  target-measured children observed after TB in each diagnosis-age group.
- Infancy interaction = infancy effect minus age 1–<5 effect.
- Direct components = s × d and s × d1.

Weights are recomputed for each selected sample, including each observation
window. Infancy is nested within the before-five contrast. Both compare with
the modelled pre/no-TB state. The all-age family also retains later-TB,
any-TB weighted and later-versus-earlier contrasts. Spirometry and hazard
summaries use posterior means and equal-tailed 95% credible intervals.
Hazard ratios exponentiate the appropriate coefficient without target scaling.

## Table inputs and attenuation

The ten additional fits produce 64 spirometry contrasts, 25 early-model
hazard estimates and 300 rows of counts by process and exposure.

- Table S1 uses five early models with two contrasts each and eight attenuation values.
- The core Table S3 output contains twelve models with two contrasts each,
  including the two full-follow-up primary fits. The [final tables](FINAL_MANUSCRIPT.md)
  omit baseline-only adjustments already shown in Table S1.
- Table S4 combines two wheeze models, two processes and three attained-age bands.

Table S1 attenuation is calculated from full-precision posterior means as
`100 * (1 - abs(adjusted_mean) / abs(core_mean))`. Negative values indicate
an increase in magnitude. A zero core mean makes attenuation undefined.
No interval is calculated. The [manuscript table](FINAL_MANUSCRIPT.md#table-s1)
uses the original posterior means. The refitted table uses the current draws.

Table S4 retains posterior medians and equal-tailed 95% credible intervals
for scheduled-wheeze conditional odds ratios and recurrent-episode incidence
rate ratios after infancy TB, within attained-age bands 1–<3, 3–<5 and
5–10.5 years. The comparator is pre/no-TB time within each band. The model
represents other diagnosis ages separately. Figure 3A uses standardized
probability ratios. See [wheeze methods](WHEEZE_MODELS.md).

## Sampling, validation and execution

The sampler uses four chains, 3,200 retained draws per
chain, 2,200 tuning iterations, target acceptance 0.95 and maximum tree depth
10. Seeds use the selected source seed or default plus the prespecified
offset 104729. `adapt_diag` starts the four mechanics-indicator and target
loadings at 0.25, 0.35, 0.45 and 0.55, with initial target residual SD 0.9.
These starts do not constrain the target-loading prior. All realized controls,
complete posterior arrays and numeric sampler statistics remain private.

The original early-model archives establish the number of chains and
retained draws. Seeds, tuning and initialization are unavailable for these
fits. The original all-age window fits record their sampling controls.

Diagnostics cover all posterior variables, including child effects. Each fit
requires zero divergences and maximum tree-depth hits, maximum R-hat ≤1.01,
minimum bulk and tail ESS ≥400 and BFMI ≥0.3. For each of 89 estimands,
the posterior mean and both interval limits must fall within four combined
Monte Carlo standard errors of their respective reference estimates.
All 267 comparisons met this criterion at 3,200 draws per chain. The planned
extension to 6,400 draws for all ten models was unnecessary.

Run `../dchs-runtime/bin/python run.py --through M12` with the private input and analysis configurations.
Use `--sensitivity-sampling FILE` to supply the sampling settings for the
ten additional fits.
