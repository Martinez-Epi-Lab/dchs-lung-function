# Supporting MMEF and X6 models

The supporting analyses include three MMEF and four X6 joint models, two GEE models of paired change, four repeated-measures X6 models and two X6 trajectory analyses. Each trajectory analysis includes a full and a reduced model.

## MMEF joint models

The main text reports available-case pre-bronchodilator MMEF estimates. Table S2 uses separate pre- and post-bronchodilator models restricted to paired measurements. Each model compares lung function across TB exposure states. A separate analysis estimates change within visits.

Each joint model includes the oriented resistance, compliance, end-expiratory reactance and end-expiratory resistance processes, an independent LCI process and MMEF. Process-specific nuisance regressions use visit category, standardized height and sex, trained on pre/no-TB observations. Each response is centered using its fitted nuisance regression and divided by the training residual SD, with degrees of freedom equal to the nuisance design column count. Post-diagnosis measurements after first TB at age five or later are excluded. Records before those diagnoses remain eligible.

The mechanics child factor has a unit-normal prior. Its indicator loadings and residual scales have half-normal priors with SD one. The separate LCI process is a unit-normal child effect multiplied by a half-normal scale. LCI contributes neither to the target mean nor to the TB hazard. The MMEF mechanics loading is normal with SD one. Direct effects, process shifts, infancy additions and hazard associations are normal with SD 0.75. Residual scales have half-normal priors with SD one.

First-TB events and censoring use the strict before-five definition, with piecewise hazard intervals 0–<1, 1–<3 and 3–<5 years. Baseline log hazards have normal priors centered on the logarithms of 0.045, 0.018 and 0.006, with SD 1.25. The hazard includes the pre-TB mechanics factor and sex.

For each draw, the age-one-to-under-five total effect is the direct effect plus target loading times mechanics shift. The infancy total adds both the direct infancy term and the loading times the infancy mechanics shift. The pooled before-five effect weights those totals by distinct post-TB target children in the two diagnosis-age groups. Native L/s estimates multiply the complete draw-wise contrast by the target residual scale. Six effect/component rows and two exponentiated hazard-association rows are retained per MMEF fit.

## Paired MMEF change

The response is post-minus-pre MMEF for the same child and test date. Both values are converted to double precision before subtraction.

The change sample retains future-TB and post-later-TB states as separate covariates and therefore differs from the paired joint-model sample. The before-five and infancy designs are fitted separately, adjusting for visit, height and sex. The infancy design also retains the age-one-to-under-five state separately.

Gaussian independence GEE supplies the coefficient and child-cluster robust covariance, without an additional small-sample covariance multiplier. Coefficients are independently checked against ordinary least squares. The intervals use the robust SE and multiplier 1.96. Standardized reference and exposed changes average the observed covariate design after setting other TB states to zero. Whole-child bootstrap intervals use 2,000 resamples stratified by first-TB age group with seed 20260903. Exact leave-one-child-out coefficient ranges are separate influence summaries. Neither supporting interval replaces the selected robust interval. Only aggregate summaries are exported.

## Joint X6

Native X6 and South African reference X6 z-scores each have separate before-one and before-five fits. Each model estimates its own threshold-specific contrast directly. Target measurements require exact age three through seventeen years inclusive, valid dates, height and sex. Post-TB measurements following first TB at or after the selected cutoff are excluded.

The joint X6 model uses the four mechanics indicators and a unit-normal child factor, without an LCI process. Nuisance regressions again train on pre/no-TB observations. Their residual scale is the square root of training residual sum of squares divided by residual degrees of freedom. Indicator loadings and residual scales have half-normal priors with SD one. The target loading is normal with SD one. The mechanics shift, direct target effect and hazard associations have normal priors with SD 0.75. Eligible hazard intervals are drawn from 0–<1, 1–<3 and 3–<5 years. Baseline log hazards are normal with mean log(0.03) and SD 1.25. Sex and the pre-TB mechanics factor enter the hazard.

Total X6 effect equals the direct effect plus target loading times mechanics shift. Total, direct and shared-mechanics effects are rescaled draw by draw to native hPa*s/L or reference SD. The X6 results omit separate hazard estimates.

## Repeated X6 and trajectories

Repeated native and reference-z X6 models retain all eligible exact-age three-through-seventeen observations, with target-TB, later-TB and future-TB states separate. The model has a child random intercept and adjusts for visit, height and sex.

The reference-z trajectory analyses use the distinct exact-age three-through-ten sample. A natural cubic spline with three degrees of freedom replaces visit category. The full model interacts the target-TB state with all three spline terms. The reduced model estimates a parallel trajectory difference. Full and reduced models adjust for height, sex, later TB and future TB. Both use the Gaussian REML procedure described for [spirometry trajectories](TRAJECTORY_MODELS.md), including its variance search and child-cluster robust covariance correction `G/(G-1) * (N-1)/(N-P)`.

Predictions reuse the training knots and centering constraints. Sex is standardized to its measurement-weighted mean, height to its fitted cubic age relationship, and future/later TB states to zero. The age polynomial remains centered at 7.5 years. Each analysis produces 202 mean predictions on a 101-point grid and eight annual exposed-minus-reference contrasts. Full coefficient vectors, model and robust covariance matrices, variance components and sample counts accompany the outputs.

Results include the unadjusted three-degree-of-freedom interaction Wald test, the overall trajectory test and the reduced-model contrast. The original exploratory multiple-testing adjustment included an additional age cutoff and is not recalculated for this subset.

## Execution and validation

```sh
../dchs-runtime/bin/python run.py --through M08 --config ../dchs-config/paths.local.json --analysis ../dchs-config/analysis.local.json --resume
```

Use `--supporting-sampling FILE` for these models, `--sampling FILE` for primary models and `--mechanics-sampling FILE` for mechanics models. The supporting models use four chains with 3,200 retained draws and 2,200 tuning iterations per chain, target acceptance 0.95 and maximum tree depth 10. Each seed adds the configured offset to the corresponding source seed. Archived arrays confirm the number of chains and retained draws. Some original sampling settings are unavailable.

MMEF uses `adapt_diag` with four distinct initial mechanics and target loadings (0.25, 0.35, 0.45 and 0.55) and initial target residual SD 0.9, as in the primary models. The target loading remains an unconstrained normal parameter. This initialization was adopted after a jittered paired-post fit produced a persistent collapsed mechanics-factor chain with markedly lower log density. The initial failed run is retained privately. X6 retains `jitter+adapt_diag`.

Complete posterior variables, including child effects, are retained privately. Acceptance requires maximum rank-normalized R-hat at most 1.01, bulk and tail effective sample sizes at least 400, BFMI at least 0.3 in every chain, and no divergences or maximum-tree-depth hits. Raw-fit and aggregate-validation fingerprints are separate. Resume verifies inventories, hashes, sampling controls and complete posterior shapes, then recomputes posterior aggregates and diagnostics. Changed reporting code can validate unchanged raw draws without refitting.

The reference analysis uses the converged unpaired MMEF fit. For 36 effect and hazard estimates, the posterior mean and both interval limits must each fall within four combined Monte Carlo standard errors of the reference. Interval checks use quantile-specific errors. One secondary upper limit exceeded this tolerance at 1,600 draws per chain. The protocol was subsequently amended to use 3,200 draws for all models with unchanged seeds, tuning, initialization and tolerances. The first 1,600 draws and non-timing sampler statistics matched exactly. All 108 comparisons met the original criterion at 3,200 draws.

The deterministic analyses produce ten fits and eight aggregate tables. Independent checks cover 117 coefficients and 2,782 covariance entries. The private `supporting_fits/` directory holds joint posterior draws. The output directories `supporting_joint/` and `supporting_repeated/` contain aggregate results. Resuming recomputes deterministic fits and checks the tables. Successful runs write `supporting_current.json`.
