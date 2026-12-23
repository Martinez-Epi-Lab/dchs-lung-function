# Primary spirometry joint models

Table 2 uses twelve models of FEV1/FVC, FEV1 and FVC measured before
and after bronchodilation, on both native and GLI z-score scales. Each
model uses its own available observations. Nuisance regressions use only
measurements before TB or from children without TB.

## Statistical specification

Each fit contains six Gaussian observation processes and a piecewise
exponential first-TB process. Four mechanics indicators share a child factor
with standard Normal prior. Their loadings and residual standard deviations
have HalfNormal(1) priors. Higher factor values represent better mechanics.
Resistance and ReE are reversed. Compliance and XeE retain their signs.

LCI has a separate process with a standard Normal child effect multiplied
by a HalfNormal(1) scale. Its observation residual SD also has a
HalfNormal(1) prior and its loading is fixed at one. This
process does not enter either the spirometry target or the TB hazard.

Mechanics and LCI each have post-TB shifts for diagnosis before five years,
an additional infancy shift, and a separate shift for diagnosis at five years
or later. The spirometry target has a Normal(0,1) mechanics loading and direct
post-TB terms with the same age coding. Each shift, direct term and hazard
covariate coefficient has a Normal(0,0.75) prior. Target residual SD has a
HalfNormal(1) prior.

The log hazard contains the mechanics factor, male sex and an interval
intercept. Its age boundaries are 0, 1, 3, 5, 8, 10 and 20 years. The six
intercepts have Normal priors with SD 1.25 and means equal to the logarithms
of 0.045, 0.018, 0.006, 0.006, 0.006 and 0.006. The log likelihood sums
event log hazards minus integrated hazards using the observed event indicators
and exact exposure durations.

Every target total association combines its direct term with the product of
the target loading and mechanics shift, calculated for each posterior draw.
Pooled contrasts use counts of distinct children with post-TB target
observations. Multiplication by the residual SD from the pre-TB nuisance
regression restores the reported units. Native FEV1/FVC is already expressed
in percentage points. Eight contrast arrays are retained, including three age groups, two
pooled contrasts and three age-group differences.

## Sampling and diagnostics

`config/primary_sampling.json` fixes four chains, 1,600 tuning iterations and
1,200 retained draws per chain, target acceptance 0.95, maximum tree depth
10, and `adapt_diag` initialization. The four positive initial loading
values are 0.25, 0.35, 0.45 and 0.55. The initial target SD is 0.9. The
configuration adds 104729 to each seed in `fit_spec`. The sampler stores
settings and actual draw counts with the private draws. Two chains run
concurrently by default, each using one BLAS thread.

Acceptance requires zero divergences and zero retained maximum-tree-depth
hits, rank-normalized R-hat at most 1.01, bulk and tail ESS at least 400, and
BFMI at least 0.3 in every chain. R-hat and ESS checks cover every posterior
scalar, including every child effect. Missing variables, incomplete latent
coordinates and nonfinite diagnostics fail validation.

The independent scientific comparison checks all 96 target/contrast
combinations. For each posterior mean and each 95% interval endpoint, the
allowed absolute difference is four times the square root of the sum of
the two runs' squared Monte Carlo standard errors. Endpoint checks use
quantile-specific MCSE, as supported by [ArviZ 0.22.0](https://python.arviz.org/en/v0.22.0/api/generated/arviz.mcse.html).
The 288 comparisons use unrounded estimates. The original archive contains
global draws and diagnostic summaries for the entire posterior. It lacks
individual latent draws and sampler statistics. New fits retain both privately.

Keep failed fits for review. Use a separate sampling configuration for a longer
run while retaining the model, parameters and comparison tolerances.

## Runtime and saved runs

`requirements-models.lock.txt` includes preparation dependencies and the
selected PyMC 5.25.1, PyTensor 2.31.7 and ArviZ 0.22.0 versions. The validated
environment is Python 3.12 on macOS ARM64 with the system Clang toolchain.
Other platforms require their own clean-install and compiler validation.
The small runtime adapter removes PyTensor 2.31.7's unsupported `-ld64`
argument on macOS.
Compiler caches remain in private work directories. Start the command in
a fresh process so the private runtime is configured before importing PyMC.

A change to the prepared inputs, model, sampler or runtime requires a new fit.
Changes confined to diagnostics or summaries allow the original draws to be
checked again without resampling.

Raw fits carry the status `sampled`. Aggregate results carry the status
`diagnostics_passed` or `diagnostics_failed`. Only passing fits can complete
the batch. Comparison with the original analysis is a separate check.

`--resume` verifies posterior and sampler archives, metadata, complete model
variable inventory and result files. It does not continue an interrupted
chain from its last draw. An interrupted unsaved fit is sampled again.
Ordinary failures clean staging directories and release locks. After a hard
process termination, first establish that no process still owns a lock. Then
use fresh output locations or deliberately clear the abandoned lock/staging
files before rerunning. A lock is never broken automatically.

## Results

`estimates.csv` contains full-precision means, medians, equal-tailed 95%
credible intervals, probabilities, MCSE, counts and weights. The core output
flags 24 Table 2 estimates, 60 Table S6 estimates and eight continuous
estimates for the earlier Figure 2. The [final workflow](FINAL_MANUSCRIPT.md)
selects the contrasts for Table S6 and Figure 1. Figure 2 uses separate
[trajectory models](TRAJECTORY_MODELS.md).
`shared_factor.csv` supplies loadings for the [mechanics analysis](MECHANICS_MODELS.md).
