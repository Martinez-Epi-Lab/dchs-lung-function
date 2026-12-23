# Spirometry trajectories

Figure 2 shows FEV1/FVC trajectories for first TB before age one and before age five, expressed in percentage points and as GLI z-scores. Each analysis fits two models. The full model supplies the curves and the reduced model estimates a constant difference between parallel trajectories. See [supporting analyses](SUPPORTING_MODELS.md) for X6 trajectories.

## Sample and design

The analyses include children with both native and GLI ratios measured at ages 5 through 10 years inclusive and complete date, height and sex data. Native ratios are converted to percentage points in preparation. Exposure starts on the diagnosis date, with strict diagnosis-age thresholds. Post-TB measurements after a first diagnosis at or above the cutoff, and prediagnosis measurements from children with future TB, have separate nuisance terms. No-recorded-TB measurements define the reference group.

The full design contains the intercept, target TB, later TB, future TB, standardized height, male sex, three centered natural-cubic age-spline columns, and three target-TB-by-age-spline interactions. Patsy constructs `cr(age, df=3, constraints="center", lower_bound=5, upper_bound=10) - 1` on the training sample. Prediction uses that training basis and its stored knot/centering state. The reduced design removes only the three interaction terms. Both fits retain the identical sample.

## Estimation and uncertainty

A Gaussian random-intercept model estimates the within-child covariance. Let `lambda = tau2 / sigma2`, where `tau2` is the random-intercept variance and `sigma2` is the residual variance. For each candidate lambda, generalized least squares estimates the fixed effects. The profiled REML objective is

```text
(n - p) * log(SSE / (n - p))
  + sum_i log(1 + n_i * lambda)
  + log(det(X' V_lambda^-1 X)).
```

The search evaluates zero and 90 positive candidates on an equally spaced log grid from -10 to 12. A positive grid minimum is refined using the neighboring positive grid bracket and 60 golden-section iterations. A zero minimum remains zero. Fit metadata retains the search diagnostics, variance components, sample size, conditioning and acceptance status.

The model covariance is `sigma2 * inverse(X' V_lambda^-1 X)`. Reported uncertainty uses the child-score sandwich with correction `G/(G-1) * (n-1)/(n-p)`. No additional residual-variance multiplier is applied to this sandwich. Confidence intervals use estimate plus or minus 1.96 robust standard errors.

The full fit supplies a three-degree-of-freedom interaction Wald test and a four-degree-of-freedom test of the target main effect plus its interactions. The reduced fit supplies the constant target difference, interval and two-sided normal p-value. These are raw p-values. No multiple-testing family is redefined for this selected subset, and no likelihood-ratio comparison is made between REML fits with different fixed-effect designs.

## Standardized predictions

Predictions use 101 equally spaced ages from 5 to 10, with two groups at each age. Later and future TB indicators are zero in both groups. Sex is standardized to the measurement-weighted male proportion. Expected height is estimated by ordinary least squares using cubic age centered at 7.5 and male sex, then transformed with the training measurement-level height mean and sample standard deviation. The same expected height and sex values are used for both groups.

Prediction bands use the full robust fixed-effect covariance and quantify uncertainty in the population mean. Six exposed-minus-reference contrasts at integer ages 5 through 10 use the covariance of the difference vector, preserving the covariance between the two predictions. They are distinct from the reduced model's constant parallel difference.

## Running the analysis

```sh
../dchs-runtime/bin/python run.py --through M06 --config ../dchs-config/paths.local.json --analysis ../dchs-config/analysis.local.json --resume
```

The command writes results to `trajectory_models/<fingerprint>/`. Outputs include four global tests, 808 predictions, 24 age contrasts, 84 coefficients and 1,800 covariance entries across the full and reduced models. The directory also contains diagnostics, a summary and a record of the run.

The run identifier depends on the sample, code, dependencies and runtime. Resuming checks file hashes, counts, fit status, covariance matrices and inference. Successful runs write `trajectory_current.json`.

## Verification

Tests cover exposure boundaries, unequal visit counts, standardization, spline predictions, covariance calculations and numerical failures. Independent checks reconstruct both models, their tests, age contrasts and predictions.
