# Pre-TB lung-function survival models

Figure S3 reports 17 Cox models of first TB. Each estimates the hazard ratio per SD of poorer lung function, adjusting for child sex and recruitment site. Models have no intercept. Each measurement is carried forward for up to two years.

## Measurements and risk intervals

Eligible measurements precede the first TB diagnosis date strictly. Same-day and later measurements do not become predictors. Measurements require valid dates, height, sex and site, exact attained age from 0.08 through 12 years, a test date within the configured observation endpoint, and observed TB follow-up beyond the measurement age. Duplicate child/test-date records follow the selected preparation rule. Each measure has its own available-case sample.

For the eight measures without applicable reference equations, adverse-oriented values are regressed on scheduled visit, standardized height and sex using eligible pre-TB observations. Residuals are divided by their SD with degrees of freedom equal to the nuisance design column count. The nine frequency-domain outcomes use adverse-oriented South African reference z-scores directly. Higher resistance, resistance differences, within-breath reactance differences, resonant frequency and reactance area are adverse. Compliance and the end-expiratory, end-inspiratory and frequency-domain reactances are reversed.

The analysis time scale is attained age. Each measurement contributes until the next eligible measurement of that outcome, two years after measurement, first TB, or the end of observed TB follow-up, whichever occurs first. Gaps after the two-year limit contribute no risk time. Only positive-length intervals are retained. Event assignment requires `start < TB age <= stop`.

PHReg includes intervals with `start <= event age <= stop` in an event-time risk set. Consequently, adjacent intervals can both contribute when their shared boundary equals an event age. This boundary convention is preserved and audited separately from the strictly pre-diagnosis measurement rule and event-assignment rule.

## Estimation and uncertainty

The Cox models use Efron's partial likelihood for tied events and the corresponding observed information. The child-clustered standard errors use PHReg score residuals with Breslow-style martingale increments.

In the original residual calculation, intervals entirely outside the observed event span had undefined residuals and were assigned zero scores. Some intervals within the span contained no event time but still contributed to scores at earlier event times, including times before entry. This affected the robust covariance. The partial likelihood used the correct risk sets under the inclusive boundary convention. Figure S3 corrects risk-set membership when computing the scores.

Scores are summed by child. With inverse observed information `B`, child score vectors `U`, `G` children, `N` intervals and three covariates, the selected archived covariance is

```text
B @ (U.T @ U) @ B * G/(G-1) * (N-1)/(N-3)
```

The target hazard ratio is `exp(beta)`, its 95% interval is `exp(beta ± 1.96 * robust_SE)`, and its two-sided p-value uses the standard normal distribution. Both model and robust covariance matrices, all three coefficients, sample counts and aggregate risk-set support are retained. Benjamini–Hochberg q-values use the selected family of 17 two-year models. Raw p-values remain available.

Models with fewer than three events are marked non-estimable by design. All sample and event counts are retained. Numerical failure, singular information, invalid covariance or nonconvergence prevents reporting an estimate.

## Figure S3 confidence intervals

The figure calculation uses the fitted coefficients and inverse Efron observed
information. It reconstructs event-time membership directly as
`start <= event age <= stop`. Intervals outside every event-time risk set receive
exactly zero score contributions. For each event time, weighted covariate means
and martingale increments use the retained Breslow-style `d/S0` calculation,
restricted to the actual members of that risk set. Scores are summed by child
and use the same `G/(G-1) * (N-1)/(N-3)` finite-sample multiplier.

The correction preserves coefficients, hazard ratios, model covariance and
samples. It recalculates robust standard errors, Wald confidence intervals
and p-values for all three terms, then applies Benjamini–Hochberg adjustment
to the same 17 lung-function tests. The figure uses the corrected confidence
intervals. The original calculation remains available separately for comparison.
The corrected results are stored under `pretb_corrected/estimates`.

## Execution and validation

```sh
../dchs-runtime/bin/python run.py --through M09 --config ../dchs-config/paths.local.json --analysis ../dchs-config/analysis.local.json --resume
```

The command checks earlier models before fitting the Cox models. Sampling options affect only the earlier Bayesian models. Run all targets. The three aggregate tables include coefficients and covariance matrices. Resuming recomputes all models and checks the saved results and metadata. A successful run writes `pretb_current.json` in the private work directory.

Checks cover risk intervals, risk sets, likelihood derivatives, model and robust covariance and the 17 archived estimates. [Figure preparation](PUBLICATION_FIGURES.md) verifies the original results before calculating the corrected intervals.
