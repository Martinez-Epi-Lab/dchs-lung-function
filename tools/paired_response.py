"""Same-visit bronchodilator response for Figure 1 and Tables S7–S8.

The mechanics, LCI and first-event processes use the all-age sample.
The response changes with each endpoint, as do its residual scale and the
child counts used to combine the two early diagnosis ages.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from dchs_lung_function.diagnostics import REQUIRED_STATS, evaluate_diagnostics
from dchs_lung_function.execution import load_artifacts
from dchs_lung_function.models.spirometry import (
    BASELINE_HAZARDS,
    MECHANICS,
    POST_TERMS,
    validate_contract,
)
from dchs_lung_function.preparation import exposure_frame, residualize

VOLUMES = {
    "fev1_baseline": "FEV₁ / baseline",
    "fev1_predicted": "FEV₁ / predicted",
    "fvc_baseline": "FVC / baseline",
    "fvc_predicted": "FVC / predicted",
}
THRESHOLDS = {
    "baseline_ge12": "≥12% of baseline",
    "predicted_ge12": "≥12% of predicted",
    "predicted_gt10": ">10% of predicted (sensitivity)",
}
GROUPS = {
    "lt5": "post_before5",
    "infancy": "post_infancy",
    "1to5": "post_age1_before5",
    "late": "post_at_after5",
}


def responses(pft, volume):
    """Require the same positive pre, post and predicted volumes for both formulas."""
    pre, post, predicted = (pft[volume + key].astype(float) for key in ("", "_post", "_gli_pred"))
    ok = np.isfinite(pre) & np.isfinite(post) & np.isfinite(predicted)
    ok &= (pre > 0) & (post > 0) & (predicted > 0)
    change = 100 * (post - pre).where(ok)
    return change / pre.where(ok), change / predicted.where(ok)


def prepare(pft, contract, target):
    volume, denominator = target.split("_")
    pre, predicted = responses(pft, volume)
    data = pft.assign(response=pre if denominator == "baseline" else predicted)
    frame = exposure_frame(data, "response", respect_exit=True)
    if frame.duplicated(["pid_child", "test_date"]).any():
        raise ValueError("Duplicate same-day bronchodilator pairs.")
    frame, design, audit = residualize(frame)
    ids = contract["children"].set_index("pid_child").child_index
    frame["child_index"] = frame.pid_child.map(ids).astype(int)
    if not np.isfinite(frame.y_std).all() or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Invalid response or rank-deficient adjustment design.")
    return frame, design.to_numpy(float), audit["scale"]


def positive(frame, threshold):
    values = frame.outcome_value.to_numpy(float)
    if threshold not in THRESHOLDS:
        raise ValueError("Unknown FEV1 response threshold.")
    return (values > 10 if threshold == "predicted_gt10" else values >= 12).astype(int)


def early_weight(frame):
    counts = [
        frame.loc[frame[GROUPS[key]].eq(1), "child_index"].nunique() for key in ("infancy", "1to5")
    ]
    if not all(counts):
        raise ValueError("Both early diagnosis groups must contribute paired observations.")
    return counts[0] / sum(counts)


def standardize(draws, design, weight, nodes=40):
    """Integrate over both independent normal effects at each observed covariate row.

    The before-five contrast combines probabilities *after* the inverse link.
    A weighted log odds contrast would answer a different question.
    """
    x, w = np.polynomial.hermite.hermgauss(nodes)
    x *= np.sqrt(2)
    w /= np.sqrt(np.pi)
    intercept = draws["intercept"].reshape(-1)
    beta = draws["beta"].reshape(len(intercept), design.shape[1] - 1)
    sd = np.hypot(draws["response_sd"], draws["loading_response"]).reshape(-1)
    shifts = {age: draws["total_" + age].reshape(-1) for age in ("infancy", "1to5", "late")}
    probabilities = {age: np.empty_like(intercept, dtype=float) for age in ("reference", *shifts)}
    for i, b in enumerate(beta):
        eta = intercept[i] + design[:, 1:] @ b
        values = eta[:, None] + sd[i] * x
        probabilities["reference"][i] = np.mean(expit(values) @ w)
        for age, shift in shifts.items():
            probabilities[age][i] = np.mean(expit(values + shift[i]) @ w)
    probabilities["lt5"] = weight * probabilities["infancy"] + (1 - weight) * probabilities["1to5"]
    ref = probabilities.pop("reference")
    if not np.all(np.isfinite(ref) & (ref > 0)):
        raise ValueError("Invalid standardized reference probabilities.")
    return {age: prob / ref for age, prob in probabilities.items()}


def gee(frame, design):
    """Fit pooled early TB and disjoint diagnosis ages as separate regressions."""
    from statsmodels.genmod import families, cov_struct
    from statsmodels.genmod.generalized_estimating_equations import GEE

    result = {}
    for terms in (["lt5"], ["infancy", "1to5"]):
        columns = [GROUPS[key] for key in terms + ["late"]] + ["future_tb"]
        x = np.column_stack((frame[columns].to_numpy(float), design))
        if np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError("Rank-deficient response GEE design.")
        fit = GEE(
            frame.outcome_value.to_numpy(float),
            x,
            groups=frame.child_index.to_numpy(),
            family=families.Gaussian(),
            cov_struct=cov_struct.Independence(),
        ).fit(cov_type="robust")
        if not fit.converged:
            raise RuntimeError("Response GEE did not converge.")
        for i, age in enumerate(terms if terms == ["lt5"] else terms + ["late"]):
            result[age] = (fit.params[i], *fit.conf_int()[i])
    return result


def build_model(contract, frame, design, family, binary=None):
    """Attach a Gaussian, Student-t or binary endpoint to the shared processes."""
    import pymc as pm
    import pytensor.tensor as pt

    if family not in ("gaussian", "student_t", "logistic") or (family == "logistic") != (
        binary is not None
    ):
        raise ValueError("Response endpoint and likelihood do not agree.")
    children = contract["children"]
    n = len(children)
    event = contract["event"]

    def shifts(name, scale=0.75):
        return [pm.Normal(name + suffix, 0, scale) for suffix in ("", "_infancy", "_late")]

    def offset(f, coefficients):
        return sum(c * f[k].to_numpy(float) for c, k in zip(coefficients, POST_TERMS))

    def shifted(f, latent, coefficients):
        return latent[f.child_index.to_numpy(int)] + offset(f, coefficients)

    with pm.Model() as model:
        mechanics = pm.Normal("mechanics", 0, 1, shape=n)
        lci = pm.Normal("lci_raw", 0, 1, shape=n) * pm.HalfNormal("tau_lci", 1)
        loading = pm.HalfNormal("loading_mechanics", 1, shape=len(MECHANICS))
        sigma = pm.HalfNormal("sigma_mechanics", 1, shape=len(MECHANICS))
        sigma_lci = pm.HalfNormal("sigma_lci", 1)
        delta = shifts("shift_mechanics")
        delta_lci = shifts("shift_lci")
        for j, key in enumerate(MECHANICS):
            f = contract["frames"][key]
            pm.Normal(
                "obs_" + key,
                loading[j] * shifted(f, mechanics, delta),
                sigma[j],
                observed=f.y_std.to_numpy(float),
            )
        f = contract["frames"]["lci"]
        pm.Normal("obs_lci", shifted(f, lci, delta_lci), sigma_lci, observed=f.y_std.to_numpy(float))

        loading_response = pm.Normal("loading_response", 0, 1)
        direct = shifts("direct_response", 1 if family == "logistic" else 0.75)
        mu = loading_response * shifted(frame, mechanics, delta) + offset(frame, direct)
        if family == "logistic":
            intercept = pm.Normal("intercept", 0, 2.5)
            beta = pm.Normal("beta", 0, 1, shape=design.shape[1] - 1)
            mu += intercept + pt.dot(design[:, 1:], beta)
        else:
            noise = pm.HalfNormal("sigma_response", 1)
        if family != "gaussian":
            sd = pm.HalfNormal("response_sd", 1)
            raw = pm.Normal("response_raw", 0, 1, shape=n)
            mu += sd * raw[frame.child_index.to_numpy(int)]
        if family == "logistic":
            pm.Bernoulli("obs_response", logit_p=mu, observed=binary)
        elif family == "student_t":
            nu = 2 + pm.Exponential("nu_minus_two", 0.1)
            mu += pm.Normal("response_intercept", 0, 1)
            pm.StudentT("obs_response", nu=nu, mu=mu, sigma=noise, observed=frame.y_std.to_numpy(float))
        else:
            pm.Normal("obs_response", mu, noise, observed=frame.y_std.to_numpy(float))

        base = pm.Normal("log_baseline_hazard", np.log(BASELINE_HAZARDS), 1.25)
        assoc = pm.Normal("assoc_mechanics", 0, 0.75)
        male = pm.Normal("hazard_male", 0, 0.75)
        log_h = base[None, :] + (assoc * mechanics + male * children.male.to_numpy(float))[:, None]
        pm.Potential(
            "first_tb", pt.sum(event["event_interval"] * log_h - event["exposure"] * pt.exp(log_h))
        )
        terms = [d + loading_response * shift for d, shift in zip(direct, delta)]
        pm.Deterministic("total_1to5", terms[0])
        pm.Deterministic("total_infancy", terms[0] + terms[1])
        pm.Deterministic("total_late", terms[2])
    return model


def sampling_plan(target, family):
    """Each entry represents an independent four-chain fit of the same posterior."""
    if family == "logistic":
        i = list(THRESHOLDS).index(target)
        return [(seed, 1600, 0.97, None) for seed in (10222300 + i, 2026102241 + i, 729103)]
    i = list(VOLUMES).index(target)
    positive_starts = [0.25, 0.35, 0.45, 0.55]

    def init(starts):
        return [
            dict(loading_response=a, loading_mechanics=[b] * 4, sigma_response=0.9)
            for a, b in zip(starts, positive_starts)
        ]

    mixed = init([-0.25, -0.10, 0.10, 0.25])
    replicate = (202610229, 1600, 0.95, init(positive_starts))
    if family == "student_t":
        tune, accept = (2000, 0.99) if target == "fvc_predicted" else (1600, 0.95)
        return [(202610320 + i, tune, accept, mixed), replicate]
    return [(202610220 + i, 1600, 0.95, mixed), replicate, (2026102201 + i, 1600, 0.95, None)]


def sample(model, target, family, output):
    """Check the complete pooled posterior, including every child effect."""
    import pymc as pm

    plan = sampling_plan(target, family)
    fits = []
    with model:
        for seed, tune, accept, initial in plan:
            fits.append(
                pm.sample(
                    draws=1200,
                    tune=tune,
                    chains=4,
                    cores=2,
                    target_accept=accept,
                    init="adapt_diag",
                    initvals=initial,
                    random_seed=seed,
                    blas_cores=2,
                    progressbar=False,
                    compute_convergence_checks=False,
                )
            )

    def combine(group, keys):
        return {
            key: np.concatenate([np.asarray(getattr(fit, group)[key]) for fit in fits], axis=0)
            for key in keys
        }

    draws = combine("posterior", fits[0].posterior.data_vars)
    stats = combine("sample_stats", REQUIRED_STATS)
    fits.clear()
    diagnostics = evaluate_diagnostics(draws, stats)
    diagnostics["warmup"] = [entry[1] for entry in plan]
    diagnostics["target_accept"] = [entry[2] for entry in plan]
    diagnostics["seeds"] = [entry[0] for entry in plan]
    (output / f"{target}_{family}_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    if not diagnostics["passed"]:
        raise RuntimeError(f"Pooled response diagnostics failed for {target} ({family}).")
    keep = ("total_infancy", "total_1to5", "total_late")
    if family == "logistic":
        keep += ("intercept", "beta", "loading_response", "response_sd")
    return {key: draws[key] for key in keep}


def summarize(draws, design, weight, scale, family):
    if family == "logistic":
        samples = standardize(draws, design, weight)
    else:
        samples = {age: draws["total_" + age] * scale for age in ("infancy", "1to5", "late")}
        samples["lt5"] = weight * samples["infancy"] + (1 - weight) * samples["1to5"]
    center = np.median if family == "logistic" else np.mean
    return {age: (center(x), *np.quantile(x, [0.025, 0.975])) for age, x in samples.items()}


def rows(target, family, frame, results, binary=None):
    for age, column in GROUPS.items():
        mask = frame[column].eq(1)
        estimate, lower, upper = results[age]
        if not np.isfinite([estimate, lower, upper]).all() or lower > upper:
            raise ValueError("Invalid bronchodilator response interval.")
        yield dict(
            target=target,
            contrast=age,
            model=family,
            estimate=estimate,
            lower=lower,
            upper=upper,
            n_pairs=len(frame),
            min_age=frame.age_years.min(),
            max_age=frame.age_years.max(),
            n_children=frame.child_index.nunique(),
            exposed_pairs=int(mask.sum()),
            exposed_children=frame.loc[mask, "child_index"].nunique(),
            positive=None if binary is None else int(binary[mask].sum()),
        )


def write_tables(records, output):
    results = pd.DataFrame(records)
    results["positive"] = results.positive.astype("Int64")
    results.to_csv(output / "paired_response.csv", index=False)
    values = results.set_index(["target", "model", "contrast"], verify_integrity=True)

    def cell(target, model, age):
        row = values.loc[(target, model, age)]
        return f"{row.estimate:.2f} ({row.lower:.2f} to {row.upper:.2f})".replace("-", "−")

    s7 = []
    for family, targets, panel in (
        ("gaussian", VOLUMES, "A. Mean difference (pp)"),
        ("logistic", THRESHOLDS, "B. FEV₁ risk ratio"),
    ):
        for target, label in targets.items():
            s7.append(
                [panel, label, *(cell(target, family, age) for age in ("infancy", "1to5", "late"))]
            )
    s8 = [
        [label, title, *(cell(target, family, age) for family in ("gaussian", "student_t", "gee"))]
        for target, label in VOLUMES.items()
        for age, title in [("lt5", "<5 years"), ("infancy", "<1 year")]
    ]
    for name, data, columns in [
        ("Table_S7", s7, ["Panel", "Response", "TB <1 year", "TB 1–<5 years", "TB ≥5 years"]),
        (
            "Table_S8",
            s8,
            [
                "Response measure",
                "First TB",
                "Primary joint 95% CrI",
                "Student-t joint 95% CrI",
                "GEE 95% CI",
            ],
        ),
    ]:
        pd.DataFrame(data, columns=columns).to_csv(output / (name + ".tsv"), sep="\t", index=False)


def run(root, output):
    """Read a completed release work directory and write aggregate results only."""
    from dchs_lung_function.primary_execution import contract_descriptor

    root, output = Path(root), Path(output)
    key = json.loads((root / "preparation_current.json").read_text())["fingerprint"]
    if len(key) != 64 or set(key) - set("0123456789abcdef"):
        raise ValueError("Invalid preparation fingerprint.")
    prep = root / "preparation_runs" / key
    contract_descriptor(prep, "ratio_pre")
    contract = load_artifacts(prep, ("M03", "pft", "samples", "primary/ratio_pre"))
    validate_contract(contract, "ratio_pre")
    pft = load_artifacts(prep, ("M02", "pft"))
    records = []
    for target in VOLUMES:
        frame, design, scale = prepare(pft, contract, target)
        weight = early_weight(frame)
        records.extend(rows(target, "gee", frame, gee(frame, design)))
        models = [(target, "gaussian", None), (target, "student_t", None)]
        for threshold in THRESHOLDS:
            if target == "fev1_" + threshold.split("_")[0]:
                models.append((threshold, "logistic", positive(frame, threshold)))
        for name, family, binary in models:
            model = build_model(contract, frame, design, family, binary)
            draws = sample(model, name, family, output)
            results = summarize(draws, design, weight, scale, family)
            records.extend(rows(name, family, frame, results, binary))
    write_tables(records, output)
