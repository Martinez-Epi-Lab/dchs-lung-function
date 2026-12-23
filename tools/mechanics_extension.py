"""Respiratory mechanics by scheduled age and measure-specific TB shifts (S13–14)."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.linalg import helmert

from dchs_lung_function.diagnostics import evaluate_diagnostics, REQUIRED_STATS
from dchs_lung_function.execution import load_artifacts, write_json
from dchs_lung_function.model_runtime import configure_runtime
from dchs_lung_function.models.spirometry import (
    BASELINE_HAZARDS,
    HAZARD_LABELS,
    MECHANICS,
    POST_TERMS,
    fit_spec,
    validate_contract,
)
from dchs_lung_function.pipeline import read_json
from dchs_lung_function.primary_execution import (
    COMPUTE_SOURCES,
    contract_descriptor,
    digest,
    read_array_archive,
    source_hashes,
    verify_files,
)


def _fingerprint(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid private run fingerprint.")
    return value


def load_primary(root, target="ratio_pre"):
    """Load the analysis sample and its validated primary model fit."""
    root = Path(root)
    selected = read_json(root / "primary_current.json", "Primary run")
    prep = read_json(root / "preparation_current.json", "Preparation run")
    prep_id = _fingerprint(prep["fingerprint"])
    directory = root / "preparation_runs" / prep_id
    descriptor = contract_descriptor(directory, target)
    matches = [row for row in selected["models"] if row["target"] == target]
    if (
        len(matches) != 1
        or not matches[0]["diagnostics_passed"]
        or not selected["diagnostics_passed"]
        or selected["preparation_fingerprint"] != prep_id
        or descriptor["preparation_fingerprint"] != prep_id
    ):
        raise ValueError("A matching validated primary fit is required.")
    fit_id = _fingerprint(matches[0]["fit_fingerprint"])
    fit = root / "primary_fits" / target / fit_id
    receipt = read_json(fit / "receipt.json", "Primary fit")
    identity = receipt["identity"]
    expected_source = source_hashes(Path(__file__).resolve().parents[1], COMPUTE_SOURCES)
    if (
        receipt["status"] != "sampled"
        or receipt["fingerprint"] != fit_id
        or digest(identity) != fit_id
        or identity["target"] != target
        or identity["source"] != expected_source
        or identity["contract_sha256"] != descriptor["sha256"]
    ):
        raise ValueError("Selected posterior does not match the primary model and sample.")
    verify_files(fit, receipt["files"], ["posterior.npz", "sample_stats.npz", "sampling.json"])
    contract = load_artifacts(directory, ("M03", "pft", "samples", "primary/" + target))
    validate_contract(contract, target)
    return contract, read_array_archive(fit / "posterior.npz")


def build_model(contract):
    """Add three orthogonal contrasts per TB term to the primary model.

    The Helmert basis constrains the departures to sum to zero. The primary
    fit and its sampling settings remain unchanged.
    """
    import pymc as pm
    import pytensor.tensor as pt

    validated = validate_contract(contract, "ratio_pre")
    helmert_basis = helmert(len(MECHANICS)).T.copy()
    frames, children, event = contract["frames"], contract["children"], contract["event"]
    coords = {
        "child": np.arange(validated["joint_children"]),
        "mechanics_indicator": list(MECHANICS),
        "hazard_interval": list(HAZARD_LABELS),
    }
    with pm.Model(coords=coords) as model:
        mechanics = pm.Normal("mechanics", 0.0, 1.0, dims="child")
        lci_raw = pm.Normal("lci_raw", 0.0, 1.0, dims="child")
        tau_lci = pm.HalfNormal("tau_lci", 1.0)
        lci_process = pm.Deterministic("lci_process", tau_lci * lci_raw, dims="child")
        loading_mechanics = pm.HalfNormal("loading_mechanics", 1.0, dims="mechanics_indicator")
        sigma_mechanics = pm.HalfNormal("sigma_mechanics", 1.0, dims="mechanics_indicator")
        sigma_lci = pm.HalfNormal("sigma_lci", 1.0)
        shift_mechanics = pm.Normal("shift_mechanics", 0.0, 0.75)
        shift_mechanics_infancy = pm.Normal("shift_mechanics_infancy", 0.0, 0.75)
        shift_lci = pm.Normal("shift_lci", 0.0, 0.75)
        shift_lci_infancy = pm.Normal("shift_lci_infancy", 0.0, 0.75)
        shift_mechanics_late = pm.Normal("shift_mechanics_late", 0.0, 0.75)
        shift_lci_late = pm.Normal("shift_lci_late", 0.0, 0.75)
        direct_ratio_late = pm.Normal("direct_ratio_late", 0.0, 0.75)

        contrasts = pm.Normal("measure_deviation_contrasts", 0.0, 0.75, shape=(3, 3))
        deviations = pm.Deterministic("measure_deviations", pt.dot(helmert_basis, contrasts))
        for j, key in enumerate(MECHANICS):
            frame = frames[key]
            child_idx = frame["child_index"].to_numpy(dtype=int)
            z0, zinf, zlate = (frame[name].to_numpy(dtype=float) for name in POST_TERMS)
            current = (
                mechanics[child_idx]
                + shift_mechanics * z0
                + shift_mechanics_infancy * zinf
                + shift_mechanics_late * zlate
            )
            added_shift = deviations[j, 0] * z0 + deviations[j, 1] * zinf + deviations[j, 2] * zlate
            pm.Normal(
                f"obs_{key}",
                mu=loading_mechanics[j] * current + added_shift,
                sigma=sigma_mechanics[j],
                observed=frame["y_std"].to_numpy(dtype=float),
            )

        lci = frames["lci"]
        lci_idx = lci["child_index"].to_numpy(dtype=int)
        lci_z0, lci_zinf, lci_zlate = (lci[name].to_numpy(dtype=float) for name in POST_TERMS)
        current_lci = (
            lci_process[lci_idx]
            + shift_lci * lci_z0
            + shift_lci_infancy * lci_zinf
            + shift_lci_late * lci_zlate
        )
        pm.Normal(
            "obs_lci", mu=current_lci, sigma=sigma_lci, observed=lci["y_std"].to_numpy(dtype=float)
        )

        ratio = frames["target"]
        ratio_idx = ratio["child_index"].to_numpy(dtype=int)
        ratio_z0, ratio_zinf, ratio_zlate = (ratio[name].to_numpy(dtype=float) for name in POST_TERMS)
        loading_ratio_mechanics = pm.Normal("loading_ratio_mechanics", 0.0, 1.0)
        direct_ratio = pm.Normal("direct_ratio", 0.0, 0.75)
        direct_ratio_infancy = pm.Normal("direct_ratio_infancy", 0.0, 0.75)
        sigma_ratio = pm.HalfNormal("sigma_ratio", 1.0)
        ratio_current_mechanics = (
            mechanics[ratio_idx]
            + shift_mechanics * ratio_z0
            + shift_mechanics_infancy * ratio_zinf
            + shift_mechanics_late * ratio_zlate
        )
        ratio_mu = (
            loading_ratio_mechanics * ratio_current_mechanics
            + direct_ratio * ratio_z0
            + direct_ratio_infancy * ratio_zinf
            + direct_ratio_late * ratio_zlate
        )
        pm.Normal(
            "obs_fev1_fvc", mu=ratio_mu, sigma=sigma_ratio, observed=ratio["y_std"].to_numpy(dtype=float)
        )

        log_baseline_hazard = pm.Normal(
            "log_baseline_hazard",
            mu=np.log(np.asarray(BASELINE_HAZARDS)),
            sigma=1.25,
            dims="hazard_interval",
        )
        assoc_mechanics = pm.Normal("assoc_mechanics", 0.0, 0.75)
        hazard_male = pm.Normal("hazard_male", 0.0, 0.75)
        eta = assoc_mechanics * mechanics + hazard_male * children["male"].to_numpy(dtype=float)
        exposure = pt.as_tensor_variable(np.asarray(event["exposure"]))
        event_interval = pt.as_tensor_variable(np.asarray(event["event_interval"]))
        log_h = log_baseline_hazard[None, :] + eta[:, None]
        pm.Potential("first_tb_loglik", pt.sum(event_interval * log_h - exposure * pt.exp(log_h)))

        total_1to5 = pm.Deterministic(
            "total_ratio_1to5", direct_ratio + loading_ratio_mechanics * shift_mechanics
        )
        total_infancy = pm.Deterministic(
            "total_ratio_infancy",
            direct_ratio
            + direct_ratio_infancy
            + loading_ratio_mechanics * (shift_mechanics + shift_mechanics_infancy),
        )
        n_inf, n_noninf, n_late = validated["weights"]
        weight_inf = n_inf / (n_inf + n_noninf)
        pm.Deterministic(
            "total_ratio_lt5_child_weighted",
            weight_inf * total_infancy + (1.0 - weight_inf) * total_1to5,
        )
        pm.Deterministic("total_ratio_infancy_difference", total_infancy - total_1to5)
        total_late = pm.Deterministic(
            "total_ratio_late", direct_ratio_late + loading_ratio_mechanics * shift_mechanics_late
        )
        pm.Deterministic(
            "total_ratio_any_child_weighted",
            (n_inf * total_infancy + n_noninf * total_1to5 + n_late * total_late)
            / (n_inf + n_noninf + n_late),
        )
        pm.Deterministic("total_ratio_late_minus_infancy", total_late - total_infancy)
        pm.Deterministic("total_ratio_late_minus_1to5", total_late - total_1to5)
    return model


def sample(contract, root):
    configure_runtime(Path(root) / "mechanics_extension_cache")
    import pymc as pm
    from threadpoolctl import threadpool_limits

    controls = fit_spec("ratio_pre")["sampling"]
    controls.update(draws=2000, cores=4, random_seed=2026121407)
    with threadpool_limits(limits=1), build_model(contract):
        trace = pm.sample(
            **controls,
            nuts={"max_treedepth": 10},
            blas_cores=4,
            mp_ctx="fork",
            idata_kwargs={"log_likelihood": False},
            compute_convergence_checks=False,
        )
    posterior = {name: data.values for name, data in trace.posterior.data_vars.items()}
    stats = {name: trace.sample_stats[name].values for name in REQUIRED_STATS}
    return posterior, stats


VISITS = {
    "6-10 weeks": "6–10 weeks",
    **{f"{age * 12} months": f"{age} years" for age in range(2, 9)},
    "10 years": "10 years",
}
PAIRS = {
    "R–ReE": ("resistance", "ree"),
    "R–C": ("resistance", "compliance"),
    "R–XeE": ("resistance", "xee"),
    "C–ReE": ("compliance", "ree"),
    "C–XeE": ("compliance", "xee"),
    "ReE–XeE": ("ree", "xee"),
}


def paired_observations(contract):
    """Match standardized residuals by respiratory mechanics measurement date."""
    keys = ["child_index", "visit_label", "test_date"]
    series = []
    for measure in MECHANICS:
        frame = contract["frames"][measure]
        if frame[keys].isna().any().any() or not frame.test_date.eq(frame.date_of_test_ilf2).all():
            raise ValueError("Missing or inconsistent respiratory mechanics dates.")
        before = frame.tb_first_dx.isna() | frame.test_date.lt(frame.tb_first_dx)
        if not np.array_equal(before, frame.post_any.eq(0)):
            raise ValueError("Incorrect TB timing for mechanics measurements.")
        orientation = -1 if measure in ("resistance", "ree") else 1
        if not np.array_equal(frame.outcome_value, frame[measure] * orientation):
            raise ValueError("Mechanics measurements have inconsistent orientation.")
        values = frame.loc[before].set_index(keys).y_std
        if not values.index.is_unique:
            raise ValueError("Duplicate measurement on a recorded visit.")
        series.append(values.rename(measure))
    records = pd.concat(series, axis=1).reset_index()
    if records.duplicated(keys[:2]).any() or records.duplicated(keys[::2]).any():
        raise ValueError("Ambiguous visit or measurement date within a child.")
    return records


def correlations(contract, output):
    """Calculate pairwise-complete Pearson correlations and matched-visit checks."""
    records = paired_observations(contract)
    by_visit = []
    pairs = []
    endpoints = {}
    for visit, label in VISITS.items():
        data = records[records.visit_label.eq(visit)].set_index("child_index")
        row = {"Scheduled age": label}
        counts = []
        for pair, columns in PAIRS.items():
            complete = data[list(columns)].dropna()
            r = complete.iloc[:, 0].corr(complete.iloc[:, 1])
            if len(complete) < 3 or not np.isfinite(r):
                raise ValueError("Insufficient paired observations or constant measure.")
            pairs.append(dict(visit=visit, pair=pair, children=len(complete), pearson_r=r))
            row[pair] = f"{r:.2f}"
            counts.append(len(complete))
        row["Children*"] = f"{min(counts)}–{max(counts)}"
        by_visit.append(row)
        if visit in ("6-10 weeks", "10 years"):
            endpoints[visit] = data[["compliance", "xee"]].dropna()

    first, last = endpoints.values()
    same = first.index.intersection(last.index)
    if len(same) < 3:
        raise ValueError("Too few matched children for the infancy to age ten comparison.")
    matched = {
        age: frame.loc[same].compliance.corr(frame.loc[same].xee) for age, frame in endpoints.items()
    }
    write_json(
        output / "S13_matched_compliance_reactance.json", {"children": len(same), "pearson_r": matched}
    )
    pd.DataFrame(pairs).to_csv(output / "S13_pairs.csv", index=False)
    pd.DataFrame(by_visit, columns=["Scheduled age", "Children*", *PAIRS]).to_csv(
        output / "Table_S13.tsv", sep="\t", index=False
    )


def _interval(draws):
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return draws.mean(), lower, upper


def compare_models(contract, primary, alternative, output):
    """Return the same child-weighted ratio contrasts for the two graphs."""
    from itertools import combinations
    from dchs_lung_function.analysis.primary_results import derive_primary_contrast_draws

    common = derive_primary_contrast_draws(primary, contract)
    specific = derive_primary_contrast_draws(alternative, contract)
    departures = alternative["measure_deviations"]
    expected = helmert(4).T @ alternative["measure_deviation_contrasts"]
    if not np.allclose(departures, expected, atol=1e-12, rtol=0) or not np.allclose(
        departures.sum(axis=-2), 0, atol=1e-12
    ):
        raise ValueError("Measure-specific departures violate the Helmert constraint.")
    infancy, preschool, _ = map(int, contract["weights"])
    groups = [
        ("Before age five", "TB <5 weighted", infancy + preschool, infancy / (infancy + preschool)),
        ("During infancy", "TB <1", infancy, 1.0),
        ("Ages 1 to <5", "TB 1-<5", preschool, 0.0),
    ]
    rows, estimates, differences = [], [], []
    for label, key, n, weight in groups:
        row = [label, n]
        for name, draws in [("common", common[key]), ("measure_specific", specific[key])]:
            mean, lower, upper = _interval(draws)
            estimates.append(
                dict(group=key, model=name, children=n, mean=mean, lower=lower, upper=upper)
            )
            row.append(f"{mean:.2f} ({lower:.2f} to {upper:.2f})".replace("-", "−"))
        rows.append(row)
        # Posterior pairwise differences in departures from the shared shift.
        age_shift = departures[..., 0] + weight * departures[..., 1]
        for i, j in combinations(range(len(MECHANICS)), 2):
            mean, lower, upper = _interval(age_shift[..., i] - age_shift[..., j])
            differences.append(
                dict(
                    group=key,
                    first=MECHANICS[i],
                    second=MECHANICS[j],
                    mean=mean,
                    lower=lower,
                    upper=upper,
                )
            )
    pd.DataFrame(
        rows,
        columns=[
            "Age at first TB",
            "Children*",
            "Model assuming a common change after TB",
            "Model allowing each measure to change differently after TB",
        ],
    ).to_csv(output / "Table_S14.tsv", sep="\t", index=False)
    pd.DataFrame(estimates).to_csv(output / "S14_estimates.csv", index=False)
    pd.DataFrame(differences).to_csv(output / "S14_departure_differences.csv", index=False)


def run(root, output):
    """Run the two supplemental analyses in a private, empty results directory."""
    output = Path(output)
    if any(output.iterdir()):
        raise ValueError("Mechanics output directory must be empty.")
    contract, primary = load_primary(root)
    correlations(contract, output)
    posterior, stats = sample(contract, root)
    diagnostics = evaluate_diagnostics(posterior, stats)
    write_json(output / "S14_diagnostics.json", diagnostics)
    if not diagnostics["passed"]:
        raise ValueError("Measure-specific sensitivity model failed diagnostics.")
    compare_models(contract, primary, posterior, output)
