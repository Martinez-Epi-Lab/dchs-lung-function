"""Conditional posterior predictive checks for pre- and post-BD FEV1/FVC."""

import numpy as np
import pandas as pd

KEYS = ["resistance", "compliance", "xee", "ree", "target"]


def sample_scores(precision, linear, cumulative, assoc, rng):
    # Full conditional proportional to exp(linear*z-P*z*z/2 - H*exp(a*z)).
    # The Gaussian measurements and N(0,1) prior determine P. The linear
    # term includes the event contribution d*a. The tangent at the posterior
    # mode bounds -H*exp(a*z) above for all real z.
    point = linear / precision
    for _ in range(5):
        scale = cumulative * np.exp(assoc * point)
        point += (linear - precision * point - assoc * scale) / (precision + assoc**2 * scale)
    scale = cumulative * np.exp(assoc * point)
    proposal_mean = (linear - assoc * scale) / precision
    scores = np.empty_like(point)
    remaining = np.arange(len(point))
    for _ in range(1000):
        if not len(remaining):
            return scores
        j = remaining
        candidates = proposal_mean[j] + rng.normal(size=len(j)) / np.sqrt(precision[j])
        u = assoc * (candidates - point[j])
        log_accept = -scale[j] * (np.expm1(u) - u)
        accepted = np.log(rng.random(len(j))) < log_accept
        scores[j[accepted]] = candidates[accepted]
        remaining = j[~accepted]
    raise ArithmeticError("Conditional score sampler did not converge")


def evaluate(stage, seed, p, pars):
    scale = p["audit"]["outcomes"]["target"]["scale"]
    if pars["sigma_ratio"].shape != (4, 1200):
        raise ValueError("Table S12 requires four chains of 1200 retained draws.")
    d = len(p["children"])
    frame = p["frames"]["target"]
    groups = ["All observations", "Before/no TB", "TB before 1", "TB at 1–<5", "TB at ≥5"]
    subsets = [
        np.ones(len(frame), bool),
        frame.post_any.eq(0).to_numpy(),
        frame.post_infancy.eq(1).to_numpy(),
        frame.post_age1_before5.eq(1).to_numpy(),
        frame.post_at_after5.eq(1).to_numpy(),
    ]
    metrics = ["Mean", "SD", "5th percentile", "95th percentile"]

    def summarize(y):
        rows = []
        for mask in subsets:
            v = y[mask]
            rows.append([v.mean(), v.std(ddof=1), *np.quantile(v, [0.05, 0.95])])
        return np.array(rows)

    observed = frame.outcome_value.to_numpy()
    orig = summarize(observed)
    offsets = observed - scale * frame.y_std.to_numpy()
    n = len(frame)
    stage_counts = [int(mask.sum()) for mask in subsets]
    # Store per-child sufficient statistics for Gaussian indicator likelihoods.
    counts = []
    sum_y = []
    sum_z = []
    end_indices = None
    for key in KEYS:
        f = p["frames"][key]
        idx = f.child_index.to_numpy()
        z = f[["post_tb_lt5", "post_tb_infancy", "post_tb_late"]].to_numpy(float)
        counts.append(np.bincount(idx, minlength=d))
        sum_y.append(np.bincount(idx, weights=f.y_std, minlength=d))
        sum_z.append(np.stack([np.bincount(idx, weights=v, minlength=d) for v in z.T]))
        if key == "target":
            end_indices = idx
            end_states = z
    counts = np.stack(counts)
    sum_y = np.stack(sum_y)
    sum_z = np.stack(sum_z)
    ev = p["event"]
    male = p["children"].male.to_numpy()
    chain, draw = pars["sigma_ratio"].shape
    # 400 equally spaced draws from each of the four original chains.
    use = np.arange(0, draw, 3)
    rng = np.random.default_rng(seed)
    allrep = []
    for c in range(chain):
        for k in use:

            def par(name):
                return pars[name][c, k]

            loads = np.r_[par("loading_mechanics"), par("loading_ratio_mechanics")]
            sigmas = np.r_[par("sigma_mechanics"), par("sigma_ratio")]
            shifts = np.array(
                [par(x) for x in ["shift_mechanics", "shift_mechanics_infancy", "shift_mechanics_late"]]
            )
            directs = np.array(
                [par(x) for x in ["direct_ratio", "direct_ratio_infancy", "direct_ratio_late"]]
            )
            effect_by_stage = loads[:, None] * shifts[None, :]
            effect_by_stage[-1] += directs
            assert np.isclose(par("total_ratio_infancy"), effect_by_stage[-1, :2].sum())
            assert np.isclose(par("total_ratio_1to5"), effect_by_stage[-1, 0])
            prec = 1 + (loads / sigmas) ** 2 @ counts
            numer = (loads / sigmas**2) @ (sum_y - np.einsum("ij,ijk->ik", effect_by_stage, sum_z))
            a = par("assoc_mechanics")
            cum = ev["exposure"] @ np.exp(par("log_baseline_hazard")) * np.exp(par("hazard_male") * male)
            scores = sample_scores(prec, numer + ev["event"] * a, cum, a, rng)
            mu = loads[-1] * scores[end_indices] + end_states @ effect_by_stage[-1]
            replica = offsets + scale * (mu + sigmas[-1] * rng.normal(size=n))
            allrep.append(summarize(replica))
    sims = np.stack(allrep)
    rows = []
    for i, g in enumerate(groups):
        for j, metric in enumerate(metrics):
            s = sims[:, i, j]
            low, med, high = np.quantile(s, [0.025, 0.5, 0.975])
            rows.append(
                dict(
                    stage=stage,
                    group=g,
                    n=stage_counts[i],
                    metric=metric,
                    observed=orig[i, j],
                    median=med,
                    lower=low,
                    upper=high,
                    draws=len(s),
                )
            )
    return rows


def components(contract, draws):
    """Under-five decomposition on the percentage-point scale, before bronchodilation."""
    n1, n2 = contract["weights"][:2]
    weight = n1 / (n1 + n2)
    scale = contract["audit"]["outcomes"]["target"]["scale"]
    shared = (
        scale
        * draws["loading_ratio_mechanics"]
        * (draws["shift_mechanics"] + weight * draws["shift_mechanics_infancy"])
    )
    additional = scale * (draws["direct_ratio"] + weight * draws["direct_ratio_infancy"])
    terms = {
        "mechanics_component": shared,
        "additional_component": additional,
        "total": shared + additional,
        "tb_rate_ratio_per_sd": np.exp(draws["assoc_mechanics"]),
    }
    rows = []
    for name, values in terms.items():
        center = np.median if name == "tb_rate_ratio_per_sd" else np.mean
        lo, hi = np.quantile(values, [0.025, 0.975])
        rows.append(
            dict(
                term=name,
                estimate=center(values),
                lower=lo,
                upper=hi,
                infancy_children=n1,
                age_1_to_under_5_children=n2,
            )
        )
    return pd.DataFrame(rows)


def run(root, output):
    from mechanics_extension import load_primary

    rows = []
    for stage, seed in [("ratio_pre", 190221), ("ratio_post", 45321)]:
        contract, draws = load_primary(root, stage)
        if stage == "ratio_pre":
            components(contract, draws).to_csv(output / "ratio_components.csv", index=False)
        rows.extend(evaluate(stage, seed, contract, draws))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "conditional_ppc.csv", index=False)
    table = {}
    for stage, part in frame.groupby("stage", sort=False):
        values = part.loc[(part.group == "All observations") | (part.metric == "Mean")]
        table[stage + "_observed"] = [f"{x:.2f}" for x in values.observed]
        table[stage + "_simulated"] = [
            f"{r.median:.2f} ({r.lower:.2f}–{r.upper:.2f})" for r in values.itertuples()
        ]
    labels = [
        "Mean",
        "SD",
        "5th percentile",
        "95th percentile",
        "Mean before or without TB",
        "Mean after TB in infancy",
        "Mean after TB at ages 1–<5 years",
        "Mean after TB at age ≥5 years",
    ]
    pd.DataFrame(table, index=labels).to_csv(
        output / "Table_S12.tsv", sep="\t", index_label="FEV₁/FVC (%)"
    )
