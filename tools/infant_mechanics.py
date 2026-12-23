"""Infant mechanics, school-age spirometry and same-sample TB contrasts (S11)."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ID = "pid_child"
MECH = {
    "resistance": ("Respiratory-system resistance, higher", 1),
    "compliance": ("Respiratory-system compliance, lower", -1),
    "ree": ("End-expiratory resistance, higher", 1),
    "xee": ("End-expiratory reactance, lower", -1),
}
OUTCOMES = {
    "fev1_fvc": ("FEV₁/FVC, percentage points", 100),
    "fev1_gli_z": ("FEV₁, GLI z-score", 1),
    "fvc_gli_z": ("FVC, GLI z-score", 1),
}


def infant_mechanics(pft, output):
    p = pft.rename(columns={"exit_date": "exit", "visit": "visit_code", "visit_label": "visit"}).copy()
    i = p.loc[p.visit.eq("6-10 weeks")].rename(
        columns={"date_of_test_ilf2": "early_date", "height": "early_length"}
    )
    if not i[ID].is_unique:
        raise ValueError("Duplicate infant visits")
    i["early_days"] = (i.early_date - i.child_dob).dt.days
    i = i[
        i.early_date.notna()
        & (i.exit.isna() | i.early_date.le(i.exit))
        & i.early_length.notna()
        & i.sex.notna()
        & i.early_days.ge(0)
    ].copy()
    before = i.tb_first_dx.isna() | i.early_date.lt(i.tb_first_dx)
    i0 = i.copy()
    i = i[before].copy()
    for k, (_, sign) in MECH.items():
        i[k + "_std"] = sign * (i[k] - i[k].mean()) / i[k].std(ddof=1)
    # Only the infant measurements enter the four predictors and their scaling.
    s = p[
        p.date_of_test.notna()
        & (p.exit.isna() | p.date_of_test.le(p.exit))
        & p.height.notna()
        & p.sex.notna()
        & p[list(OUTCOMES)].notna().any(axis=1)
    ].copy()
    s["visit"] = s["visit"].astype("category")

    s["later_age"] = (s.date_of_test - s.child_dob).dt.days / 365.25
    s["tb_age"] = (s.tb_first_dx - s.child_dob).dt.days / 365.25
    s["post"] = s.tb_first_dx.notna() & s.date_of_test.ge(s.tb_first_dx)
    s["tb_state"] = np.select(
        [s.post & s.tb_age.lt(1), s.post & s.tb_age.lt(5), s.post, s.tb_first_dx.notna()],
        ["infancy", "one_to_four", "five_plus", "future"],
        default="never",
    )
    s["early_onset"] = (s.post & s.tb_age.lt(5)).astype(int)
    s["later_onset"] = (s.post & s.tb_age.ge(5)).astype(int)
    s["future_tb"] = s.tb_state.eq("future").astype(int)
    joined = s.merge(
        i[[ID, "early_date", "early_length", "early_days", *[k + "_std" for k in MECH]]],
        on=ID,
        validate="many_to_one",
    )
    if not joined.date_of_test.gt(joined.early_date).all():
        raise ValueError("Infant tests must precede spirometry")
    joined["lag"] = (joined.date_of_test - joined.early_date).dt.days / 365.25
    # Nominal visit is categorical, using the source labels (including supplemental school-age visit).
    terms = "early_days + early_length + C(sex) + height + C(visit) + C(tb_state)"

    def fit(formula, df):
        if df[ID].isna().any():
            raise ValueError("Missing child cluster")
        model = smf.ols(formula, df).fit(
            cov_type="cluster", cov_kwds={"groups": df[ID], "use_correction": True}, use_t=False
        )
        if model.nobs != len(df) or np.linalg.matrix_rank(model.model.exog) != model.model.exog.shape[1]:
            raise ValueError("Incomplete or rank-deficient infant regression")
        return model

    rows = []
    support = []
    for k, (label, sign) in MECH.items():
        for y, (ylabel, scale) in OUTCOMES.items():
            g = joined.dropna(subset=[k + "_std", y]).copy()
            g["outcome"] = g[y] * scale
            v = k + "_std"
            res = fit("outcome ~ " + v + " + " + terms, g)
            lo, hi = res.conf_int().loc[v]
            rows.append(
                dict(
                    measure=k,
                    outcome=y,
                    estimate=res.params[v],
                    low=lo,
                    high=hi,
                    children=g[ID].nunique(),
                    assessments=len(g),
                )
            )
            who = g.drop_duplicates(ID)
            postinf = g[g.post & g.tb_age.lt(1)]
            support.append(
                dict(
                    measure=k,
                    outcome=y,
                    early_observed=i0[k].notna().sum(),
                    after_or_on_TB=i0.loc[~before, k].notna().sum(),
                    preTB_index=i[k].notna().sum(),
                    index_SD=i[k].std(),
                    included=who[ID].nunique(),
                    age_med_weeks=who.early_days.median() / 7,
                    spirometry_min_year=g.later_age.min(),
                    spirometry_max_year=g.later_age.max(),
                    gap_med_years=g.lag.median(),
                    gap_iqr_low=g.lag.quantile(0.25),
                    gap_iqr_high=g.lag.quantile(0.75),
                    infant_TB=postinf[ID].nunique(),
                    before_five_TB=g[g.early_onset.eq(1)][ID].nunique(),
                    any_TB=g[g.post][ID].nunique(),
                )
            )
    r = pd.DataFrame(rows)
    cover = pd.DataFrame(support)
    r.to_csv(output / "early_later_estimates.csv", index=False)
    cover.to_csv(output / "early_later_coverage.csv", index=False)
    # Optional complementary sensitivity in identical children/observations with all four early measures.
    complete = joined.dropna(subset=["fev1_fvc", *[k + "_std" for k in MECH]]).copy()
    complete["outcome"] = 100 * complete.fev1_fvc
    standard = (
        "early_days + early_length + C(sex) + height + C(visit) + early_onset + later_onset + future_tb"
    )
    comp_rows = []
    for name, add in [("base", ""), ("four_measures", " + " + " + ".join(k + "_std" for k in MECH))]:
        res = fit("outcome ~ " + standard + add, complete)
        term = "early_onset"
        lo, hi = res.conf_int().loc[term]
        comp_rows.append(
            dict(
                model=name,
                estimate=res.params[term],
                low=lo,
                high=hi,
                n_children=complete[ID].nunique(),
                n_visits=len(complete),
                exposed_children=complete[complete.early_onset.eq(1)][ID].nunique(),
            )
        )
    pd.DataFrame(comp_rows).to_csv(output / "same_sample_preTB_sensitivity.csv", index=False)

    table = []
    for measure, (label, _) in MECH.items():
        vals = r[r.measure == measure]
        if len(vals[["children", "assessments"]].drop_duplicates()) != 1:
            raise ValueError("Report outcome-specific sample sizes for infant mechanics.")
        first = vals.iloc[0]
        table.append(
            [
                label,
                f"{first.children} / {first.assessments:,}",
                *[
                    f"{x.estimate:.2f} ({x.low:.2f} to {x.high:.2f})".replace("-", "−")
                    for x in vals.itertuples()
                ],
            ]
        )
    columns = [
        "Infant measure (per SD)",
        "Children / tests",
        "FEV₁/FVC, pp",
        "FEV₁, z-score",
        "FVC, z-score",
    ]
    pd.DataFrame(table, columns=columns).to_csv(output / "Table_S11.tsv", sep="\t", index=False)
