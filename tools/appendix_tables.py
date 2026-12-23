"""Spirometric abnormalities and the spirometry joint-model priors (Tables S9–S10)."""

import pandas as pd

from dchs_lung_function.models.binary_spirometry import fit_binary
from dchs_lung_function.models.spirometry import BASELINE_HAZARDS, HAZARD_LABELS
from dchs_lung_function.preparation import binary_inputs


def abnormalities(pft, output):
    outcomes = {
        "ratio_LLN": "FEV₁/FVC below LLN",
        "FEV1_LLN": "FEV₁ below LLN",
        "FVC_LLN": "FVC below LLN",
        "obstructive_pattern": "Obstructive pattern",
        "possible_restriction": "Possible restriction",
        "any_abnormal": "Any abnormal pattern",
    }
    columns = {}
    estimates = []
    for stage in ("pre", "post"):
        for design, term, age in [
            ("before5", "post_before5", "<5"),
            ("age_groups", "post_infancy", "<1"),
        ]:
            cells = []
            for outcome in outcomes:
                sample = binary_inputs(pft, stage=stage, outcome=outcome)
                rows = fit_binary(sample, design, stage=stage, outcome=outcome).estimates
                (row,) = rows.loc[rows.term == term].itertuples()
                if not row.estimable:
                    raise ValueError(f"Non-estimable contrast in Table S9: {stage}/{outcome}/{term}")
                estimates.append(rows.loc[rows.term == term])
                cells.append(f"{row.rr:.2f} ({row.lower:.2f} to {row.upper:.2f})")
            columns[f"{stage.title()}-BD TB {age} year{'s' if age == '<5' else ''}"] = cells
    pd.concat(estimates).to_csv(output / "abnormalities.csv", index=False)
    pd.DataFrame(columns, index=list(outcomes.values())).to_csv(
        output / "Table_S9.tsv", index_label="Outcome", sep="\t"
    )


def priors(output):
    rates = ", ".join(
        f"{label} years: {rate}" for label, rate in zip(HAZARD_LABELS, BASELINE_HAZARDS, strict=True)
    )
    rows = [
        ("Child-specific mechanics score", "Normal(0, 1)"),
        ("Mechanics loadings and residual SDs", "Half-normal(1)"),
        ("Spirometry loading and residual SD", "Normal(0, 1) and half-normal(1), respectively"),
        (
            "Post-TB mechanics shifts and direct spirometry effects",
            "Independent Normal(0, 0.75) per term",
        ),
        ("Mechanics and male sex log-rate coefficients", "Normal(0, 0.75)"),
        ("Age-specific log baseline rates", f"Normal(log r, 1.25), r per child-year: {rates}"),
        (
            "Separate lung clearance index",
            "Standard normal child score times a half-normal(1) SD, "
            "half-normal(1) residual SD, Normal(0, 0.75) per post-TB term",
        ),
    ]
    pd.DataFrame(rows, columns=["Parameter", "Prior (normal distributions use mean and SD)"]).to_csv(
        output / "Table_S10.tsv", sep="\t", index=False
    )
