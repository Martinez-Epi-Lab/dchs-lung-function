"""Draw the manuscript figures from the core and paired-response analyses."""

import csv
import hashlib
import json
from pathlib import Path

from dchs_lung_function.figures_execution import verify_pdf_fonts
from dchs_lung_function.reporting.figure_data import points_csv
from dchs_lung_function.reporting.figures import FIGURE_IDS, _build_figure, _Canvas
from dchs_lung_function.reporting.formatting import number


def _baseline(root):
    files = list((root / "publication_figures").glob("*/plot_data.json"))
    if len(files) != 1:
        raise ValueError("Provide a single accepted M14 publication in this output root.")
    path = files[0]
    receipt = json.loads(path.with_name("receipt.json").read_text())
    payload = path.read_bytes()
    if (
        receipt["status"] != "accepted"
        or receipt["fingerprint"] != path.parent.name
        or receipt["summary"]["uncertainty_selection"] != "corrected_actual_risk_membership"
        or hashlib.sha256(payload).hexdigest() != receipt["files"][path.name]
    ):
        raise ValueError("M14 plotting data failed receipt or corrected-interval checks.")
    figures = json.loads(payload)["figures"]
    if [f["id"] for f in figures] != list(FIGURE_IDS):
        raise ValueError("Unexpected M14 figures or ordering.")
    return figures


def _response_panel(results, binary):
    if binary:
        targets = {"baseline_ge12": "≥12% of baseline FEV₁", "predicted_ge12": "≥12% of predicted FEV₁"}
        model, series = "logistic", "threshold"
    else:
        targets = {
            "fev1_baseline": "Relative to baseline FEV₁",
            "fev1_predicted": "Relative to predicted FEV₁",
        }
        model, series = "gaussian", "continuous"
    rows = []
    for target, label in targets.items():
        matches = [
            r for r in results if (r["target"], r["model"], r["contrast"]) == (target, model, "lt5")
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one paired estimate for {target}, {model}, TB before five.")
        fields = {"point": "estimate", "lower": "lower", "upper": "upper"}
        values = {k: float(matches[0][v]) for k, v in fields.items()}
        point, lo, hi = map(number, values.values())
        rows.append(
            dict(
                id=target,
                label=label,
                series=series,
                support={},
                status="available",
                display=f"{point} ({lo} to {hi})",
                **values,
                bindings=dict(
                    fields=fields, values=values, result_key=f"paired_response/{target}/{model}/lt5"
                ),
            )
        )
    style = dict(
        label="Threshold response" if binary else "Continuous response",
        marker="circle" if binary else "square",
        fill="filled",
        color="#BA510B" if binary else "#24556C",
    )
    axis = (
        dict(label="Adjusted risk ratio (log scale)", scale="log", null=1, ticks=[0.75, 1, 1.5, 2, 3])
        if binary
        else dict(
            label="Adjusted mean difference (percentage points)", scale="linear", null=0, ticks=[0, 1, 2]
        )
    )
    return dict(
        id="C" if binary else "B",
        kind="forest",
        orientation="horizontal",
        title="FEV₁ response thresholds" if binary else "FEV₁ bronchodilator response",
        rows=rows,
        row_order=list(targets),
        series_styles={series: style},
        value_axis=axis,
        series_order=[series],
        annotation={"show": True},
        interval="Risk ratio (95% CrI)" if binary else "Mean difference (95% CrI)",
        estimate="posterior median risk ratio" if binary else "posterior mean difference",
    )


def _spirometry(previous, results):
    panel = previous["panels"][0]
    rows = {r["id"]: r for r in panel["rows"]}
    panel["row_order"] = ["before5_pre", "before5_post"]
    panel["rows"] = [rows[k] for k in panel["row_order"]]
    for row in panel["rows"]:
        row["label"] = panel["series_styles"][row["series"]]["label"]
    panel["interval"] = "Mean difference (95% CrI)"
    panel["title"] = "FEV₁/FVC"
    caption = (
        "Estimates compare assessments after tuberculosis (TB) before age five with the "
        "no-prior-TB state at school age. Panel A shows separate pre- and post-bronchodilator "
        "FEV₁/FVC differences. Panel B shows paired FEV₁ change as a percentage of baseline or "
        "predicted FEV₁. A and B report posterior mean differences in percentage points. "
        "C reports posterior median risk ratios from standardized probabilities for two "
        "definitions of response applied to the same assessments. Bars show 95% credible "
        "intervals (CrIs). The joint models account for respiratory mechanics, visit, height "
        "and sex, with separate terms for first TB at age five or older."
    )
    return dict(
        id="main_figure_1",
        kind="forest",
        title="Figure 1. School-age spirometry and bronchodilator response after early-childhood tuberculosis",
        panels=[panel, _response_panel(results, False), _response_panel(results, True)],
        caption=dict(text=caption, bindings={}),
    )


def _flow(spec, results):
    # Pregnancy-stage totals are reported in the appendix, outside the child-level files.
    counts = {
        "antenatal_enrollment": 1225,
        "excluded_before_child_cohort": 88,
        "antenatal_loss_to_followup": 66,
        "pregnancy_loss": 22,
    }
    nodes = {n["id"]: n for n in spec["panels"][0]["nodes"]}
    if nodes["women_with_liveborn_children"]["bindings"]["count"]["values"] != [1225 - 88]:
        raise ValueError("Antenatal counts disagree with the live-birth cohort.")
    for key, count in counts.items():
        node = nodes[key]
        node.update(status="manuscript", text=node["template"].format(count=f"{count:,}"))
        node["bindings"]["count"] = dict(
            result_key="appendix/figure_s1/" + key, fields=["count"], values=[count], status="manuscript"
        )
    bindings = spec["caption"]["bindings"]
    for target in ("fev1_baseline", "fvc_baseline"):
        (row,) = [
            r
            for r in results
            if r["target"] == target and r["contrast"] == "lt5" and r["model"] == "gaussian"
        ]
        pairs, children = (int(row[k]) for k in ("n_pairs", "n_children"))
        bindings[target] = dict(
            result_key=f"paired_response/{target}/gaussian/lt5",
            status="available",
            fields=["n_pairs", "n_children"],
            values=[pairs, children],
        )

    def count(key):
        return int(bindings[key]["values"][0])

    fev, fvc = (bindings[k]["values"] for k in ("fev1_baseline", "fvc_baseline"))
    spec["title"] = "Figure S1. Study population and flow"
    spec["caption"]["text"] = (
        "Counts refer to women through live births and children thereafter. Antenatal enrolment "
        "and losses come from the manuscript. Samples overlap. Separate-stage spirometry included "
        f"{count('pre_children')} children before bronchodilation, {count('post_children')} for FEV₁ "
        f"and FEV₁/FVC and {count('post_fvc_children')} for FVC after bronchodilation. Paired analyses "
        f"included {fev[0]:,} FEV₁ assessments in {fev[1]} children and {fvc[0]:,} FVC assessments in "
        f"{fvc[1]} children. The linked cohort included {count('joint_children'):,} children. "
        "BD, bronchodilator. TB, tuberculosis."
    )


def _diagram(spec, fonts):
    from matplotlib.patches import FancyBboxPatch

    canvas = _Canvas(12, 6.9, fonts)
    canvas.label(0.4, 6.6, spec["title"], size=13, bold=True)
    ax = canvas.axes(0.3, 1.25, 11.4, 4.9)
    ax.set(xlim=(0, 12), ylim=(0, 5))
    ax.axis("off")
    for x, y, title, body in [
        (
            1.85,
            2.5,
            "Repeated measurements",
            "Respiratory-system resistance and compliance\nEnd-expiratory resistance and reactance",
        ),
        (
            5.8,
            2.5,
            "Shared mechanics score",
            "The model estimates how each measure varies with a child’s score. The score can shift after TB diagnosis.",
        ),
        (
            10.15,
            3.8,
            "First TB diagnosis",
            "The model estimates how the first-TB rate varies with the score at a given age and sex.",
        ),
        (
            10.15,
            1.2,
            "School-age spirometry",
            "The outcome depends on the score at the visit and an additional post-TB term.",
        ),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (x - 1.68, y - 1),
                3.36,
                2,
                boxstyle="round,pad=0.04",
                edgecolor="#567489",
                facecolor="#E6EFF3" if x == 5.8 else "#F4F6F7",
            )
        )
        ax.text(x, y + 0.60, title, ha="center", va="center", fontproperties=canvas.font(12, True))
        ax.text(
            x,
            y - 0.18,
            canvas.wrap(body, 2.98, 10.5),
            ha="center",
            va="center",
            fontproperties=canvas.font(10.5),
            linespacing=1.3,
        )
    ax.plot([7.52, 8, 8, 8], [2.5, 2.5, 1.2, 3.8], color="#567489")
    for left, right, y in [(3.57, 4.08, 2.5), (8, 8.43, 3.8), (8, 8.43, 1.2)]:
        ax.annotate(
            "",
            xy=(right, y),
            xytext=(left, y),
            arrowprops=dict(arrowstyle="-|>", color="#567489", lw=1.6, shrinkA=0, shrinkB=0),
        )
    canvas.label(0.4, 1, spec["caption"]["text"], width=11.2, size=10)
    return canvas


def _publication(root, paired):
    trajectories, spirometry, wheeze, flow, visits, hazard, _, score, episodes = _baseline(root)
    with (paired / "paired_response.csv").open(newline="") as source:
        results = list(csv.DictReader(source))
    revised = _spirometry(spirometry, results)
    trajectories["title"] = trajectories["title"].replace("Figure 1.", "Figure 2.")
    _flow(flow, results)
    score["title"] = score["title"].replace("Figure S5.", "Figure S4.")
    diagram = dict(
        kind="diagram",
        panels=[],
        title="Figure S5. How the joint model links respiratory mechanics, first TB and school-age spirometry",
        caption=dict(
            bindings={},
            text=(
                "Arrows indicate relationships in the joint model. Respiratory mechanics, first TB history "
                "and spirometry jointly inform the underlying score. After diagnosis, the score includes "
                "a shift specific to age at first TB. The spirometry contrast combines this shift’s "
                "contribution with an additional post-TB term."
            ),
        ),
    )
    figures = [revised, trajectories, wheeze, flow, visits, hazard, score, diagram, episodes]
    for ident, spec in zip(FIGURE_IDS, figures, strict=True):
        spec["id"] = ident
    return figures


def run(root, output, paths, paired, *, pdf_fonts_tool):
    """Produce nine numbered figures, the combined PDF and a plotted-value audit."""
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_pdf import PdfPages

    figures = _publication(Path(root), Path(paired))
    fonts = paths["fonts"]
    for key in ("arial", "arial_bold"):
        font_manager.fontManager.addfont(str(fonts[key]))
    directory = Path(output) / "figures"
    directory.mkdir(parents=True, exist_ok=False)
    style = {
        "font.family": "Arial",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "mathtext.fontset": "custom",
        "mathtext.fallback": None,
        "mathtext.default": "regular",
        **{"mathtext." + k: "Arial" for k in ("rm", "it", "sf", "tt", "cal")},
        "mathtext.bf": "Arial:bold",
        "mathtext.bfit": "Arial:bold",
    }
    # Reuse the original layouts for renumbered figures. Keep the final
    # numbering in titles, audit rows, filenames and the combined PDF.
    layouts = {
        "main_figure_1": "main_figure_2",
        "main_figure_2": "main_figure_1",
        "appendix_figure_s4": "appendix_figure_s5",
    }
    metadata = {"CreationDate": None, "ModDate": None}
    with (
        rc_context(style),
        PdfPages(directory / "publication_figures.pdf", metadata=metadata) as combined,
    ):
        for spec in figures:
            key = spec["id"]
            if spec["kind"] == "diagram":
                canvas = _diagram(spec, fonts)
            else:
                canvas = _build_figure(dict(spec, id=layouts.get(key, key)), fonts)
            canvas.audit()
            canvas.fig.savefig(directory / (key + ".pdf"), metadata=dict(metadata, Title=spec["title"]))
            combined.savefig(canvas.fig)
            canvas.fig.savefig(directory / (key + ".png"), dpi=600)
            canvas.fig.clear()
    audit = verify_pdf_fonts(directory, pdf_fonts_tool, fonts)
    (directory / "font_validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    (directory / "plot_points.csv").write_text(points_csv({"figures": figures}), encoding="utf-8")
    captions = "\n\n".join(f["title"] + "\n" + f["caption"]["text"] for f in figures)
    (directory / "figure_captions.txt").write_text(captions + "\n", encoding="utf-8")
    return directory
