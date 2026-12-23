"""Reconstruct the revised tables and figures after an accepted full analysis."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dchs_lung_function.execution import file_hash, load_artifacts, resolve_paths
from dchs_lung_function.reporting.sources import digest

STEPS = ("tables", "paired", "mechanics", "figures")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected(root, outputs):
    current = read(root / "full_current.json")
    key = current["fingerprint"]
    if len(key) != 64 or set(key) - set("0123456789abcdef"):
        raise ValueError("Invalid full reconstruction identifier.")
    full = read(outputs / "full_reconstruction" / key / "receipt.json")
    if (
        current != full["summary"]
        or not current["accepted"]
        or full["status"] != "accepted"
        or digest(full["identity"]) != key
        or full["fingerprint"] != key
    ):
        raise ValueError("A matching, accepted full reconstruction is required.")
    for name, folder in [("reporting", "manuscript_reporting"), ("figures", "publication_figures")]:
        directory = outputs / folder / current[name + "_fingerprint"]
        receipt = directory / "receipt.json"
        if file_hash(receipt) != full[name + "_receipt_sha256"]:
            raise ValueError("Changed reporting or figure receipt.")
        for filename, expected in read(receipt)["files"].items():
            if file_hash(directory / filename) != expected:
                raise ValueError("Changed baseline output.")
    prep = root / "preparation_runs" / current["preparation_fingerprint"]
    if (
        read(root / "preparation_current.json")["fingerprint"] != prep.name
        or file_hash(prep / "artifacts.json") != read(prep / "receipt.json")["artifact_manifest_sha256"]
    ):
        raise ValueError("Prepared data do not match the selected analysis.")
    models = read(root / "primary_current.json")["models"]
    for target in ("ratio_pre", "ratio_post"):
        (fit,) = [row for row in models if row["target"] == target]
        rel = f"primary_fits/{target}/{fit['fit_fingerprint']}"
        if (
            rel not in full["raw_receipts"]
            or file_hash(root / rel / "receipt.json") != full["raw_receipts"][rel]
        ):
            raise ValueError("Selected ratio posterior differs from full reconstruction.")
    return current, prep, outputs / "manuscript_reporting" / current["reporting_fingerprint"]


def revised_table(name, rows):
    if name.startswith("appendix_table_s6_"):
        if len(rows) != 7 or rows[0][1:5] != [
            "TB <1 year",
            "TB 1 to <5 years",
            "TB ≥5 years",
            "TB <5 years*",
        ]:
            raise ValueError("Unexpected S6 contrasts.")
        return [[r[i] for i in (0, 2, 3, 5)] for r in rows]
    if name == "appendix_table_s3":
        by_name = {r[0]: r for r in rows}
        labels = [
            ("Core model", "Core model"),
            ("Exploratory LRTI adjustment", "LRTI adjustment"),
            ("Core + ever-recorded LRTI", "Core + ever-recorded LRTI"),
            (
                "Core + all three baseline covariates + LRTI",
                "Core + all three baseline covariates + LRTI",
            ),
            ("Restricted observation window", "Follow-up window and age at first TB"),
            ("Core early-TB model; restricted follow-up", "Core, end of follow-up for TB (pre)"),
        ]
        for stage in ["pre", "post"]:
            labels.extend(
                [
                    (f"Expanded primary; {stage}-bronchodilator", f"All-age, full follow-up ({stage})"),
                    (
                        f"Expanded restricted follow-up; {stage}-bronchodilator",
                        f"All-age, end of follow-up for TB ({stage})",
                    ),
                ]
            )
        return [rows[0]] + [[title, *by_name[key][1:]] for key, title in labels]
    return rows


def tables(root, prep, reporting, dest):
    import appendix_tables
    import infant_mechanics
    from manuscript_s1 import manuscript_rows
    import predictive_checks

    for path in sorted(reporting.glob("*table_*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = revised_table(path.stem, list(csv.reader(f)))
        with (dest / path.name).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    if len(list(dest.glob("*table_*.csv"))) != 10:
        raise ValueError("Incomplete main or supplementary tables.")
    # Keep the original summary separate from the coherent set of refitted tables.
    with (dest / "manuscript_s1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(manuscript_rows())
    pft = load_artifacts(prep, ("M02", "pft"))
    appendix_tables.abnormalities(pft, dest)
    appendix_tables.priors(dest)
    infant_mechanics.infant_mechanics(pft, dest)
    predictive_checks.run(root, dest)


def inventory(folder):
    return {
        str(path.relative_to(folder)): file_hash(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path != folder / "completion.json"
    }


def execute(args):
    from dchs_lung_function.model_runtime import configure_runtime

    paths = read(args.config)
    _, dirs = resolve_paths(paths, args.config)
    root, outputs = dirs["work"], dirs["outputs"]
    destination = args.destination.resolve()
    for source in (REPO, root, outputs):
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError(
                "Use a separate private destination outside source and baseline directories."
            )
    current, prep, reporting = selected(root, outputs)
    paths["fonts"] = {
        k: str((args.config.resolve().parent / Path(v).expanduser()).resolve())
        for k, v in paths["fonts"].items()
    }
    identity = {
        "baseline": current["fingerprint"],
        "source": {
            str(p.relative_to(REPO)): file_hash(p)
            for folder in ("tools", "src")
            for p in sorted((REPO / folder).rglob("*.py"))
        },
        "figures_config": file_hash(args.figures_config),
        "fonts": {k: file_hash(Path(v)) for k, v in paths["fonts"].items()},
    }
    if destination.is_dir() and any(
        p.name not in STEPS or p.is_symlink() or not p.is_dir() for p in destination.iterdir()
    ):
        raise ValueError("Use a dedicated destination for manuscript outputs.")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dchs-final-") as cache:
        configure_runtime(Path(cache))
        for step in STEPS:
            dest = destination / step
            if (
                step == "figures"
                and args.step in ("all", "figures")
                and not (destination / "paired" / "completion.json").is_file()
            ):
                raise ValueError("Run paired before figures.")
            step_identity = dict(identity)
            if step == "figures" and (destination / "paired" / "completion.json").is_file():
                step_identity["paired"] = file_hash(destination / "paired" / "completion.json")
            if dest.exists():
                receipt = read(dest / "completion.json")
                if receipt != {"identity": step_identity, "step": step, "files": inventory(dest)}:
                    raise ValueError(f"Cannot reuse changed {step} results. Use a new destination.")
                continue
            if args.step not in (step, "all"):
                continue
            print(f"Running {step}", flush=True)
            with tempfile.TemporaryDirectory(dir=destination) as temp:
                stage = Path(temp)
                if step == "tables":
                    tables(root, prep, reporting, stage)
                elif step == "paired":
                    import paired_response

                    paired_response.run(root, stage)
                elif step == "mechanics":
                    import mechanics_extension

                    mechanics_extension.run(root, stage)
                else:
                    import final_figures

                    settings = read(args.figures_config)
                    tool = (
                        args.figures_config.resolve().parent
                        / Path(settings["pdf_fonts_tool"]).expanduser()
                    ).resolve()
                    final_figures.run(
                        outputs, stage, paths, destination / "paired", pdf_fonts_tool=str(tool)
                    )
                receipt = {"identity": step_identity, "step": step, "files": inventory(stage)}
                (stage / "completion.json").write_text(json.dumps(receipt, indent=2) + "\n")
                stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--figures-config", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--step", choices=("all", *STEPS), default="all")
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"
    execute(parser.parse_args())
