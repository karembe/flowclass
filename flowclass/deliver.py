"""Build the PDF report and the final zip.

Run with:  python -m flowclass.deliver      (needs pdflatex)

The tables of the report are written from the result files, so no number is copied by hand.
"""

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from flowclass import config, dataset, experiments, figures, models

REPORT_DIR = config.REPO_ROOT / "report"
BUILD_DIR = config.REPO_ROOT / "build" / "report"
ARCHIVE = config.REPO_ROOT / "dist" / "Bellagnech_Achemlal_SP4.zip"
TOP_FOLDER = "Bellagnech_Achemlal_SP4"

# Files of the final zip, relative to the root of the project
CONTENT = ("README.md", "Ai.md", "pyproject.toml", "uv.lock", "flowclass/*.py", "tests/*.py", "results/**/*",
           "report/*.tex")
# This test needs the git repository, which is not in the zip
LEFT_OUT = {"tests/test_gitignore.py"}

# Longest length allowed for each section, in pages
PAGE_LIMITS = {"Introduction": 1, "Project structure": 3, "Evaluation": 10, "Conclusion and perspectives": 2}


def number(value: float | None, digits: int = 3) -> str:
    """Write a number, or n/a when the measure does not exist."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def spread(summary: dict) -> str:
    """Write a mean and its standard deviation."""
    if summary["mean"] is None:
        return "n/a"
    return f"{summary['mean']:.3f} $\\pm$ {summary['std']:.3f}"


def table(columns: str, header: list[str], rows: list[list[str]]) -> str:
    """Write a LaTeX table. An empty row becomes a thin line."""
    lines = [" & ".join(row) + r" \\" if row else r"\midrule" for row in rows]
    return "\n".join([
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule",
        *lines, r"\bottomrule", r"\end{tabular}", "",
    ])


def _title(application: str) -> str:
    return "All traffic" if application == dataset.POOLED else application


def _by_model(results: dict, line) -> list[list[str]]:
    """Make one row per application and model, with a thin line between the applications."""
    rows = []
    for application, by_name in results.items():
        if rows:
            rows.append([])
        for position, (name, entry) in enumerate(by_name.items()):
            rows.append([_title(application) if position == 0 else "", figures.NAMES[name], *line(entry)])
    return rows


def make_tables() -> dict[str, str]:
    """Write every table of the report from the measured results."""
    audit, cv, test, errors = (
        json.loads(path.read_text())
        for path in (config.DATASET_AUDIT, experiments.CV_RESULTS, experiments.TEST_RESULTS, figures.ERROR_RESULTS)
    )
    main = test[experiments.MAIN_SCOPE]
    tables = {}

    rows = []
    for application, scopes in audit["applications"].items():
        parts = scopes[experiments.MAIN_SCOPE]["parts"]
        if application == dataset.POOLED:
            rows.append([])
        rows.append([
            "Other" if application == "OTHER" else _title(application), f"{parts['all']['benign']:,}",
            f"{parts['all']['attacks']:,}", f"{parts['train']['attacks']:,}", f"{parts['test']['attacks']:,}",
        ])
    tables["data"] = table("lrrrr", ["Application", "Not listed", "Attacks", "in training", "in test"], rows)

    tables["cv"] = table(
        "llccccc", ["Application", "Model", "Precision", "Recall", "F1", "ROC AUC", "PR AUC"],
        _by_model(cv, lambda e: [
            spread(e["summary"][m]) for m in ("precision", "recall", "f1", "roc_auc", "average_precision")
        ]),
    )
    tables["test"] = table(
        "llrrrccccc", ["Application", "Model", "TP", "FP", "FN", "Precision", "Recall", "F1", "FPR", "PR AUC"],
        _by_model(main, lambda e: [
            *(f"{e['measures'][m]:,}" for m in ("tp", "fp", "fn")),
            *(number(e["measures"][m]) for m in (
                "precision", "recall", "f1", "false_positive_rate", "average_precision"
            )),
        ]),
    )

    def setting(value) -> str:
        return str(value).replace("_", r"\_")

    tables["settings"] = table(
        "lll", ["Application", "Model", "Chosen settings"],
        _by_model(cv, lambda e: [", ".join(f"{setting(k)}={setting(v)}" for k, v in e["params"].items())]),
    )

    pooled = main[dataset.POOLED]
    rows = []
    for application in experiments.APPLICATIONS:
        row = [application]
        for name in experiments.POOLED_MODELS:
            row += [
                number(main[application][name]["measures"]["f1"]),
                number(pooled[name]["by_application"][application]["f1"]),
            ]
        rows.append(row)
    tables["pooled"] = table(
        "lcccc", ["Application", "NB, dedicated", "NB, general", "RF, dedicated", "RF, general"], rows
    )

    rows = [
        [title, figures.NAMES[name], *(number(test[scope][dataset.POOLED][name]["measures"][m]) for m in (
            "precision", "recall", "f1", "average_precision", "accuracy"
        ))]
        for scope, title in ((experiments.MAIN_SCOPE, "Annotated period"), (dataset.FULL, "All flows"))
        for name in experiments.POOLED_MODELS
    ]
    tables["scopes"] = table("llccccc", ["Flows used", "Model", "Precision", "Recall", "F1", "PR AUC", "Accuracy"], rows)

    rows = [
        [_title(application), figures.NAMES[name],
         f"{e['normal_machine_false_alarms']:,} of {e['normal_machine_flows']:,}",
         f"{e['unlisted_attacker_false_alarms']:,} of {e['unlisted_attacker_flows']:,}", number(e["attacker_roc_auc"])]
        for application in ("HTTP", dataset.POOLED)
        for name, e in ((n, errors[application][n]) for n in models.MODELS if n in errors[application])
    ]
    tables["errors"] = table(
        "llrrc", ["Trained on", "Model", "Normal machines", "Attacker network", "AUC inside attacker"], rows
    )
    return tables


def page_counts(contents: str, last_page: int) -> dict[str, int]:
    """Count the pages of each section from the LaTeX table of contents. Each one starts a new page."""
    found = re.findall(r"\\contentsline \{section\}\{(?:\\numberline \{[^}]*\})?([^}]*)\}\{(\d+)\}", contents)
    starts = [int(page) for _, page in found] + [last_page + 1]
    return {title: starts[i + 1] - starts[i] for i, (title, _) in enumerate(found)}


def build_report() -> Path:
    """Compile the report and refuse it if a section is too long."""
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    (BUILD_DIR / "tables").mkdir(parents=True)
    for name, text in make_tables().items():
        (BUILD_DIR / "tables" / f"{name}.tex").write_text(text)
    shutil.copy(REPORT_DIR / "report.tex", BUILD_DIR)
    shutil.copytree(figures.FIGURES_DIR, BUILD_DIR / "figures")
    # Three passes: the references and the table of contents need the previous pass
    for _ in range(3):
        done = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
            cwd=BUILD_DIR, capture_output=True, text=True, errors="replace",
        )
        if done.returncode:
            raise RuntimeError("pdflatex failed:\n" + done.stdout[-2500:])
    last_page = int(re.search(r"Output written on report\.pdf \((\d+) pages?", done.stdout).group(1))
    counts = page_counts((BUILD_DIR / "report.toc").read_text(), last_page)
    for title, limit in PAGE_LIMITS.items():
        if counts[title] > limit:
            raise RuntimeError(f"section {title} has {counts[title]} pages, the limit is {limit}")
    print(f"report: {last_page} pages, {counts}")
    return BUILD_DIR / "report.pdf"


def build_archive(report: Path) -> Path:
    """Put the code, the tests, the results and the documents in one zip."""
    ARCHIVE.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(report, f"{TOP_FOLDER}/Report.pdf")
        for pattern in CONTENT:
            paths = [path for path in sorted(config.REPO_ROOT.glob(pattern)) if path.is_file()]
            if not paths:
                raise FileNotFoundError(f"nothing matches {pattern}")
            for path in paths:
                relative = path.relative_to(config.REPO_ROOT).as_posix()
                if relative not in LEFT_OUT:
                    archive.write(path, f"{TOP_FOLDER}/{relative}")
    return ARCHIVE


def main() -> None:
    """Command line entry point."""
    print(f"written: {build_archive(build_report())}")
    if "TO FILL IN" in (config.REPO_ROOT / "Ai.md").read_text():
        print("warning: Ai.md still has parts marked TO FILL IN")


if __name__ == "__main__":
    main()
