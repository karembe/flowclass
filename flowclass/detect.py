"""We train the final detector and scan new captures with it."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from flowclass import build, config, convert, dataset, experiments, extract, fan, models
from flowclass.packets import CaptureError

DEFAULT_THRESHOLD = 0.5
CONNECTION = ("src_ip", "src_port", "dst_ip", "dst_port", "protocol")
FORMATS = ("table", "csv", "json")


class ModelError(RuntimeError):
    """The saved model can't be used."""


def _card_path(model_path: Path) -> Path:
    return model_path.with_suffix(".json")


def save_model(model, card: dict, model_path: Path) -> None:
    """Save the model and a card that describes it."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=("xz", 6))
    card = card | {
        "features": list(dataset.FEATURE_COLUMNS),
        "scikit_learn_version": version("scikit-learn"),
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    _card_path(model_path).write_text(json.dumps(card, indent=1) + "\n")


def load_model(model_path: Path = config.MODEL_FILE):
    """Load the model, only if it is the file described by its card."""
    try:
        card = json.loads(_card_path(model_path).read_text())
        content = model_path.read_bytes()
    except OSError as error:
        raise ModelError(f"cannot read the model: {error}") from None
    # A joblib file can run code, so we check it before loading
    if hashlib.sha256(content).hexdigest() != card["sha256"]:
        raise ModelError(f"{model_path.name} does not match the checksum of its card")
    if card["scikit_learn_version"] != version("scikit-learn"):
        raise ModelError(
            f"the model needs scikit-learn {card['scikit_learn_version']}, found {version('scikit-learn')}"
        )
    if card["features"] != list(dataset.FEATURE_COLUMNS):
        raise ModelError("the model was trained on other features")
    return joblib.load(model_path)


def train(model_path: Path = config.MODEL_FILE, jobs: int = 4) -> dict:
    """Train the general Random Forest on the 80%, the same model as in the final test."""
    views = build.open_build()
    chosen = json.loads(experiments.CV_RESULTS.read_text())[dataset.POOLED][models.RANDOM_FOREST]["params"]
    training, evaluation = views.load(dataset.POOLED, experiments.MAIN_SCOPE)
    model = models.make_model(models.RANDOM_FOREST, chosen, jobs).fit(training.features, training.labels)
    measures = experiments.measure(evaluation, model.predict_proba(evaluation.features)[:, 1])
    model.set_params(classifier__n_jobs=1)
    card = {
        "model": models.RANDOM_FOREST,
        "params": chosen,
        "seed": config.RANDOM_SEED,
        "training_flows": len(training.flow_id),
        "test_measures": measures,
    }
    save_model(model, card, model_path)
    return card


def capture_flows(capture: Path) -> pd.DataFrame:
    """Extract the flows of any capture, with the settings used for the training."""
    with tempfile.TemporaryDirectory(prefix="flowclass-") as folder:
        cooked = Path(folder) / "capture.pcap"
        # NFStream never stops on an empty capture
        if convert.to_cooked(capture, cooked) == 0:
            raise CaptureError(f"{capture.name} has no packet")
        # Fewer workers can only change application names, which the model never sees
        workers = max(1, min(config.NFSTREAM_WORKERS, len(os.sched_getaffinity(0)) - 1))
        rows = list(extract.read_flows(cooked, workers))
    return pd.DataFrame(rows, columns=extract.NFSTREAM_SCHEMA.names)


def score_flows(model, flows: pd.DataFrame) -> pd.DataFrame:
    """Give each flow its attack score, the most suspicious first."""
    if flows.empty:
        return flows.assign(score=pd.Series(dtype=float))
    features = dataset.features(pd.concat([flows[list(fan.MEASURE_COLUMNS)], fan.capture_fan(flows)], axis=1))
    scored = flows.assign(score=model.predict_proba(features)[:, 1])
    return scored.sort_values(["score", "bidirectional_first_seen_ms"], ascending=[False, True], ignore_index=True)


def _report(scored: pd.DataFrame) -> pd.DataFrame:
    started = pd.to_datetime(scored["bidirectional_first_seen_ms"], unit="ms", utc=True)
    return pd.DataFrame({
        "score": scored["score"].round(4),
        "start": started.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        **{name: scored[name] for name in CONNECTION},
        "application": scored["application_name"],
        "packets": scored["bidirectional_packets"],
        "bytes": scored["bidirectional_bytes"],
    })


def _render(report: pd.DataFrame, form: str, limit: int) -> str:
    if form == "csv":
        return report.to_csv(index=False)
    if form == "json":
        return report.to_json(orient="records", indent=1) + "\n"
    if report.empty:
        return ""
    hidden = len(report) - limit
    text = report.head(limit).drop(columns="start").to_string(index=False) + "\n"
    return text + (f"... and {hidden} more, use --limit or --format csv\n" if hidden > 0 else "")


def _scan(options: argparse.Namespace) -> None:
    scored = score_flows(load_model(options.model), capture_flows(options.capture))
    alerts = scored["score"] > options.threshold
    report = _report(scored if options.all else scored[alerts])
    text = _render(report, options.format, options.limit)
    if options.output:
        options.output.write_text(text)
    else:
        sys.stdout.write(text)
    # The summary goes to stderr, so the output can be piped
    print(f"{len(scored)} flows, {int(alerts.sum())} alerts above {options.threshold}", file=sys.stderr)


def _threshold(text: str) -> float:
    value = float(text)
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="flowclass", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    scan = commands.add_parser("scan", help="score the flows of a pcap or pcapng capture")
    scan.add_argument("capture", type=Path)
    scan.add_argument(
        "--threshold", type=_threshold, default=DEFAULT_THRESHOLD, help="alert above this score (default: 0.5)"
    )
    scan.add_argument("--all", action="store_true", help="show every flow, not only the alerts")
    scan.add_argument("--format", choices=FORMATS, default="table")
    scan.add_argument("--limit", type=extract.positive_int, default=20, help="rows of the table (default: 20)")
    scan.add_argument("--output", type=Path, help="write to this file")
    scan.add_argument("--model", type=Path, default=config.MODEL_FILE)

    trainer = commands.add_parser("train", help="train the detector again from the built dataset")
    trainer.add_argument("--jobs", type=extract.positive_int, default=4)
    trainer.add_argument("--model", type=Path, default=config.MODEL_FILE)

    options = parser.parse_args(arguments)
    extract.stop_cleanly_on_signals()
    try:
        if options.command == "scan":
            _scan(options)
        else:
            print(json.dumps(train(options.model, options.jobs), indent=1))
    except (CaptureError, ModelError, build.BuildError, OSError) as error:
        sys.exit(f"flowclass: {error}")


if __name__ == "__main__":
    main()
