"""
CLI entrypoint: python train.py

Trains the fraud detection model(s) directly from the CSV dataset(s) in
data/ -- there is no web upload step. Every CSV placed directly under data/
is used: files are grouped by detected schema (a single training run can
only fit one feature space, so CSVs with different columns can't be
merged), one model is trained per group, and files that match no supported
schema (e.g. an unlabeled holdout, or a pre-engineered duplicate of another
file) are reported and skipped rather than blocking the run.

The schema whose training set has the most rows becomes the "active" model
the web app serves for /predict, /results, /dashboard -- every trained
model's artifacts stay on disk under app/models/<schema_name>/versions/<n>/
regardless, so you can inspect or roll back to any past training run:

    python train.py                       # train from data/*.csv
    python train.py --history             # list every trained version
    python train.py --history paysim      # ...for one schema
    python train.py --rollback paysim 2   # make version 2 current again
"""
from __future__ import annotations

import argparse

from app.config import settings
from app.models.train import train_model
from app.utils import DatasetValidationError, get_schema, group_datasets_by_schema


def do_train() -> int:
    datasets = settings.discover_datasets()
    if not datasets:
        print(f"No CSV datasets found in {settings.DATA_DIR}. Add one and re-run.")
        return 1

    print(f"Found {len(datasets)} CSV file(s) in {settings.DATA_DIR}:")
    for path in datasets:
        print(f"  - {path.name}")
    print()

    groups, unmatched = group_datasets_by_schema(datasets)

    for path in unmatched:
        print(f"Skipping {path.name}: does not match any supported dataset schema.")
    if unmatched:
        print()

    if not groups:
        print("No dataset matched a supported schema. Nothing to train.")
        return 1

    summaries: dict[str, dict] = {}
    for schema_name, paths in groups.items():
        schema = get_schema(schema_name)
        print(f"=== Training '{schema.display_name}' from {', '.join(p.name for p in paths)} ===")
        try:
            summary = train_model(paths, schema)
        except DatasetValidationError as exc:
            print(f"  failed: {exc}")
            print()
            continue

        summaries[schema_name] = summary
        sampled_note = " (stratified-sampled)" if summary["sampled"] else ""
        print(f"  version: {summary['version']}")
        print(f"  rows used: {summary['dataset_rows_used']} / {summary['dataset_rows_total']}{sampled_note}")
        for key, value in summary["metrics"].items():
            if key != "confusion_matrix":
                print(f"  {key}: {value}")
        bias_flag = summary["fairness_report"]["overall_bias_detected"]
        print(f"  fairness: {'BIAS FLAGGED' if bias_flag else 'no significant bias detected'}")
        print(f"  top feature: {summary['shap_report'][0]['feature']}" if summary["shap_report"] else "")
        print()

    if not summaries:
        print("All training attempts failed.")
        return 1

    active_name = max(summaries, key=lambda name: summaries[name]["dataset_rows_used"])
    settings.set_active_schema_name(active_name)

    print(f"Trained {len(summaries)} model(s): {', '.join(summaries)}")
    print(
        f"Active model for the web app: '{get_schema(active_name).display_name}' "
        f"({summaries[active_name]['dataset_rows_used']} rows) -- app/models/{active_name}/"
    )
    print("(Every trained version remains on disk -- see `python train.py --history`.)")
    print("Start the web app with `python run.py` (or it'll pick this up automatically if already running).")
    return 0


def show_history(schema_name: str | None) -> int:
    import json

    schema_names = [schema_name] if schema_name else settings.list_trained_schemas()
    if not schema_names:
        print("No trained models found. Run `python train.py` first.")
        return 1

    found_any = False
    for name in schema_names:
        versions = settings.list_versions(name)
        if not versions:
            if schema_name:
                print(f"No trained versions found for schema '{name}'.")
            continue
        found_any = True
        current = settings.get_current_version(name)
        print(f"=== {get_schema(name).display_name} ({name}) ===")
        for version in reversed(versions):
            summary_path = settings.training_summary_path(name, version=version)
            if not summary_path.exists():
                continue
            summary = json.loads(summary_path.read_text())
            marker = " (current)" if version == current else ""
            bias_flag = summary["fairness_report"]["overall_bias_detected"]
            print(
                f"  v{version}{marker}: trained {summary['trained_at']}, "
                f"{summary['dataset_rows_used']} rows, "
                f"accuracy {summary['metrics']['accuracy']:.4f}, "
                f"f1 {summary['metrics']['f1_score']:.4f}, "
                f"fairness {'BIAS FLAGGED' if bias_flag else 'ok'}"
            )
        print()

    if not found_any:
        print("No trained versions found.")
        return 1
    return 0


def do_rollback(schema_name: str, version_str: str) -> int:
    try:
        version = int(version_str)
    except ValueError:
        print(f"'{version_str}' is not a valid version number.")
        return 1

    available = settings.list_versions(schema_name)
    if not available:
        print(f"No trained versions found for schema '{schema_name}'.")
        return 1
    if version not in available:
        print(f"Version {version} does not exist for '{schema_name}'. Available: {', '.join(map(str, available))}")
        return 1

    settings.set_current_version(schema_name, version)
    print(f"'{schema_name}' now serves version {version}.")

    if settings.get_active_schema_name() == schema_name:
        print("This schema is the web app's active model -- it'll pick up the rolled-back version automatically.")
    else:
        print(
            f"Note: the web app's active schema is currently "
            f"'{settings.get_active_schema_name()}', not '{schema_name}'."
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--history",
        nargs="?",
        const="__all__",
        metavar="SCHEMA",
        help="List trained versions instead of training (optionally for one schema).",
    )
    parser.add_argument(
        "--rollback",
        nargs=2,
        metavar=("SCHEMA", "VERSION"),
        help="Make an older version current again instead of training.",
    )
    args = parser.parse_args()

    if args.rollback:
        return do_rollback(args.rollback[0], args.rollback[1])
    if args.history is not None:
        return show_history(None if args.history == "__all__" else args.history)
    return do_train()


if __name__ == "__main__":
    raise SystemExit(main())
