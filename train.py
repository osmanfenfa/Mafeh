"""Train, inspect or roll back the pooled PaySim + MoMTSim model."""
from __future__ import annotations

import argparse
import json

from app.config import settings
from app.utils import DatasetValidationError, POOLED_SCHEMA

PROTOCOL = "pooled-chronological-4way-v1"
NAME = POOLED_SCHEMA.name


def do_train() -> int:
    from app.models.train import train_pooled

    try:
        summary = train_pooled()
    except (DatasetValidationError, FileNotFoundError) as exc:
        print(f"Training failed: {exc}")
        return 1
    m = summary["metrics"]
    print(f"\nVersion {summary['version']} | selected model: {summary['selected_model']}")
    print(f"Test PR-AUC {m['average_precision']:.4f} | F1 {m['f1_score']:.4f} | precision {m['precision']:.4f} | "
          f"recall {m['recall']:.4f} | threshold {m['threshold']:.4f}")
    for source, s in summary["evaluation"]["post_transaction"]["by_source"].items():
        print(f"  {source}: PR-AUC {s['average_precision']} | F1 {s['f1_score']} | recall {s['recall']} | FPR {s['false_positive_rate']}")
    print("Demographic groups in the fairness report are SIMULATED; see data/pooled/README.md.")
    return 0


def show_history() -> int:
    versions = settings.list_versions(NAME)
    current = settings.get_current_version(NAME) if versions else None
    shown = False
    for version in reversed(versions):
        path = settings.training_summary_path(NAME, version=version)
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("validation_protocol") != PROTOCOL:
            continue
        shown = True
        m = summary["metrics"]
        marker = " (current)" if version == current else ""
        print(f"v{version}{marker}: {summary['trained_at'][:10]} {summary['selected_model']} "
              f"PR-AUC {m['average_precision']:.4f} F1 {m['f1_score']:.4f}")
    if not shown:
        print("No pooled model versions yet. Run `python train.py`.")
    return 0 if shown else 1


def do_rollback(version_text: str) -> int:
    try:
        version = int(version_text)
    except ValueError:
        print(f"{version_text!r} is not a valid version number.")
        return 1
    path = settings.training_summary_path(NAME, version=version)
    if not path.exists() or json.loads(path.read_text(encoding="utf-8")).get("validation_protocol") != PROTOCOL:
        print(f"Version {version} does not exist or uses an older protocol.")
        return 1
    settings.set_current_version(NAME, version)
    settings.set_active_schema_name(NAME)
    print(f"Now serving pooled model version {version}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="List saved pooled model versions.")
    parser.add_argument("--rollback", metavar="VERSION", help="Serve an earlier saved version.")
    args = parser.parse_args()
    if args.rollback:
        return do_rollback(args.rollback)
    if args.history:
        return show_history()
    return do_train()


if __name__ == "__main__":
    raise SystemExit(main())
