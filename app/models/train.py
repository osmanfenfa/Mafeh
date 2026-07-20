"""
Model training pipeline: detect the dataset schema, load (and, for very
large files, stratified-sample) every CSV in data/, train a Random Forest
fraud classifier, evaluate accuracy/fairness/explainability, and persist
everything the rest of the app needs to serve predictions.

Training is driven entirely from disk (see the root-level train.py CLI) --
there is no web upload step. Every CSV placed directly under data/ is used:
the CLI groups them by detected schema (see app/utils.py's
group_datasets_by_schema) and calls train_model() once per group, so files
that don't share a feature space each get their own model rather than
blocking each other.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.config import settings
from app.explain import compute_global_shap
from app.fairness import evaluate_fairness
from app.utils import (
    DatasetSchema,
    DatasetValidationError,
    build_pipeline,
    compute_metrics,
    engineer_features,
    validate_columns,
)


def _scan_fraud_mask(csv_path: Path, schema: DatasetSchema) -> np.ndarray:
    """Read just the target column so we know, per row, whether it's fraud --
    cheap even for multi-million-row files, and lets us keep every fraud row
    while sampling only the legitimate rows."""
    target_series = pd.read_csv(csv_path, usecols=[schema.target_column])[schema.target_column]
    return pd.to_numeric(target_series, errors="coerce").fillna(0).astype(int).to_numpy() == 1


def _class_quotas(total_fraud: int, total_legit: int, target: int) -> tuple[int, int]:
    """How many fraud rows and legit rows to keep out of a combined
    total_fraud + total_legit > target.

    Datasets vary wildly in fraud prevalence: PaySim/Xente are ~0.1% fraud
    (fraud is precious, keep every row and fill the rest with legit), but a
    dataset like MoMTSim can be >50% fraud, where "keep every fraud row"
    alone would blow straight through `target`. So: keep every fraud row
    only while there's room; once fraud alone exceeds the target, cap both
    classes, reserving at least a quarter of the budget for whichever class
    would otherwise be crowded out entirely.
    """
    if total_fraud <= target:
        fraud_quota = total_fraud
        legit_quota = min(total_legit, target - fraud_quota)
    else:
        legit_quota = min(total_legit, max(target // 4, target - total_fraud))
        fraud_quota = min(total_fraud, target - legit_quota)
    return fraud_quota, legit_quota


def _load_dataset(csv_paths: list[Path], schema: DatasetSchema) -> tuple[pd.DataFrame, dict]:
    """Load and concatenate every training CSV, applying stratified sampling
    when the combined row count exceeds settings.MAX_TRAINING_ROWS (see
    _class_quotas for how the fraud/legit split is decided). Sampling is
    proportional across files within each class.
    """
    read_columns = list(schema.read_columns)
    dtype_hints = {k: v for k, v in schema.dtype_hints.items() if k in read_columns}

    per_file = []
    total_rows = 0
    total_fraud = 0
    for path in csv_paths:
        fraud_mask = _scan_fraud_mask(path, schema)
        per_file.append({"path": path, "fraud_mask": fraud_mask})
        total_rows += len(fraud_mask)
        total_fraud += int(fraud_mask.sum())

    sampling_info = {
        "dataset_rows_total": total_rows,
        "dataset_rows_used": total_rows,
        "sampled": False,
        "dataset_sources": [p.name for p in csv_paths],
    }

    frames = []
    if total_rows <= settings.MAX_TRAINING_ROWS:
        for info in per_file:
            frames.append(pd.read_csv(info["path"], usecols=read_columns, dtype=dtype_hints or None))
    else:
        rng = np.random.default_rng(settings.RANDOM_STATE)
        total_legit = total_rows - total_fraud
        fraud_quota, legit_quota = _class_quotas(total_fraud, total_legit, settings.MAX_TRAINING_ROWS)

        for info in per_file:
            fraud_mask = info["fraud_mask"]
            fraud_idx = np.flatnonzero(fraud_mask)
            legit_idx = np.flatnonzero(~fraud_mask)

            file_fraud_quota = int(round(fraud_quota * (len(fraud_idx) / total_fraud))) if total_fraud else 0
            file_fraud_quota = min(file_fraud_quota, len(fraud_idx))
            file_legit_quota = int(round(legit_quota * (len(legit_idx) / total_legit))) if total_legit else 0
            file_legit_quota = min(file_legit_quota, len(legit_idx))

            keep_fraud_idx = (
                fraud_idx if file_fraud_quota >= len(fraud_idx)
                else rng.choice(fraud_idx, size=file_fraud_quota, replace=False)
            )
            keep_legit_idx = (
                legit_idx if file_legit_quota >= len(legit_idx)
                else rng.choice(legit_idx, size=file_legit_quota, replace=False)
            )

            keep_mask = np.zeros(len(fraud_mask), dtype=bool)
            keep_mask[keep_fraud_idx] = True
            keep_mask[keep_legit_idx] = True

            def _skip_row(row_index: int, keep_mask: np.ndarray = keep_mask) -> bool:
                if row_index == 0:  # header
                    return False
                return not keep_mask[row_index - 1]

            frames.append(
                pd.read_csv(info["path"], usecols=read_columns, dtype=dtype_hints or None, skiprows=_skip_row)
            )
        sampling_info["sampled"] = True

    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    sampling_info["dataset_rows_used"] = len(df)
    return df, sampling_info


def train_model(csv_paths: list[Path], schema: DatasetSchema) -> dict:
    """Train a fraud detection model for one dataset schema from every given
    CSV (all must already match that schema -- see
    app.utils.group_datasets_by_schema) and return a training summary
    (metrics, fairness report, SHAP report, dataset stats).

    As a side effect, persists a new numbered version under
    app/models/<schema.name>/versions/<n>/ (see settings.next_version).
    The version is only marked "current" (i.e. picked up by predict.py)
    once every artifact has been written successfully, and the train.py
    CLI decides separately whether this schema becomes the web app's
    *active* schema (settings.set_active_schema_name) -- so a training run
    that raises partway through never becomes live, and older versions stay
    on disk for comparison/rollback (see settings.set_current_version).
    """
    if not csv_paths:
        raise DatasetValidationError(f"No CSV datasets given for schema '{schema.name}'.")

    for path in csv_paths:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        validate_columns(columns, schema.required_columns)

    df, sampling_info = _load_dataset(csv_paths, schema)
    df = engineer_features(df, schema)
    df = df.dropna(subset=["is_fraud"])

    if df.empty:
        raise DatasetValidationError(
            f"No usable rows remain after cleaning. Check that '{schema.target_column}' "
            "contains valid fraud/legitimate labels."
        )
    if df["is_fraud"].nunique() < 2:
        raise DatasetValidationError(
            f"Training data must contain both fraud and legitimate examples "
            f"('{schema.target_column}' must have both classes)."
        )

    X = df[schema.feature_columns]
    y = df["is_fraud"].astype(int)
    sensitive = df[list(schema.sensitive_features)].reset_index(drop=True)

    X_train, X_test, y_train, y_test, _, sens_test = train_test_split(
        X,
        y,
        sensitive,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_pipeline(schema.numeric_features, schema.categorical_features)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    fairness_report = evaluate_fairness(
        y_test, y_pred, sens_test.reset_index(drop=True), list(schema.sensitive_features)
    )
    shap_report = compute_global_shap(
        pipeline, X_test, schema.feature_columns, list(schema.categorical_features)
    )

    dataset_stats = {
        "total_transactions": int(len(df)),
        "fraud_count": int((y == 1).sum()),
        "legitimate_count": int((y == 0).sum()),
    }

    version = settings.next_version(schema.name)
    joblib.dump(pipeline, settings.model_path(schema.name, version=version))

    training_summary = {
        "schema_name": schema.name,
        "schema_display_name": schema.display_name,
        "version": version,
        "dataset_sources": sampling_info["dataset_sources"],
        "dataset_rows_total": sampling_info["dataset_rows_total"],
        "dataset_rows_used": sampling_info["dataset_rows_used"],
        "sampled": sampling_info["sampled"],
        "metrics": metrics,
        "fairness_report": fairness_report,
        "shap_report": shap_report,
        "dataset_stats": dataset_stats,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    settings.metrics_path(schema.name, version=version).write_text(json.dumps(metrics, indent=2))
    settings.fairness_report_path(schema.name, version=version).write_text(json.dumps(fairness_report, indent=2))
    settings.shap_report_path(schema.name, version=version).write_text(json.dumps(shap_report, indent=2))
    settings.training_summary_path(schema.name, version=version).write_text(json.dumps(training_summary, indent=2))

    # Only now that every artifact is safely on disk does this version
    # become the one predict.py / the web app will load.
    settings.set_current_version(schema.name, version)

    return training_summary
