"""Input loading and reproducible sampling for pooled model training."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from app.config import settings
from app.utils import DatasetValidationError, SIM_DEMOGRAPHIC_COLUMNS, SOURCES, SPLITS, engineer_features

INTERSECTIONS = {"simA_residence_x_sex": ("simA_residence", "simA_sex"),
                 "simB_residence_x_sex": ("simB_residence", "simB_sex"),
                 "simC_residence_x_sex": ("simC_residence", "simC_sex")}


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def load_manifest() -> dict:
    path = settings.POOLED_DIR / "manifest.json"
    if not path.is_file():
        raise DatasetValidationError("Pooled dataset missing. Run `python scripts/build_pooled_dataset.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_samples(manifest: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    totals = {name: {"rows": 0, "fraud": 0} for name in SPLITS}
    for splits in manifest["splits_by_source"].values():
        for name, info in splits.items():
            totals[name]["rows"] += info["rows"]
            totals[name]["fraud"] += info["fraud"]
    caps = {"validation": settings.VALIDATION_ROWS, "threshold": settings.THRESHOLD_ROWS, "test": settings.TEST_ROWS}
    rates = {name: min(1.0, caps[name] / totals[name]["rows"]) for name in caps}
    rates["train"] = min(1.0, settings.TRAIN_LEGIT_ROWS / max(1, totals["train"]["rows"] - totals["train"]["fraud"]))
    rng = np.random.default_rng(settings.RANDOM_STATE)
    parts = {name: [] for name in SPLITS}
    dtypes = {"sender_token": str, "split": str, "source": str, "txn_type": str, "source_txn_type": str,
              "counterparty_type": str, "amount_band": str}
    log("Sampling pooled transactions")
    for chunk in pd.read_csv(settings.POOLED_DIR / "transactions.csv.gz", chunksize=500_000, dtype=dtypes):
        draw = rng.random(len(chunk))
        for name in SPLITS:
            in_split = (chunk["split"] == name).to_numpy()
            if not in_split.any():
                continue
            keep = in_split & (draw < rates[name])
            if name == "train":
                keep |= in_split & (chunk["is_fraud"].to_numpy() == 1)
            if keep.any():
                parts[name].append(chunk.loc[keep])
    samples = {name: pd.concat(parts[name], ignore_index=True) for name in SPLITS}

    log("Joining simulated demographics (audit only)")
    tokens = set().union(*(set(frame["sender_token"]) for frame in samples.values()))
    demo_parts = []
    for chunk in pd.read_csv(settings.POOLED_DIR / "simulated_demographics.csv.gz", chunksize=1_000_000,
                             dtype={"sender_token": str}):
        demo_parts.append(chunk.loc[chunk["sender_token"].isin(tokens)])
    demographics = pd.concat(demo_parts, ignore_index=True).drop_duplicates(["sender_token", "source"])
    test_start = {source: manifest["splits_by_source"][source]["test"]["first_step"] for source in SOURCES}
    for name in SPLITS:
        frame = samples[name].merge(demographics, on=["sender_token", "source"], how="left", validate="many_to_one")
        for column in SIM_DEMOGRAPHIC_COLUMNS:
            frame[column] = frame[column].fillna("unknown")
        for column, (a, b) in INTERSECTIONS.items():
            frame[column] = frame[a] + "|" + frame[b]
        # An account whose first transaction falls inside the test period was never seen before it.
        frame["sender_unseen_before_test"] = frame["first_step"] >= frame["source"].map(test_start)
        frame = engineer_features(frame)
        frame["is_fraud"] = frame["is_fraud"].astype(int)
        if frame["is_fraud"].nunique() != 2:
            raise DatasetValidationError(f"The {name} sample must contain both classes.")
        samples[name] = frame
    info = {
        name: {
            "available_rows": totals[name]["rows"], "available_fraud": totals[name]["fraud"],
            "sampled_rows": int(len(samples[name])), "sampled_fraud": int(samples[name]["is_fraud"].sum()),
            "sampling": ("all fraud rows + uniform legitimate sample" if name == "train" else "uniform sample (natural fraud rate)"),
            "sampling_rate": round(rates[name], 6),
            "by_source": {
                source: {"rows": int((samples[name]["source"] == source).sum()),
                         "fraud": int(samples[name].loc[samples[name]["source"] == source, "is_fraud"].sum())}
                for source in SOURCES
            },
        } for name in SPLITS
    }
    return samples, info
