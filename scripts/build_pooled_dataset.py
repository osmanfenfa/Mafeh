"""Build the pooled, harmonised PaySim + MoMTSim research dataset.

Outputs (data/pooled/):
  transactions.csv.gz           every valid transaction from both simulators, one
                                shared column set, a `split` column, ordered by
                                split -> source -> step.
  simulated_demographics.csv.gz one row per sender account token with SIMULATED
                                sex / residence / income_band under two scenarios.
                                Audit-only: never used as model features.
  group_counts.csv              rows / fraud / legitimate per split, source and group.
  manifest.json                 hashes, row accounting, cut-offs, scenario rules,
                                seeds, licences, software versions and git commit.
  DATA_DICTIONARY.md, README.md

Splits are chronological WITHIN each source (whole simulation steps are never
divided): train 60%, validation 15%, threshold 10%, test 15% of that source's rows.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.utils import (
    AMOUNT_BANDS, HISTORY_INPUT_COLUMNS, OPERATIONAL_GROUPS, RAW_COLUMNS, SIM_DEMOGRAPHIC_COLUMNS, SOURCES, SPLITS,
    account_token, harmonize_raw,
)

CHUNK_SIZE = 500_000
SPLIT_RATIOS = {"train": 0.60, "validation": 0.15, "threshold": 0.10, "test": 0.15}
TOKEN_SALT = "unimak-8655-pooled-v1"
DEMOGRAPHIC_SEED_SALT = "unimak-8655-simdemo-v1"

SOURCE_INFO = {
    "paysim": {
        "file": "paysim dataset.csv",
        "title": "Synthetic Financial Datasets For Fraud Detection (PaySim)",
        "citation": "Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). PaySim: A financial mobile money "
                    "simulator for fraud detection. 28th European Modeling and Simulation Symposium (EMSS), 249-255.",
        "distribution": "Kaggle dataset ealaxi/paysim1 (https://www.kaggle.com/datasets/ealaxi/paysim1), "
                        "local copy downloaded by the author.",
        "license": "Listed as CC BY-SA 4.0 on the Kaggle page according to the author's download; the page could not be machine-verified on 19 Oct 2026 - author must confirm on the page before citing.",
        "step_unit": "1 step = 1 hour of simulated time (PaySim documentation); 743 steps = about 30 days.",
    },
    "momtsim": {
        "file": "synthetic_mobile_money_transaction_dataset.csv",
        "title": "Synthetic Mobile Money Transaction Dataset (MoMTSim)",
        "citation": "Azamuke, D. (2024). Synthetic Mobile Money Transaction Dataset (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/zhj366m53p.2 (published 29 October 2024; Makerere University). Related article: https://doi.org/10.1109/ACCESS.2024.3439012 (full citation to be completed from the article).",
        "distribution": "Mendeley Data record https://data.mendeley.com/datasets/zhj366m53p/2",
        "license": "CC BY 4.0 (verified on the Mendeley Data record, 19 Oct 2026).",
        "step_unit": "Not defined on the Mendeley record. Treated as 1 hour because transaction counts show a 24-step daily cycle (see hour_cycle_evidence).",
    },
}

# Scenario parameters. Marginals are documented population figures; the
# behaviour links in scenario B are ASSUMPTIONS chosen for a stress test.
DEMOGRAPHIC_SCENARIOS = {
    "marginals": {
        "female_share": 0.508,
        "rural_share": 0.591,
        "income_band": "relative terciles (low / middle / high), one third each by construction",
        # Census (verified): sex ratio 96.8 males per 100 females (50.8% female); 59.0% rural. The v1 data
        # were generated with 0.591, 0.1 percentage point above the census; kept so rebuilds match v1.
        "source": "Statistics Sierra Leone (2016), 2015 Population and Housing Census: Summary of Final Results - sex ratio "
                  "96.8 males per 100 females (50.8% female); 59.0% rural, 41.0% urban. Data generated with rural_share "
                  "0.591, 0.1 percentage point above the census figure.",
        "caveat": "Population shares are not mobile-money-user shares; they only set plausible group sizes.",
    },
    "simA": {
        "name": "Scenario A - independent (null) assignment",
        "rule": "Each sender account gets sex, residence and income band from deterministic per-account random "
                "draws using the marginals above, independent of every transaction field and of fraud.",
        "expected_behaviour": "Any FPR/TPR gap is sampling noise; gaps should be small and intervals should cover zero.",
    },
    "simB": {
        "name": "Scenario B - behaviour-linked assignment (assumed relationships)",
        "rule": "p = within-source percentile of the account's sender balance at its first observed transaction. "
                "P(rural) = 0.591 + 0.25 * (1 - 2p); P(female) = 0.508 + 0.08 * (1 - 2p); "
                "income band = within-source tercile of (p + 0.15 * z), z ~ N(0, 1) per account.",
        "expected_behaviour": "Groups differ in balance-related behaviour, so a model that uses balances can produce "
                              "group gaps. Gaps measure the model under this imposed construction, not social reality.",
    },
    "simC": {
        "name": "Scenario C - transfer-reliance-linked assignment (assumed relationships; mitigation stress test)",
        "rule": "q = within-source percentile (average ranks) of the account's share of TRANSFER transactions over all "
                "its observed transactions. P(rural) = 0.591 + 0.35 * (2q - 1); P(female) = 0.508 + 0.15 * (2q - 1); "
                "income band = within-source tercile of ((1 - q) + 0.15 * z), z ~ N(0, 1) per account.",
        "rationale": "Scenario B produced no measurable gap because the model's errors do not follow balances. The "
                     "errors concentrate in legitimate transfers, so C links groups to transfer reliance (an assumed "
                     "pattern, e.g. remittance-dependent rural customers) to test whether mitigation can reduce a gap "
                     "that is actually present.",
        "expected_behaviour": "Groups that rely more on transfers receive more false alerts; mitigation should shrink "
                              "that gap at some cost in accuracy. Not evidence about real customers.",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _uniform(tokens: pd.Series, key: str) -> np.ndarray:
    """Deterministic U(0,1) per token for a named draw."""
    hash_key = hashlib.sha256(f"{DEMOGRAPHIC_SEED_SALT}:{key}".encode()).hexdigest()[:16]
    hashed = pd.util.hash_array(tokens.to_numpy(dtype=object), hash_key=hash_key, categorize=False)
    return (hashed >> np.uint64(11)).astype(np.float64) / float(2 ** 53)


def load_source(source: str) -> tuple[pd.DataFrame, dict]:
    info = SOURCE_INFO[source]
    path = settings.DATA_DIR / info["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing source file: {path}")
    usecols = list(RAW_COLUMNS[source])
    parts, row_hashes = [], []
    source_rows = 0
    print(f"[{source}] reading {path.name}")
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNK_SIZE):
        source_rows += len(chunk)
        row_hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64))
        frame = harmonize_raw(chunk, source)
        frame["sender_token"] = account_token(frame["sender_id"], source, TOKEN_SALT)
        # Raw IDs are kept only until the history features are computed, then dropped.
        frame["sender_id"] = frame["sender_id"].astype(str)
        frame["recipient_id"] = frame["recipient_id"].astype(str)
        for column in ("amount", "sender_balance_before", "sender_balance_after",
                       "recipient_balance_before", "recipient_balance_after"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["step"] = pd.to_numeric(frame["step"], errors="coerce")
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    duplicates = int(source_rows - np.unique(np.concatenate(row_hashes)).size)
    required = ["step", "amount", "is_fraud", "sender_balance_before", "sender_balance_after",
                "recipient_balance_before", "recipient_balance_after"]
    invalid = frame[required].isna().any(axis=1)
    accounting = {
        "source_rows": source_rows,
        "invalid_rows_removed": int(invalid.sum()),
        "invalid_label_rows": int(frame["is_fraud"].isna().sum()),
        "exact_duplicate_rows_retained": duplicates,
        "negative_amount_rows": int((frame["amount"] < 0).sum()),
    }
    frame = frame.loc[~invalid].copy()
    frame["is_fraud"] = frame["is_fraud"].astype(np.int8)
    frame["step"] = frame["step"].astype(np.int32)
    frame = frame.sort_values("step", kind="stable").reset_index(drop=True)
    accounting["retained_rows"] = int(len(frame))
    print(f"[{source}] computing account-history features (earlier steps only)")
    frame["sender_code"] = pd.factorize(frame.pop("sender_id"))[0]
    frame["recipient_code"] = pd.factorize(frame.pop("recipient_id"))[0]
    for column, values in history_features(frame).items():
        frame[column] = values
    frame = frame.drop(columns=["sender_code", "recipient_code"])
    return frame, accounting


def _earlier_steps(frame: pd.DataFrame, keys: list[str], total: str | None = None) -> pd.DataFrame:
    """Per row: rows (and sum of `total`) with the same key in strictly EARLIER steps, and the last such step.

    Rows in the same step are never counted, so the value is what an hourly history store would hold
    before the transaction is scored; it never depends on the row's own label or on later rows.
    """
    grouped = frame.groupby(keys + ["step"], sort=True)
    per_step = grouped.size().rename("n").to_frame()
    if total:
        per_step["total"] = grouped[total].sum()
    per_step = per_step.reset_index()
    by_key = per_step.groupby(keys, sort=False)
    per_step["prior_n"] = by_key["n"].cumsum() - per_step["n"]
    if total:
        per_step["prior_total"] = by_key["total"].cumsum() - per_step["total"]
    per_step["prev_step"] = by_key["step"].shift()
    return frame[keys + ["step"]].merge(per_step, on=keys + ["step"], how="left", validate="many_to_one")


def history_features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    sender = _earlier_steps(frame, ["sender_code"], total="amount")
    pair = _earlier_steps(frame, ["sender_code", "recipient_code"])
    recipient = _earlier_steps(frame, ["recipient_code"])
    count = sender["prior_n"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_amount = np.where(count > 0, sender["prior_total"].to_numpy() / np.maximum(count, 1), 0.0)
    return {
        "sender_prior_txn_count": count.astype(np.int32),
        "sender_hours_since_last": (frame["step"].to_numpy() - sender["prev_step"]).fillna(-1).to_numpy(dtype=np.int32),
        "sender_prior_mean_amount": np.round(mean_amount, 2),
        "pair_prior_txn_count": pair["prior_n"].to_numpy(dtype=np.int32),
        "recipient_prior_txn_count": recipient["prior_n"].to_numpy(dtype=np.int32),
    }


def assign_splits(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    counts = frame["step"].value_counts().sort_index()
    cumulative = counts.cumsum() / counts.sum()
    bounds, cutoffs, running = {}, {}, 0.0
    for name in SPLITS[:-1]:
        running += SPLIT_RATIOS[name]
        cutoffs[name] = int(cumulative.index[np.searchsorted(cumulative.to_numpy(), running - 1e-12)])
    if not (cutoffs["train"] < cutoffs["validation"] < cutoffs["threshold"] < int(counts.index.max())):
        raise ValueError("Could not create four non-empty chronological partitions.")
    step = frame["step"]
    split = np.select(
        [step <= cutoffs["train"], step <= cutoffs["validation"], step <= cutoffs["threshold"]],
        ["train", "validation", "threshold"], default="test",
    )
    previous = int(counts.index.min()) - 1
    for name in SPLITS:
        upper = cutoffs.get(name, int(counts.index.max()))
        bounds[name] = {"first_step": previous + 1 if name != "train" else int(counts.index.min()), "last_step": upper}
        previous = upper
    return pd.Series(split, index=frame.index), bounds


def amount_bands(frame: pd.DataFrame) -> tuple[pd.Series, list[float]]:
    edges = np.quantile(frame.loc[frame["split"] == "train", "amount"], [0.2, 0.4, 0.6, 0.8]).tolist()
    index = np.searchsorted(np.asarray(edges), frame["amount"].to_numpy(), side="right")
    return pd.Series(np.asarray(AMOUNT_BANDS)[index], index=frame.index), [round(e, 4) for e in edges]


def simulate_demographics(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Account-level SIMULATED attributes; deterministic per account token."""
    is_transfer = (frame["txn_type"] == "TRANSFER") if "txn_type" in frame else pd.Series(False, index=frame.index)
    first = frame.assign(is_transfer=is_transfer.astype(float)).groupby("sender_token", sort=False).agg(
        first_step=("step", "first"), first_sender_balance=("sender_balance_before", "first"),
        transactions=("step", "size"), transfer_share=("is_transfer", "mean"),
    ).reset_index()
    tokens = first["sender_token"]
    p = first["first_sender_balance"].rank(pct=True, method="average").to_numpy()
    m = DEMOGRAPHIC_SCENARIOS["marginals"]
    keys = ("a_sex", "a_res", "a_inc", "b_sex", "b_res", "b_inc", "c_sex", "c_res", "c_inc")
    u = {key: _uniform(tokens, f"{source}:{key}") for key in keys}

    out = pd.DataFrame({"sender_token": tokens, "source": source, "first_step": first["first_step"],
                        "transactions": first["transactions"], "first_balance_percentile": p.round(5)})
    out["simA_sex"] = np.where(u["a_sex"] < m["female_share"], "female", "male")
    out["simA_residence"] = np.where(u["a_res"] < m["rural_share"], "rural", "urban")
    out["simA_income_band"] = np.select([u["a_inc"] < 1 / 3, u["a_inc"] < 2 / 3], ["low", "middle"], default="high")

    rural_probability = np.clip(m["rural_share"] + 0.25 * (1 - 2 * p), 0, 1)
    female_probability = np.clip(m["female_share"] + 0.08 * (1 - 2 * p), 0, 1)
    out["simB_sex"] = np.where(u["b_sex"] < female_probability, "female", "male")
    out["simB_residence"] = np.where(u["b_res"] < rural_probability, "rural", "urban")
    score = p + 0.15 * norm.ppf(np.clip(u["b_inc"], 1e-12, 1 - 1e-12))
    score_rank = pd.Series(score).rank(pct=True, method="first").to_numpy()
    out["simB_income_band"] = np.select([score_rank <= 1 / 3, score_rank <= 2 / 3], ["low", "middle"], default="high")

    q = first["transfer_share"].rank(pct=True, method="average").to_numpy()
    out["transfer_share_percentile"] = q.round(5)
    out["simC_sex"] = np.where(u["c_sex"] < np.clip(m["female_share"] + 0.15 * (2 * q - 1), 0, 1), "female", "male")
    out["simC_residence"] = np.where(u["c_res"] < np.clip(m["rural_share"] + 0.35 * (2 * q - 1), 0, 1), "rural", "urban")
    score_c = (1 - q) + 0.15 * norm.ppf(np.clip(u["c_inc"], 1e-12, 1 - 1e-12))
    rank_c = pd.Series(score_c).rank(pct=True, method="first").to_numpy()
    out["simC_income_band"] = np.select([rank_c <= 1 / 3, rank_c <= 2 / 3], ["low", "middle"], default="high")
    return out


def hour_cycle_evidence(frame: pd.DataFrame) -> dict:
    counts = frame.groupby("step").size()
    values = counts.to_numpy(dtype=float) - counts.mean()
    lag = lambda k: round(float(np.corrcoef(values[:-k], values[k:])[0, 1]), 4) if len(values) > k + 2 else None
    by_hour = counts.groupby(counts.index % 24).mean()
    return {
        "autocorrelation_lag_12": lag(12), "autocorrelation_lag_24": lag(24),
        "mean_rows_per_step_by_step_mod_24": {int(k): round(float(v), 1) for k, v in by_hour.items()},
        "interpretation": "A positive lag-24 and negative lag-12 autocorrelation indicates a daily cycle, "
                          "supporting hour_of_day = step mod 24.",
    }


def group_count_rows(frame: pd.DataFrame, demo: pd.DataFrame, source: str) -> list[dict]:
    joined = frame[["split", "is_fraud", *OPERATIONAL_GROUPS, "sender_token"]].merge(
        demo[["sender_token", *SIM_DEMOGRAPHIC_COLUMNS]], on="sender_token", how="left", validate="many_to_one")
    joined["simB_residence_x_sex"] = joined["simB_residence"] + "|" + joined["simB_sex"]
    joined["simC_residence_x_sex"] = joined["simC_residence"] + "|" + joined["simC_sex"]
    joined["simA_residence_x_sex"] = joined["simA_residence"] + "|" + joined["simA_sex"]
    rows = []
    attributes = [a for a in OPERATIONAL_GROUPS if a != "source"] + list(SIM_DEMOGRAPHIC_COLUMNS) + \
                 ["simA_residence_x_sex", "simB_residence_x_sex", "simC_residence_x_sex"]
    for attribute in attributes:
        table = joined.groupby(["split", attribute])["is_fraud"].agg(["size", "sum"]).reset_index()
        for record in table.itertuples(index=False):
            rows.append({
                "split": record.split, "source": source,
                "attribute_type": "simulated_demographic" if attribute.startswith("sim") else "operational",
                "attribute": attribute, "group": getattr(record, attribute),
                "rows": int(record.size), "fraud": int(record.sum), "legitimate": int(record.size - record.sum),
                "unique_senders": None,
            })
    return rows


def write_gzip_csv(frame: pd.DataFrame, path: Path) -> None:
    with gzip.open(path, "wt", compresslevel=5, newline="") as handle:
        for start in range(0, len(frame), CHUNK_SIZE):
            frame.iloc[start:start + CHUNK_SIZE].to_csv(handle, header=start == 0, index=False)


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=settings.ROOT_DIR, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def software_versions() -> dict:
    result = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scipy", "scikit-learn"):
        try:
            result[name] = package_version(name)
        except Exception:
            result[name] = None
    return result


TRANSACTION_COLUMNS = [
    "split", "source", "step", "hour_of_day", "txn_type", "source_txn_type", "counterparty_type", "amount",
    "amount_band", "sender_balance_before", "sender_balance_after", "recipient_balance_before",
    "recipient_balance_after", *HISTORY_INPUT_COLUMNS, "sender_token", "is_fraud",
]


def build(target: Path) -> dict:
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} already contains files; move it aside before rebuilding.")
    target.mkdir(parents=True, exist_ok=True)
    transactions, demographics, counts = [], [], []
    manifest_sources, split_summary = {}, {}
    for source in SOURCES:
        frame, accounting = load_source(source)
        frame["split"], bounds = assign_splits(frame)
        frame["amount_band"], edges = amount_bands(frame)
        frame["hour_of_day"] = (frame["step"] % 24).astype(np.int8)
        print(f"[{source}] simulating account-level demographics")
        demo = simulate_demographics(frame, source)
        counts.extend(group_count_rows(frame, demo, source))
        split_summary[source] = {}
        for name in SPLITS:
            part = frame.loc[frame["split"] == name]
            split_summary[source][name] = {
                "rows": int(len(part)), "fraud": int(part["is_fraud"].sum()),
                "legitimate": int((part["is_fraud"] == 0).sum()),
                "fraud_prevalence": round(float(part["is_fraud"].mean()), 6),
                "unique_senders": int(part["sender_token"].nunique()),
                **bounds[name],
            }
        test_tokens = set(frame.loc[frame["split"] == "test", "sender_token"])
        earlier_tokens = set(frame.loc[frame["split"] != "test", "sender_token"])
        info = SOURCE_INFO[source]
        manifest_sources[source] = {
            "file": info["file"], "sha256": _sha256(settings.DATA_DIR / info["file"]),
            "title": info["title"], "citation": info["citation"], "distribution": info["distribution"],
            "license": info["license"], "step_unit": info["step_unit"],
            "row_accounting": accounting, "amount_band_edges_from_train": edges,
            "hour_cycle_evidence": hour_cycle_evidence(frame),
            "fraud_by_source_txn_type": {
                str(k): {"rows": int(v["size"]), "fraud": int(v["sum"])}
                for k, v in frame.groupby("source_txn_type")["is_fraud"].agg(["size", "sum"]).iterrows()
            },
            "accounts": {
                "unique_sender_accounts": int(len(demo)),
                "test_senders_also_seen_earlier": int(len(test_tokens & earlier_tokens)),
                "test_unique_senders": int(len(test_tokens)),
            },
        }
        transactions.append(frame[TRANSACTION_COLUMNS])
        demographics.append(demo)
        del frame

    pooled = pd.concat(transactions, ignore_index=True)
    order = {name: i for i, name in enumerate(SPLITS)}
    pooled = pooled.iloc[np.lexsort((pooled["step"].to_numpy(), pooled["source"].map({s: i for i, s in enumerate(SOURCES)}).to_numpy(),
                                     pooled["split"].map(order).to_numpy()))].reset_index(drop=True)
    print("Writing transactions.csv.gz")
    write_gzip_csv(pooled, target / "transactions.csv.gz")
    demo_all = pd.concat(demographics, ignore_index=True)
    print("Writing simulated_demographics.csv.gz")
    write_gzip_csv(demo_all, target / "simulated_demographics.csv.gz")
    pd.DataFrame(counts).drop(columns="unique_senders").to_csv(target / "group_counts.csv", index=False)

    pooled_summary = {
        name: {
            "rows": int((pooled["split"] == name).sum()),
            "fraud": int(pooled.loc[pooled["split"] == name, "is_fraud"].sum()),
        } for name in SPLITS
    }
    manifest = {
        "dataset": "pooled_paysim_momtsim_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": manifest_sources,
        "split_policy": {
            "ratios_within_each_source": SPLIT_RATIOS,
            "method": "Chronological by whole simulation step within each source; steps are never divided.",
            "roles": {
                "train": "model fitting only",
                "validation": "model/feature-set selection and probability calibration (isotonic)",
                "threshold": "decision-threshold selection and ThresholdOptimizer fitting for the final fitted model",
                "test": "final evaluation only; never used for any choice",
            },
        },
        "splits_by_source": split_summary,
        "splits_pooled": pooled_summary,
        "pooling_note": "Sources keep separate step clocks; `source` is a model feature and every result is also "
                        "reported per source. The two simulators have very different fraud rates.",
        "account_tokens": {"method": "salted SipHash-2-4 of source-scoped raw sender ID (pandas hash_array), 16 hex chars",
                           "salt_id": TOKEN_SALT, "raw_ids_retained": False},
        "simulated_demographics": {
            "file": "simulated_demographics.csv.gz", "columns": list(SIM_DEMOGRAPHIC_COLUMNS),
            "status": "SIMULATED. Not observed, not inferred from real people, not Sierra Leone customer data.",
            "use": "Offline fairness stress tests only. Excluded from model features and from the prediction API.",
            "seed_salt": DEMOGRAPHIC_SEED_SALT, "scenarios": DEMOGRAPHIC_SCENARIOS,
        },
        "operational_groups": list(OPERATIONAL_GROUPS),
        "history_features": {
            "columns": list(HISTORY_INPUT_COLUMNS),
            "method": "Computed per source from raw sender/recipient IDs before they are discarded. Each value counts "
                      "only rows in strictly EARLIER steps (same-step rows excluded), so it is available to a live "
                      "system before scoring and never uses labels or future rows. History may reach back across "
                      "split boundaries because it describes the past.",
            "no_history_encoding": "sender_hours_since_last = -1 and sender_prior_mean_amount = 0 when the sender has "
                                   "no earlier transaction.",
        },
        "software": software_versions(),
        "git": git_state(),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_docs(target, manifest)
    return manifest


def write_docs(target: Path, manifest: dict) -> None:
    rows = []
    for source, splits in manifest["splits_by_source"].items():
        for name, s in splits.items():
            rows.append(f"| {source} | {name} | {s['first_step']}-{s['last_step']} | {s['rows']:,} | {s['fraud']:,} | {s['fraud_prevalence']:.4%} |")
    (target / "README.md").write_text(f"""# Pooled PaySim + MoMTSim research dataset

Built by `python scripts/build_pooled_dataset.py`. Do not edit by hand; rebuild instead.

## Files
| File | Purpose |
|---|---|
| `transactions.csv.gz` | All valid transactions from both simulators in one harmonised schema with a `split` column. Used for **accuracy** (model training and evaluation). |
| `simulated_demographics.csv.gz` | One row per sender account: **simulated** sex, residence and income band under scenario A (independent) and scenario B (behaviour-linked). Used only for the **fairness stress test**; join on `sender_token`. |
| `group_counts.csv` | Rows, fraud and legitimate counts per split, source, attribute and group (operational and simulated). |
| `manifest.json` | Source hashes, licences, row accounting, split cut-offs, scenario rules, seeds, software versions, git commit. |
| `DATA_DICTIONARY.md` | Column definitions. |

## Splits (chronological within each source)
| Source | Split | Steps | Rows | Fraud | Fraud rate |
|---|---|---|---|---|---|
{chr(10).join(rows)}

Roles: **train** fits models; **validation** selects the model/feature set and fits probability calibration;
**threshold** chooses the decision threshold for the final fitted model (no refit afterwards) and fits
ThresholdOptimizer; **test** is used once, for final reporting.

## What the demographic columns are and are not
They are **simulated**. Neither PaySim nor MoMTSim contains people's demographics. Scenario A assigns groups at
random using census-level shares (a null check). Scenario B links groups to account balance by stated assumption
(a stress test). Scenario C links groups to how much of the account's activity is transfers (a mitigation stress test:
the model's false alerts concentrate in transfers). Results on these columns describe how the model behaves under those constructions; they are
**not** evidence about Sierra Leonean customers and must not be reported as demographic fairness findings.
""", encoding="utf-8")
    (target / "DATA_DICTIONARY.md").write_text("""# Data dictionary

## transactions.csv.gz
| Column | Type | Meaning |
|---|---|---|
| split | text | train / validation / threshold / test (chronological within source) |
| source | text | paysim or momtsim |
| step | int | Source-native simulation step (1 step = 1 hour; clocks differ between sources) |
| hour_of_day | int | step mod 24 |
| txn_type | text | Harmonised type: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER (MoMTSim DEPOSIT->CASH_IN, WITHDRAWAL->CASH_OUT) |
| source_txn_type | text | Original type name in the source |
| counterparty_type | text | Customer, Merchant_or_Agent, Bank (from recipient ID format) |
| amount | float | Transaction amount in the simulator's currency unit (not converted to SLE) |
| amount_band | text | Within-source quintile of amount, edges fitted on train rows (Q1_lowest..Q5_highest) |
| sender_balance_before / _after | float | Sender balance before / after the transaction |
| recipient_balance_before / _after | float | Recipient balance before / after the transaction |
| sender_prior_txn_count | int | Transactions by the same sender in earlier steps |
| sender_hours_since_last | int | Steps since the sender's previous earlier-step transaction (-1 = none) |
| sender_prior_mean_amount | float | Mean amount of the sender's earlier-step transactions (0 = none) |
| pair_prior_txn_count | int | Earlier-step transactions from this sender to this recipient |
| recipient_prior_txn_count | int | Earlier-step transactions received by the recipient |
| sender_token | text | Salted pseudonymous sender account token; not a model feature |
| is_fraud | int | 1 = fraud, 0 = legitimate (source label) |

Derived at training/prediction time (not stored): sender/recipient balance change, sender/recipient balance
error (before - amount - after), amount_to_sender_balance.

Feature sets: **pre_authorisation** = source, txn_type, counterparty_type, amount, hour_of_day,
sender_balance_before, amount_to_sender_balance. **post_transaction** = pre_authorisation + all after-balances,
recipient balances, changes and errors. The **_history** variants of both add the account-history columns above
plus amount_to_sender_prior_mean (amount / sender_prior_mean_amount, -1 when there is no history).

## simulated_demographics.csv.gz (SIMULATED, audit only)
| Column | Meaning |
|---|---|
| sender_token, source | Join keys |
| first_step | Step of the account's first observed transaction |
| transactions | Number of transactions by the account |
| first_balance_percentile | Within-source percentile of sender balance at first transaction (drives scenario B) |
| simA_sex / simA_residence / simA_income_band | Scenario A: independent draws (female 50.8%, rural 59.1%, income terciles) |
| simB_sex / simB_residence / simB_income_band | Scenario B: probabilities linked to first_balance_percentile (see manifest) |
| transfer_share_percentile | Within-source percentile of the account's share of TRANSFER transactions (drives scenario C) |
| simC_sex / simC_residence / simC_income_band | Scenario C: probabilities linked to transfer_share_percentile (see manifest) |
""", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=settings.DATA_DIR / "pooled")
    args = parser.parse_args()
    manifest = build(args.output)
    for source, splits in manifest["splits_by_source"].items():
        for name, s in splits.items():
            print(f"{source:8s} {name:10s} rows={s['rows']:>9,} fraud={s['fraud']:>7,} ({s['fraud_prevalence']:.3%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
