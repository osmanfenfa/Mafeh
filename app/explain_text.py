"""Plain-language SHAP explanations about the transaction that was entered.

SHAP contributions are computed on the model score before calibration. For display they are
rescaled linearly so that they add up to the shown fraud risk:
    starting risk + sum(contributions) = fraud risk of this transaction
where starting risk = calibrated score of the SHAP base value. Signs and ranking are unchanged.
Field names follow the format the user typed the transaction in (PaySim, MoMTSim or harmonised).
"""
from __future__ import annotations

import numpy as np

from app.utils import FORMAT_FIELD_NAMES

SIMULATOR_NAMES = {"paysim": "PaySim", "momtsim": "MoMTSim"}


def _money(value) -> str:
    return f"{float(value):,.2f}"


def _clean_choice(value) -> str:
    return str(value).split(" (")[0]


def _describe(key: str, row: dict, original: dict, fmt: str) -> tuple[str, str, str]:
    """Return (field label, value shown, sentence about the entered transaction)."""
    names = FORMAT_FIELD_NAMES[fmt]
    before, after = names["sender_balance_before"], names["sender_balance_after"]
    r_before, r_after = names["recipient_balance_before"], names["recipient_balance_after"]
    amount = float(row["amount"])
    if key == "source":
        sim = SIMULATOR_NAMES.get(row["source"], row["source"])
        return "Simulator format", sim, f"The transaction is in {sim} format."
    if key == "txn_type":
        value = original.get("type") or original.get("transactionType") or row["txn_type"]
        return names["txn_type"], str(value), f"The transaction type is {value}."
    if key == "counterparty_type":
        value = _clean_choice(original.get("nameDest_type") or original.get("recipient_type")
                              or str(row["counterparty_type"]).replace("_", " "))
        return names["counterparty_type"], value, f"The money goes to a {value.lower()} account."
    if key == "amount":
        return "amount", _money(amount), f"The amount sent is {_money(amount)}."
    if key == "hour_of_day":
        hour = int(float(row["hour_of_day"]))
        return names["hour_of_day"], str(hour), f"The transaction took place at hour {hour} of the day."
    if key == "sender_balance_before":
        v = row[key]
        return before, _money(v), f"The sender had {_money(v)} before the transaction."
    if key == "sender_balance_after":
        v = row[key]
        if float(v) == 0 and float(row["sender_balance_before"]) > 0:
            return after, _money(v), "The sender's account was left empty after the transaction."
        return after, _money(v), f"The sender had {_money(v)} left after the transaction."
    if key == "recipient_balance_before":
        v = row[key]
        return r_before, _money(v), f"The recipient had {_money(v)} before the transaction."
    if key == "recipient_balance_after":
        v = row[key]
        return r_after, _money(v), f"The recipient had {_money(v)} after the transaction."
    if key == "sender_balance_change":
        v = float(row[key])
        label = f"{before} − {after}"
        if v == 0:
            return label, _money(v), "The sender's balance did not change."
        word = "went down" if v > 0 else "went up"
        return label, _money(v), f"The sender's balance {word} by {_money(abs(v))}."
    if key == "recipient_balance_change":
        v = float(row[key])
        label = f"{r_after} − {r_before}"
        if v == 0:
            return label, _money(v), "The recipient's balance did not change."
        word = "went up" if v > 0 else "went down"
        return label, _money(v), f"The recipient's balance {word} by {_money(abs(v))}."
    if key == "sender_balance_error":
        v = float(row[key])
        label = f"{before} − amount − {after}"
        if abs(v) < 0.01:
            return label, _money(v), "The sender's balances add up exactly: the balance before, minus the amount, equals the balance after."
        return label, _money(v), (f"The sender's balances do not add up: the balance before minus the amount differs from "
                                  f"the balance after by {_money(abs(v))}.")
    if key == "recipient_balance_error":
        v = float(row[key])
        label = f"{r_before} + amount − {r_after}"
        if abs(v) < 0.01:
            return label, _money(v), "The recipient's balances add up exactly: the balance before, plus the amount, equals the balance after."
        return label, _money(v), (f"The recipient's balance did not rise by the amount sent: there is a difference of "
                                  f"{_money(abs(v))}.")
    if key == "amount_to_sender_balance":
        balance = float(row["sender_balance_before"])
        label = f"amount ÷ {before}"
        if balance <= 0:
            return label, "no balance", "The sender had no recorded balance before sending."
        ratio = amount / balance
        if ratio >= 0.99 and ratio <= 1.01:
            return label, f"{ratio:.0%}", "The amount is equal to the sender's whole balance."
        return label, f"{ratio:.0%}", f"The amount is {ratio:.0%} of the sender's balance before the transaction."
    return key, str(row.get(key, "")), f"{key} = {row.get(key, '')}."


def _effect(points: float) -> str:
    if abs(points) < 0.05:
        return "This had almost no effect on the risk."
    word = "raised" if points > 0 else "lowered"
    return f"This {word} the fraud risk by {abs(points):.1f} percentage points."


def explain_risk(contributions, base_raw: float, raw: float, calibrator, columns, row: dict,
                 original: dict, fmt: str, top_n: int = 6) -> dict:
    contributions = np.asarray(contributions, dtype=float)
    calibrate = (lambda x: float(calibrator.predict([x])[0])) if calibrator is not None else (lambda x: float(x))
    risk, base_risk = calibrate(raw), calibrate(base_raw)
    if abs(raw - base_raw) > 1e-9 and abs(risk - base_risk) > 1e-6:
        scale = (risk - base_risk) / (raw - base_raw)
    else:
        scale = 1.0
    points = contributions * scale * 100
    order = np.argsort(-np.abs(points))
    factors = []
    for index in order[:top_n]:
        label, value, sentence = _describe(columns[index], row, original, fmt)
        p = round(float(points[index]), 1)  # one rounding, used for the number and the sentence
        factors.append({
            "field": label, "value": value, "sentence": sentence, "effect": _effect(p),
            "points": p, "direction": "up" if p > 0 else "down",
        })
    other = float(points[order[top_n:]].sum()) if len(order) > top_n else 0.0
    largest = max((abs(f["points"]) for f in factors), default=1.0) or 1.0
    for f in factors:
        f["bar_width"] = round(100 * abs(f["points"]) / largest, 1)
    raising = [f for f in factors if f["points"] >= 0.05]
    lowering = [f for f in factors if f["points"] <= -0.05]
    summary = [f"A typical transaction starts at a fraud risk of {base_risk * 100:.1f}%. "
               f"The details of this transaction moved the risk {'up' if risk >= base_risk else 'down'} to {risk * 100:.1f}%."]
    if raising:
        summary.append("The main reasons the risk went up: " + "; ".join(
            f"{f['sentence'].rstrip('.')} (+{f['points']:.1f})" for f in raising[:3]) + ".")
    if lowering:
        summary.append("The main reasons the risk went down: " + "; ".join(
            f"{f['sentence'].rstrip('.')} ({f['points']:.1f})" for f in lowering[:3]) + ".")
    return {
        "starting_risk_percent": round(base_risk * 100, 1),
        "risk_percent": round(risk * 100, 1),
        "factors": factors,
        "other_factors_points": round(other, 1),
        "summary": summary,
    }
