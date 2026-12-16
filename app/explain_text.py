"""Plain-language SHAP explanations about the transaction that was entered. Signs and ranking are unchanged.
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
        if balance < 0:
            return label, "overdrawn", f"The sender's account was already overdrawn ({_money(balance)}) before sending."
        if balance == 0:
            return label, "no balance", "The sender had no recorded balance before sending."
        ratio = amount / balance
        if ratio >= 0.99 and ratio <= 1.01:
            return label, f"{ratio:.0%}", "The amount is equal to the sender's whole balance."
        return label, f"{ratio:.0%}", f"The amount is {ratio:.0%} of the sender's balance before the transaction."
    if key == "sender_prior_txn_count":
        n = int(float(row[key]))
        if n == 0:
            return key, "0", "The sender has no earlier transaction on record."
        return key, str(n), f"The sender had made {n:,} earlier transaction{'s' if n != 1 else ''}."
    if key == "sender_hours_since_last":
        hours = int(float(row[key]))
        if hours < 0:
            return key, "none", "There is no earlier transaction by this sender to measure the gap from."
        return key, str(hours), f"The sender's previous transaction was {hours} hour{'s' if hours != 1 else ''} earlier."
    if key == "amount_to_sender_prior_mean":
        ratio = float(row[key])
        label = "amount ÷ sender_prior_mean_amount"
        if ratio < 0:
            return label, "no history", "There is no earlier amount from this sender to compare with."
        return label, f"{ratio:.1f}×", f"The amount is {ratio:.1f} times the sender's average earlier amount."
    if key == "pair_prior_txn_count":
        n = int(float(row[key]))
        if n == 0:
            return key, "0", "The sender has not sent money to this recipient before."
        return key, str(n), f"The sender had sent money to this recipient {n:,} time{'s' if n != 1 else ''} before."
    if key == "recipient_prior_txn_count":
        n = int(float(row[key]))
        return key, str(n), f"The recipient had received {n:,} earlier transaction{'s' if n != 1 else ''}."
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
    source_raw = 0.0
    keep = np.ones(len(contributions), dtype=bool)
    if "source" in list(columns):
        source_index = list(columns).index("source")
        source_raw = float(contributions[source_index])
        keep[source_index] = False
    start_raw = base_raw + source_raw
    risk, start_risk = calibrate(raw), calibrate(start_raw)
    if abs(raw - start_raw) > 1e-9 and abs(risk - start_risk) > 1e-6:
        scale = (risk - start_risk) / (raw - start_raw)
    else:
        scale = 1.0
    points = np.where(keep, contributions * scale * 100, 0.0)
    order = [i for i in np.argsort(-np.abs(points)) if keep[i]]
    start_percent = start_risk * 100
    simulator = SIMULATOR_NAMES.get(str(row.get("source", "")), "")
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
    typical = f"A typical {simulator} transaction" if simulator else "A typical transaction"
    summary = [f"{typical} starts at a fraud risk of {start_percent:.1f}%. "
               f"The details of this transaction moved the risk {'up' if risk * 100 >= start_percent else 'down'} to {risk * 100:.1f}%."]
    if raising:
        summary.append("The main reasons the risk went up: " + "; ".join(
            f"{f['sentence'].rstrip('.')} (+{f['points']:.1f})" for f in raising[:3]) + ".")
    if lowering:
        summary.append("The main reasons the risk went down: " + "; ".join(
            f"{f['sentence'].rstrip('.')} ({f['points']:.1f})" for f in lowering[:3]) + ".")
    return {
        "starting_risk_percent": round(start_percent, 1),
        "starting_risk_note": "Average risk for transactions from the same simulator, before this transaction's details.",
        "risk_percent": round(risk * 100, 1),
        "factors": factors,
        "other_factors_points": round(other, 1),
        "summary": summary,
    }
