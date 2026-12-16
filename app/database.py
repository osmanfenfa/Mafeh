"""Persistence: PostgreSQL (Supabase) in production, or a local SQLite file when DATABASE_URL is sqlite:///path."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

import psycopg2
import psycopg2.extras
import psycopg2.pool

from app.config import settings

_pool: "psycopg2.pool.SimpleConnectionPool | None" = None
CASE_STATUSES = ("New", "Contacting customer", "Confirmed fraud", "False alert", "Closed")


class DatabaseUnavailableError(RuntimeError):
    """Raised when DATABASE_URL is unset or the database can't be reached."""


def _sqlite() -> bool:
    return settings.DATABASE_URL.startswith("sqlite:")


def _pg_pool() -> psycopg2.pool.SimpleConnectionPool:
    global _pool
    if _pool is None:
        if not settings.DATABASE_URL:
            raise DatabaseUnavailableError("DATABASE_URL is not set. Add your Supabase Postgres connection string to .env.")
        try:
            _pool = psycopg2.pool.SimpleConnectionPool(1, 10, dsn=settings.DATABASE_URL)
        except psycopg2.OperationalError as exc:
            raise DatabaseUnavailableError(f"Could not connect to the database: {exc}") from exc
    return _pool


@contextmanager
def get_connection():
    if _sqlite():
        conn = sqlite3.connect(settings.DATABASE_URL.split("///", 1)[-1], timeout=10)
        conn.row_factory = sqlite3.Row
    else:
        conn = _pg_pool().getconn()
    try:
        yield conn
    except (psycopg2.Error, sqlite3.Error) as exc:
        conn.rollback()
        raise DatabaseUnavailableError(f"Database error: {exc}") from exc
    except Exception:
        conn.rollback()  # e.g. insufficient funds: nothing half-written stays behind
        raise
    finally:
        conn.close() if _sqlite() else _pg_pool().putconn(conn)


@contextmanager
def tx():
    """One atomic unit of work: `run(sql, params)` executes and returns rows as dicts."""
    with get_connection() as conn:
        cur = conn.cursor() if _sqlite() else conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        def run(sql: str, params=()):
            cur.execute(sql.replace("%s", "?") if _sqlite() else sql, params)
            return [dict(r) for r in cur.fetchall()] if cur.description else []
        yield run
        conn.commit()


def query(sql: str, params=()) -> list[dict]:
    with tx() as run:
        return run(sql, params)


def one(sql: str, params=()) -> "dict | None":
    rows = query(sql, params)
    return rows[0] if rows else None


def _json(value):
    return json.dumps(value) if _sqlite() else psycopg2.extras.Json(value)


def init_db() -> None:
    pk, ts = ("INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP") if _sqlite() else \
             ("BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT now()")
    num, js = ("REAL", "TEXT") if _sqlite() else ("DOUBLE PRECISION", "JSONB")
    tables = {
        "predictions": f"id {pk}, schema_name TEXT NOT NULL, reference_id TEXT, amount {num}, input_data {js} NOT NULL, "
                       f"prediction TEXT NOT NULL, confidence {num} NOT NULL, fraud_probability {num} NOT NULL, "
                       f"model_version INTEGER, model_variant TEXT, decision_threshold {num}, created_at {ts}",
        "users": f"id {pk}, username TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, role TEXT NOT NULL, created_at {ts}",
        "customers": f"id {pk}, phone TEXT NOT NULL UNIQUE, name TEXT NOT NULL, pin_hash TEXT NOT NULL, "
                     f"balance {num} NOT NULL DEFAULT 0, created_at {ts}",
        "transactions": f"id {pk}, reference_id TEXT NOT NULL UNIQUE, customer_id INTEGER NOT NULL, kind TEXT NOT NULL, "
                        f"counterparty TEXT NOT NULL, recipient_id INTEGER, amount {num} NOT NULL, sender_before {num}, "
                        f"sender_after {num}, recipient_before {num}, recipient_after {num}, hour INTEGER, ts {num}, "
                        f"status TEXT NOT NULL, label TEXT, risk {num}, model_version INTEGER, model_variant TEXT, "
                        f"decision_threshold {num}, input_data TEXT, explanation TEXT, created_at {ts}",
        "cases": f"id {pk}, transaction_id INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'New', assignee TEXT, "
                 f"reason TEXT, opened_at {ts}",
        "case_actions": f"id {pk}, case_id INTEGER NOT NULL, username TEXT, action TEXT NOT NULL, note TEXT, created_at {ts}",
        "notifications": f"id {pk}, customer_id INTEGER NOT NULL, message TEXT NOT NULL, created_at {ts}",
        "audit_log": f"id {pk}, username TEXT, action TEXT NOT NULL, detail TEXT, created_at {ts}",
    }
    with tx() as run:
        for name, columns in tables.items():
            run(f"CREATE TABLE IF NOT EXISTS {name} ({columns})")
        if not _sqlite():  # older Supabase predictions tables predate these columns
            for column, kind in (("model_version", "INTEGER"), ("model_variant", "TEXT"), ("decision_threshold", num)):
                run(f"ALTER TABLE predictions ADD COLUMN IF NOT EXISTS {column} {kind}")


# ---------------------------------------------------------------- staff users and audit
def get_user_by_username(username: str) -> "dict | None":
    return one("SELECT * FROM users WHERE username = %s", (username,))


def create_user(username: str, password_hash: str, role: str) -> None:
    query("INSERT INTO users (username, password_hash, role) VALUES (%s, %s, %s) ON CONFLICT (username) "
          "DO UPDATE SET password_hash = EXCLUDED.password_hash, role = EXCLUDED.role", (username, password_hash, role))


def list_users() -> list[dict]:
    return query("SELECT id, username, role, created_at FROM users ORDER BY id")


def delete_user(username: str) -> bool:
    return bool(query("DELETE FROM users WHERE username = %s RETURNING id", (username,)))


def audit(username: str, action: str, detail: str = "") -> None:
    query("INSERT INTO audit_log (username, action, detail) VALUES (%s, %s, %s)", (username, action, detail))


def audit_log(limit: int = 200) -> list[dict]:
    return query("SELECT * FROM audit_log ORDER BY id DESC LIMIT %s", (limit,))


# ---------------------------------------------------------------- spot-check predictions
_PRED_COLS = ("schema_name", "reference_id", "amount", "input_data", "prediction", "confidence", "fraud_probability",
              "model_version", "model_variant", "decision_threshold")


def save_prediction(record: dict) -> None:
    save_predictions_bulk([record])


def save_predictions_bulk(records: list[dict]) -> None:
    sql = f"INSERT INTO predictions ({', '.join(_PRED_COLS)}) VALUES ({', '.join(['%s'] * len(_PRED_COLS))})"
    with tx() as run:
        for r in records:
            run(sql, tuple(_json(r.get(c, {})) if c == "input_data" else r.get(c) for c in _PRED_COLS))


def get_all_predictions(limit: int = 100) -> list[dict]:
    return query("SELECT * FROM predictions ORDER BY id DESC LIMIT %s", (limit,))


def get_prediction_stats() -> dict:
    row = one("SELECT COUNT(*) AS total, SUM(CASE WHEN prediction = 'FRAUD' THEN 1 ELSE 0 END) AS fraud FROM predictions")
    total, fraud = int(row["total"] or 0), int(row["fraud"] or 0)
    return {"total_predictions": total, "fraud_predictions": fraud, "legitimate_predictions": total - fraud}


# ---------------------------------------------------------------- customers, wallet and cases
def create_customer(phone: str, name: str, pin_hash: str) -> int:
    return query("INSERT INTO customers (phone, name, pin_hash) VALUES (%s, %s, %s) RETURNING id",
                 (phone, name, pin_hash))[0]["id"]


def get_customer(customer_id: int = None, phone: str = None) -> "dict | None":
    if phone is not None:
        return one("SELECT * FROM customers WHERE phone = %s", (phone,))
    return one("SELECT * FROM customers WHERE id = %s", (customer_id,))


def history_features(customer_id: int, counterparty: str) -> dict:
    """Account-history inputs computed from strictly earlier transactions, as in training."""
    sent = one("SELECT COUNT(*) AS n, AVG(amount) AS mean, MAX(ts) AS last FROM transactions WHERE customer_id = %s",
               (customer_id,))
    pair = one("SELECT COUNT(*) AS n FROM transactions WHERE customer_id = %s AND counterparty = %s",
               (customer_id, counterparty))
    received = one("SELECT COUNT(*) AS n FROM transactions WHERE counterparty = %s", (counterparty,))
    return {"sender_prior_txn_count": int(sent["n"]), "sender_prior_mean_amount": float(sent["mean"] or 0),
            "last_ts": sent["last"], "pair_prior_txn_count": int(pair["n"]),
            "recipient_prior_txn_count": int(received["n"])}


def post_transaction(txn: dict, flagged: bool, reason: str) -> int:
    """Move the money, store the scored transaction and, when flagged, open a case and notify - all or nothing."""
    with tx() as run:
        sender = run("SELECT balance FROM customers WHERE id = %s", (txn["customer_id"],))[0]
        if abs(sender["balance"] - txn["sender_before"]) > 1e-6:
            raise ValueError("Your balance changed while this was being processed. Please try again.")
        run("UPDATE customers SET balance = %s WHERE id = %s", (txn["sender_after"], txn["customer_id"]))
        if txn.get("recipient_id"):
            run("UPDATE customers SET balance = balance + %s WHERE id = %s", (txn["amount"], txn["recipient_id"]))
        cols = list(txn)
        txn_id = run(f"INSERT INTO transactions ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) RETURNING id",
                     tuple(txn[c] for c in cols))[0]["id"]
        if flagged:
            case_id = run("INSERT INTO cases (transaction_id, reason) VALUES (%s, %s) RETURNING id", (txn_id, reason))[0]["id"]
            run("INSERT INTO case_actions (case_id, username, action, note) VALUES (%s, 'system', 'Case opened', %s)",
                (case_id, reason))
            run("INSERT INTO notifications (customer_id, message) VALUES (%s, %s)", (txn["customer_id"],
                f"We're checking a recent transaction ({txn['reference_id']}) to keep your money safe. "
                "You don't need to do anything. If we need you, we'll call you."))
    return txn_id


def customer_transactions(customer_id: int, limit: int = 30) -> list[dict]:
    return query("SELECT * FROM transactions WHERE customer_id = %s OR recipient_id = %s ORDER BY id DESC LIMIT %s",
                 (customer_id, customer_id, limit))


def notifications(customer_id: int) -> list[dict]:
    return query("SELECT * FROM notifications WHERE customer_id = %s ORDER BY id DESC LIMIT 30", (customer_id,))


def report_transaction(customer_id: int, txn_id: int) -> None:
    """Customer says "I didn't make this": open (or reuse) a case and thank them."""
    with tx() as run:
        txn = run("SELECT id, reference_id FROM transactions WHERE id = %s AND customer_id = %s", (txn_id, customer_id))
        if not txn:
            raise ValueError("Transaction not found.")
        case = run("SELECT id FROM cases WHERE transaction_id = %s", (txn_id,))
        case_id = case[0]["id"] if case else run(
            "INSERT INTO cases (transaction_id, reason) VALUES (%s, 'Reported by customer') RETURNING id", (txn_id,))[0]["id"]
        run("UPDATE transactions SET status = 'Under review' WHERE id = %s", (txn_id,))
        run("INSERT INTO case_actions (case_id, username, action) VALUES (%s, 'customer', %s)",
            (case_id, "Customer reported: I didn't make this"))
        run("INSERT INTO notifications (customer_id, message) VALUES (%s, %s)", (customer_id,
            f"Thank you. We've started a check on {txn[0]['reference_id']} and will contact you within one working day."))


_CASE_SELECT = ("SELECT c.*, t.reference_id, t.kind, t.amount, t.risk, t.label, t.counterparty, t.customer_id, "
                "t.created_at AS txn_time, cu.name AS customer_name, cu.phone AS customer_phone "
                "FROM cases c JOIN transactions t ON t.id = c.transaction_id JOIN customers cu ON cu.id = t.customer_id")


def list_cases(status: "str | None" = None, limit: int = 200) -> list[dict]:
    where, params = ("WHERE c.status = %s", (status, limit)) if status else ("", (limit,))
    return query(f"{_CASE_SELECT} {where} ORDER BY t.risk DESC, c.id DESC LIMIT %s", params)


def case_counts() -> dict:
    return {r["status"]: int(r["n"]) for r in query("SELECT status, COUNT(*) AS n FROM cases GROUP BY status")}


def get_case(case_id: int) -> "dict | None":
    case = one(f"{_CASE_SELECT} WHERE c.id = %s", (case_id,))
    if case:
        case["transaction"] = one("SELECT * FROM transactions WHERE id = %s", (case["transaction_id"],))
        case["actions"] = query("SELECT * FROM case_actions WHERE case_id = %s ORDER BY id", (case_id,))
        case["history"] = one("SELECT COUNT(*) AS n FROM transactions WHERE customer_id = %s AND id < %s",
                              (case["customer_id"], case["transaction_id"]))["n"]
        case["past_cases"] = one("SELECT COUNT(*) AS n FROM cases c JOIN transactions t ON t.id = c.transaction_id "
                                 "WHERE t.customer_id = %s AND c.id <> %s", (case["customer_id"], case_id))["n"]
    return case


def case_action(case_id: int, username: str, action: str, note: str = "") -> None:
    """Record an analyst action; outcome actions also change the case and the customer-visible status."""
    with tx() as run:
        case = run("SELECT transaction_id FROM cases WHERE id = %s", (case_id,))
        if not case:
            raise ValueError("Case not found.")
        if action in CASE_STATUSES:
            run("UPDATE cases SET status = %s WHERE id = %s", (action, case_id))
            if action in ("False alert", "Closed"):
                run("UPDATE transactions SET status = 'Completed' WHERE id = %s", (case[0]["transaction_id"],))
        elif action == "Assign to me":
            run("UPDATE cases SET assignee = %s WHERE id = %s", (username, case_id))
        run("INSERT INTO case_actions (case_id, username, action, note) VALUES (%s, %s, %s, %s)",
            (case_id, username, action, note))


def recent_transactions(limit: int = 100) -> list[dict]:
    return query("SELECT t.*, cu.name AS customer_name FROM transactions t JOIN customers cu ON cu.id = t.customer_id "
                 "ORDER BY t.id DESC LIMIT %s", (limit,))


def get_transaction(txn_id: int) -> "dict | None":
    return one("SELECT t.*, cu.name AS customer_name FROM transactions t JOIN customers cu ON cu.id = t.customer_id "
               "WHERE t.id = %s", (txn_id,))


def case_for_transaction(txn_id: int) -> "dict | None":
    return one("SELECT id FROM cases WHERE transaction_id = %s", (txn_id,))


def platform_stats() -> dict:
    """Counts and distributions for the admin and staff dashboards."""
    return {"customers": one("SELECT COUNT(*) AS n FROM customers")["n"],
            "transactions": one("SELECT COUNT(*) AS n FROM transactions")["n"],
            "hours": {int(r["hour"]): int(r["n"]) for r in query(
                "SELECT hour, COUNT(*) AS n FROM transactions WHERE hour IS NOT NULL GROUP BY hour")},
            "risks": [r["risk"] for r in query("SELECT risk FROM transactions WHERE risk IS NOT NULL")]}
