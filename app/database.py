"""
PostgreSQL (Supabase) persistence for prediction history.

Uses a small connection pool since each request would otherwise pay a fresh
TCP+TLS handshake to the remote Supabase instance. The schema is
intentionally generic (a JSONB input_data column) because the app supports
separate dataset schemas (PaySim and MoMTSim) whose raw transaction
fields differ.

All functions raise DatabaseUnavailableError if DATABASE_URL isn't
configured yet or the connection fails, so callers (app/main.py) can degrade
gracefully -- predictions still work without history logging until Supabase
credentials are added to .env.
"""
from __future__ import annotations

from contextlib import contextmanager

import psycopg2
import psycopg2.extras
import psycopg2.pool

from app.config import settings

_pool: "psycopg2.pool.SimpleConnectionPool | None" = None


class DatabaseUnavailableError(RuntimeError):
    """Raised when DATABASE_URL is unset or the database can't be reached."""


def _get_pool() -> psycopg2.pool.SimpleConnectionPool:
    global _pool
    if _pool is None:
        if not settings.DATABASE_URL:
            raise DatabaseUnavailableError(
                "DATABASE_URL is not set. Add your Supabase Postgres connection string to .env."
            )
        try:
            _pool = psycopg2.pool.SimpleConnectionPool(1, 10, dsn=settings.DATABASE_URL)
        except psycopg2.OperationalError as exc:
            raise DatabaseUnavailableError(f"Could not connect to the database: {exc}") from exc
    return _pool


@contextmanager
def get_connection():
    pool = _get_pool()
    conn = pool.getconn()
    try:
        yield conn
    except psycopg2.OperationalError as exc:
        raise DatabaseUnavailableError(f"Database connection error: {exc}") from exc
    except psycopg2.Error as exc:
        # e.g. a schema mismatch: undo the failed transaction so the pooled
        # connection stays usable, and let callers degrade gracefully.
        try:
            conn.rollback()
        except psycopg2.Error:
            pass
        raise DatabaseUnavailableError(f"Database error: {exc}") from exc
    finally:
        pool.putconn(conn)


def init_db() -> None:
    """Create the predictions and users tables if they don't already exist.
    Safe to call on every startup; no-ops (raises DatabaseUnavailableError,
    caught by the caller) if Supabase isn't configured yet."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id BIGSERIAL PRIMARY KEY,
                    schema_name TEXT NOT NULL,
                    reference_id TEXT,
                    amount DOUBLE PRECISION,
                    input_data JSONB NOT NULL,
                    prediction TEXT NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL,
                    fraud_probability DOUBLE PRECISION NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            # Every retained prediction records which model/version/threshold produced it.
            for column, kind in (("model_version", "INTEGER"), ("model_variant", "TEXT"), ("decision_threshold", "DOUBLE PRECISION")):
                cur.execute(f"ALTER TABLE predictions ADD COLUMN IF NOT EXISTS {column} {kind}")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id BIGSERIAL PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
        conn.commit()


# --------------------------------------------------------------------------
# Users (see app/auth.py for hashing/session logic; no web UI creates these
# on purpose -- manage accounts with `python manage_users.py`).
# --------------------------------------------------------------------------
def get_user_by_username(username: str) -> "dict | None":
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT * FROM users WHERE username = %s", (username,))
            row = cur.fetchone()
            return dict(row) if row else None


def create_user(username: str, password_hash: str, role: str) -> None:
    """Create a user, or reset an existing one's password/role."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO users (username, password_hash, role)
                VALUES (%s, %s, %s)
                ON CONFLICT (username)
                DO UPDATE SET password_hash = EXCLUDED.password_hash, role = EXCLUDED.role
                """,
                (username, password_hash, role),
            )
        conn.commit()


def list_users() -> list[dict]:
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT id, username, role, created_at FROM users ORDER BY id")
            return [dict(r) for r in cur.fetchall()]


def delete_user(username: str) -> bool:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE username = %s", (username,))
            deleted = cur.rowcount > 0
        conn.commit()
    return deleted


def save_prediction(record: dict) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO predictions
                    (schema_name, reference_id, amount, input_data, prediction, confidence, fraud_probability,
                     model_version, model_variant, decision_threshold)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record["schema_name"],
                    record.get("reference_id"),
                    record.get("amount"),
                    psycopg2.extras.Json(record.get("input_data", {})),
                    record["prediction"],
                    record["confidence"],
                    record["fraud_probability"],
                    record.get("model_version"),
                    record.get("model_variant"),
                    record.get("decision_threshold"),
                ),
            )
        conn.commit()


def save_predictions_bulk(records: list[dict]) -> None:
    """Batch-insert many predictions in a single round trip (used by
    POST /api/predict/batch, where inserting row-by-row against a remote
    Supabase instance would be far slower than the scoring itself)."""
    if not records:
        return
    values = [
        (
            r["schema_name"],
            r.get("reference_id"),
            r.get("amount"),
            psycopg2.extras.Json(r.get("input_data", {})),
            r["prediction"],
            r["confidence"],
            r["fraud_probability"],
            r.get("model_version"),
            r.get("model_variant"),
            r.get("decision_threshold"),
        )
        for r in records
    ]
    with get_connection() as conn:
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO predictions
                    (schema_name, reference_id, amount, input_data, prediction, confidence, fraud_probability,
                     model_version, model_variant, decision_threshold)
                VALUES %s
                """,
                values,
            )
        conn.commit()


def get_all_predictions(limit: int = 100) -> list[dict]:
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT %s", (limit,))
            return [dict(r) for r in cur.fetchall()]


def get_prediction_stats() -> dict:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM predictions")
            total = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM predictions WHERE prediction IN ('FRAUD', 'Fraud', 'Flag for review')")
            fraud = cur.fetchone()[0]
    return {
        "total_predictions": total,
        "fraud_predictions": fraud,
        "legitimate_predictions": total - fraud,
    }
