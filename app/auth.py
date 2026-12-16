"""
Authentication for the fraud detection platform:

Deliberately no user-management web UI: creating a privilege-bearing
account over HTTP is its own attack surface. Accounts are created with the
`manage_users.py` CLI, or bootstrapped once from ADMIN_USERNAME/
ADMIN_PASSWORD in .env (see app/main.py's startup handler).
"""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import secrets
import threading
import time

from fastapi import HTTPException, Request

from app import database
from app.config import settings

ROLES = ("viewer", "analyst", "admin")  # viewer = read-only supervisor

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    derived = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_DKLEN)
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False
    derived = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=len(expected))
    return hmac.compare_digest(derived, expected)


def verify_login(username: str, password: str) -> "dict | None":
    """Returns the user record on success, None on a bad username/password.
    Raises database.DatabaseUnavailableError if Supabase isn't configured --
    callers should show a distinct "login unavailable" message for that."""
    if not username or not password:
        return None
    user = database.get_user_by_username(username)
    if user is None or not verify_password(password, user["password_hash"]):
        return None
    return user


def login_user(request: Request, user: dict) -> None:
    request.session["user_id"] = user["id"]
    request.session["username"] = user["username"]
    request.session["role"] = user["role"]


def logout_user(request: Request) -> None:
    request.session.clear()


def get_current_user(request: Request) -> "dict | None":
    if "user_id" not in request.session:
        return None
    return {
        "id": request.session["user_id"],
        "username": request.session["username"],
        "role": request.session["role"],
    }


def require_api_key(request: Request) -> None:
    """FastAPI dependency guarding /api/* (except /api/health). Checked
    against a single static token in .env rather than per-user credentials."""
    if not settings.API_KEY:
        raise HTTPException(status_code=503, detail="API access is not configured (set API_KEY in .env).")
    auth_header = request.headers.get("authorization", "")
    if not auth_header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token: set 'Authorization: Bearer <API_KEY>'.")
    token = auth_header[len("bearer "):].strip()
    if not secrets.compare_digest(token, settings.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key.")


class RateLimiter:
    """Token bucket per API client. In-memory, so each worker process keeps its own buckets: with N workers
    the effective limit is up to N times the setting. A shared store (e.g. Redis) would be needed for one
    global limit; that is out of scope for this prototype."""

    def __init__(self):
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, client: str, cost: float = 1.0) -> float | None:
        """Spend `cost` tokens; return None if allowed, else seconds until enough tokens exist."""
        rate = settings.API_RATE_LIMIT_PER_MINUTE / 60.0
        if rate <= 0:
            return None
        capacity = float(max(settings.API_RATE_BURST, cost))
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(client, (capacity, now))
            tokens = min(capacity, tokens + (now - last) * rate)
            if tokens >= cost:
                self._buckets[client] = (tokens - cost, now)
                return None
            self._buckets[client] = (tokens, now)
            return (cost - tokens) / rate


rate_limiter = RateLimiter()


def _client_key(request: Request) -> str:
    token = request.headers.get("authorization", "")
    ip = request.client.host if request.client else "unknown"
    return hashlib.sha256(f"{token}|{ip}".encode()).hexdigest()[:16]


def _enforce(request: Request, cost: float) -> None:
    wait = rate_limiter.take(_client_key(request), cost)
    if wait is not None:
        raise HTTPException(status_code=429, detail="Rate limit exceeded; retry later.",
                            headers={"Retry-After": str(max(1, math.ceil(wait)))})


def rate_limit(request: Request) -> None:
    """FastAPI dependency for single-request /api/* endpoints (runs after require_api_key)."""
    _enforce(request, 1.0)


def rate_limit_batch(request: Request) -> None:
    _enforce(request, float(settings.BATCH_RATE_COST))
