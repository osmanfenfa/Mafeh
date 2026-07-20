"""
Authentication for the fraud detection platform:

- Browser session login for human users, with two roles: "admin" can view
  everything and submit predictions; "viewer" is read-only (can see
  /results and /dashboard but not submit via /predict). Sessions are a
  signed cookie (Starlette's SessionMiddleware, wired up in app/main.py).

- A static bearer token for machine-to-machine calls to /api/* (see
  require_api_key) -- a browser session cookie doesn't make sense for a
  server-to-server integration, so this is a separate, simpler mechanism.

Deliberately no user-management web UI: creating a privilege-bearing
account over HTTP is its own attack surface. Accounts are created with the
`manage_users.py` CLI, or bootstrapped once from ADMIN_USERNAME/
ADMIN_PASSWORD in .env (see app/main.py's startup handler).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets

from fastapi import HTTPException, Request

from app import database
from app.config import settings

ROLES = ("viewer", "admin")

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
    against a single static token in .env rather than per-user credentials
    -- appropriate for one trusted backend system integrating with this
    service; extend to per-partner keys in the `users`-style DB table if
    multiple external systems need independent, revocable access."""
    if not settings.API_KEY:
        raise HTTPException(status_code=503, detail="API access is not configured (set API_KEY in .env).")
    auth_header = request.headers.get("authorization", "")
    if not auth_header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token: set 'Authorization: Bearer <API_KEY>'.")
    token = auth_header[len("bearer "):].strip()
    if not secrets.compare_digest(token, settings.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key.")
