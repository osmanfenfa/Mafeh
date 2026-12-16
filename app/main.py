"""FastAPI application setup and stable ASGI entrypoint."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app import auth, database
from app.config import settings

logger = logging.getLogger("fraud_platform")
app = FastAPI(title=settings.APP_NAME)
app.add_middleware(SessionMiddleware, secret_key=settings.SECRET_KEY, max_age=settings.SESSION_MAX_AGE_SECONDS)


def _body_limit(path: str) -> int | None:
    if path == "/api/predict":
        return settings.MAX_JSON_BYTES
    if path == "/api/predict/batch":
        return settings.MAX_BATCH_BYTES + 64 * 1024  # multipart framing overhead
    return None


@app.middleware("http")
async def reject_oversized_bodies(request: Request, call_next):
    """Refuse a declared-oversized API body before any of it is read (413). Bodies sent without
    Content-Length are bounded again while being read (see _read_json_body and the batch upload)."""
    limit = _body_limit(request.url.path)
    declared = request.headers.get("content-length")
    if limit is not None and declared:
        try:
            too_big = int(declared) > limit
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)
        if too_big:
            return JSONResponse({"detail": f"Request body exceeds the {limit}-byte limit."}, status_code=413)
    return await call_next(request)


app.mount("/static", StaticFiles(directory=str(settings.STATIC_DIR)), name="static")


@app.on_event("startup")
def on_startup() -> None:
    if settings.SECRET_KEY_WAS_GENERATED:
        logger.warning(
            "SECRET_KEY not set in .env -- a random one was generated, so every "
            "restart will log everyone out. Set SECRET_KEY for stable sessions."
        )
    try:
        database.init_db()
        if settings.ADMIN_USERNAME and settings.ADMIN_PASSWORD and not database.list_users():
            database.create_user(settings.ADMIN_USERNAME, auth.hash_password(settings.ADMIN_PASSWORD), "admin")
            logger.info("Bootstrapped initial admin user '%s' from .env.", settings.ADMIN_USERNAME)
    except database.DatabaseUnavailableError as exc:
        logger.warning("Database unavailable at startup -- prediction history AND login are disabled: %s", exc)


from app.web_routes import _validate_and_build_input, router as web_router  # noqa: E402  (re-exported for tests)
from app.api_routes import router as api_router  # noqa: E402
from app.customer_routes import router as customer_router  # noqa: E402

app.include_router(customer_router)
app.include_router(web_router)
app.include_router(api_router)
