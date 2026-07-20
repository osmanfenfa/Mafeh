"""
Entrypoint: python run.py

Starts the FastAPI application with Uvicorn using host/port/reload settings
from the environment (see .env / app/config.py).
"""
import uvicorn

from app.config import settings

if __name__ == "__main__":
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.RELOAD)
