"""ASGI entry point used by auto-deploy's native FastAPI launcher."""
from backend.main import app

__all__ = ["app"]
