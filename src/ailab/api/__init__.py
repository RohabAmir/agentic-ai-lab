"""HTTP service for the lab (``pip install -e ".[api]"``)."""

from .app import Settings, create_app

__all__ = ["Settings", "create_app"]
