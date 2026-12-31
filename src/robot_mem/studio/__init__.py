"""Mission Control Studio FastAPI + WebSocket backend."""

from __future__ import annotations

from robot_mem.studio.server import create_studio_app

__all__ = ["create_studio_app"]
