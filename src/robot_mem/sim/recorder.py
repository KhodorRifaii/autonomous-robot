"""Headless MP4 rollout recorder backed by imageio + imageio-ffmpeg."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio
import numpy as np

from robot_mem.contracts import RobotEnvAdapter


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer (booleans are not allowed)")
    return value


def _validate_output_path(output_path: str | Path, root_dir: str | Path | None) -> Path:
    if isinstance(output_path, bool) or not isinstance(output_path, (str, Path)):
        raise ValueError("output_path must be a string or pathlib.Path")
    raw = str(output_path)
    if not raw or "\x00" in raw:
        raise ValueError("output_path must be a non-empty path without null bytes")

    path = Path(raw)
    if ".." in path.parts:
        raise ValueError("output_path must not contain parent-directory traversal ('..')")
    if not path.name or path.name.startswith("-"):
        raise ValueError("output_path filename must not be empty or start with '-'")
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"output_path must end with '.mp4', got {path.suffix!r}")

    if root_dir is not None:
        if isinstance(root_dir, bool) or not isinstance(root_dir, (str, Path)):
            raise ValueError("root_dir must be a string or pathlib.Path")
        raw_root = str(root_dir)
        if not raw_root or "\x00" in raw_root:
            raise ValueError("root_dir must be a non-empty path without null bytes")
        resolved_root = Path(raw_root).resolve()
        candidate = path.resolve() if path.is_absolute() else (resolved_root / path).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"output_path '{candidate}' escapes allowed root_dir '{resolved_root}'"
            ) from exc
        if candidate == resolved_root:
            raise ValueError("output_path must point to a file inside root_dir")
        return candidate

    return path


class RolloutRecorder:
    """Captures RGB frames from a RobotEnvAdapter and writes playable H.264 MP4."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        fps: int = 20,
        camera: str = "agentview",
        capture_every: int = 2,
        root_dir: str | Path | None = None,
    ) -> None:
        self.fps = _validate_positive_int("fps", fps)
        self.capture_every = _validate_positive_int("capture_every", capture_every)
        if not isinstance(camera, str) or not camera or "\x00" in camera:
            raise ValueError("camera must be a non-empty string without null bytes")
        self.camera = camera
        self.output_path = _validate_output_path(output_path, root_dir)
        self._writer: Any | None = None
        self._closed = False
        self.frame_count = 0

    def _ensure_writer(self) -> Any:
        if self._closed:
            raise RuntimeError("RolloutRecorder is already closed")
        if self._writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = imageio.get_writer(
                str(self.output_path),
                fps=self.fps,
                codec="libx264",
                format="FFMPEG",
                macro_block_size=1,
            )
        return self._writer

    def add_frame(self, frame: np.ndarray) -> None:
        """Append one upright (H, W, 3) uint8 RGB frame to the MP4 stream."""
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                f"Expected RGB uint8 frame of shape (H, W, 3), got {arr.shape} {arr.dtype}"
            )
        writer = self._ensure_writer()
        writer.append_data(np.ascontiguousarray(arr))
        self.frame_count += 1

    def capture(self, adapter: RobotEnvAdapter) -> None:
        """Render one RGB frame from ``adapter`` and append it to the MP4."""
        frame = adapter.render_rgb(camera=self.camera)
        self.add_frame(frame)

    def close(self) -> None:
        """Flush and close the underlying ffmpeg writer (idempotent)."""
        if self._writer is not None:
            try:
                self._writer.close()
            finally:
                self._writer = None
        self._closed = True

    def __enter__(self) -> RolloutRecorder:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
