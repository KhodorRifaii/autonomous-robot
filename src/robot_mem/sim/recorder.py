"""Headless MP4 rollout recorder backed by imageio + imageio-ffmpeg."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio
import numpy as np

from robot_mem.contracts import RobotEnvAdapter


class RolloutRecorder:
    """Captures RGB frames from a RobotEnvAdapter and writes playable H.264 MP4."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        fps: int = 20,
        camera: str = "agentview",
        capture_every: int = 2,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if capture_every <= 0:
            raise ValueError("capture_every must be positive")
        self.output_path = Path(output_path)
        self.fps = int(fps)
        self.camera = str(camera)
        self.capture_every = int(capture_every)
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
