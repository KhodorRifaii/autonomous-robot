"""Headless MP4 rollout recorder backed by imageio + imageio-ffmpeg.

Enforces parent/target symlink and hard-link rejection (matching ``cli.py``'s
macOS system-symlink allowance for ``/tmp``, ``/var``, ``/etc``) and writes
atomically via a private ``0o700`` sibling staging directory + ``0o600`` temp
MP4 + ``os.replace``.
"""

from __future__ import annotations

import os
import platform
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any

import imageio
import numpy as np

from robot_mem.contracts import RobotEnvAdapter

_MACOS_ALLOWED_SYSTEM_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)
_BARE_TMP_DIRS: frozenset[Path] = frozenset({Path("/tmp"), Path("/private/tmp")})


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer (booleans are not allowed)")
    return value


def _check_parent_chain_no_unsafe_symlinks(parent: Path) -> None:
    """Reject symlinked parent components except macOS /tmp, /var, /etc."""
    abs_parent = parent if parent.is_absolute() else (Path.cwd() / parent)
    is_darwin = platform.system() == "Darwin"
    current = Path(abs_parent.anchor) if abs_parent.anchor else Path("/")
    parts = abs_parent.parts[1:] if abs_parent.anchor else abs_parent.parts
    for part in parts:
        current = current / part
        if current.is_symlink():
            if is_darwin and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS:
                continue
            raise ValueError(f"Refusing symlinked parent directory component: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"Parent path component is not a directory: {current}")


def _check_target_not_symlink_or_hardlink(target: Path) -> None:
    """Reject symlinked, directory, non-regular, or hard-linked target files."""
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked output file: {target}")
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing to overwrite symlinked output file: {target}")
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Output file path is an existing directory: {target}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing non-regular output file: {target}")
    if st.st_nlink > 1:
        raise ValueError(
            f"Refusing hard-linked output file (nlink={st.st_nlink}): {target}"
        )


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
        root_path = Path(raw_root)
        if ".." in root_path.parts:
            raise ValueError("root_dir must not contain parent-directory traversal ('..')")
        _check_parent_chain_no_unsafe_symlinks(root_path)
        resolved_root = root_path.resolve()
        if resolved_root in _BARE_TMP_DIRS:
            raise ValueError(
                "Refusing bare /tmp as root_dir; specify a dedicated subdirectory such as /tmp/robot_run"
            )
        candidate_unres = path if path.is_absolute() else (resolved_root / path)
        _check_parent_chain_no_unsafe_symlinks(candidate_unres.parent)
        _check_target_not_symlink_or_hardlink(candidate_unres)
        candidate = candidate_unres.resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"output_path '{candidate}' escapes allowed root_dir '{resolved_root}'"
            ) from exc
        if candidate == resolved_root:
            raise ValueError("output_path must point to a file inside root_dir")
        if candidate.parent in _BARE_TMP_DIRS:
            raise ValueError(
                "Refusing bare /tmp as output directory; specify a dedicated subdirectory"
            )
        _check_target_not_symlink_or_hardlink(candidate)
        return candidate

    abs_unres = path if path.is_absolute() else (Path.cwd() / path)
    _check_parent_chain_no_unsafe_symlinks(abs_unres.parent)
    if abs_unres.parent.resolve() in _BARE_TMP_DIRS:
        raise ValueError(
            "Refusing bare /tmp as output directory; specify a dedicated subdirectory"
        )
    _check_target_not_symlink_or_hardlink(abs_unres)
    return abs_unres


class RolloutRecorder:
    """Captures RGB frames from a RobotEnvAdapter and writes playable H.264 MP4 atomically."""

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
        self._staging_dir: Path | None = None
        self._tmp_path: Path | None = None
        self._closed = False
        self._failed = False
        self.frame_count = 0

    def _cleanup_staging(self) -> None:
        """Remove private staging temp file and directory safely (idempotent)."""
        if self._tmp_path is not None:
            try:
                self._tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            finally:
                self._tmp_path = None
        if self._staging_dir is not None:
            try:
                shutil.rmtree(self._staging_dir, ignore_errors=True)
            finally:
                self._staging_dir = None

    def _ensure_writer(self) -> Any:
        if self._closed:
            raise RuntimeError("RolloutRecorder is already closed")
        if self._writer is None:
            _check_parent_chain_no_unsafe_symlinks(self.output_path.parent)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            _check_parent_chain_no_unsafe_symlinks(self.output_path.parent)
            _check_target_not_symlink_or_hardlink(self.output_path)

            # Create a private 0o700 sibling directory on the same filesystem so no
            # other local user/process can swap the temp MP4 before ffmpeg opens it.
            staging_dir = Path(
                tempfile.mkdtemp(prefix=".rollout_stage_", dir=str(self.output_path.parent))
            )
            os.chmod(staging_dir, 0o700)
            self._staging_dir = staging_dir
            fd, tmp_name = tempfile.mkstemp(
                prefix="recording_", suffix=".mp4", dir=str(staging_dir)
            )
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
            self._tmp_path = Path(tmp_name)

            try:
                self._writer = imageio.get_writer(
                    str(self._tmp_path),
                    fps=self.fps,
                    codec="libx264",
                    format="FFMPEG",
                    macro_block_size=1,
                )
            except Exception:
                self._failed = True
                self._cleanup_staging()
                raise
        return self._writer

    def add_frame(self, frame: np.ndarray) -> None:
        """Append one upright (H, W, 3) uint8 RGB frame to the staged MP4 stream."""
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                f"Expected RGB uint8 frame of shape (H, W, 3), got {arr.shape} {arr.dtype}"
            )
        writer = self._ensure_writer()
        try:
            writer.append_data(np.ascontiguousarray(arr))
        except Exception:
            self._failed = True
            raise
        self.frame_count += 1

    def capture(self, adapter: RobotEnvAdapter) -> None:
        """Render one RGB frame from ``adapter`` and append it to the MP4."""
        frame = adapter.render_rgb(camera=self.camera)
        self.add_frame(frame)

    def close(self) -> None:
        """Flush writer and atomically commit MP4 via os.replace (idempotent)."""
        if self._closed:
            return
        self._closed = True
        close_error: Exception | None = None

        if self._writer is not None:
            try:
                self._writer.close()
            except Exception as exc:
                self._failed = True
                close_error = exc
            finally:
                self._writer = None

        try:
            if not self._failed and self.frame_count > 0 and self._tmp_path is not None:
                _check_parent_chain_no_unsafe_symlinks(self.output_path.parent)
                _check_target_not_symlink_or_hardlink(self.output_path)
                st = os.lstat(self._tmp_path)
                if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
                    raise ValueError(
                        f"Staged MP4 temp file is non-regular or hard-linked: {self._tmp_path}"
                    )
                os.chmod(self._tmp_path, 0o600)
                os.replace(str(self._tmp_path), str(self.output_path))
                self._tmp_path = None
        finally:
            self._cleanup_staging()

        if close_error is not None:
            raise close_error

    def __enter__(self) -> RolloutRecorder:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None:
            self._failed = True
        self.close()
