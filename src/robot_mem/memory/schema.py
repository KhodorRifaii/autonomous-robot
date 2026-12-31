"""Module 3 Pydantic contracts, SQLite + sqlite-vec DDL, and DB path hardening."""

from __future__ import annotations

import os
import platform
import stat
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from robot_mem.contracts import (
    FiniteFloat,
    ScenarioName,
    StrictInt,
    StrictStr,
    VerifierSignal,
)

_STRICT_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False)
_MACOS_ALLOWED_SYSTEM_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)
_BARE_TMP_DIRS: frozenset[Path] = frozenset({Path("/tmp"), Path("/private/tmp")})

PatchType = Literal["symbolic_prefix", "param_delta", "plan_and_param"]
FailureStage = Literal["precondition", "execution", "placement", "safety", "planning"]


class RecoveryPatch(BaseModel):
    """Structured symbolic-prefix and/or continuous parameter recovery patch."""

    model_config = _STRICT_CONFIG

    patch_id: StrictStr
    patch_type: PatchType
    symbolic_prefix: list[dict[str, Any]] = Field(default_factory=list)
    param_delta: dict[StrictStr, FiniteFloat] = Field(default_factory=dict)
    root_cause: StrictStr

    @field_validator("patch_id", "root_cause")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return value


class FailureDiagnosis(BaseModel):
    """REFLECT-style failure attribution and candidate recovery patch."""

    model_config = _STRICT_CONFIG

    failure_stage: FailureStage
    root_cause: StrictStr
    verifier_signal: VerifierSignal
    candidate_patch: RecoveryPatch


class EpisodeMemoryRecord(BaseModel):
    """Persisted episodic failure-recovery row stored in ``episodes`` + ``episode_vecs``."""

    model_config = _STRICT_CONFIG

    episode_id: StrictStr = Field(min_length=1)
    scenario: ScenarioName
    task_name: StrictStr
    instruction: StrictStr
    object_tags: list[StrictStr]
    failed_skill_name: StrictStr
    failed_skill_args: dict[str, Any] = Field(default_factory=dict)
    verifier_signal: VerifierSignal
    failure_stage: FailureStage
    root_cause: StrictStr
    recovery_patch: RecoveryPatch
    verified_success: bool
    uses: StrictInt = 1
    success_rate_on_reuse: FiniteFloat = 1.0
    created_at: StrictStr
    updated_at: StrictStr

    @field_validator("episode_id")
    @classmethod
    def _validate_episode_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("episode_id must not be empty or whitespace-only")
        return value

    @field_validator("object_tags")
    @classmethod
    def _normalize_object_tags(cls, tags: list[str]) -> list[str]:
        return sorted({t for t in tags if t})

    @field_validator("uses")
    @classmethod
    def _validate_uses(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"uses must be >= 1, got {value}")
        return value

    @field_validator("success_rate_on_reuse")
    @classmethod
    def _validate_success_rate(cls, value: float) -> float:
        if value < 0.0 or value > 1.0:
            raise ValueError(f"success_rate_on_reuse must be in [0.0, 1.0], got {value}")
        return value


class RetrievedPatch(BaseModel):
    """Ranked memory patch returned by the 3-stage MemoryRetriever."""

    model_config = _STRICT_CONFIG

    episode_id: StrictStr = Field(min_length=1)
    scenario: ScenarioName
    verifier_signal: VerifierSignal
    failed_skill_name: StrictStr
    root_cause: StrictStr
    recovery_patch: RecoveryPatch
    uses: StrictInt
    success_rate_on_reuse: FiniteFloat
    vec_sim: FiniteFloat
    object_overlap: FiniteFloat
    score: FiniteFloat

    @field_validator("episode_id")
    @classmethod
    def _validate_retrieved_episode_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("episode_id must not be empty or whitespace-only")
        return value


MEMORY_META_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS memory_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
)
"""


EPISODES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    scenario TEXT NOT NULL,
    task_name TEXT NOT NULL,
    instruction TEXT NOT NULL,
    object_tags_json TEXT NOT NULL,
    failed_skill_name TEXT NOT NULL,
    failed_skill_args_json TEXT NOT NULL,
    verifier_signal TEXT NOT NULL,
    failure_stage TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    recovery_patch_json TEXT NOT NULL,
    verified_success INTEGER NOT NULL CHECK (verified_success IN (0, 1)),
    uses INTEGER NOT NULL DEFAULT 1,
    success_rate_on_reuse REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

EPISODES_INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_episodes_verified_scenario ON episodes(verified_success, scenario)",
    "CREATE INDEX IF NOT EXISTS idx_episodes_verified_signal ON episodes(verified_success, verifier_signal)",
    "CREATE INDEX IF NOT EXISTS idx_episodes_verified_skill ON episodes(verified_success, failed_skill_name)",
)


def episode_vecs_table_sql(dim: int) -> str:
    """Build DDL for ``episode_vecs`` vec0 virtual table with validated integer dimension."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1 or dim > 4096:
        raise ValueError(f"Embedding dim must be an integer in [1, 4096], got {dim!r}")
    return (
        f"CREATE VIRTUAL TABLE IF NOT EXISTS episode_vecs USING vec0("
        f"episode_id TEXT PRIMARY KEY, "
        f"embedding float[{dim}] distance_metric=cosine)"
    )


def _check_parent_chain(parent_unres: Path) -> None:
    """Reject symlinked parent components except macOS /tmp, /var, /etc as non-final ancestors."""
    abs_parent = parent_unres if parent_unres.is_absolute() else (Path.cwd() / parent_unres)
    is_darwin = platform.system() == "Darwin"
    current = Path(abs_parent.anchor) if abs_parent.anchor else Path("/")
    parts = abs_parent.parts[1:] if abs_parent.anchor else abs_parent.parts

    for part in parts:
        current = current / part
        if current.is_symlink():
            if is_darwin and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS and current != abs_parent:
                continue
            raise ValueError(f"Refusing symlinked parent directory component: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"Parent path component is not a directory: {current}")


def _check_regular_unlinked_file(target: Path) -> None:
    """Reject symlinks, directories, special files, and hard links (st_nlink > 1)."""
    if target.is_symlink():
        raise ValueError(f"Refusing symlinked database file: {target}")
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlinked database file: {target}")
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Database path is an existing directory: {target}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing non-regular database file: {target}")
    if st.st_nlink > 1:
        raise ValueError(f"Refusing hard-linked database file (nlink={st.st_nlink}): {target}")


def validate_db_path(db_path: str | Path) -> Path:
    """Validate SQLite database path against traversal, bare /tmp, symlinks, and hard links."""
    if isinstance(db_path, bool) or not isinstance(db_path, (str, Path)):
        raise ValueError("db_path must be a string or pathlib.Path")
    raw = str(db_path).strip()
    if not raw or "\x00" in raw:
        raise ValueError("db_path must be a non-empty path without null bytes")
    if raw == ":memory:" or raw.lower().startswith("file:"):
        raise ValueError("db_path must be a local filesystem path (URI / :memory: not allowed)")

    path = Path(raw)
    if ".." in path.parts:
        raise ValueError("db_path must not contain parent-directory traversal ('..')")
    if not path.name or path.name.startswith("-"):
        raise ValueError("db_path filename must not be empty or start with '-'")

    abs_unres = path if path.is_absolute() else (Path.cwd() / path)
    if abs_unres in _BARE_TMP_DIRS or abs_unres.parent in _BARE_TMP_DIRS:
        raise ValueError(
            "Refusing bare /tmp or /private/tmp for memory.db; use a dedicated subdirectory"
        )

    _check_parent_chain(abs_unres.parent)
    if abs_unres.parent.resolve() in _BARE_TMP_DIRS:
        raise ValueError(
            "Refusing bare /tmp or /private/tmp for memory.db; use a dedicated subdirectory"
        )
    _check_regular_unlinked_file(abs_unres)

    resolved = abs_unres.resolve()
    if resolved in _BARE_TMP_DIRS or resolved.parent in _BARE_TMP_DIRS:
        raise ValueError(
            "Refusing bare /tmp or /private/tmp for memory.db; use a dedicated subdirectory"
        )
    _check_regular_unlinked_file(resolved)

    # Also refuse pre-planted symlinked, hard-linked, FIFO, or directory SQLite sidecar paths.
    for suffix in ("-journal", "-wal", "-shm"):
        sidecar = Path(f"{resolved}{suffix}")
        _check_regular_unlinked_file(sidecar)

    return resolved


def ensure_secure_db_file(db_path: str | Path) -> Path:
    """Validate, create parent directory, and pre-open ``db_path`` with O_NOFOLLOW & 0o600."""
    resolved = validate_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    _check_parent_chain(resolved.parent)
    _check_regular_unlinked_file(resolved)

    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(resolved), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(
                f"Refusing non-regular or hard-linked database file (nlink={st.st_nlink}): {resolved}"
            )
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
    finally:
        os.close(fd)
    return resolved
