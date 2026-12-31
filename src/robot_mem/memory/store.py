"""Single-file SQLite + sqlite-vec episodic memory store and deterministic text embedder."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import sqlite_vec
from pydantic import ValidationError

from robot_mem.memory.recovery import clamp_recovery_patch
from robot_mem.memory.schema import (
    EPISODES_INDEXES_SQL,
    EPISODES_TABLE_SQL,
    MEMORY_META_TABLE_SQL,
    EpisodeMemoryRecord,
    RecoveryPatch,
    _check_regular_unlinked_file,
    ensure_secure_db_file,
    episode_vecs_table_sql,
)

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_VEC_DIM_RE = re.compile(r"float\[(\d+)\]")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _safe_json_loads(raw: str) -> Any:
    try:
        return json.loads(raw, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError, TypeError) as exc:
        raise ValueError(f"Invalid JSON in memory.db: {exc}") from exc


@runtime_checkable
class TextEmbedder(Protocol):
    """Pluggable deterministic text embedder returning L2-normalized float32 vectors."""

    dim: int

    def embed(self, text: str) -> np.ndarray:
        """Embed ``text`` into a unit-norm 1D ``np.float32`` vector of shape ``(dim,)``."""
        ...


class HashingTextEmbedder:
    """Zero-cost deterministic offline embedder via BLAKE2b signed word + char n-gram hashing."""

    embedder_id: str = "hashing-blake2b-v1"

    def __init__(self, dim: int = 128) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 8 or dim > 4096:
            raise ValueError(f"dim must be an integer in [8, 4096], got {dim!r}")
        self.dim = dim

    def _accumulate(self, vec: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8", errors="replace"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def embed(self, text: str) -> np.ndarray:
        """Compute deterministic L2-normalized float32 embedding for ``text``."""
        if not isinstance(text, str):
            raise ValueError(f"Expected string to embed, got {type(text).__name__}")
        clean = text.encode("utf-8", errors="replace").decode("utf-8").lower().strip()
        vec = np.zeros(self.dim, dtype=np.float64)

        words = _TOKEN_RE.findall(clean)
        for w in words:
            self._accumulate(vec, f"w:{w}", 2.0)
            padded = f"<{w}>"
            for n in (3, 4, 5):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        self._accumulate(vec, f"c{n}:{padded[i : i + n]}", 0.5)

        for i in range(len(words) - 1):
            self._accumulate(vec, f"bg:{words[i]}_{words[i + 1]}", 1.5)

        norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm < 1e-12:
            out = np.zeros(self.dim, dtype=np.float32)
            out[0] = 1.0
            return out
        return (vec / norm).astype(np.float32)


def build_embedding_text(
    *,
    scenario: str,
    instruction: str,
    spatial_relations: Sequence[str] = (),
    verifier_signal: str | None = None,
) -> str:
    """Canonical query/document string embedded into ``episode_vecs``."""
    rels = ",".join(sorted({r for r in spatial_relations if r}))
    sig = verifier_signal or "proactive"
    return f"{scenario} | {instruction} | {rels} | {sig}"


class EpisodicMemoryStore:
    """Single-file ``0o600`` SQLite + ``sqlite-vec`` episodic failure-recovery store."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.embedder: TextEmbedder = embedder or HashingTextEmbedder(dim=128)
        self.db_path: Path = ensure_secure_db_file(db_path)
        self._closed = False

        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA journal_mode=DELETE")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA foreign_keys=ON")

            # Load ONLY the locked .venv sqlite_vec package, then disable extension loading immediately.
            self._conn.enable_load_extension(True)
            try:
                sqlite_vec.load(self._conn)
            finally:
                self._conn.enable_load_extension(False)

            row = self._conn.execute("SELECT vec_version()").fetchone()
            if row is None or not row[0]:
                raise RuntimeError("sqlite-vec failed to initialize (vec_version() empty)")
            self.vec_version: str = str(row[0])

            embedder_id = str(getattr(self.embedder, "embedder_id", type(self.embedder).__name__))
            expected_dim = self.embedder.dim
            if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim < 1 or expected_dim > 4096:
                raise ValueError(f"Embedding dim must be an integer in [1, 4096], got {expected_dim!r}")

            with self._conn:
                self._conn.execute(MEMORY_META_TABLE_SQL)
                meta_rows = {
                    str(r["key"]): str(r["value"])
                    for r in self._conn.execute("SELECT key, value FROM memory_meta").fetchall()
                }
                if "embedding_dim" in meta_rows:
                    stored_dim = int(meta_rows["embedding_dim"])
                    if stored_dim != expected_dim:
                        raise ValueError(
                            f"Embedder dimension mismatch for {self.db_path}: "
                            f"DB has embedding_dim={stored_dim}, embedder has dim={expected_dim}"
                        )
                else:
                    vec_schema_row = self._conn.execute(
                        "SELECT sql FROM sqlite_master WHERE type='table' AND name='episode_vecs'"
                    ).fetchone()
                    if vec_schema_row is not None and vec_schema_row[0]:
                        m = _VEC_DIM_RE.search(str(vec_schema_row[0]))
                        if m is not None and int(m.group(1)) != expected_dim:
                            raise ValueError(
                                f"Embedder dimension mismatch for {self.db_path}: "
                                f"episode_vecs has dim={int(m.group(1))}, embedder has dim={expected_dim}"
                            )
                if "embedder_id" in meta_rows and meta_rows["embedder_id"] != embedder_id:
                    raise ValueError(
                        f"Embedder ID mismatch for {self.db_path}: "
                        f"DB has embedder_id={meta_rows['embedder_id']!r}, got {embedder_id!r}"
                    )

                self._conn.execute(
                    "INSERT OR IGNORE INTO memory_meta (key, value) VALUES (?, ?)",
                    ("embedding_dim", str(expected_dim)),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO memory_meta (key, value) VALUES (?, ?)",
                    ("embedder_id", embedder_id),
                )
                self._conn.execute(EPISODES_TABLE_SQL)
                self._conn.execute(episode_vecs_table_sql(expected_dim))
                for idx_sql in EPISODES_INDEXES_SQL:
                    self._conn.execute(idx_sql)

            _check_regular_unlinked_file(self.db_path)
            os.chmod(self.db_path, 0o600)
        except Exception:
            self._conn.close()
            self._closed = True
            raise

    def _require_open(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("EpisodicMemoryStore is closed")
        return self._conn

    def _validate_vector(self, vec: np.ndarray) -> bytes:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.embedder.dim:
            raise ValueError(
                f"Expected 1D embedding of length {self.embedder.dim}, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Embedding vector must contain finite float32 values only")
        return arr.tobytes()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> EpisodeMemoryRecord:
        patch_dict = _safe_json_loads(row["recovery_patch_json"])
        patch = clamp_recovery_patch(RecoveryPatch.model_validate(patch_dict))
        raw_verified = row["verified_success"]
        if isinstance(raw_verified, bool) or raw_verified not in (0, 1):
            raise ValueError(f"Invalid verified_success value in memory.db: {raw_verified!r}")
        return EpisodeMemoryRecord(
            episode_id=row["episode_id"],
            scenario=row["scenario"],
            task_name=row["task_name"],
            instruction=row["instruction"],
            object_tags=_safe_json_loads(row["object_tags_json"]),
            failed_skill_name=row["failed_skill_name"],
            failed_skill_args=_safe_json_loads(row["failed_skill_args_json"]),
            verifier_signal=row["verifier_signal"],
            failure_stage=row["failure_stage"],
            root_cause=row["root_cause"],
            recovery_patch=patch,
            verified_success=(raw_verified == 1),
            uses=int(row["uses"]),
            success_rate_on_reuse=float(row["success_rate_on_reuse"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def upsert_episode(
        self,
        record: EpisodeMemoryRecord,
        *,
        spatial_relations: Sequence[str] = (),
    ) -> str:
        """Persist or update one verified episode row + its ``episode_vecs`` vector atomically.

        Enforces the verified-only consolidation invariant: raises ``ValueError`` if
        ``record.verified_success`` is not strictly ``True``. Preserves existing ``uses``
        and ``success_rate_on_reuse`` when re-upserting an existing ``episode_id``.
        """
        conn = self._require_open()
        if record.verified_success is not True:
            raise ValueError(
                f"Refusing to persist unverified episode {record.episode_id!r} into memory.db; "
                "only verified_success=True episodes may be consolidated."
            )
        if not isinstance(record.episode_id, str) or not record.episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        safe_patch = clamp_recovery_patch(record.recovery_patch)
        safe_record = record.model_copy(update={"recovery_patch": safe_patch})

        embed_text = build_embedding_text(
            scenario=safe_record.scenario,
            instruction=safe_record.instruction,
            spatial_relations=spatial_relations,
            verifier_signal=safe_record.verifier_signal,
        )
        vec_bytes = self._validate_vector(self.embedder.embed(embed_text))

        tags_json = json.dumps(sorted(set(safe_record.object_tags)), separators=(",", ":"), allow_nan=False)
        args_json = json.dumps(safe_record.failed_skill_args, separators=(",", ":"), allow_nan=False)
        patch_json = safe_patch.model_dump_json()

        with conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, scenario, task_name, instruction, object_tags_json,
                    failed_skill_name, failed_skill_args_json, verifier_signal,
                    failure_stage, root_cause, recovery_patch_json, verified_success,
                    uses, success_rate_on_reuse, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    scenario = excluded.scenario,
                    task_name = excluded.task_name,
                    instruction = excluded.instruction,
                    object_tags_json = excluded.object_tags_json,
                    failed_skill_name = excluded.failed_skill_name,
                    failed_skill_args_json = excluded.failed_skill_args_json,
                    verifier_signal = excluded.verifier_signal,
                    failure_stage = excluded.failure_stage,
                    root_cause = excluded.root_cause,
                    recovery_patch_json = excluded.recovery_patch_json,
                    verified_success = excluded.verified_success,
                    updated_at = excluded.updated_at
                """,
                (
                    safe_record.episode_id,
                    safe_record.scenario,
                    safe_record.task_name,
                    safe_record.instruction,
                    tags_json,
                    safe_record.failed_skill_name,
                    args_json,
                    safe_record.verifier_signal,
                    safe_record.failure_stage,
                    safe_record.root_cause,
                    patch_json,
                    1 if safe_record.verified_success else 0,
                    int(safe_record.uses),
                    float(safe_record.success_rate_on_reuse),
                    safe_record.created_at,
                    safe_record.updated_at,
                ),
            )
            conn.execute("DELETE FROM episode_vecs WHERE episode_id = ?", (safe_record.episode_id,))
            conn.execute(
                "INSERT INTO episode_vecs (episode_id, embedding) VALUES (?, ?)",
                (safe_record.episode_id, vec_bytes),
            )

        return safe_record.episode_id

    def get_episode(self, episode_id: str) -> EpisodeMemoryRecord | None:
        """Fetch a single episode record by primary key."""
        conn = self._require_open()
        row = conn.execute(
            "SELECT * FROM episodes WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def count_episodes(self, *, verified_only: bool = False) -> int:
        """Count persisted episodes (optionally restricted to ``verified_success = 1``)."""
        conn = self._require_open()
        if verified_only:
            row = conn.execute("SELECT COUNT(*) FROM episodes WHERE verified_success = 1").fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()
        return int(row[0]) if row is not None else 0

    def list_verified_candidates(
        self,
        *,
        scenario: str | None = None,
        object_tags: Sequence[str] = (),
        skill_name: str | None = None,
        verifier_signal: str | None = None,
    ) -> list[EpisodeMemoryRecord]:
        """Stage-1 parameterized SQL symbolic filter over ``verified_success = 1`` rows.

        When ``verifier_signal`` is supplied, filters to exact ``verifier_signal`` first,
        falling back to the broader symbolic match only if exact matching returns 0 rows.
        """
        conn = self._require_open()
        clean_tags = sorted({t for t in object_tags if isinstance(t, str) and t})

        def _query(*, require_signal: bool) -> list[sqlite3.Row]:
            clauses: list[str] = ["verified_success = 1"]
            params: list[Any] = []

            if require_signal and verifier_signal is not None:
                clauses.append("verifier_signal = ?")
                params.append(verifier_signal)

            or_parts: list[str] = []
            if scenario is not None:
                or_parts.append("scenario = ?")
                params.append(scenario)
            if skill_name is not None:
                or_parts.append("failed_skill_name = ?")
                params.append(skill_name)
            if clean_tags:
                placeholders = ",".join("?" for _ in clean_tags)
                or_parts.append(
                    f"EXISTS (SELECT 1 FROM json_each(episodes.object_tags_json) "
                    f"WHERE json_each.value IN ({placeholders}))"
                )
                params.extend(clean_tags)

            if or_parts:
                clauses.append("(" + " OR ".join(or_parts) + ")")

            sql = "SELECT * FROM episodes WHERE " + " AND ".join(clauses) + " ORDER BY episode_id ASC"
            return list(conn.execute(sql, tuple(params)).fetchall())

        def _parse_rows(rows: Sequence[sqlite3.Row]) -> list[EpisodeMemoryRecord]:
            parsed: list[EpisodeMemoryRecord] = []
            for r in rows:
                try:
                    parsed.append(self._row_to_record(r))
                except (ValueError, ValidationError, TypeError, OverflowError) as exc:
                    logger.warning(
                        "Skipping corrupt or unclampable episode row %r: %s",
                        r["episode_id"] if "episode_id" in r.keys() else "<unknown>",
                        exc,
                    )
            return parsed

        if verifier_signal is not None:
            exact_rows = _query(require_signal=True)
            if exact_rows:
                exact_parsed = _parse_rows(exact_rows)
                if exact_parsed:
                    return exact_parsed
        broad_rows = _query(require_signal=False)
        return _parse_rows(broad_rows)

    def query_vector_distances(
        self,
        query_vec: np.ndarray,
        candidate_ids: Sequence[str],
    ) -> dict[str, float]:
        """Stage-2 parameterized ``sqlite-vec`` cosine distance over Stage-1 candidates."""
        conn = self._require_open()
        unique_ids = list(dict.fromkeys(candidate_ids))
        if not unique_ids:
            return {}

        vec_bytes = self._validate_vector(query_vec)
        out: dict[str, float] = {}
        chunk_size = 500
        for start in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            sql = (
                "SELECT episode_id, vec_distance_cosine(embedding, ?) AS distance "
                f"FROM episode_vecs WHERE episode_id IN ({placeholders}) "
                "ORDER BY distance ASC"
            )
            params: list[Any] = [vec_bytes, *chunk]
            rows = conn.execute(sql, tuple(params)).fetchall()
            for row in rows:
                out[str(row["episode_id"])] = float(row["distance"])
        return out

    def record_reuse_outcome(
        self,
        episode_id: str,
        *,
        succeeded: bool,
    ) -> EpisodeMemoryRecord | None:
        """Update ``uses`` and ``success_rate_on_reuse`` (with utility decay on reuse failure)."""
        conn = self._require_open()
        row = conn.execute(
            "SELECT uses, success_rate_on_reuse FROM episodes WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        if row is None:
            return None

        old_uses = max(1, int(row["uses"]))
        old_rate = min(1.0, max(0.0, float(row["success_rate_on_reuse"])))
        new_uses = old_uses + 1
        prior_successes = old_rate * old_uses

        if succeeded:
            new_rate = min(1.0, (prior_successes + 1.0) / float(new_uses))
        else:
            # Empirical update plus 15% utility decay penalty so failing patches lose rank cleanly.
            new_rate = max(0.0, (prior_successes / float(new_uses)) * 0.85)

        now_iso = datetime.now(timezone.utc).isoformat()
        with conn:
            conn.execute(
                """
                UPDATE episodes
                SET uses = ?, success_rate_on_reuse = ?, updated_at = ?
                WHERE episode_id = ?
                """,
                (new_uses, round(new_rate, 6), now_iso, episode_id),
            )
        return self.get_episode(episode_id)

    def close(self) -> None:
        """Close the SQLite connection cleanly (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._conn.close()

    def __enter__(self) -> EpisodicMemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
