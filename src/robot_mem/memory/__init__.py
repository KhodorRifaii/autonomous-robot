"""Module 3: sqlite-vec episodic failure-recovery memory, 3-stage retriever, and REFLECT recovery."""

from robot_mem.memory.recovery import (
    FailureDiagnostician,
    PendingConsolidation,
    clamp_recovery_patch,
    consolidate_pending_patches,
    skill_applied_patch,
)
from robot_mem.memory.retriever import (
    MemoryRetriever,
    estimate_tokens,
    extract_spatial_relations,
    format_patches_for_prompt,
)
from robot_mem.memory.schema import (
    EPISODES_INDEXES_SQL,
    EPISODES_TABLE_SQL,
    MEMORY_META_TABLE_SQL,
    EpisodeMemoryRecord,
    FailureDiagnosis,
    FailureStage,
    PatchType,
    RecoveryPatch,
    RetrievedPatch,
    ensure_secure_db_file,
    episode_vecs_table_sql,
    validate_db_path,
)
from robot_mem.memory.store import (
    EpisodicMemoryStore,
    HashingTextEmbedder,
    TextEmbedder,
    build_embedding_text,
)

__all__ = [
    "EPISODES_INDEXES_SQL",
    "EPISODES_TABLE_SQL",
    "EpisodeMemoryRecord",
    "EpisodicMemoryStore",
    "FailureDiagnosis",
    "FailureDiagnostician",
    "FailureStage",
    "HashingTextEmbedder",
    "MEMORY_META_TABLE_SQL",
    "MemoryRetriever",
    "PatchType",
    "PendingConsolidation",
    "RecoveryPatch",
    "RetrievedPatch",
    "TextEmbedder",
    "build_embedding_text",
    "clamp_recovery_patch",
    "consolidate_pending_patches",
    "ensure_secure_db_file",
    "episode_vecs_table_sql",
    "estimate_tokens",
    "extract_spatial_relations",
    "format_patches_for_prompt",
    "skill_applied_patch",
    "validate_db_path",
]
