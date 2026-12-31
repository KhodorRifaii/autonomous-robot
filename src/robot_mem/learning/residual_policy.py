"""Module 4 Bounded Residual RL trainer (PPO/SAC via SB3) and hardened adapter.

Trains a bounded residual parameter refinement policy over Tarek's
``ResidualSkillEnv`` using Stable-Baselines3 (``PPO`` or ``SAC``) with strict
disjoint train/eval seed separation and atomic ``0o600`` bundle persistence.

Security boundary:
- Observation normalization statistics (``obs_mean``, ``obs_var``, ``clip_obs``,
  ``epsilon``) are serialized as plain finite JSON floats in ``manifest.json``
  instead of ``VecNormalize.save()`` / ``.pkl`` files, eliminating pickle RCE
  from normalization stats.
- SB3 ``.zip`` checkpoints still use PyTorch/pickle internals when loaded via
  ``PPO.load`` / ``SAC.load``. Therefore ``ResidualPolicyAdapter.load()`` MUST
  ONLY be used on local/trusted policy bundles, and always enforces full path
  hardening, strict manifest schema/dimension validation, and SHA-256 digest
  verification on the exact file descriptor bytes BEFORE calling SB3 ``load()``.
- All policy outputs are bounded 6-D parameter deltas refined strictly through
  ``apply_residual_to_skill_call`` + ``SafetyGate`` (0 raw torques / ``ctrl``).
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import numbers
import os
import platform
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnasium
import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robot_mem.contracts import (
    RESIDUAL_ACTION_DIM,
    RESIDUAL_ENV_SCHEMA_VERSION,
    RESIDUAL_OBS_DIM,
    FiniteFloat,
    PerturbationConfig,
    ScenarioName,
    SceneState,
    SkillCall,
    StrictInt,
    StrictStr,
)
from robot_mem.sim.residual_env import (
    ResidualSkillEnv,
    action_to_param_deltas,
    apply_residual_to_skill_call,
    extract_residual_obs,
)
from robot_mem.sim.safety import FORBIDDEN_RAW_KEYS, SafetyGate

DEFAULT_RESIDUAL_SCENARIOS: tuple[ScenarioName, ...] = (
    "blocking_obstacle",
    "slippery_grasp",
    "mid_reach_nudge",
    "swapped_layout",
)

_MACOS_ALLOWED_SYSTEM_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)
_BARE_TMP_DIRS: frozenset[Path] = frozenset({Path("/tmp"), Path("/private/tmp")})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_MODEL_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.zip$")
_DEVICE_RE = re.compile(r"^(?:auto|cpu|mps|xpu|cuda(?::\d+)?)$")
_MAX_MANIFEST_BYTES = 1_048_576  # 1 MiB
_MAX_MODEL_BYTES = 268_435_456  # 256 MiB
_SUPPORTED_ALGOS: frozenset[str] = frozenset({"ppo", "sac"})
_STRICT_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _validate_non_bool_int(value: Any, *, field_name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {out}")
    return out


def _validate_device(device: Any) -> str:
    if not isinstance(device, str):
        raise ValueError("device must be a non-empty string (e.g. 'cpu', 'auto', 'cuda')")
    if "\n" in device or "\r" in device or "\x00" in device:
        raise ValueError(f"Invalid device string: {device!r}")
    cleaned = device.strip()
    if not _DEVICE_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid device string {device!r}; expected one of auto, cpu, mps, xpu, cuda, or cuda:<index>"
        )
    return cleaned


def _validate_scenarios(scenarios: Sequence[ScenarioName]) -> tuple[ScenarioName, ...]:
    if (
        not isinstance(scenarios, Sequence)
        or isinstance(scenarios, (str, bytes, bytearray, memoryview))
        or len(scenarios) == 0
    ):
        raise ValueError("scenarios must be a non-empty sequence of ScenarioName strings")
    validated: list[ScenarioName] = []
    for item in scenarios:
        cfg = PerturbationConfig(scenario=item)
        if cfg.scenario not in validated:
            validated.append(cfg.scenario)
    return tuple(validated)


def _check_ancestor_chain(abs_target: Path, *, allow_final_macos_link: bool = False) -> None:
    """Reject symlinks and non-dir ancestors along ``abs_target``."""
    is_darwin = platform.system() == "Darwin"
    current = Path(abs_target.anchor) if abs_target.anchor else Path("/")
    parts = abs_target.parts[1:] if abs_target.anchor else abs_target.parts
    for idx, part in enumerate(parts):
        is_last = idx == len(parts) - 1
        current = current / part
        if current.is_symlink():
            if (
                is_darwin
                and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS
                and (not is_last or allow_final_macos_link)
            ):
                continue
            raise ValueError(f"Refusing symlinked path component: {current}")
        if not is_last and current.exists() and not current.is_dir():
            raise ValueError(f"Parent path component is not a directory: {current}")


def _validate_dir_path(
    raw_dir: str | Path,
    *,
    create: bool,
    root_dir: str | Path | None = None,
    label: str = "output_dir",
) -> Path:
    """Validate and canonicalize a directory path against traversal, symlinks, bare /tmp, and escapes."""
    if isinstance(raw_dir, bool) or not isinstance(raw_dir, (str, Path)):
        raise ValueError(f"{label} must be a string or pathlib.Path")
    raw = str(raw_dir).strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"{label} must be a non-empty path without null bytes")

    path = Path(raw)
    if ".." in path.parts:
        raise ValueError(f"{label} must not contain parent-directory traversal ('..')")
    if not path.name or path.name.startswith("-"):
        raise ValueError(f"{label} leaf name must not be empty or start with '-'")

    abs_unres = path if path.is_absolute() else (Path.cwd() / path)
    if abs_unres in _BARE_TMP_DIRS:
        raise ValueError(f"Refusing bare /tmp or /private/tmp for {label}; use a dedicated subdirectory")

    _check_ancestor_chain(abs_unres)

    resolved_root: Path | None = None
    if root_dir is not None:
        resolved_root = _validate_dir_path(root_dir, create=False, root_dir=None, label="root_dir")

    if abs_unres.exists() and not abs_unres.is_dir():
        raise ValueError(f"{label} exists and is not a directory: {abs_unres}")

    resolved_candidate = abs_unres.resolve()
    if resolved_candidate in _BARE_TMP_DIRS:
        raise ValueError(f"Refusing bare /tmp or /private/tmp for {label}; use a dedicated subdirectory")

    if resolved_root is not None:
        try:
            resolved_candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"{label} '{resolved_candidate}' escapes allowed root_dir '{resolved_root}'"
            ) from exc

    if create:
        abs_unres.mkdir(parents=True, exist_ok=True)
        _check_ancestor_chain(abs_unres)
        if abs_unres.is_symlink() or not abs_unres.is_dir():
            raise ValueError(f"{label} is not a real directory: {abs_unres}")
        resolved = abs_unres.resolve()
    else:
        try:
            st = os.lstat(abs_unres)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{label} does not exist: {abs_unres}") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"{label} must be an existing real directory: {abs_unres}")
        resolved = abs_unres.resolve()

    if resolved in _BARE_TMP_DIRS:
        raise ValueError(f"Refusing bare /tmp or /private/tmp for {label}; use a dedicated subdirectory")
    return resolved


def _check_writable_regular_file(target: Path, *, label: str) -> None:
    """Reject symlink, directory, non-regular, or hard-linked targets before writing."""
    if target.is_symlink():
        raise ValueError(f"Refusing symlinked {label}: {target}")
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlinked {label}: {target}")
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} path is a directory: {target}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing non-regular {label}: {target}")
    if st.st_nlink > 1:
        raise ValueError(f"Refusing hard-linked {label} (nlink={st.st_nlink}): {target}")


def _read_regular_file_bytes(
    file_path: Path,
    *,
    max_bytes: int,
    label: str,
) -> bytes:
    """Read a regular unlinked file atomically via O_NOFOLLOW + fstat (eliminates TOCTOU)."""
    if file_path.is_symlink():
        raise ValueError(f"Refusing symlinked {label}: {file_path}")
    try:
        lst = os.lstat(file_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing required {label}: {file_path}") from exc
    if stat.S_ISLNK(lst.st_mode):
        raise ValueError(f"Refusing symlinked {label}: {file_path}")
    if stat.S_ISDIR(lst.st_mode):
        raise ValueError(f"{label} path is a directory: {file_path}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Refusing non-regular {label}: {file_path}")
    if lst.st_nlink > 1:
        raise ValueError(f"Refusing hard-linked {label} (nlink={lst.st_nlink}): {file_path}")

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    fd = os.open(str(file_path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular {label}: {file_path}")
        if st.st_nlink > 1:
            raise ValueError(f"Refusing hard-linked {label} (nlink={st.st_nlink}): {file_path}")
        if st.st_size > max_bytes:
            raise ValueError(
                f"{label} size ({st.st_size} bytes) exceeds safety cap ({max_bytes} bytes)"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"{label} exceeded safety cap ({max_bytes} bytes) while reading")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class PolicyManifest(BaseModel):
    """Strict JSON manifest for a trained M4 residual RL policy bundle."""

    model_config = _STRICT_CONFIG

    algorithm: Literal["ppo", "sac"]
    env_schema_version: StrictStr
    obs_dim: StrictInt
    action_dim: StrictInt
    model_filename: StrictStr
    model_sha256: StrictStr
    normalize_obs: bool
    obs_mean: list[FiniteFloat]
    obs_var: list[FiniteFloat]
    clip_obs: FiniteFloat
    epsilon: FiniteFloat
    train_seed: StrictInt
    train_seed_start: StrictInt
    total_timesteps: StrictInt
    scenarios: list[ScenarioName]

    @model_validator(mode="after")
    def _validate_manifest_invariants(self) -> PolicyManifest:
        if self.obs_dim < 1:
            raise ValueError(f"obs_dim must be >= 1, got {self.obs_dim}")
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}")
        if self.total_timesteps < 1:
            raise ValueError(f"total_timesteps must be >= 1, got {self.total_timesteps}")
        if self.train_seed < 0:
            raise ValueError(f"train_seed must be >= 0, got {self.train_seed}")
        if self.train_seed_start < 0:
            raise ValueError(f"train_seed_start must be >= 0, got {self.train_seed_start}")
        if self.clip_obs <= 0.0:
            raise ValueError(f"clip_obs must be > 0.0, got {self.clip_obs}")
        if self.epsilon <= 0.0:
            raise ValueError(f"epsilon must be > 0.0, got {self.epsilon}")
        if not self.scenarios:
            raise ValueError("scenarios must be non-empty")
        if not _SHA256_RE.fullmatch(self.model_sha256):
            raise ValueError("model_sha256 must be a 64-character lowercase hex SHA-256 digest")
        if not _SAFE_MODEL_FILENAME_RE.fullmatch(self.model_filename):
            raise ValueError(
                f"Unsafe model_filename {self.model_filename!r}; must be a bare safe '.zip' filename"
            )
        if self.normalize_obs:
            if len(self.obs_mean) != self.obs_dim:
                raise ValueError(
                    f"obs_mean length ({len(self.obs_mean)}) must equal obs_dim ({self.obs_dim})"
                )
            if len(self.obs_var) != self.obs_dim:
                raise ValueError(
                    f"obs_var length ({len(self.obs_var)}) must equal obs_dim ({self.obs_dim})"
                )
        else:
            if len(self.obs_mean) not in (0, self.obs_dim):
                raise ValueError(
                    f"obs_mean length ({len(self.obs_mean)}) must be 0 or obs_dim ({self.obs_dim})"
                )
            if len(self.obs_var) not in (0, self.obs_dim):
                raise ValueError(
                    f"obs_var length ({len(self.obs_var)}) must be 0 or obs_dim ({self.obs_dim})"
                )
        if any(v < 0.0 for v in self.obs_var):
            raise ValueError("obs_var entries must all be non-negative")
        return self


@dataclass(frozen=True)
class PolicyBundleResult:
    """Artifacts and training summary returned by ``train_residual_policy``."""

    policy_dir: Path
    model_path: Path
    manifest_path: Path
    manifest: PolicyManifest
    train_wall_time_s: float
    device: str
    algorithm: Literal["ppo", "sac"]


class _DisjointSeedResidualWrapper(gymnasium.Wrapper[np.ndarray, np.ndarray, np.ndarray, np.ndarray]):
    """Enforce deterministic training seeds strictly >= ``train_seed_start`` on every reset."""

    def __init__(self, env: ResidualSkillEnv, *, train_seed_start: int) -> None:
        super().__init__(env)
        self._train_seed_start = int(train_seed_start)
        self._next_seed = int(train_seed_start)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            seed_int = _validate_non_bool_int(seed, field_name="seed", minimum=0)
            ep_seed = max(self._next_seed, self._train_seed_start + seed_int)
        else:
            ep_seed = self._next_seed
        self._next_seed = ep_seed + 1
        return self.env.reset(seed=ep_seed, options=options)


def _choose_ppo_batch_size(n_steps: int, max_batch: int = 64) -> int:
    """Choose the largest divisor of ``n_steps`` <= ``max_batch`` to prevent truncated minibatches."""
    limit = min(n_steps, max_batch)
    for cand in range(limit, 0, -1):
        if n_steps % cand == 0:
            return cand
    return n_steps


def train_residual_policy(
    output_dir: str | Path,
    *,
    algorithm: Literal["ppo", "sac"] = "ppo",
    device: str = "cpu",
    scenarios: Sequence[ScenarioName] = DEFAULT_RESIDUAL_SCENARIOS,
    total_timesteps: int = 512,
    seed: int = 1000,
    train_seed_start: int = 1000,
    normalize_obs: bool = True,
    root_dir: str | Path | None = None,
    max_steps: int = 8,
) -> PolicyBundleResult:
    """Train a bounded M4 residual RL policy over ``ResidualSkillEnv`` and save atomically.

    Saves ``model.zip`` and ``manifest.json`` with ``0o600`` permissions using a
    sibling ``0o700`` staging directory and atomic ``os.replace``. Observation
    normalization statistics are extracted as plain finite JSON lists so no
    ``VecNormalize`` ``.pkl`` file is ever saved or loaded.
    """
    if not isinstance(algorithm, str) or algorithm not in _SUPPORTED_ALGOS:
        raise ValueError(f"Unsupported algorithm {algorithm!r}; choose from {sorted(_SUPPORTED_ALGOS)}")
    if not isinstance(normalize_obs, bool):
        raise ValueError(f"normalize_obs must be a bool, got {type(normalize_obs).__name__}")

    clean_device = _validate_device(device)
    validated_scenarios = _validate_scenarios(scenarios)
    steps_budget = _validate_non_bool_int(total_timesteps, field_name="total_timesteps", minimum=1)
    train_seed = _validate_non_bool_int(seed, field_name="seed", minimum=0)
    seed_start = _validate_non_bool_int(train_seed_start, field_name="train_seed_start", minimum=0)
    ep_max_steps = _validate_non_bool_int(max_steps, field_name="max_steps", minimum=1)

    resolved_dir = _validate_dir_path(
        output_dir,
        create=True,
        root_dir=root_dir,
        label="output_dir",
    )

    model_filename = "model.zip"
    target_model = resolved_dir / model_filename
    target_manifest = resolved_dir / "manifest.json"
    _check_writable_regular_file(target_model, label="model.zip")
    _check_writable_regular_file(target_manifest, label="manifest.json")

    def _make_env() -> gymnasium.Env[np.ndarray, np.ndarray]:
        base = ResidualSkillEnv(
            scenarios=validated_scenarios,
            max_steps=ep_max_steps,
        )
        seeded = _DisjointSeedResidualWrapper(base, train_seed_start=seed_start)
        return Monitor(seeded)

    t0 = time.perf_counter()
    vec_env: DummyVecEnv | VecNormalize = DummyVecEnv([_make_env])
    norm_env: VecNormalize | None = None
    if normalize_obs:
        norm_env = VecNormalize(
            vec_env,
            training=True,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
        )
        train_env: DummyVecEnv | VecNormalize = norm_env
    else:
        train_env = vec_env

    try:
        if algorithm == "ppo":
            n_steps = min(256, max(8, steps_budget))
            batch_size = _choose_ppo_batch_size(n_steps, max_batch=64)
            model: PPO | SAC = PPO(
                "MlpPolicy",
                train_env,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=4,
                verbose=0,
                seed=train_seed,
                device=clean_device,
            )
        else:
            learning_starts = min(100, max(1, steps_budget // 2))
            batch_size = min(64, max(4, steps_budget // 2))
            buffer_size = max(10_000, steps_budget * 2)
            model = SAC(
                "MlpPolicy",
                train_env,
                learning_starts=learning_starts,
                batch_size=batch_size,
                buffer_size=buffer_size,
                train_freq=1,
                gradient_steps=1,
                verbose=0,
                seed=train_seed,
                device=clean_device,
            )

        model.learn(total_timesteps=steps_budget, progress_bar=False)
        wall_time_s = time.perf_counter() - t0

        if norm_env is not None:
            mean_arr = np.asarray(norm_env.obs_rms.mean, dtype=np.float64)
            var_arr = np.asarray(norm_env.obs_rms.var, dtype=np.float64)
            if mean_arr.shape != (RESIDUAL_OBS_DIM,) or var_arr.shape != (RESIDUAL_OBS_DIM,):
                raise ValueError(
                    f"Unexpected VecNormalize obs_rms shapes: mean={mean_arr.shape}, var={var_arr.shape}"
                )
            if not (np.all(np.isfinite(mean_arr)) and np.all(np.isfinite(var_arr))):
                raise ValueError("VecNormalize obs_rms contains non-finite values")
            obs_mean = [float(x) for x in mean_arr.tolist()]
            obs_var = [float(max(0.0, x)) for x in var_arr.tolist()]
            clip_obs = float(norm_env.clip_obs)
            epsilon = float(norm_env.epsilon)
        else:
            obs_mean = []
            obs_var = []
            clip_obs = 10.0
            epsilon = 1e-8

        # Atomic sibling 0o700 staging directory inside validated output_dir
        staging_dir = Path(tempfile.mkdtemp(prefix=".policy_stage_", dir=str(resolved_dir)))
        try:
            os.chmod(staging_dir, 0o700)
            staged_model = staging_dir / model_filename
            staged_manifest = staging_dir / "manifest.json"

            model.save(str(staged_model))
            os.chmod(staged_model, 0o600)

            model_bytes = _read_regular_file_bytes(
                staged_model, max_bytes=_MAX_MODEL_BYTES, label="staged model.zip"
            )
            model_sha256 = hashlib.sha256(model_bytes).hexdigest()

            manifest = PolicyManifest(
                algorithm=algorithm,
                env_schema_version=RESIDUAL_ENV_SCHEMA_VERSION,
                obs_dim=RESIDUAL_OBS_DIM,
                action_dim=RESIDUAL_ACTION_DIM,
                model_filename=model_filename,
                model_sha256=model_sha256,
                normalize_obs=normalize_obs,
                obs_mean=obs_mean,
                obs_var=obs_var,
                clip_obs=clip_obs,
                epsilon=epsilon,
                train_seed=train_seed,
                train_seed_start=seed_start,
                total_timesteps=steps_budget,
                scenarios=list(validated_scenarios),
            )
            manifest_json = json.dumps(manifest.model_dump(), indent=2, allow_nan=False) + "\n"

            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(str(staged_manifest), flags, 0o600)
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(manifest_json)
                    fh.flush()
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            os.chmod(staged_manifest, 0o600)

            # Re-verify target files immediately prior to atomic swap
            _check_ancestor_chain(resolved_dir)
            _check_writable_regular_file(target_model, label="model.zip")
            _check_writable_regular_file(target_manifest, label="manifest.json")

            os.replace(str(staged_model), str(target_model))
            os.replace(str(staged_manifest), str(target_manifest))
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
    finally:
        try:
            train_env.close()
        except Exception:
            pass

    return PolicyBundleResult(
        policy_dir=resolved_dir,
        model_path=target_model,
        manifest_path=target_manifest,
        manifest=manifest,
        train_wall_time_s=round(wall_time_s, 3),
        device=clean_device,
        algorithm=algorithm,
    )


class ResidualPolicyAdapter:
    """Frozen inference adapter wrapping a verified local SB3 residual policy bundle.

    WARNING (Trust Boundary):
        Stable-Baselines3 ``.zip`` checkpoints rely on PyTorch/pickle internals
        inside ``PPO.load`` / ``SAC.load``. Only load local, trusted policy
        bundles produced by ``train_residual_policy``. ``load()`` enforces path
        hardening, strict JSON manifest validation, and SHA-256 verification on
        the exact in-memory bytes before invoking SB3's loader.
    """

    def __init__(
        self,
        model: PPO | SAC,
        manifest: PolicyManifest,
        *,
        policy_dir: Path | None = None,
    ) -> None:
        self._model = model
        self.manifest = manifest
        self.policy_dir = policy_dir
        self._obs_mean = (
            np.asarray(manifest.obs_mean, dtype=np.float64)
            if manifest.normalize_obs
            else None
        )
        self._obs_var = (
            np.asarray(manifest.obs_var, dtype=np.float64)
            if manifest.normalize_obs
            else None
        )
        self._clip_obs = float(manifest.clip_obs)
        self._epsilon = float(manifest.epsilon)

    @classmethod
    def load(
        cls,
        policy_dir: str | Path,
        *,
        device: str = "cpu",
        root_dir: str | Path | None = None,
    ) -> ResidualPolicyAdapter:
        """Load and verify a local/trusted M4 residual policy bundle fail-closed.

        Verifies path safety, strict ``PolicyManifest`` schema/version/dims,
        and exact ``model.zip`` SHA-256 BEFORE invoking ``PPO.load``/``SAC.load``.
        """
        clean_device = _validate_device(device)
        resolved_dir = _validate_dir_path(
            policy_dir,
            create=False,
            root_dir=root_dir,
            label="policy_dir",
        )

        manifest_path = resolved_dir / "manifest.json"
        raw_manifest_bytes = _read_regular_file_bytes(
            manifest_path,
            max_bytes=_MAX_MANIFEST_BYTES,
            label="manifest.json",
        )
        try:
            manifest_text = raw_manifest_bytes.decode("utf-8")
            parsed_json = json.loads(manifest_text, parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid manifest.json in {resolved_dir}: {exc}") from exc

        if not isinstance(parsed_json, dict):
            raise ValueError("manifest.json must contain a top-level JSON object")

        try:
            manifest = PolicyManifest.model_validate(parsed_json)
        except ValidationError as exc:
            raise ValueError(f"PolicyManifest validation failed: {exc}") from exc

        # Fail closed on schema/dimension/algorithm mismatch BEFORE reading or loading model.zip
        if manifest.env_schema_version != RESIDUAL_ENV_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible policy env_schema_version={manifest.env_schema_version!r}; "
                f"expected {RESIDUAL_ENV_SCHEMA_VERSION!r}"
            )
        if manifest.obs_dim != RESIDUAL_OBS_DIM:
            raise ValueError(
                f"Incompatible policy obs_dim={manifest.obs_dim}; expected {RESIDUAL_OBS_DIM}"
            )
        if manifest.action_dim != RESIDUAL_ACTION_DIM:
            raise ValueError(
                f"Incompatible policy action_dim={manifest.action_dim}; expected {RESIDUAL_ACTION_DIM}"
            )
        if manifest.algorithm not in _SUPPORTED_ALGOS:
            raise ValueError(f"Unsupported policy algorithm: {manifest.algorithm!r}")

        model_path = resolved_dir / manifest.model_filename
        if model_path.parent != resolved_dir:
            raise ValueError(f"model_filename escapes policy_dir: {manifest.model_filename!r}")

        # Read exact bytes via O_NOFOLLOW fd and verify SHA-256 BEFORE calling SB3 load
        model_bytes = _read_regular_file_bytes(
            model_path,
            max_bytes=_MAX_MODEL_BYTES,
            label=manifest.model_filename,
        )
        actual_sha256 = hashlib.sha256(model_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha256, manifest.model_sha256):
            raise ValueError(
                f"Policy SHA-256 digest mismatch for {model_path.name}: "
                f"expected {manifest.model_sha256}, got {actual_sha256}"
            )

        # Load directly from verified in-memory BytesIO buffer (eliminates TOCTOU swap)
        buf = io.BytesIO(model_bytes)
        if manifest.algorithm == "ppo":
            model: PPO | SAC = PPO.load(buf, device=clean_device)
        else:
            model = SAC.load(buf, device=clean_device)

        obs_shape = getattr(model.observation_space, "shape", None)
        act_shape = getattr(model.action_space, "shape", None)
        if obs_shape != (RESIDUAL_OBS_DIM,):
            raise ValueError(
                f"Loaded SB3 model observation_space shape {obs_shape} != ({RESIDUAL_OBS_DIM},)"
            )
        if act_shape != (RESIDUAL_ACTION_DIM,):
            raise ValueError(
                f"Loaded SB3 model action_space shape {act_shape} != ({RESIDUAL_ACTION_DIM},)"
            )

        return cls(model=model, manifest=manifest, policy_dir=resolved_dir)

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Apply frozen JSON VecNormalize formula matching SB3 ``VecNormalize._normalize_obs``."""
        if not self.manifest.normalize_obs or self._obs_mean is None or self._obs_var is None:
            return obs.astype(np.float32, copy=False)
        normed = np.clip(
            (obs.astype(np.float64) - self._obs_mean) / np.sqrt(self._obs_var + self._epsilon),
            -self._clip_obs,
            self._clip_obs,
        )
        if not np.all(np.isfinite(normed)):
            raise ValueError("Normalized residual observation contains non-finite values")
        return normed.astype(np.float32, copy=False)

    def predict_action(
        self,
        state: SceneState,
        scene_graph: dict[str, Any] | None = None,
        *,
        last_verifier_signal: str = "ok",
        step_index: int = 0,
        max_steps: int = 8,
    ) -> np.ndarray:
        """Predict a bounded deterministic 6-D residual action in ``[-1.0, 1.0]`` ``float32``."""
        raw_obs = extract_residual_obs(
            state,
            scene_graph,
            last_verifier_signal=last_verifier_signal,
            step_index=step_index,
            max_steps=max_steps,
        )
        obs = self._normalize_obs(raw_obs)
        raw_action, _ = self._model.predict(obs, deterministic=True)
        arr = np.asarray(raw_action, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.shape != (RESIDUAL_ACTION_DIM,):
            raise ValueError(
                f"Policy returned action with shape {arr.shape}; expected ({RESIDUAL_ACTION_DIM},)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Policy predicted non-finite residual action")
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

    def predict_param_delta(
        self,
        skill_name: str,
        state: SceneState,
        scene_graph: dict[str, Any] | None = None,
        *,
        last_verifier_signal: str = "ok",
        step_index: int = 0,
        max_steps: int = 8,
    ) -> dict[str, float]:
        """Predict signed skill-scoped parameter deltas bounded to ``[-scale, +scale]``."""
        action = self.predict_action(
            state,
            scene_graph,
            last_verifier_signal=last_verifier_signal,
            step_index=step_index,
            max_steps=max_steps,
        )
        raw_deltas = action_to_param_deltas(action, skill_name=skill_name)
        mapped: dict[str, float] = {}
        for k, v in raw_deltas.items():
            out_key = "place_speed_scale" if (skill_name == "place" and k == "speed_scale") else k
            if out_key.strip().lower() in FORBIDDEN_RAW_KEYS:
                raise ValueError(f"Forbidden raw motor key in residual delta: {out_key!r}")
            val = float(v)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite residual delta for {out_key!r}: {val!r}")
            mapped[out_key] = val
        return mapped

    def refine_skill_call(
        self,
        skill_call: SkillCall,
        state: SceneState,
        scene_graph: dict[str, Any] | None = None,
        *,
        last_verifier_signal: str = "ok",
        step_index: int = 0,
        max_steps: int = 8,
        safety_gate: SafetyGate | None = None,
    ) -> SkillCall:
        """Apply bounded residual refinement onto ``skill_call`` strictly through ``SafetyGate``."""
        action = self.predict_action(
            state,
            scene_graph,
            last_verifier_signal=last_verifier_signal,
            step_index=step_index,
            max_steps=max_steps,
        )
        return apply_residual_to_skill_call(
            skill_call,
            action,
            safety_gate=safety_gate,
            scene_state=state,
        )
