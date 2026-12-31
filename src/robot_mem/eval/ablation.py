"""Module 5: 4-Arm Controlled Ablation Runner, Symmetric Metrics, and Safe CSV/JSON Export.

Evaluates 4 strictly controlled arms across matched held-out seeds ``0..trials-1``,
identical base System-2 provider (``naive_baseline=True`` for ``mock``), identical
``max_steps``, and identical ``SafetyGate``:
  - Arm 0: ``no_memory_no_reflect`` (stateless System-2 + primitives)
  - Arm 1: ``reflect_only`` (in-episode FailureDiagnostician only, no SQLite memory)
  - Arm 2: ``memory_plus_reflect`` (fresh per-scenario SQLite memory + REFLECT)
  - Arm 3: ``memory_plus_residual_rl`` (fresh per-scenario SQLite memory + REFLECT + frozen M4 ResidualPolicyAdapter)
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from robot_mem.contracts import PerturbationConfig, ScenarioName
from robot_mem.eval.plots import generate_ablation_plots
from robot_mem.learning.residual_policy import (
    DEFAULT_RESIDUAL_SCENARIOS,
    ResidualPolicyAdapter,
    _check_ancestor_chain,
    _check_writable_regular_file,
    _validate_dir_path,
    _validate_non_bool_int,
    train_residual_policy,
)
from robot_mem.memory import (
    EpisodicMemoryStore,
    FailureDiagnostician,
    MemoryRetriever,
    validate_db_path,
)
from robot_mem.planner.providers import create_provider
from robot_mem.planner.system2 import EpisodeTrace, System2Planner, run_episode

PHASE3_DEFAULT_SCENARIOS: tuple[ScenarioName, ...] = DEFAULT_RESIDUAL_SCENARIOS

ARM_ORDER: tuple[str, ...] = ("arm0", "arm1", "arm2", "arm3")

ARM_NAMES: dict[str, str] = {
    "arm0": "no_memory_no_reflect",
    "arm1": "reflect_only",
    "arm2": "memory_plus_reflect",
    "arm3": "memory_plus_residual_rl",
}

ARM_DEFINITIONS: dict[str, str] = {
    "arm0": "no_memory_no_reflect: stateless System-2 base planner + System-1 primitives (no REFLECT, no SQLite memory, no residual RL)",
    "arm1": "reflect_only: same base planner + in-episode FailureDiagnostician recovery (no SQLite read/write, no residual RL)",
    "arm2": "memory_plus_reflect: same base planner + fresh per-scenario EpisodicMemoryStore + MemoryRetriever + FailureDiagnostician",
    "arm3": "memory_plus_residual_rl: same base planner + fresh per-scenario EpisodicMemoryStore + MemoryRetriever + FailureDiagnostician + frozen M4 ResidualPolicyAdapter",
}

_CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")

_CSV_FIELDNAMES: tuple[str, ...] = (
    "scenario",
    "non_discriminating",
    "arm_key",
    "arm",
    "episodes",
    "successes",
    "success_rate",
    "trial2_plus_count",
    "first_try_success_trial2_plus",
    "trial2plus_first_try_rate",
    "episodes_with_failure",
    "recovered_after_failure",
    "recovery_rate",
    "avg_steps",
    "avg_latency_ms",
    "safety_violations",
)


def sanitize_csv_cell(value: Any) -> str:
    """Guard against CSV formula injection by prefixing ``'`` on formula-starting strings."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value).encode("utf-8", errors="replace").decode("utf-8")
    if text and (
        text[0] in _CSV_FORMULA_PREFIXES
        or text.lstrip(" ").startswith(_CSV_FORMULA_PREFIXES)
    ):
        return "'" + text
    return text


def compute_arm_metrics(traces: Sequence[EpisodeTrace]) -> dict[str, Any]:
    """Compute symmetric metrics across all episodes in one arm."""
    n = len(traces)
    succ = sum(1 for t in traces if t.task_success)
    trial2_plus = [t for t in traces if t.seed >= 1]
    ft2_succ = sum(1 for t in trial2_plus if t.first_try_success)
    failed = [t for t in traces if t.had_failure]
    recovered = sum(1 for t in failed if t.recovered_after_failure)
    safety_v = sum(t.safety_violations for t in traces)
    avg_steps = (sum(t.steps_executed for t in traces) / n) if n > 0 else 0.0

    step_latencies = [
        float(step.provider_meta.get("latency_ms", 0.0) or 0.0)
        for t in traces
        for step in t.steps
        if step.provider_meta
    ]
    if step_latencies:
        avg_latency_ms = sum(step_latencies) / len(step_latencies)
    elif n > 0:
        avg_latency_ms = sum(float(t.avg_planner_latency_ms) for t in traces) / n
    else:
        avg_latency_ms = 0.0

    return {
        "episodes": n,
        "successes": succ,
        "success_rate": round(succ / n, 4) if n > 0 else 0.0,
        "trial2_plus_count": len(trial2_plus),
        "first_try_success_trial2_plus": ft2_succ,
        "trial2plus_first_try_rate": (
            round(ft2_succ / len(trial2_plus), 4) if trial2_plus else None
        ),
        "episodes_with_failure": len(failed),
        "recovered_after_failure": recovered,
        "recovery_rate": round(recovered / len(failed), 4) if failed else None,
        "avg_steps": round(avg_steps, 2),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "safety_violations": safety_v,
    }


def _atomic_write_text_0600(target_path: Path, text: str) -> Path:
    """Atomically write UTF-8 text via a ``0o700`` staging dir and ``0o600`` target file."""
    parent = target_path.parent
    _check_ancestor_chain(parent)
    _check_writable_regular_file(target_path, label=target_path.name)

    staging_dir = Path(tempfile.mkdtemp(prefix=".eval_stage_", dir=str(parent)))
    try:
        os.chmod(staging_dir, 0o700)
        staged = staging_dir / target_path.name
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(staged), flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        os.chmod(staged, 0o600)

        _check_ancestor_chain(parent)
        _check_writable_regular_file(target_path, label=target_path.name)
        os.replace(str(staged), str(target_path))
        return target_path
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _init_empty_file_0600(target_path: Path) -> None:
    _check_writable_regular_file(target_path, label=target_path.name)
    flags = os.O_WRONLY | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(target_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(
                f"Refusing non-regular or hard-linked file (nlink={st.st_nlink}): {target_path}"
            )
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        os.ftruncate(fd, 0)
    finally:
        os.close(fd)


def _format_optional_rate(rate: float | None) -> str:
    return "N/A" if rate is None else f"{rate:.4f}"


def _build_metrics_csv(
    per_scenario: Mapping[str, Mapping[str, Any]],
    overall_arms: Mapping[str, Mapping[str, Any]],
    scenarios: Sequence[str],
) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_CSV_FIELDNAMES), lineterminator="\n")
    writer.writeheader()

    for scenario in scenarios:
        sc_entry = per_scenario[scenario]
        non_disc = bool(sc_entry.get("non_discriminating", False))
        for arm_key in ARM_ORDER:
            m = sc_entry[arm_key]
            row = {
                "scenario": sanitize_csv_cell(scenario),
                "non_discriminating": sanitize_csv_cell(non_disc),
                "arm_key": sanitize_csv_cell(arm_key),
                "arm": sanitize_csv_cell(ARM_NAMES[arm_key]),
                "episodes": sanitize_csv_cell(m["episodes"]),
                "successes": sanitize_csv_cell(m["successes"]),
                "success_rate": sanitize_csv_cell(m["success_rate"]),
                "trial2_plus_count": sanitize_csv_cell(m["trial2_plus_count"]),
                "first_try_success_trial2_plus": sanitize_csv_cell(
                    m["first_try_success_trial2_plus"]
                ),
                "trial2plus_first_try_rate": sanitize_csv_cell(
                    _format_optional_rate(m["trial2plus_first_try_rate"])
                ),
                "episodes_with_failure": sanitize_csv_cell(m["episodes_with_failure"]),
                "recovered_after_failure": sanitize_csv_cell(m["recovered_after_failure"]),
                "recovery_rate": sanitize_csv_cell(_format_optional_rate(m["recovery_rate"])),
                "avg_steps": sanitize_csv_cell(m["avg_steps"]),
                "avg_latency_ms": sanitize_csv_cell(m["avg_latency_ms"]),
                "safety_violations": sanitize_csv_cell(m["safety_violations"]),
            }
            writer.writerow(row)

    for arm_key in ARM_ORDER:
        m = overall_arms[arm_key]
        row = {
            "scenario": sanitize_csv_cell("OVERALL"),
            "non_discriminating": sanitize_csv_cell(False),
            "arm_key": sanitize_csv_cell(arm_key),
            "arm": sanitize_csv_cell(ARM_NAMES[arm_key]),
            "episodes": sanitize_csv_cell(m["episodes"]),
            "successes": sanitize_csv_cell(m["successes"]),
            "success_rate": sanitize_csv_cell(m["success_rate"]),
            "trial2_plus_count": sanitize_csv_cell(m["trial2_plus_count"]),
            "first_try_success_trial2_plus": sanitize_csv_cell(
                m["first_try_success_trial2_plus"]
            ),
            "trial2plus_first_try_rate": sanitize_csv_cell(
                _format_optional_rate(m["trial2plus_first_try_rate"])
            ),
            "episodes_with_failure": sanitize_csv_cell(m["episodes_with_failure"]),
            "recovered_after_failure": sanitize_csv_cell(m["recovered_after_failure"]),
            "recovery_rate": sanitize_csv_cell(_format_optional_rate(m["recovery_rate"])),
            "avg_steps": sanitize_csv_cell(m["avg_steps"]),
            "avg_latency_ms": sanitize_csv_cell(m["avg_latency_ms"]),
            "safety_violations": sanitize_csv_cell(m["safety_violations"]),
        }
        writer.writerow(row)

    return buf.getvalue()


def _format_arm_row(scenario_label: str, arm_label: str, m: Mapping[str, Any]) -> list[str]:
    t2_rate = m["trial2plus_first_try_rate"]
    t2_str = (
        f"{m['first_try_success_trial2_plus']}/{m['trial2_plus_count']} ({t2_rate * 100:.0f}%)"
        if t2_rate is not None and m["trial2_plus_count"] > 0
        else "N/A"
    )
    rec_rate = m["recovery_rate"]
    rec_str = (
        f"{m['recovered_after_failure']}/{m['episodes_with_failure']} ({rec_rate * 100:.0f}%)"
        if rec_rate is not None and m["episodes_with_failure"] > 0
        else "N/A"
    )
    return [
        scenario_label,
        arm_label,
        f"{m['successes']}/{m['episodes']} ({m['success_rate'] * 100:.1f}%)",
        t2_str,
        rec_str,
        f"{m['avg_steps']:.2f}",
        f"{m['avg_latency_ms']:.2f}",
        str(m["safety_violations"]),
    ]


def format_phase3_table(summary: Mapping[str, Any]) -> str:
    """Format a clean ASCII summary table for the 4-arm Phase 3 ablation."""
    headers = [
        "Scenario",
        "Arm",
        "Success",
        "T2+ 1stTry",
        "Recovery",
        "AvgSteps",
        "LatencyMs",
        "SafetyViol",
    ]
    arm_labels = (
        ("arm0", "Arm0 (no_mem_no_reflect)"),
        ("arm1", "Arm1 (reflect_only)"),
        ("arm2", "Arm2 (mem+reflect)"),
        ("arm3", "Arm3 (mem+residual_rl)"),
    )
    per_scenario = summary["per_scenario"]
    overall_arms = summary["overall"]

    rows: list[list[str]] = []
    for scenario, arms in per_scenario.items():
        tag = f"{scenario} [NON-DISCRIMINATING]" if arms.get("non_discriminating") else scenario
        for arm_idx, (arm_key, arm_label) in enumerate(arm_labels):
            rows.append(_format_arm_row(tag if arm_idx == 0 else "", arm_label, arms[arm_key]))

    for arm_idx, (arm_key, arm_label) in enumerate(arm_labels):
        rows.append(
            _format_arm_row("OVERALL" if arm_idx == 0 else "", arm_label, overall_arms[arm_key])
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    tb = summary.get("training_budget", {})
    non_disc = summary.get("non_discriminating_scenarios", [])
    plots = summary.get("plots") or {}

    lines = [
        f"Scope            : {summary.get('benchmark_scope', '')}",
        (
            f"Training Budget  : algo={tb.get('algorithm')} timesteps={tb.get('total_timesteps')} "
            f"device={tb.get('device')} train_seed_start={tb.get('train_seed_start')} "
            f"wall_s={tb.get('train_wall_time_s')}"
        ),
        sep,
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        sep,
    ]
    for idx, r in enumerate(rows):
        if idx > 0 and idx % 4 == 0:
            lines.append(sep)
        lines.append(
            "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        )
    lines.append(sep)
    lines.append(
        "non_discriminating_scenarios : " + (", ".join(non_disc) if non_disc else "none")
    )
    lines.append(f"summary_json     : {summary.get('summary_json', 'none')}")
    lines.append(f"metrics_csv      : {summary.get('metrics_csv', 'none')}")
    lines.append(f"plot_success     : {plots.get('success_rate_png', 'none')}")
    lines.append(f"plot_steps       : {plots.get('steps_by_scenario_png', 'none')}")
    return "\n".join(lines)


async def run_phase3_ablation(
    output_dir: str | Path,
    *,
    scenarios: Sequence[ScenarioName] = PHASE3_DEFAULT_SCENARIOS,
    trials: int = 3,
    max_steps: int = 8,
    provider_name: str = "mock",
    model: str | None = None,
    fallback_provider: str | None = None,
    fallback_model: str | None = None,
    timeout_s: float = 15.0,
    max_retries: int = 2,
    send_image: bool = False,
    policy_adapter: ResidualPolicyAdapter | None = None,
    policy_path: str | Path | None = None,
    rl_algorithm: Literal["ppo", "sac"] = "ppo",
    train_timesteps: int = 256,
    rl_device: str = "cpu",
    train_seed_start: int = 1000,
    plot_dir: str | Path | None = None,
    root_dir: str | Path | None = None,
    allow_seed_overlap: bool = False,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute the full 4-arm controlled ablation, export JSON/CSV, and render PNG plots."""
    from robot_mem.sim import SimAdapter

    trials_int = _validate_non_bool_int(trials, field_name="trials", minimum=1)
    max_steps_int = _validate_non_bool_int(max_steps, field_name="max_steps", minimum=1)
    train_steps_int = _validate_non_bool_int(
        train_timesteps, field_name="train_timesteps", minimum=1
    )
    seed_start_int = _validate_non_bool_int(
        train_seed_start, field_name="train_seed_start", minimum=0
    )

    if (
        not isinstance(scenarios, Sequence)
        or isinstance(scenarios, (str, bytes, bytearray, memoryview))
        or len(scenarios) == 0
    ):
        raise ValueError("scenarios must be a non-empty sequence of ScenarioName strings")
    validated_scenarios: list[ScenarioName] = []
    for sc in scenarios:
        cfg = PerturbationConfig(scenario=sc)
        if cfg.scenario not in validated_scenarios:
            validated_scenarios.append(cfg.scenario)

    output_root = _validate_dir_path(
        output_dir, create=True, root_dir=root_dir, label="output_dir"
    )
    plot_root = (
        _validate_dir_path(plot_dir, create=True, root_dir=root_dir, label="plot_dir")
        if plot_dir is not None
        else output_root
    )

    train_wall_time_s = 0.0
    policy_dir_resolved: Path | None = None
    active_adapter: ResidualPolicyAdapter

    if policy_adapter is not None:
        active_adapter = policy_adapter
        policy_dir_resolved = policy_adapter.policy_dir
    elif policy_path is not None:
        active_adapter = ResidualPolicyAdapter.load(
            policy_path,
            device=rl_device,
            root_dir=root_dir,
        )
        policy_dir_resolved = active_adapter.policy_dir
    else:
        if not allow_seed_overlap and seed_start_int < trials_int:
            raise ValueError(
                f"Train/eval seed overlap detected: train_seed_start={seed_start_int} < "
                f"eval trials={trials_int} (eval seeds 0..{trials_int - 1})."
            )
        bundle = train_residual_policy(
            output_dir=output_root / "residual_policy",
            algorithm=rl_algorithm,
            device=rl_device,
            scenarios=validated_scenarios,
            total_timesteps=train_steps_int,
            seed=seed_start_int,
            train_seed_start=seed_start_int,
            normalize_obs=True,
            root_dir=root_dir if root_dir is not None else output_root,
            max_steps=max_steps_int,
        )
        train_wall_time_s = bundle.train_wall_time_s
        policy_dir_resolved = bundle.policy_dir
        active_adapter = ResidualPolicyAdapter.load(
            bundle.policy_dir,
            device=rl_device,
            root_dir=root_dir if root_dir is not None else output_root,
        )

    # Disjoint train/eval seed leakage guard
    if not allow_seed_overlap and active_adapter.manifest.train_seed_start < trials_int:
        raise ValueError(
            f"Train/eval seed overlap detected: policy manifest train_seed_start="
            f"{active_adapter.manifest.train_seed_start} < eval trials={trials_int} "
            f"(eval seeds 0..{trials_int - 1}). Retrain with train_seed_start >= {trials_int}."
        )

    base_provider = create_provider(
        provider_name,
        model=model,
        fallback_provider=fallback_provider,
        fallback_model=fallback_model,
        timeout_s=timeout_s,
        max_retries=max_retries,
        naive_baseline=True,
    )
    planner = System2Planner(provider=base_provider)

    arm_jsonls: dict[str, Path] = {}
    for arm_key in ARM_ORDER:
        jp = output_root / f"{arm_key}_episodes.jsonl"
        _init_empty_file_0600(jp)
        arm_jsonls[arm_key] = jp

    all_traces: dict[str, list[EpisodeTrace]] = {arm_key: [] for arm_key in ARM_ORDER}
    per_scenario_metrics: dict[str, dict[str, Any]] = {}
    non_discriminating_scenarios: list[str] = []
    any_error = False

    for scenario in validated_scenarios:
        sc_traces: dict[str, list[EpisodeTrace]] = {arm_key: [] for arm_key in ARM_ORDER}

        # Arm 0: no_memory_no_reflect
        for seed in range(trials_int):
            adapter0 = SimAdapter(
                viewer=False, scenario=scenario, camera_height=240, camera_width=320
            )
            t0 = await run_episode(
                adapter0,
                planner,
                seed=seed,
                max_steps=max_steps_int,
                jsonl_path=arm_jsonls["arm0"],
                jsonl_root_dir=output_root,
                send_image=send_image,
                close_adapter=True,
                scenario=scenario,
                memory_store=None,
                retriever=None,
                diagnostician=None,
                residual_policy=None,
            )
            sc_traces["arm0"].append(t0)
            all_traces["arm0"].append(t0)
            if t0.error is not None:
                any_error = True

        # Arm 1: reflect_only
        arm1_diag = FailureDiagnostician()
        for seed in range(trials_int):
            adapter1 = SimAdapter(
                viewer=False, scenario=scenario, camera_height=240, camera_width=320
            )
            t1 = await run_episode(
                adapter1,
                planner,
                seed=seed,
                max_steps=max_steps_int,
                jsonl_path=arm_jsonls["arm1"],
                jsonl_root_dir=output_root,
                send_image=send_image,
                close_adapter=True,
                scenario=scenario,
                memory_store=None,
                retriever=None,
                diagnostician=arm1_diag,
                residual_policy=None,
            )
            sc_traces["arm1"].append(t1)
            all_traces["arm1"].append(t1)
            if t1.error is not None:
                any_error = True

        # Arm 2: memory_plus_reflect (fresh per-scenario DB)
        db2_path = validate_db_path(output_root / f"memory_arm2_{scenario}.db")
        for suffix in ("", "-wal", "-shm", "-journal"):
            sidecar = Path(f"{db2_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
        with EpisodicMemoryStore(db2_path) as store2:
            retriever2 = MemoryRetriever(store2)
            diag2 = FailureDiagnostician()
            for seed in range(trials_int):
                adapter2 = SimAdapter(
                    viewer=False, scenario=scenario, camera_height=240, camera_width=320
                )
                t2 = await run_episode(
                    adapter2,
                    planner,
                    seed=seed,
                    max_steps=max_steps_int,
                    jsonl_path=arm_jsonls["arm2"],
                    jsonl_root_dir=output_root,
                    send_image=send_image,
                    close_adapter=True,
                    scenario=scenario,
                    memory_store=store2,
                    retriever=retriever2,
                    diagnostician=diag2,
                    residual_policy=None,
                )
                sc_traces["arm2"].append(t2)
                all_traces["arm2"].append(t2)
                if t2.error is not None:
                    any_error = True

        # Arm 3: memory_plus_residual_rl (isolated fresh per-scenario DB + frozen M4 policy)
        db3_path = validate_db_path(output_root / f"memory_arm3_{scenario}.db")
        for suffix in ("", "-wal", "-shm", "-journal"):
            sidecar = Path(f"{db3_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
        with EpisodicMemoryStore(db3_path) as store3:
            retriever3 = MemoryRetriever(store3)
            diag3 = FailureDiagnostician()
            for seed in range(trials_int):
                adapter3 = SimAdapter(
                    viewer=False, scenario=scenario, camera_height=240, camera_width=320
                )
                t3 = await run_episode(
                    adapter3,
                    planner,
                    seed=seed,
                    max_steps=max_steps_int,
                    jsonl_path=arm_jsonls["arm3"],
                    jsonl_root_dir=output_root,
                    send_image=send_image,
                    close_adapter=True,
                    scenario=scenario,
                    memory_store=store3,
                    retriever=retriever3,
                    diagnostician=diag3,
                    residual_policy=active_adapter,
                )
                sc_traces["arm3"].append(t3)
                all_traces["arm3"].append(t3)
                if t3.error is not None:
                    any_error = True

        sc_arm_metrics = {arm_key: compute_arm_metrics(sc_traces[arm_key]) for arm_key in ARM_ORDER}
        is_non_disc = sc_arm_metrics["arm0"]["success_rate"] >= 1.0
        if is_non_disc:
            non_discriminating_scenarios.append(scenario)

        per_scenario_metrics[scenario] = {
            **sc_arm_metrics,
            "non_discriminating": is_non_disc,
        }

    overall_arms = {arm_key: compute_arm_metrics(all_traces[arm_key]) for arm_key in ARM_ORDER}

    benchmark_scope = (
        "mock + CPU residual RL ablation smoke test (not real-VLM evidence)"
        if provider_name == "mock"
        else f"real-provider evaluation ({provider_name}) + residual RL ablation"
    )

    manifest = active_adapter.manifest
    training_budget: dict[str, Any] = {
        "algorithm": manifest.algorithm,
        "total_timesteps": manifest.total_timesteps,
        "device": rl_device,
        "train_seed": manifest.train_seed,
        "train_seed_start": manifest.train_seed_start,
        "train_wall_time_s": round(train_wall_time_s, 3),
        "policy_dir": str(policy_dir_resolved) if policy_dir_resolved is not None else None,
        "normalize_obs": manifest.normalize_obs,
        "scenarios": list(manifest.scenarios),
    }

    summary_json_path = output_root / "phase3_ablation_summary.json"
    metrics_csv_path = output_root / "phase3_ablation_metrics.csv"

    summary_payload: dict[str, Any] = {
        "mode": "phase3",
        "benchmark_scope": benchmark_scope,
        "provider": provider_name,
        "trials_per_scenario": trials_int,
        "eval_seeds": list(range(trials_int)),
        "max_steps": max_steps_int,
        "scenarios": list(validated_scenarios),
        "non_discriminating_scenarios": non_discriminating_scenarios,
        "arm_names": dict(ARM_NAMES),
        "arm_definitions": dict(ARM_DEFINITIONS),
        "training_budget": training_budget,
        "per_scenario": per_scenario_metrics,
        "overall": overall_arms,
        "any_error": any_error,
        "arm0_jsonl": str(arm_jsonls["arm0"]),
        "arm1_jsonl": str(arm_jsonls["arm1"]),
        "arm2_jsonl": str(arm_jsonls["arm2"]),
        "arm3_jsonl": str(arm_jsonls["arm3"]),
        "summary_json": str(summary_json_path),
        "metrics_csv": str(metrics_csv_path),
        "plots": None,
    }

    if generate_plots:
        plot_paths = generate_ablation_plots(summary_payload, plot_root, root_dir=root_dir)
        summary_payload["plots"] = plot_paths

    csv_text = _build_metrics_csv(per_scenario_metrics, overall_arms, validated_scenarios)
    _atomic_write_text_0600(metrics_csv_path, csv_text)
    _atomic_write_text_0600(
        summary_json_path,
        json.dumps(summary_payload, indent=2, allow_nan=False) + "\n",
    )

    return summary_payload
