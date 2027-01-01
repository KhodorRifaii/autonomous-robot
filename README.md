# Autonomous Learning Robot

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MuJoCo 3.9](https://img.shields.io/badge/MuJoCo-3.9-0F172A.svg)](https://mujoco.org/)
[![Robosuite 1.5](https://img.shields.io/badge/robosuite-1.5-1D4ED8.svg)](https://robosuite.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-22C55E.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Mission%20Control%20Studio-22D3EE.svg)](https://khodorrifaii.github.io/autonomous-robot/)

**[Try the Interactive Mission Control Replay Demo (no install required)](https://khodorrifaii.github.io/autonomous-robot/)** — inspect the real MuJoCo failure-recovery split-screen, 3-cube tower stacking, mid-reach shove recovery, Brain X-Ray traces, and SafetyGate telemetry directly in your browser.

An autonomous tabletop manipulation system that learns from execution failures across trials using a three-layer architecture: a Vision-Language Model (VLM) System-2 planner, a `sqlite-vec` episodic failure-recovery memory with REFLECT diagnosis, and a bounded Stable-Baselines3 (SB3) residual Reinforcement Learning (RL) policy gated by a fail-closed System-1 `SafetyGate`.

![Trial 1 failure and REFLECT recovery vs Trial 2 first-try memory solve](docs/assets/hero_recovery.gif)

*Left: Trial 1 encounters an overhead blocking obstacle, fails the initial grasp, diagnoses the root cause via REFLECT, pushes the obstacle aside, and completes the task in 4 steps. Right: Trial 2 retrieves the verified recovery patch before step 0 and solves the scene on the first try in 3 steps.*

## System architecture

Every high-level command passes through strict schema validation and a fail-closed `SafetyGate` before reaching the MuJoCo Operational Space Controller (OSC). Neither the planner, the memory store, nor the residual RL policy can emit raw joint torques or actuator `ctrl` vectors.

```mermaid
flowchart LR
    U["Natural-language goal / Mission Control UI"] --> S2["System-2 Planner (Gemini / Groq / MLX / Mock)"]
    M[("Episodic Memory (SQLite + sqlite-vec)")] <-->|3-stage retrieval & verified consolidation| S2
    S2 -->|Typed SkillCall JSON| RL["Bounded Residual RL Policy (PPO / SAC)"]
    RL -->|Clamped 6-D parameter deltas| SG{"System-1 SafetyGate (AABB + 120 N limit)"}
    SG -->|Safe OSC primitives| SIM["MuJoCo + Robosuite Tabletop Arena"]
    SIM -->|SceneState + OutcomeVerifier| REF["REFLECT FailureDiagnostician"]
    REF -->|Clamped RecoveryPatch| M
    SIM -->|Live RGB + WebSocket telemetry| API["Mission Control Studio API (FastAPI)"]
```

Core modules inside `src/robot_mem/`:

- **Simulation and safety (`sim/`)**: wraps Robosuite Panda tabletop manipulation with deterministic perturbations (`blocking_obstacle`, `mid_reach_nudge`, `slippery_grasp`, `swapped_layout`, `multi_object_clutter`), multi-camera Red-Green-Blue (RGB) rendering (`agentview`, `frontview`, `robot0_eye_in_hand`), live perturbations (`nudge`, `slip`, `reset_friction`), and the fail-closed `SafetyGate`
- **System-2 planner (`planner/`)**: converts `SceneState` into a compact `SceneGraph`, parses multi-object natural-language goals (`red_cube`, `blue_cube`, `green_cube` to `bin` or `sort_zone`), and routes structured JSON generation across `gemini`, `groq`, `mlx_vlm`, or offline `mock` providers with ordered fallback
- **Episodic memory and REFLECT (`memory/`)**: stores verified recovery patches in a `0o600` SQLite + `sqlite-vec` database, ranks patches via a 3-stage symbolic + cosine + utility retriever, and consolidates new patches only when `task_success=True`
- **Bounded residual RL (`learning/`)**: trains Proximal Policy Optimization (PPO) or Soft Actor-Critic (SAC) policies over the 35-D observation / 6-D continuous parameter-delta `ResidualSkillEnv` using disjoint training seeds (`train_seed_start >= 1000`) and plain-JSON `VecNormalize` statistics
- **Mission Control Studio (`studio/`)**: serves a localhost-only FastAPI + WebSocket backend for live camera streaming, natural-language goal execution, perturbation injection, memory inspection, and ablation runs

## Controlled 4-arm ablation results

The table below reports a reproducible Phase 3 ablation (`trials=3`, `train_timesteps=256`, `rl_algo=ppo`, `train_seed_start=1000`, `rl_device=cpu`, training wall time `56.948s`) executed with the offline `mock` planner (`naive_baseline=True`) across matched held-out seeds `0..2`.

> **Benchmark scope:** `mock + CPU residual RL ablation smoke test (not real-VLM evidence)`. Scenarios marked `[NON-DISCRIMINATING]` are solved at 100.0% by the stateless baseline (`Arm 0`) and are reported transparently rather than hidden.

| Scenario | Arm | Success | T2+ 1st-Try | Recovery | Avg Steps | Safety Violations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `blocking_obstacle` | Arm 0 (`no_memory_no_reflect`) | 0/3 (0.0%) | 0/2 (0%) | 0/3 (0%) | 8.00 | 0 |
| | Arm 1 (`reflect_only`) | 3/3 (100.0%) | 0/2 (0%) | 3/3 (100%) | 4.00 | 0 |
| | Arm 2 (`memory_plus_reflect`) | 3/3 (100.0%) | 2/2 (100%) | 1/1 (100%) | 3.33 | 0 |
| | Arm 3 (`memory_plus_residual_rl`) | 3/3 (100.0%) | 2/2 (100%) | 1/1 (100%) | 3.33 | 0 |
| `slippery_grasp` | Arm 0 (`no_memory_no_reflect`) | 0/3 (0.0%) | 0/2 (0%) | 0/3 (0%) | 8.00 | 0 |
| | Arm 1 (`reflect_only`) | 3/3 (100.0%) | 0/2 (0%) | 3/3 (100%) | 3.00 | 0 |
| | Arm 2 (`memory_plus_reflect`) | 3/3 (100.0%) | 2/2 (100%) | 1/1 (100%) | 2.33 | 0 |
| | Arm 3 (`memory_plus_residual_rl`) | 3/3 (100.0%) | 2/2 (100%) | 1/1 (100%) | 2.33 | 0 |
| `mid_reach_nudge` *(non-disc)* | Arm 0 / 1 / 2 / 3 | 3/3 (100.0%) | 0/2 (0%) | 3/3 (100%) | 3.00 | 0 |
| `swapped_layout` *(non-disc)* | Arm 0 / 1 / 2 / 3 | 3/3 (100.0%) | 2/2 (100%) | N/A | 2.00 | 0 |
| **OVERALL** | **Arm 0 (`no_memory_no_reflect`)** | **6/12 (50.0%)** | **2/8 (25%)** | **3/9 (33%)** | **5.25** | **0** |
| | **Arm 1 (`reflect_only`)** | **12/12 (100.0%)** | **2/8 (25%)** | **9/9 (100%)** | **3.00** | **0** |
| | **Arm 2 (`memory_plus_reflect`)** | **12/12 (100.0%)** | **6/8 (75%)** | **5/5 (100%)** | **2.67** | **0** |
| | **Arm 3 (`memory_plus_residual_rl`)** | **12/12 (100.0%)** | **6/8 (75%)** | **5/5 (100%)** | **2.67** | **0** |

![Phase 3 4-arm ablation success rate by scenario](docs/assets/ablation_success_rate.png)

![Phase 3 4-arm ablation average steps by scenario](docs/assets/ablation_steps_by_scenario.png)

## Quickstart

Clone the repository and install dependencies into a Python 3.10+ virtual environment.

### 1. Run the live 3D or headless learning showcase

Launch the interactive 3D MuJoCo viewer on macOS with `mjpython` to watch Trial 1 failure recovery followed by Trial 2 memory reuse, or run the multi-object clutter arena:

```bash
.venv/bin/mjpython scripts/demo_live.py --mode learning
.venv/bin/mjpython scripts/demo_live.py --mode clutter
```

For headless verification without a display window, pass `--headless`:

```bash
env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python scripts/demo_live.py \
  --headless --mode learning --max-episodes 2 --max-seconds 60
```

### 2. Launch Mission Control Studio (FastAPI backend + React UI)

Start the localhost-only FastAPI + WebSocket backend on port `8765`:

```bash
env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python scripts/run_studio.py \
  --host 127.0.0.1 --port 8765 --scenario blocking_obstacle
```

Then start the Mission Control React frontend from `ui/` (connects to `http://127.0.0.1:8765` and `ws://127.0.0.1:8765/ws/live`):

```bash
cd ui
npm install
npm run dev
```

### 3. Run headless CLI benchmarks (Phase 1, Phase 2, and Phase 3)

Run unperturbed Phase 1 seeds, the Phase 2 3-arm benchmark, or the full Phase 3 4-arm ablation with publication plots:

```bash
# Phase 1: 10 unperturbed seeds + MP4 rollout
env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python -m robot_mem.cli \
  --mode phase1 --provider mock --seeds 10 --output-dir /tmp/robot_phase1

# Phase 2: 3-arm benchmark + Trial 1 vs Trial 2 side-by-side MP4
env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python -m robot_mem.cli \
  --mode phase2 --provider mock --trials 3 --output-dir /tmp/robot_phase2

# Phase 3: 4-arm ablation + PPO residual RL + headless PNG plots
env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python -m robot_mem.cli \
  --mode phase3 --provider mock --trials 3 --train-timesteps 256 \
  --train-seed-start 1000 --rl-algo ppo --rl-device cpu \
  --output-dir /tmp/robot_phase3
```

To run with a hosted VLM provider instead of `mock`, export `GEMINI_API_KEY` or `GROQ_API_KEY` in your shell environment and pass `--provider gemini` or `--provider groq`. The codebase never reads `.env` files.

### 4. Train and evaluate on Kaggle T4 x2 GPUs

The Kaggle runner configures `MUJOCO_GL=egl` on Linux before importing MuJoCo, trains the bounded residual RL policy on CUDA, runs the 4-arm ablation, and exports JSON, CSV, and PNG artifacts:

```bash
PYTHONPATH=src python scripts/kaggle_phase3_ablation.py \
  --provider mock --trials 5 --train-timesteps 2048 \
  --train-seed-start 1000 --rl-algo ppo --rl-device cuda:0
```

## Safety and security architecture

Every execution boundary enforces fail-closed invariants:

- **Zero raw torque exposure**: `SafetyGate` rejects unknown skills, extra Pydantic fields, non-finite numbers (`NaN` / `Inf`), out-of-workspace Cartesian targets, and forbidden raw actuator keys (`ctrl`, `qfrc`, `torque`, `joint_torques`). Runtime contact forces above `120.0 N` trigger an immediate halt
- **Localhost-hardened Studio server**: `scripts/run_studio.py` refuses non-loopback bind hosts and runs with `workers=1`. A pure Asynchronous Server Gateway Interface (ASGI) middleware blocks Domain Name System (DNS) rebinding (`421 Misdirected Request`), enforces strict `Origin` / `Referer` / `Sec-Fetch-Site` Cross-Site Request Forgery (CSRF) checks (`403 Forbidden`), requires `application/json` on POST bodies (`415 Unsupported Media Type`), and rejects WebSocket upgrades on missing or disallowed `Origin` headers (close code `1008`)
- **Time-of-Check to Time-of-Use (TOCTOU)-free artifact and policy loading**: artifact serving (`GET /api/artifacts/{filename}`) and residual policy bundle loading validate strict allowlisted filenames, enforce root containment, open files with `O_NOFOLLOW | O_NONBLOCK`, verify `S_ISREG` and `st_nlink == 1`, and check SHA-256 digests in memory before loading SB3 checkpoints. Observation normalization stats are stored as plain finite JSON floats rather than `.pkl` files
- **Secret hygiene**: API keys are read strictly from shell environment variables, scrubbed from all logs and error messages before truncation, and never written to traces or databases

## Testing

Run the full automated test suite (System-1 safety, System-2 planner, `sqlite-vec` memory, Phase 3 residual RL + ablation, Phase 4 multi-object arena, and Mission Control Studio security/API tests):

```bash
env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python -m pytest -q
```

## License

This project is released under the [MIT License](LICENSE).
