# Urban UAV Sensor-Fusion Simulator

A deterministic, synthetic test environment for evaluating one-UAV tracking across a 200 m × 200 m urban block. Four fixed corner nodes emit idealized camera, acoustic, and passive RF control-link bearings; a raised central mast emits LiDAR positions. Roughly 30% of simulated flights are RF-silent autonomous drones that passive RF cannot hear. A constant-velocity EKF fuses timestamped observations, and paired Monte Carlo campaigns quantify detection, tracking, false alarms, and sensor contribution.

The local interface includes campaign control, a WebGPU-first 3D replay with WebGL 2 and analytical fallbacks, Monte Carlo distributions, and paired ablation comparisons.

> **Synthetic evidence, not field validation.** The scene is inspired by arid urban and industrial geometry, but it is not a digital twin of Riyadh, an airport, or a refinery. Sensor ranges, noise, detection probabilities, clutter, buildings, and trajectories are hypotheses. Do not use results as safety, procurement, regulatory, or real-deployment performance claims.

## Milestone scope

- One seeded 3D UAV trajectory in local east-north-up coordinates
- Four corner sensor nodes; noisy camera/acoustic/RF azimuth and elevation at each
- One raised central-mast LiDAR producing noisy 3D position observations
- Per-run RF-silent autonomous drones (passive RF hears nothing; configured probability per preset)
- Missed detections, Poisson clutter, covariance, confidence, and occlusion
- Six-state EKF: `[px, py, pz, vx, vy, vz]`
- Cue-only fusion policy: RF bearings acquire and confirm tracks but never refine a confirmed state (`fusion.cue_only_modalities`, measured to cut detection failures, false tracks, and the RMSE tail at a small median cost)
- Full, no-camera, no-acoustic, no-LiDAR, and no-RF paired campaigns
- Reproducible execution from one root seed, independent of worker scheduling
- FastAPI job service, React/TypeScript analysis UI, JSON/CSV artifacts

Not included: real maps or sensor data, multi-target tracking, classification, detailed acoustic/RF/weather physics, authentication, cloud deployment, ROS 2, or Gazebo. ROS 2/Gazebo adapters are deliberately a later milestone; the stable observation boundary is ready for them.

## Windows one-click download

Non-technical users on Windows do not need Python or Node. Download `UrbanUAVSimulator.exe` from the latest [GitHub release](../../releases), double-click it, and the simulator opens in the default browser (a console window stays open while it runs; close it to stop). Campaign outputs are written to `%USERPROFILE%\UrbanUAVSimulator\outputs`. Windows SmartScreen may warn because the executable is unsigned — choose "More info → Run anyway".

The executable is built by the `Windows executable` GitHub Actions workflow (PyInstaller, on tag pushes `v*` or manual dispatch), which also smoke-tests that the packaged server answers before publishing.

## Requirements and setup

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Node.js and npm
- A modern browser; WebGPU is preferred but not required

```bash
make setup
make test
```

`make test` runs the Python suite, frontend unit tests, and TypeScript type checking. Use `make lint` for Ruff.

## Run the simulator

Start the API and Vite development UI together:

```bash
make dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` to FastAPI on port 8000.

For a production-like local launch, build the frontend and serve both the UI and API from FastAPI:

```bash
make serve
```

Open `http://127.0.0.1:8000`. The API contract remains at `http://127.0.0.1:8000/docs`.

Run a quick paired campaign from the command line:

```bash
uv run python -m uavsim.cli campaign \
  --config prototype \
  --runs 10 \
  --workers 1 \
  --seed 42 \
  --ablation all \
  --output outputs/quick
```

Run the first-milestone 10,000-run evaluation:

```bash
uv run python -m uavsim.cli campaign \
  --config mid_tier \
  --runs 10000 \
  --workers auto \
  --seed 42 \
  --ablation all \
  --output outputs/mid-tier-10k \
  --yes
```

`--runs` means runs **per selected sensor set**. With `--ablation all`, 10,000 means 50,000 total simulations. Start with 10–100 runs to validate the machine and assumptions before committing to that workload.

A single replay-bearing run can be inspected without writing campaign artifacts:

```bash
uv run python -m uavsim.cli run --config prototype --seed 42 --run-id 0 --ablation full
```

Benchmark selected full-system campaign sizes (the option is repeated):

```bash
uv run python -m uavsim.cli benchmark \
  --config prototype \
  --size 100 \
  --size 1000 \
  --size 10000 \
  --workers auto \
  --seed 42 \
  --yes
```

## Preset assumptions

All presets share the same 60 s, 0.1 s-step urban scenario and five-node geometry (four corner posts plus the raised central LiDAR mast). Their values live in `configs/` and are intentionally replaceable.

| Preset | Interpretation | Camera range / angular noise | Acoustic range / angular noise | RF range / angular noise | LiDAR range / base noise |
|---|---|---|---|---|---|
| `prototype` | inexpensive COTS hypothesis | 130 m / 2.5° az, 1.8° el | 110 m / 8° az, 6° el | 250 m / 12° az, 25° el | 100 m / 0.8 m |
| `mid_tier` | improved optics, arrays, and LiDAR | 180 m / 1.2° az, 0.9° el | 160 m / 4° az, 3° el | 300 m / 8° az, 18° el | 160 m / 0.35 m |
| `deployment` | ambitious high-quality envelope | 240 m / 0.55° az, 0.40° el | 220 m / 2° az, 1.5° el | 400 m / 4° az, 10° el | 230 m / 0.15 m |

These are model parameters, not specifications for named products. Detection probability and clutter assumptions are also preset-specific; inspect the YAML before interpreting results.

## Metrics

- **Detection time (s):** first confirmed estimate within 20 m 3D error; non-detections are censored and counted separately.
- **Position RMSE (m):** 3D error across confirmed, time-aligned estimates.
- **Track availability:** fraction of truth timestamps after first valid detection with a confirmed estimate.
- **Accepted false alarms/min:** evaluator-labelled clutter accepted by fusion, normalized by duration. Fusion never receives the clutter label.
- **False-track probability:** fraction of runs that confirm a track but never enter the 20 m valid-detection bound.
- **Ablation delta:** ablated result minus the full system on the same paired seed/run ID. Positive does not universally mean better; the UI labels the preferred direction for every metric.

The evaluator alone sees ground truth. Sensor observations share one immutable envelope containing timestamp, sensor ID, modality, measurement, covariance, and confidence. Evaluation-only clutter metadata is removed before fusion.

## Outputs and reproducibility

Each campaign directory contains:

- `aggregate.json` — dependency/seed metadata, aggregate distributions, failures, and paired deltas
- `runs.csv` — one row per run and sensor set
- `config.yaml` — normalized configuration used
- `replay.json` — one bounded replay selected by run ID and ablation

Given the same code, configuration, root seed, and run IDs, worker scheduling does not change numerical results. The aggregate records elapsed time and worker count, so ignore those operational fields when comparing one-worker and multi-worker runs.

## Architecture

```text
truth + trajectory ──> idealized sensors ──> observation envelopes ──> EKF
       │                                                               │
       └──────────────── evaluator-only ground truth ──────────────────┘
                                      │
                         metrics + bounded replay
                                      │
                       CLI artifacts / FastAPI / UI
```

- `uavsim/`: configuration, truth, sensors, EKF, evaluation, Monte Carlo, artifacts, CLI
- `server/`: bounded in-memory jobs and typed API DTOs
- `frontend/`: campaign controls, replay, analytics, and ablations
- `configs/`: prototype, mid-tier, and deployment hypotheses
- `tests/`: contracts, numerical behavior, reproducibility, API, CLI, and packaging

Server jobs are in-memory and single-host. Restarting the server loses job state, although completed campaign artifacts remain on disk. This is intentional for the local test milestone.

## Verification commands

```bash
UV_CACHE_DIR=/private/tmp/uavsim-uv-cache uv run python -m pytest
uv run python -m ruff check uavsim server tests
npm --prefix frontend test -- --run
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

The Vite build currently reports a size warning for the Three.js/WebGPU chunks. It does not prevent the build or fallback modes from working. Bundle splitting is a later performance improvement, not a simulation-correctness issue.
