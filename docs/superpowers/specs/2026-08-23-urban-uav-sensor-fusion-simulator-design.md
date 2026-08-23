# Urban UAV Sensor-Fusion Simulator Design

**Date:** 2026-08-23

**Status:** Approved

**Milestone:** Pure-Python simulator, Monte Carlo evaluation, and local analysis frontend

## Purpose

Build a reproducible simulator that tests whether camera, acoustic, and LiDAR observations can support timely 3D UAV tracking in a synthetic 200 m by 200 m arid urban block. The milestone must expose sensor limitations, fusion behavior, false alarms, and ablation results without presenting synthetic performance as field validation.

The initial environment is inspired by the geometry and visual character of Riyadh-area urban and industrial sites. It is not a digital twin of Riyadh, an airport, or an oil refinery. Site-specific maps, materials, propagation measurements, safety constraints, and sensor calibration belong to a later Gazebo/ROS 2 and field-data phase.

## Scope

Milestone 1 includes:

- one UAV following a reproducible 3D trajectory;
- a synthetic 200 m by 200 m urban block with configurable box-shaped buildings;
- four fixed sensor nodes;
- noisy camera and acoustic azimuth/elevation observations at all four nodes;
- one LiDAR 3D-position sensor colocated with one node;
- missed detections, clutter observations, confidence, and measurement covariance;
- a constant-velocity extended Kalman filter with innovation gating and nearest-neighbour association;
- prototype, mid-tier, and deployment parameter presets;
- deterministic Monte Carlo execution up to 10,000 runs;
- detection-time, position-RMSE, track-availability, false-alarm, and sensor-ablation metrics;
- a FastAPI server and React/TypeScript analysis interface;
- a WebGPU-first 3D scene with a WebGL 2 fallback;
- a capability-gated TypeGPU visual enhancement;
- tests, documentation, reproducible run commands, and JSON/CSV outputs.

Milestone 1 excludes authentication, databases, cloud deployment, multi-target tracking, target classification, real maps, photorealistic assets, RF or Wi-Fi sensing, detailed acoustic propagation, detailed weather physics, ROS 2, Gazebo, and claims about particular commercial sensors.

## Design Principles

1. Ground truth is private to truth generation, sensor simulation, and evaluation. Fusion and the frontend receive observations and estimates, never a truth-world object.
2. Every observation uses one immutable, timestamped envelope with covariance and confidence.
3. A root seed deterministically derives scenario, sensor, clutter, and run seeds. Results must not depend on worker scheduling.
4. Scientific computation stays in Python. The frontend visualizes server-produced data and does not calculate authoritative metrics.
5. Presets describe assumed performance envelopes, not vendor specifications or deployment guarantees.
6. TypeGPU is an optional visual enhancement, not a simulation dependency or metric source.
7. The implementation remains small enough to understand and replace when real data changes an assumption.

## Repository Architecture

```text
urban-uav-sim/
├── pyproject.toml
├── README.md
├── Makefile
├── configs/
│   ├── prototype.yaml
│   ├── mid_tier.yaml
│   └── deployment.yaml
├── src/uavsim/
│   ├── config.py
│   ├── contracts.py
│   ├── truth.py
│   ├── trajectories.py
│   ├── sensors/
│   │   ├── bearing.py
│   │   └── lidar.py
│   ├── fusion/
│   │   └── ekf.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── monte_carlo.py
│   ├── artifacts.py
│   └── cli.py
├── server/
│   └── app.py
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── api.ts
│       ├── App.tsx
│       ├── components/
│       ├── scene/
│       └── styles/
└── tests/
    ├── test_contracts.py
    ├── test_truth.py
    ├── test_sensors.py
    ├── test_ekf.py
    ├── test_metrics.py
    ├── test_monte_carlo.py
    ├── test_api.py
    └── test_cli.py
```

Python uses a `src` layout. Modules are divided by responsibility rather than introducing a plugin framework. ROS 2 and Gazebo will later translate their messages into the same observation contract at the system boundary.

## Domain Contracts

### Truth state

At time `t`, the UAV truth state is:

```text
[x, y, z, vx, vy, vz]
```

Positions are metres in a local east-north-up frame. Velocities are metres per second, angles are radians, timestamps are seconds from scenario start, and covariance uses matching SI units.

Truth samples contain timestamp, state vector, and UAV identifier. Fusion APIs do not accept this type.

### Observation

Every sensor emits the same envelope:

```text
Observation(
    timestamp: float,
    sensor_id: str,
    modality: "camera" | "acoustic" | "lidar",
    measurement: ndarray,
    covariance: ndarray,
    confidence: float,
    is_clutter: bool,
)
```

`is_clutter` is evaluation metadata. It is stripped before observations enter fusion. Camera and acoustic measurements are `[azimuth, elevation]` with 2 by 2 covariance. LiDAR measurements are `[x, y, z]` with 3 by 3 covariance. Confidence lies in `[0, 1]` and can affect association priority, but it does not replace covariance.

### Estimate

The tracker emits timestamp, six-dimensional state estimate, 6 by 6 covariance, confirmation state, update sensor ID, innovation distance, and association outcome. Evaluation joins estimates with truth by timestamp outside the tracker.

## Environment and Trajectory

The local scene spans `x=[0, 200]`, `y=[0, 200]`, and `z=[0, 120]` metres. Four sensor nodes sit near the corners but remain configurable. Rectangular building footprints and heights provide visual structure and deterministic line-of-sight occlusion.

The default UAV trajectory crosses the block with smooth horizontal turns and bounded vertical movement. A seeded trajectory generator varies entry edge, speed, altitude, turn timing, and acceleration within preset ranges. It rejects trajectories that leave the configured volume or intersect a building.

The truth integrator uses a fixed time step. Process perturbations are drawn from seed-derived random streams so a run can be replayed exactly.

## Sensor Models

### Camera bearing

Each camera checks range, field of view, and line of sight. A visible target is detected with the configured probability. A detection produces noisy azimuth and elevation using a zero-mean Gaussian with preset covariance. Confidence decreases with range, angular noise magnitude, and proximity to the field-of-view boundary.

### Acoustic bearing

Each acoustic array checks range but does not use optical line of sight. Detection probability and angular covariance degrade with range and a configurable scalar ambient-noise condition. This is an idealized bearing model; it does not claim to model wind, diffraction, or site-specific multipath.

### LiDAR position

One node emits a noisy 3D position when the target is within range and line of sight. Axis covariance grows with range. The model does not simulate individual point-cloud returns in this milestone.

### Misses and clutter

Each sensor can miss a target according to its detection probability. False observations follow a per-sensor Poisson rate. Bearing clutter is sampled uniformly within the sensor field of view; LiDAR clutter is sampled within its observable volume. Clutter labels exist only in the evaluator copy of each observation.

## Fusion

The tracker uses a six-state constant-velocity EKF:

```text
x = [px, py, pz, vx, vy, vz]
```

Prediction uses elapsed observation time and configurable white-acceleration process noise. Camera and acoustic updates use the nonlinear azimuth/elevation measurement function and analytic Jacobian. LiDAR uses a linear position update.

For each timestamp, observations are grouped by modality and processed deterministically by sensor ID. Candidate measurements are filtered using a chi-square normalized-innovation gate appropriate to measurement dimension. The accepted candidate is the one with the smallest confidence-adjusted innovation distance. Rejected observations cannot update state.

The track initializes from a LiDAR position when available. If LiDAR is ablated, it initializes by least-squares triangulation from at least two sufficiently separated bearing observations within a short time window. A track becomes confirmed after a configurable number of accepted updates within a configurable interval and becomes unavailable after a configurable coast interval.

## Configuration Presets

YAML configuration is validated into immutable Python dataclasses. Each preset includes world bounds, fixed time step, duration, building geometry, sensor placement, ranges, fields of view, noise covariance, detection probability, clutter rate, EKF process noise, gating threshold, confirmation logic, and Monte Carlo defaults.

- `prototype.yaml` represents inexpensive COTS sensors with shorter range, larger noise, more misses, and more clutter.
- `mid_tier.yaml` represents improved arrays, optics, and LiDAR without assuming military-grade performance.
- `deployment.yaml` represents an ambitious high-quality envelope that still requires field validation.

The README labels all three presets as hypotheses. Values remain centralized in configuration so later measurements can replace them without changing algorithms.

## Monte Carlo and Ablations

One run consists of truth generation, observation generation, tracking, and evaluation. A campaign executes deterministic run IDs using seeds derived from `(root_seed, preset, ablation, run_id)`. Parallel workers return compact per-run metrics; full trajectories are retained only for explicitly selected replay runs.

Every campaign runs four sensor sets:

1. full system;
2. camera removed;
3. acoustic removed;
4. LiDAR removed.

The standard 10,000-run command means 10,000 runs per selected sensor set. The CLI must state the resulting total before execution. A quick command uses fewer runs for local validation and dashboard demonstration.

## Metric Definitions

- **Detection time:** seconds from scenario start until the first confirmed estimate whose 3D position error is no more than 20 metres. Runs without such an estimate are censored and separately counted as failures.
- **Position RMSE:** square root of the mean squared 3D position error across confirmed, time-aligned estimates.
- **Track availability:** fraction of truth timestamps after first valid detection that contain a confirmed, non-stale estimate.
- **Accepted false-alarm rate:** clutter-labelled observations accepted by the tracker divided by scenario minutes. The label is inspected only after association.
- **False-track probability:** fraction of runs where a track confirms but never comes within 20 metres of truth.
- **Ablation delta:** each ablated campaign metric minus the full-system metric under paired seeds. Failure-rate deltas are reported directly; continuous metrics report median paired deltas with percentile intervals.

Aggregate output includes sample count, failures, median, mean, standard deviation, and 5th/50th/95th percentiles where meaningful. JSON preserves complete aggregate data; CSV contains tidy per-run metrics.

## API and Job Model

FastAPI provides:

- `GET /api/configs` for preset summaries;
- `POST /api/runs` to start a validated quick run or campaign;
- `GET /api/runs/{job_id}` for state and progress;
- `GET /api/runs/{job_id}/results` for aggregate metrics;
- `GET /api/runs/{job_id}/replay` for one bounded trajectory replay;
- `DELETE /api/runs/{job_id}` to cancel an in-process job.

Jobs are in-memory and single-host. Results are written atomically to a configurable local output directory. Server restart loses job state but not completed result files. This is sufficient for a local test environment and avoids adding a database or queue.

The API never exposes an unrestricted filesystem path or arbitrary Python configuration. It accepts named presets plus bounded overrides for seed, run count, and ablation selection.

## Frontend Experience

The React/TypeScript application uses a dark, high-contrast command-centre visual language with warm arid terrain, cyan sensor graphics, amber warnings, and restrained bloom-like accents. It must remain readable rather than imitate a fictional military interface.

The experience has four focused views:

1. **Mission overview:** site, preset, seed, sensor status, run controls, progress, and headline metrics.
2. **3D replay:** urban block, buildings, sensor nodes, coverage volumes, UAV truth path for post-run analysis, EKF path, observations, uncertainty ellipsoid, camera controls, timeline, and playback speed.
3. **Monte Carlo analysis:** detection-time distribution, RMSE distribution, track availability, false-alarm rates, failures, and percentile summaries.
4. **Ablation comparison:** modality cards, paired deltas, comparative distributions, and a concise explanation of what changed.

The frontend distinguishes truth and estimate visually and labels truth as evaluation-only. It includes reduced-motion behavior, keyboard-operable controls, visible focus states, sufficient contrast, loading/empty/error states, and responsive layouts down to tablet width.

## WebGPU and TypeGPU Boundary

React Three Fiber uses Three.js `WebGPURenderer`, which prefers WebGPU and can fall back to WebGL 2. Standard scene geometry, trajectory lines, sensor nodes, and data inspection must work on both backends.

On WebGPU-capable devices, a dynamically loaded TypeGPU module enhances the scene with animated scan pulses, soft volumetric sensor boundaries, atmospheric noise, uncertainty-field shading, and instanced observation particles. The enhancement consumes already computed visualization data and produces no authoritative numerical output.

If TypeGPU initialization or shader compilation fails, the frontend records a diagnostic and switches to standard Three.js materials without failing the run or analysis views. Automated tests verify capability detection and fallback selection. This constraint avoids making `@typegpu/three` and its WebGPU-only behavior a requirement for the entire interface.

## Outputs and Reproducibility

Each campaign output directory contains:

- normalized configuration and dependency versions;
- root seed and deterministic seed scheme version;
- aggregate JSON;
- tidy per-run CSV;
- one bounded replay JSON;
- runtime and worker-count metadata.

The CLI prints the preset, seed, requested runs per sensor set, selected ablations, total run count, output location, and elapsed time. Re-running with the same code version, configuration, and root seed must reproduce numerical outputs regardless of worker count.

## Error Handling

Configuration errors fail before execution with the invalid field and allowed range. Numerical inputs must be finite; covariance matrices must have correct dimensions, be symmetric, and be positive definite. Sensor models return no observation for valid misses or occlusion rather than raising errors.

A failed Monte Carlo run records its run ID and exception category, then fails the campaign unless the failure was explicit cancellation. Partial aggregate results are not presented as complete. API errors use stable machine-readable codes and user-facing messages. Frontend errors preserve controls needed to return to a valid state.

## Testing Strategy

Python tests use pytest and follow test-first development:

- contract validation and truth/fusion separation;
- deterministic trajectory and seed derivation;
- bearing geometry, angle wrapping, covariance, line of sight, misses, and clutter;
- LiDAR range, occlusion, and covariance behavior;
- EKF prediction, bearing Jacobian, LiDAR update, gating, association, initialization, confirmation, and coasting;
- metric definitions including censored detections and false tracks;
- paired ablations and worker-count reproducibility;
- CLI output and artifact schemas;
- FastAPI validation, job progress, result retrieval, and cancellation.

Frontend tests use Vitest and Testing Library for controls, state, API failure behavior, TypeGPU capability selection, and accessibility-critical interactions. One Playwright smoke test opens the app, starts a tiny run, waits for completion, and verifies the four result views. Numerical correctness is tested in Python, not through pixels.

## Verification and Performance Targets

Milestone 1 is accepted when:

1. The same root seed produces identical observations and metrics with one worker and multiple workers.
2. Fusion APIs cannot receive truth-state objects, and the frontend receives truth only in the explicitly labelled replay endpoint.
3. A deterministic noise-free geometry test reconstructs the expected trajectory within numerical tolerance.
4. A seeded nominal scenario confirms a track and stays below a test-defined 3D RMSE bound.
5. All four sensor sets produce separately identified, paired metrics.
6. Accepted clutter and false-track metrics are verified using controlled fixtures.
7. The 10,000-run command streams compact results without retaining all trajectories in memory.
8. Python tests, frontend tests, type checking, production build, and the browser smoke test pass.
9. A benchmark reports wall-clock time and peak resident memory for 100, 1,000, and 10,000 quick-model runs on the test machine. No fixed runtime promise is made before the first benchmark.
10. The app remains usable when WebGPU or TypeGPU is unavailable.

## Later Integration

ROS 2 and Gazebo integration will be added through adapters that translate simulated sensor messages into the observation envelope. The Python truth simulator remains useful for fast Monte Carlo work, while Gazebo supplies richer occlusion, camera, and LiDAR behavior. Site-specific acoustic and environmental models require measured data and are separate validation work, not an automatic upgrade from this milestone.
