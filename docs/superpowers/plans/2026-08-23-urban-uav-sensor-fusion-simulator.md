# Urban UAV Sensor-Fusion Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic 3D urban UAV sensor-fusion simulator, 10,000-run Monte Carlo evaluator, FastAPI service, and polished React/WebGPU analysis interface.

**Architecture:** A dependency-light Python core owns truth, idealized sensors, EKF fusion, metrics, and artifacts. FastAPI exposes bounded in-process jobs and immutable result DTOs. A React/TypeScript client renders analytical views and a Three.js replay; TypeGPU is a dynamically loaded, non-authoritative enhancement.

**Tech Stack:** Python 3.12, NumPy, PyYAML, FastAPI, Uvicorn, pytest, React 19, TypeScript, Vite, TanStack Query, Zustand, ECharts, Three.js WebGPURenderer, React Three Fiber, Vitest, Testing Library, Playwright, TypeGPU.

**Spec:** `docs/superpowers/specs/2026-08-23-urban-uav-sensor-fusion-simulator-design.md`

## Global Constraints

- Use metres, seconds, radians, and a local east-north-up coordinate frame.
- Use the six-state vector `[x, y, z, vx, vy, vz]` for truth and fusion.
- Fusion APIs must not accept truth-state objects or clutter labels.
- Derive every random stream from a root seed and stable integer identifiers; worker count must not affect results.
- Treat prototype, mid-tier, and deployment configurations as hypotheses, not vendor claims.
- Keep authoritative simulation, fusion, and metrics in Python.
- TypeGPU must be optional and must not produce metric values.
- The base analysis interface must remain usable without WebGPU or TypeGPU.
- Use test-first development for every production behavior.
- Do not add authentication, databases, cloud deployment, multi-target tracking, classification, real maps, ROS 2, or Gazebo in this milestone.

## Locked Baseline Assumptions

These are synthetic starting hypotheses, not measured or vendor-backed performance:

- Scenario duration: 60 seconds; fixed truth and fusion step: 0.1 seconds so the 10 Hz sensor presets are represented without interpolation.
- World bounds: `[0, 200]` metres east, `[0, 200]` metres north, and `[0, 120]` metres up.
- Sensor nodes: `(10, 10, 8)`, `(190, 10, 8)`, `(190, 190, 8)`, and `(10, 190, 8)` metres; the first node also carries LiDAR.
- Buildings `(x_min, x_max, y_min, y_max, height)` in metres: `(25,55,25,60,22)`, `(75,105,18,48,35)`, `(130,175,25,55,18)`, `(20,60,90,135,28)`, `(82,118,78,122,45)`, `(145,182,88,130,32)`, `(35,72,155,188,20)`, and `(120,160,150,185,38)`.
- Camera field of view: 120 degrees horizontal and 70 degrees vertical; acoustic field of view: 360 degrees horizontal and 120 degrees vertical.
- Prototype camera: 130 metre range, 5 Hz, 0.72 detection probability, 2.5/1.8 degree azimuth/elevation standard deviation, and 0.04 clutter observations per second.
- Mid-tier camera: 180 metre range, 5 Hz, 0.86 detection probability, 1.2/0.9 degree standard deviation, and 0.02 clutter observations per second.
- Deployment camera: 240 metre range, 10 Hz, 0.94 detection probability, 0.55/0.40 degree standard deviation, and 0.01 clutter observations per second.
- Prototype acoustic: 110 metre range, 5 Hz, 0.58 detection probability, 8/6 degree standard deviation, and 0.08 clutter observations per second.
- Mid-tier acoustic: 160 metre range, 10 Hz, 0.76 detection probability, 4/3 degree standard deviation, and 0.04 clutter observations per second.
- Deployment acoustic: 220 metre range, 10 Hz, 0.88 detection probability, 2/1.5 degree standard deviation, and 0.02 clutter observations per second.
- Prototype LiDAR: 100 metre range, 5 Hz, 0.82 detection probability, per-axis standard deviation `0.8 + 0.008 * range` metres, and 0.02 clutter observations per second.
- Mid-tier LiDAR: 160 metre range, 10 Hz, 0.92 detection probability, per-axis standard deviation `0.35 + 0.004 * range` metres, and 0.01 clutter observations per second.
- Deployment LiDAR: 230 metre range, 10 Hz, 0.97 detection probability, per-axis standard deviation `0.15 + 0.002 * range` metres, and 0.005 clutter observations per second.
- EKF acceleration standard deviation: 2 metres per second squared; bearing gate: chi-square 9.21; position gate: chi-square 11.34; confirmation: 3 accepted updates within 2 seconds; coast expiry: 3 seconds.
- Default instantaneous trajectory envelope: 0 to 15 metres per second, allowing realistic slowing or hovering inside the small block, and 25 to 80 metres altitude.
- Valid detection error threshold: 20 metres.

## Target File Map

- `pyproject.toml`: Python metadata, dependencies, CLI entry point, and test configuration.
- `Makefile`: concise setup, test, run, benchmark, and frontend commands.
- `configs/*.yaml`: three explicit sensor-performance hypotheses.
- `src/uavsim/contracts.py`: immutable truth, observation, fusion-observation, estimate, and result types.
- `src/uavsim/config.py`: immutable validated configuration types and YAML loader.
- `src/uavsim/seeding.py`: scheduling-independent seed derivation.
- `src/uavsim/truth.py`: world geometry, occlusion, and truth simulation.
- `src/uavsim/trajectories.py`: bounded seeded UAV trajectory generation.
- `src/uavsim/sensors/bearing.py`: camera and acoustic bearing models.
- `src/uavsim/sensors/lidar.py`: idealized LiDAR position model.
- `src/uavsim/fusion/ekf.py`: initialization, prediction, gating, association, updates, confirmation, and coasting.
- `src/uavsim/evaluation/metrics.py`: per-run and paired-ablation metrics.
- `src/uavsim/evaluation/monte_carlo.py`: deterministic sequential/parallel campaigns.
- `src/uavsim/artifacts.py`: atomic JSON/CSV/config/replay writing.
- `src/uavsim/cli.py`: `run`, `campaign`, and `benchmark` commands.
- `server/app.py`: FastAPI job service and static frontend hosting.
- `frontend/src/api.ts`: typed API client.
- `frontend/src/app/*`: application state and layout.
- `frontend/src/scene/*`: WebGPU-first replay and optional TypeGPU layer.
- `frontend/src/features/*`: overview, analytics, and ablation panels.
- `tests/*`: Python behavior, API, CLI, and determinism tests.
- `frontend/src/**/*.test.tsx`: component and capability tests.
- `frontend/e2e/smoke.spec.ts`: browser smoke test.
- `README.md`: assumptions, limits, setup, and exact run commands.

---

### Task 1: Project foundation, contracts, configuration, and deterministic seeds

**Files:**
- Create: `pyproject.toml`
- Create: `Makefile`
- Create: `src/uavsim/__init__.py`
- Create: `src/uavsim/contracts.py`
- Create: `src/uavsim/config.py`
- Create: `src/uavsim/seeding.py`
- Create: `configs/prototype.yaml`
- Create: `configs/mid_tier.yaml`
- Create: `configs/deployment.yaml`
- Test: `tests/test_contracts.py`
- Test: `tests/test_config.py`
- Test: `tests/test_seeding.py`

**Interfaces:**
- Produces: `TruthSample`, `Observation`, `FusionObservation`, `TrackEstimate`, `SensorNode`, `SimulatorConfig`.
- Produces: `load_config(path: Path) -> SimulatorConfig`.
- Produces: `derive_seed(root_seed: int, *parts: str | int) -> int` and `rng_for(root_seed: int, *parts: str | int) -> numpy.random.Generator`.

- [ ] **Step 1: Write failing contract tests**

```python
def test_observation_strips_evaluation_metadata_before_fusion() -> None:
    observation = Observation(
        timestamp=1.0,
        sensor_id="north-west-camera",
        modality=Modality.CAMERA,
        measurement=np.array([0.2, 0.1]),
        covariance=np.diag([0.01, 0.02]),
        confidence=0.8,
        is_clutter=True,
    )

    fusion_observation = observation.for_fusion()

    assert isinstance(fusion_observation, FusionObservation)
    assert not hasattr(fusion_observation, "is_clutter")


def test_observation_rejects_non_positive_definite_covariance() -> None:
    with pytest.raises(ValueError, match="positive definite"):
        Observation(
            timestamp=0.0,
            sensor_id="lidar-1",
            modality=Modality.LIDAR,
            measurement=np.zeros(3),
            covariance=np.diag([1.0, 0.0, 1.0]),
            confidence=1.0,
            is_clutter=False,
        )
```

- [ ] **Step 2: Run the contract tests and verify missing-module failures**

Run: `python -m pytest tests/test_contracts.py -q`

Expected: collection fails because `uavsim.contracts` does not exist.

- [ ] **Step 3: Implement immutable contracts with dimensional validation**

Use frozen dataclasses, copy incoming arrays, make stored arrays read-only, validate finite values, enforce modality dimensions, enforce confidence in `[0, 1]`, and check covariance symmetry and positive definiteness with `numpy.linalg.cholesky`.

```python
class Modality(StrEnum):
    CAMERA = "camera"
    ACOUSTIC = "acoustic"
    LIDAR = "lidar"


@dataclass(frozen=True, slots=True)
class Observation:
    timestamp: float
    sensor_id: str
    modality: Modality
    measurement: NDArray[np.float64]
    covariance: NDArray[np.float64]
    confidence: float
    is_clutter: bool

    def for_fusion(self) -> FusionObservation:
        return FusionObservation(
            timestamp=self.timestamp,
            sensor_id=self.sensor_id,
            modality=self.modality,
            measurement=self.measurement,
            covariance=self.covariance,
            confidence=self.confidence,
        )
```

- [ ] **Step 4: Run contract tests and verify they pass**

Run: `python -m pytest tests/test_contracts.py -q`

Expected: all contract tests pass.

- [ ] **Step 5: Write failing configuration and seed tests**

```python
def test_load_config_exposes_four_nodes_and_one_lidar() -> None:
    config = load_config(Path("configs/prototype.yaml"))
    assert len(config.sensor_nodes) == 4
    assert sum(node.lidar is not None for node in config.sensor_nodes) == 1
    assert config.world.size_m == (200.0, 200.0, 120.0)


def test_seed_derivation_is_stable_and_order_sensitive() -> None:
    assert derive_seed(42, "prototype", "full", 7) == derive_seed(42, "prototype", "full", 7)
    assert derive_seed(42, "prototype", "full", 7) != derive_seed(42, "full", "prototype", 7)
```

- [ ] **Step 6: Run configuration and seed tests and verify expected failures**

Run: `python -m pytest tests/test_config.py tests/test_seeding.py -q`

Expected: failures because config loading and seed derivation are not implemented.

- [ ] **Step 7: Implement configuration and seed derivation**

Use SHA-256 over a versioned, length-prefixed encoding and take the first unsigned 64 bits. Load YAML through `yaml.safe_load`, reject unknown fields, and validate ranges in frozen dataclasses. Put all assumed numeric values in the three YAML files; use the same geometry and progressively lower noise/miss/clutter envelopes across tiers.

```python
def derive_seed(root_seed: int, *parts: str | int) -> int:
    digest = hashlib.sha256(b"uavsim-seed-v1")
    for part in (root_seed, *parts):
        encoded = str(part).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big", signed=False)
```

- [ ] **Step 8: Verify foundation tests and static checks**

Run: `python -m pytest tests/test_contracts.py tests/test_config.py tests/test_seeding.py -q`

Run: `python -m ruff check src tests`

Expected: all tests and checks pass.

- [ ] **Step 9: Commit the foundation**

```bash
git add pyproject.toml Makefile configs src/uavsim tests/test_contracts.py tests/test_config.py tests/test_seeding.py
git commit -m "feat: establish simulator contracts and configuration"
```

---

### Task 2: Urban truth world and seeded 3D trajectories

**Files:**
- Create: `src/uavsim/geometry.py`
- Create: `src/uavsim/truth.py`
- Create: `src/uavsim/trajectories.py`
- Test: `tests/test_geometry.py`
- Test: `tests/test_truth.py`

**Interfaces:**
- Consumes: `SimulatorConfig`, `TruthSample`, `rng_for`.
- Produces: `Building`, `World`, `line_of_sight(origin, target, buildings) -> bool`.
- Produces: `generate_trajectory(config: SimulatorConfig, run_seed: int) -> tuple[TruthSample, ...]`.

- [ ] **Step 1: Write failing geometry tests**

```python
def test_building_blocks_line_segment_that_crosses_its_volume() -> None:
    building = Building(x_min=40, x_max=60, y_min=40, y_max=60, height=30)
    assert not line_of_sight(np.array([0, 50, 5]), np.array([100, 50, 20]), (building,))


def test_building_does_not_block_segment_above_roof() -> None:
    building = Building(x_min=40, x_max=60, y_min=40, y_max=60, height=30)
    assert line_of_sight(np.array([0, 50, 40]), np.array([100, 50, 40]), (building,))
```

- [ ] **Step 2: Verify geometry tests fail, then implement slab-based segment/AABB intersection**

Run: `python -m pytest tests/test_geometry.py -q`

Implement a focused segment-versus-axis-aligned-box test that treats touching an opaque building as occlusion. Run the test again and require a pass.

- [ ] **Step 3: Write failing trajectory tests**

```python
def test_trajectory_is_reproducible_bounded_and_collision_free(prototype_config) -> None:
    first = generate_trajectory(prototype_config, run_seed=1234)
    second = generate_trajectory(prototype_config, run_seed=1234)
    assert first == second
    assert first[0].timestamp == 0.0
    assert first[-1].timestamp == prototype_config.scenario.duration_s
    for sample in first:
        assert 0 <= sample.state[0] <= 200
        assert 0 <= sample.state[1] <= 200
        assert 0 < sample.state[2] <= 120
        assert not prototype_config.world.contains_building_point(sample.state[:3])
```

- [ ] **Step 4: Verify trajectory tests fail, then implement the minimal generator**

Generate a cubic Bézier horizontal path from a seeded entry edge to the opposite edge, a bounded sinusoidal altitude change, and analytic velocities sampled at the fixed time step. Re-sample invalid control points using the same RNG, with a deterministic maximum-attempt failure.

- [ ] **Step 5: Verify truth behavior**

Run: `python -m pytest tests/test_geometry.py tests/test_truth.py -q`

Expected: geometry, reproducibility, duration, bounds, velocity, and collision tests pass.

- [ ] **Step 6: Commit truth generation**

```bash
git add src/uavsim/geometry.py src/uavsim/truth.py src/uavsim/trajectories.py tests/test_geometry.py tests/test_truth.py
git commit -m "feat: generate deterministic urban UAV truth"
```

---

### Task 3: Idealized bearing and LiDAR sensor models

**Files:**
- Create: `src/uavsim/sensors/__init__.py`
- Create: `src/uavsim/sensors/bearing.py`
- Create: `src/uavsim/sensors/lidar.py`
- Create: `src/uavsim/sensors/suite.py`
- Test: `tests/test_bearing_sensor.py`
- Test: `tests/test_lidar_sensor.py`
- Test: `tests/test_sensor_suite.py`

**Interfaces:**
- Consumes: `TruthSample`, `World`, sensor config, and a per-sensor RNG.
- Produces: `bearing_from(origin, target) -> ndarray` and `wrap_angle(angle) -> float`.
- Produces: `BearingSensor.observe(truth, world, rng) -> tuple[Observation, ...]`.
- Produces: `LidarSensor.observe(truth, world, rng) -> tuple[Observation, ...]`.
- Produces: `SensorSuite.observe(truth) -> tuple[Observation, ...]` sorted by timestamp and sensor ID.

- [ ] **Step 1: Write failing bearing geometry and covariance tests**

```python
def test_bearing_uses_azimuth_and_elevation() -> None:
    result = bearing_from(np.zeros(3), np.array([1.0, 1.0, np.sqrt(2.0)]))
    np.testing.assert_allclose(result, [np.pi / 4, np.pi / 4])


def test_noise_free_camera_emits_exact_bearing(visible_truth, noise_free_camera, clear_world) -> None:
    observations = noise_free_camera.observe(visible_truth, clear_world, np.random.default_rng(1))
    assert len(observations) == 1
    np.testing.assert_allclose(observations[0].measurement, expected_bearing)
    assert observations[0].covariance.shape == (2, 2)
```

- [ ] **Step 2: Verify bearing tests fail, implement bearing sensor, and verify pass**

Apply range, field-of-view, line-of-sight only for camera, probability of detection, Gaussian angular noise, angle wrapping, range/FOV confidence, and Poisson clutter. Acoustic detection includes the configured ambient-noise multiplier and ignores optical occlusion.

- [ ] **Step 3: Write failing LiDAR tests**

```python
def test_lidar_position_noise_is_seed_reproducible(visible_truth, lidar, clear_world) -> None:
    first = lidar.observe(visible_truth, clear_world, np.random.default_rng(9))
    second = lidar.observe(visible_truth, clear_world, np.random.default_rng(9))
    np.testing.assert_array_equal(first[0].measurement, second[0].measurement)
    assert first[0].covariance[0, 0] < lidar.observe(farther_truth, clear_world, np.random.default_rng(9))[0].covariance[0, 0]
```

- [ ] **Step 4: Verify LiDAR tests fail, implement position sensor, and verify pass**

Apply range, line-of-sight, probability of detection, range-scaled diagonal covariance, Gaussian noise, confidence, and Poisson volume clutter.

- [ ] **Step 5: Write failing suite-isolation test**

```python
def test_sensor_streams_do_not_change_when_unrelated_sensor_is_disabled(prototype_config, truth) -> None:
    full = SensorSuite.from_config(prototype_config, root_seed=77)
    without_acoustic = SensorSuite.from_config(prototype_config.without("acoustic"), root_seed=77)
    full_camera = [o for t in truth for o in full.observe(t) if o.modality is Modality.CAMERA]
    ablated_camera = [o for t in truth for o in without_acoustic.observe(t) if o.modality is Modality.CAMERA]
    assert_observations_equal(full_camera, ablated_camera)
```

- [ ] **Step 6: Implement independent sensor streams and verify all sensor tests**

Seed each sensor and clutter stream from root seed, run ID, sensor ID, and stream name. Do not share one mutable RNG across modalities.

Run: `python -m pytest tests/test_bearing_sensor.py tests/test_lidar_sensor.py tests/test_sensor_suite.py -q`

- [ ] **Step 7: Commit sensors**

```bash
git add src/uavsim/sensors tests/test_bearing_sensor.py tests/test_lidar_sensor.py tests/test_sensor_suite.py
git commit -m "feat: simulate bearing and lidar observations"
```

---

### Task 4: EKF tracking, gating, association, and lifecycle

**Files:**
- Create: `src/uavsim/fusion/__init__.py`
- Create: `src/uavsim/fusion/ekf.py`
- Create: `src/uavsim/fusion/initialization.py`
- Test: `tests/test_ekf_math.py`
- Test: `tests/test_ekf_association.py`
- Test: `tests/test_ekf_lifecycle.py`

**Interfaces:**
- Consumes: `FusionObservation`, sensor-node positions, and fusion config.
- Produces: `bearing_measurement(state, sensor_position) -> ndarray`.
- Produces: `bearing_jacobian(state, sensor_position) -> ndarray`.
- Produces: `triangulate_bearings(observations, nodes, world_size_m) -> ndarray | None`.
- Produces: `AssociationOutcome(input_index, timestamp, sensor_id, modality, accepted, innovation_distance, reason)` with no truth or clutter metadata.
- Produces: `Tracker(config, nodes, world_size_m)`, `Tracker.process(timestamp, observations) -> TrackEstimate | None`, and `Tracker.last_associations -> tuple[AssociationOutcome, ...]` aligned to the input batch.

- [ ] **Step 1: Write failing prediction and Jacobian tests**

```python
def test_constant_velocity_prediction_advances_position() -> None:
    state = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    predicted, covariance = predict(state, np.eye(6), dt=2.0, acceleration_std=0.0)
    np.testing.assert_allclose(predicted, [9, 12, 15, 4, 5, 6])
    assert covariance.shape == (6, 6)


def test_bearing_jacobian_matches_finite_difference() -> None:
    analytic = bearing_jacobian(TEST_STATE, TEST_SENSOR)
    numeric = finite_difference_jacobian(bearing_measurement, TEST_STATE, TEST_SENSOR)
    np.testing.assert_allclose(analytic, numeric, atol=1e-6)
```

- [ ] **Step 2: Verify failures, implement prediction and bearing math, then verify pass**

Use a white-acceleration process-noise matrix and Joseph-form covariance updates. Normalize azimuth innovations to `[-pi, pi)`.

- [ ] **Step 3: Write failing gating and association tests**

```python
def test_tracker_accepts_nearest_in_gate_observation_only(initialized_tracker) -> None:
    accepted = bearing_observation(azimuth=0.01, confidence=0.9, sensor_id="a")
    clutter = bearing_observation(azimuth=1.8, confidence=1.0, sensor_id="b")
    estimate = initialized_tracker.process(1.0, [clutter, accepted])
    assert estimate.association.sensor_id == "a"
    assert estimate.association.accepted is True


def test_tracker_rejects_out_of_gate_lidar(initialized_tracker) -> None:
    estimate = initialized_tracker.process(1.0, [lidar_observation([190, 190, 100])])
    assert estimate.association.accepted is False
```

- [ ] **Step 4: Implement chi-square gating and deterministic nearest-neighbour association**

Rank accepted candidates by normalized innovation squared divided by `max(confidence, 0.05)`, breaking ties by sensor ID. Process at most one observation per modality per timestamp so duplicated clutter cannot over-weight a time step.

- [ ] **Step 5: Write failing initialization and lifecycle tests**

```python
def test_lidar_initializes_position_with_zero_velocity(uninitialized_tracker) -> None:
    estimate = uninitialized_tracker.process(0.0, [lidar_observation([50, 60, 30])])
    np.testing.assert_allclose(estimate.state, [50, 60, 30, 0, 0, 0])
    assert not estimate.confirmed


def test_two_separated_bearings_initialize_without_lidar(uninitialized_tracker) -> None:
    estimate = uninitialized_tracker.process(0.0, triangulating_bearings())
    np.testing.assert_allclose(estimate.state[:3], [50, 50, 25], atol=0.5)


def test_track_confirms_then_coasts_and_expires(tracker_config) -> None:
    tracker = Tracker(tracker_config, TEST_NODES)
    feed_confirming_updates(tracker)
    assert tracker.current.confirmed
    tracker.process(tracker.current.timestamp + tracker_config.coast_s + 0.01, [])
    assert tracker.current is None
```

- [ ] **Step 6: Implement initialization, confirmation, coasting, and verify tracker tests**

Triangulate rays by least-squares closest point, rejecting insufficient angular separation or solutions outside world bounds. Confirm after the configured accepted-update count within the confirmation window. Emit an unassociated coasting estimate until coast expiry.

Run: `python -m pytest tests/test_ekf_math.py tests/test_ekf_association.py tests/test_ekf_lifecycle.py -q`

- [ ] **Step 7: Commit fusion**

```bash
git add src/uavsim/fusion tests/test_ekf_math.py tests/test_ekf_association.py tests/test_ekf_lifecycle.py
git commit -m "feat: track UAV observations with gated EKF"
```

---

### Task 5: Evaluation metrics and one complete simulation run

**Files:**
- Create: `src/uavsim/evaluation/__init__.py`
- Create: `src/uavsim/evaluation/metrics.py`
- Create: `src/uavsim/simulation.py`
- Test: `tests/test_metrics.py`
- Test: `tests/test_simulation.py`

**Interfaces:**
- Consumes: evaluator observations with clutter labels, truth samples, and estimates.
- Produces: `EvaluatedAssociation(input_index: int, timestamp: float, sensor_id: str, modality: Modality, accepted: bool, innovation_distance: float | None, reason: str, is_clutter: bool)` by joining each `Tracker.last_associations` item to the exact evaluator observation batch item with the same input index.
- Produces: `RunMetrics(run_id: int, ablation: str, detection_time_s: float | None, position_rmse_m: float | None, track_availability: float, accepted_false_alarms_per_min: float, false_track: bool)`.
- Produces: `ReplayData(truth: tuple[TruthSample, ...], observations: tuple[Observation, ...], estimates: tuple[TrackEstimate, ...], associations: tuple[EvaluatedAssociation, ...])`, with every collection capped or uniformly downsampled to at most 2,000 records.
- Produces: `RunResult(metrics: RunMetrics, replay: ReplayData | None)`.
- Produces: `evaluate_run(truth: tuple[TruthSample, ...], estimates: tuple[TrackEstimate, ...], associations: tuple[EvaluatedAssociation, ...], time_step_s: float, valid_detection_error_m: float, duration_s: float, run_id: int, ablation: str) -> RunMetrics`.
- Produces: `run_simulation(config: SimulatorConfig, root_seed: int, run_id: int, ablation: str, keep_replay: bool = False) -> RunResult`.

Metric policy: a tracker-returned estimate is non-stale; coast-expired timestamps return no estimate. RMSE uses confirmed estimates aligned to truth by the fixed timestamp grid. Track availability is the fraction of truth timestamps from first valid detection through scenario end with a confirmed returned estimate; it is zero when no valid detection occurs. Accepted false alarms are joined by input index after fusion. False track is true when any track confirms but no confirmed estimate ever falls within `valid_detection_error_m` of truth.

- [x] **Step 1: Write failing metric-definition tests**

```python
def test_detection_time_requires_confirmation_and_twenty_metre_error() -> None:
    metrics = evaluate_run(truth(), estimates_with_first_valid_detection_at(3.5), associations(), 0.1, 20.0, 60.0, 0, "full")
    assert metrics.detection_time_s == 3.5


def test_false_alarm_rate_counts_only_accepted_clutter() -> None:
    metrics = evaluate_run(
        truth(duration_s=120),
        estimates(),
        associations(accepted_clutter=3, rejected_clutter=9),
        0.1,
        20.0,
        120.0,
        0,
        "full",
    )
    assert metrics.accepted_false_alarms_per_min == 1.5


def test_confirmed_track_that_never_approaches_truth_is_false_track() -> None:
    metrics = evaluate_run(truth(), always_far_confirmed_estimates(), associations(), 0.1, 20.0, 60.0, 0, "full")
    assert metrics.false_track is True
    assert metrics.detection_time_s is None
```

- [x] **Step 2: Verify metric tests fail, implement exact definitions, and verify pass**

Align truth and estimates by integer sample index derived from the fixed time step. Calculate 3D Euclidean errors only for confirmed, non-stale estimates. Preserve censored detection as `None` in per-run data.

- [x] **Step 3: Write failing end-to-end simulation tests**

```python
def test_noise_free_simulation_tracks_with_small_error(noise_free_config) -> None:
    result = run_simulation(noise_free_config, root_seed=5, run_id=0, ablation="full")
    assert result.metrics.detection_time_s is not None
    assert result.metrics.position_rmse_m < 0.1


def test_fusion_path_never_receives_truth_or_clutter_label(prototype_config, monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(Tracker, "process", recording_process(seen))
    run_simulation(prototype_config, root_seed=5, run_id=0, ablation="full")
    assert all(isinstance(item, FusionObservation) for batch in seen for item in batch)
```

- [x] **Step 4: Implement the orchestration boundary and verify simulation tests**

Keep evaluator observations separate, convert to `FusionObservation` immediately before tracker calls, invoke the tracker at every truth timestamp including empty batches, and join `Tracker.last_associations` back to evaluator observations by input index. Retain replay arrays only when requested.

Run: `python -m pytest tests/test_metrics.py tests/test_simulation.py -q`

- [x] **Step 5: Commit evaluation and one-run orchestration**

```bash
git add src/uavsim/evaluation src/uavsim/simulation.py tests/test_metrics.py tests/test_simulation.py
git commit -m "feat: evaluate reproducible simulation runs"
```

---

### Task 6: Monte Carlo campaigns, ablations, artifacts, CLI, and benchmarks

**Files:**
- Create: `src/uavsim/evaluation/monte_carlo.py`
- Create: `src/uavsim/artifacts.py`
- Create: `src/uavsim/cli.py`
- Test: `tests/test_monte_carlo.py`
- Test: `tests/test_artifacts.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `run_simulation`, a validated `SimulatorConfig`, root seed, run count, worker count, and canonical ablation names.
- Produces: `CampaignRequest(config: SimulatorConfig, root_seed: int, runs: int, workers: int, ablations: tuple[str, ...], replay_run_id: int = 0, replay_ablation: str = "full")`, validating 1–10,000 runs per set, positive workers, canonical nonempty unique ablations, and a selected replay pair.
- Produces: `MetricSummary(sample_count, failure_count, mean, std, p05, p50, p95)`, with nullable statistics when no finite samples exist.
- Produces: `Distribution(bin_edges: tuple[float, ...], counts: tuple[int, ...], failure_count: int)` using at most 30 server-computed bins.
- Produces: `AblationAggregate` containing summaries and distributions for detection time, RMSE, availability, and accepted false alarms plus false-track probability.
- Produces: `PairedDelta` summaries for each ablation against `full`, pairing by run ID and excluding censored pairs from continuous metrics while reporting failure-rate deltas directly.
- Produces: `CampaignResult(request, runs, aggregates, paired_deltas, replay, elapsed_s, workers)` and `without_runtime()` excluding elapsed time and worker metadata.
- Produces: `aggregate_runs(runs: tuple[RunMetrics, ...]) -> dict[str, AblationAggregate]`.
- Produces: `run_campaign(request: CampaignRequest, progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None) -> CampaignResult`.
- Produces: `write_campaign(result, output_dir) -> Path`.
- Produces: Typer `app` and `main()` with CLI commands `uavsim run`, `uavsim campaign`, and `uavsim benchmark`; add `typer>=0.16,<1` as a runtime dependency.

Seed policy: derive truth and all retained sensor streams only from preset/config, root seed, run ID, sensor ID, modality, and stream name. Ablation is selection metadata and must not enter random seed derivation, so paired runs share truth and retained observations.

Replay policy: process-pool workers return `RunMetrics` only. After metrics complete, rerun exactly `(replay_run_id, replay_ablation)` in the parent with `keep_replay=True`; verify its `RunMetrics` equals the worker result before retaining its bounded replay.

Parallel policy: use a top-level serializable worker and keep at most `2 * workers` futures in flight. Progress and cancellation callbacks execute only in the parent. On cancellation, stop submission, cancel pending futures, and raise `CampaignCancelled`. On worker failure, cancel pending futures and raise `CampaignFailed(run_id, ablation, category)`.

- [x] **Step 1: Write failing paired-seed and worker-invariance tests**

```python
def test_campaign_pairs_run_ids_across_ablations(tiny_config) -> None:
    result = run_campaign(CampaignRequest(tiny_config, root_seed=9, runs=3, workers=1, ablations=ALL))
    assert {(r.ablation, r.run_id) for r in result.runs} == {
        (ablation, run_id) for ablation in ALL for run_id in range(3)
    }


def test_campaign_is_identical_across_worker_counts(tiny_config) -> None:
    sequential = run_campaign(CampaignRequest(tiny_config, 9, 8, 1, ALL))
    parallel = run_campaign(CampaignRequest(tiny_config, 9, 8, 2, ALL))
    assert sequential.without_runtime() == parallel.without_runtime()
```

- [x] **Step 2: Verify failures, implement bounded parallel campaign execution, and verify pass**

Use `concurrent.futures.ProcessPoolExecutor`, bounded in-flight submission, stable input ordering, and final sorting by `(ablation, run_id)`. Return only `RunMetrics` from workers. Call progress/cancellation only in the parent. If a worker raises, cancel pending work and raise `CampaignFailed` with run ID, ablation, and exception category.

- [x] **Step 3: Write failing aggregate and artifact tests**

```python
def test_aggregate_reports_failures_and_percentiles() -> None:
    aggregate = aggregate_runs(metrics_with_detection_times([1.0, 2.0, None]))
    assert aggregate.detection.failure_count == 1
    assert aggregate.detection.p50 == 1.5


def test_artifacts_are_atomic_and_replay_is_bounded(tmp_path, campaign_result) -> None:
    output = write_campaign(campaign_result, tmp_path)
    assert (output / "aggregate.json").is_file()
    assert (output / "runs.csv").is_file()
    assert (output / "config.yaml").is_file()
    assert len(json.loads((output / "replay.json").read_text())["truth"]) <= 2_000
    assert not list(output.glob("*.tmp"))
```

- [x] **Step 4: Implement aggregation and atomic artifact writing**

Write to sibling `.tmp` files, flush and close, then replace final files. Store dependency versions, seed scheme version, selected ablations, requested runs per sensor set, total runs, workers, elapsed time, aggregate summaries, Python-computed distribution bins, paired deltas, and the explicitly rerun bounded replay.

- [x] **Step 5: Write failing CLI tests**

```python
def test_campaign_cli_states_total_before_running(runner, tmp_path) -> None:
    result = runner.invoke(app, ["campaign", "--config", "prototype", "--runs", "2", "--ablation", "all", "--output", str(tmp_path)])
    assert result.exit_code == 0
    assert "2 runs per sensor set" in result.stdout
    assert "8 total runs" in result.stdout
    assert "root seed" in result.stdout.lower()
```

- [x] **Step 6: Implement CLI commands and benchmark output**

Use Typer. `run` keeps one replay; `campaign` resolves preset names/paths at the CLI boundary and defaults to all four sensor sets; `benchmark` runs 100, 1,000, and 10,000 simulations unless explicit sizes are supplied and reports wall time plus peak resident memory using `resource.getrusage`. Require explicit `--yes` when total runs exceed 10,000. `--ablation all` expands to all four canonical run values and is never stored as a run ablation.

- [x] **Step 7: Verify campaign, artifact, and CLI behavior**

Run: `python -m pytest tests/test_monte_carlo.py tests/test_artifacts.py tests/test_cli.py -q`

Run: `uavsim campaign --config prototype --runs 8 --workers 2 --seed 42 --ablation all --output work/smoke-campaign`

Expected: 32 total runs complete and JSON/CSV/replay/config artifacts are created.

- [x] **Step 8: Commit campaigns and CLI**

```bash
git add src/uavsim/evaluation/monte_carlo.py src/uavsim/artifacts.py src/uavsim/cli.py tests/test_monte_carlo.py tests/test_artifacts.py tests/test_cli.py
git commit -m "feat: run deterministic Monte Carlo campaigns"
```

---

### Task 7: FastAPI in-process job service

**Files:**
- Create: `server/__init__.py`
- Create: `server/models.py`
- Create: `server/jobs.py`
- Create: `server/app.py`
- Test: `tests/test_api.py`
- Test: `tests/test_jobs.py`

**Interfaces:**
- Consumes: named presets, bounded overrides, `run_campaign`, and artifact paths.
- Produces: the six API endpoints defined in the specification.
- Produces: `RunRequest(preset, runs, seed, ablations, workers, replay_run_id, replay_ablation)`; preset is one of `prototype|mid_tier|deployment`, runs are 1–10,000 per set, seed is unsigned 64-bit, workers are 1–CPU-count, `all` expands at the boundary, and replay selection must name one selected canonical run pair.
- Produces: `ConfigSummaryDTO(name, description, world_size_m, duration_s, sensor_nodes, default_runs)` with each node's ID, position, and available modalities.
- Produces: `JobDTO(job_id, status, preset, seed, ablations, runs_per_set, total_runs, completed_runs, error, results_available, replay_available)` where status is exactly `queued|running|completed|failed|cancelled` and error is `ErrorDTO(code, message) | None`.
- Produces: `ResultsDTO(job_id, preset, seed, runs_per_set, total_runs, aggregates, paired_deltas)` using Task 6's Python-authored summaries/distributions and excluding raw per-run rows.
- Produces: primitive-only `ReplayDTO` containing selected run/ablation, duration, world bounds/buildings, sensor nodes plus visual coverage (`range_m`, horizontal/vertical FoV, camera boresight azimuth), bounded truth samples, observations, estimates, and per-observation association events. Every collection is at most 2,000 records.
- Produces: `JobManager.start(request)`, `get(job_id)`, `results(job_id)`, `replay(job_id)`, `cancel(job_id)`, and `shutdown()`.

Job policy: `JobManager` owns a fixed preset registry and a configured output root; request data never contains paths. A locked state machine permits `queued -> running -> completed|failed|cancelled` and `queued -> cancelled`. Cancellation is idempotent and returns the cancelled job for repeated requests. Completed/failed jobs reject cancellation with stable code `job_terminal`. Non-completed results/replay requests return `results_not_ready`; missing jobs return `job_not_found`. App lifespan calls `shutdown()`, which cancels nonterminal jobs and closes the thread executor.

- [x] **Step 1: Write failing API validation tests**

```python
def test_run_request_accepts_named_preset_and_bounded_count(client) -> None:
    response = client.post("/api/runs", json={"preset": "prototype", "runs": 4, "seed": 42, "ablations": ["full"]})
    assert response.status_code == 202
    assert response.json()["status"] == "queued"


def test_run_request_rejects_paths_and_excessive_count(client) -> None:
    assert client.post("/api/runs", json={"preset": "../../secret", "runs": 1}).status_code == 422
    assert client.post("/api/runs", json={"preset": "prototype", "runs": 100_001}).status_code == 422
```

- [x] **Step 2: Verify failures, implement typed request/response models and preset registry**

Use the exact Pydantic request/response models above, a fixed registry mapping preset names to repository `configs/*.yaml`, and stable `ErrorDTO` responses. Expand `all` before constructing `CampaignRequest`; never accept a filesystem path.

- [x] **Step 3: Write failing job lifecycle and cancellation tests**

```python
def test_job_progress_reaches_completed(client, tiny_run_request) -> None:
    job_id = client.post("/api/runs", json=tiny_run_request).json()["job_id"]
    status = wait_for_terminal_status(client, job_id)
    assert status["status"] == "completed"
    assert status["completed_runs"] == status["total_runs"]
    assert client.get(f"/api/runs/{job_id}/results").status_code == 200


def test_cancellation_is_idempotent(client, slow_job_request) -> None:
    job_id = client.post("/api/runs", json=slow_job_request).json()["job_id"]
    assert client.delete(f"/api/runs/{job_id}").status_code == 202
    assert client.delete(f"/api/runs/{job_id}").status_code == 202
```

- [x] **Step 4: Implement thread-owned jobs around the process-pool campaign**

Keep job state behind a lock, expose monotonic progress, use a cancellation event passed as Task 6's parent-side callback, and write completed artifacts to `<output_root>/<job_id>` before marking completed. Never overwrite `cancelled` with completion in a race. Map invalid state, missing job, unavailable results, and internal failure to the stable error codes above.

- [x] **Step 5: Verify API and job tests**

Run: `python -m pytest tests/test_api.py tests/test_jobs.py -q`

Run: `uv run python -m uvicorn server.app:app --host 127.0.0.1 --port 8000`

Expected: `/docs` lists the bounded API and a tiny job reaches completed.

- [x] **Step 6: Commit the service**

```bash
git add server tests/test_api.py tests/test_jobs.py
git commit -m "feat: expose simulation jobs through FastAPI"
```

---

### Task 8: Polished frontend shell, API state, and mission overview

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/vitest.config.ts`
- Create: `frontend/index.html`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/api.ts`
- Create: `frontend/src/app/App.tsx`
- Create: `frontend/src/app/store.ts`
- Create: `frontend/src/app/theme.css`
- Create: `frontend/src/app/routes.ts`
- Create: `frontend/src/features/overview/MissionOverview.tsx`
- Create: `frontend/src/features/overview/MissionOverview.test.tsx`
- Create: `frontend/src/test/setup.ts`

**Interfaces:**
- Consumes: FastAPI config, job, results, and replay DTOs.
- Produces: typed hooks for presets, job creation, progress polling, results, cancellation, and replay.
- Produces: responsive shell and mission-overview controls.
- Freezes the audience routes now: `/` overview, `/replay`, `/analytics`, and `/ablations`.

- [x] **Step 1: Scaffold Vite configuration and write the failing overview test**

```tsx
it('starts a reproducible run with visible scope', async () => {
  render(<MissionOverview />)
  await userEvent.selectOptions(await screen.findByLabelText(/sensor tier/i), 'prototype')
  await userEvent.clear(screen.getByLabelText(/root seed/i))
  await userEvent.type(screen.getByLabelText(/root seed/i), '42')
  await userEvent.click(screen.getByRole('button', { name: /launch simulation/i }))
  expect(api.startRun).toHaveBeenCalledWith(expect.objectContaining({ preset: 'prototype', seed: 42 }))
  expect(screen.getByText(/runs per sensor set/i)).toBeVisible()
})
```

- [x] **Step 2: Run the test and verify component-module failure**

Run: `npm --prefix frontend test -- --run src/features/overview/MissionOverview.test.tsx`

- [x] **Step 3: Implement the typed client, state, visual tokens, and overview**

Use the reviewed design direction rather than a generic dark dashboard:

- Subject/audience/job: an urban-airspace evaluation instrument for technical decision-makers; launch a reproducible campaign and understand its scope/status at a glance.
- Palette: `Basalt #151B1E`, `Slate #263238`, `Riyadh Sand #D8B98A`, `Oxide Teal #2FA9A0`, `Signal Amber #E7A84B`, and `Mist #E8ECE8`.
- Type roles: a compact wayfinding-style display face, a highly legible body face, and a tabular mono utility face, installed locally rather than fetched at runtime.
- Layout: quiet scenario rail + dominant urban-block instrument + narrow evidence rail. The signature element is a topographic/isometric block frame whose datum ticks and sensor arcs encode actual simulation geometry.
- Restraint: one orchestrated scan/trace motion only; no decorative particle field, glass-card wall, neon cyberpunk treatment, or invented operational claims.

Pin verified React-19-compatible React/React DOM, React Three Fiber, Three, TypeGPU, Vite, and test-package versions in the lockfile. Add a tiny dynamic-import build test so TypeGPU stays beneath the renderer capability loader rather than the app entry point. Build the responsive shell, overview controls, live progress strip, metric cards, explicit empty/failure/cancelled states, clear focus states, and reduced-motion media query. Polling must stop for completed, failed, and cancelled jobs. Do not introduce a component library.

- [x] **Step 4: Verify frontend unit tests and type checking**

Run: `npm --prefix frontend test -- --run`

Run: `npm --prefix frontend run typecheck`

Run: `npm --prefix frontend run build`

Expected: tests, type checking, and the production build pass.

- [x] **Step 5: Commit frontend foundation**

```bash
git add frontend
git commit -m "feat: add polished simulator control interface"
```

---

### Task 9: Three-dimensional urban replay with resilient rendering

**Files:**
- Create: `frontend/src/scene/ReplayScene.tsx`
- Create: `frontend/src/scene/UrbanBlock.tsx`
- Create: `frontend/src/scene/SensorNode.tsx`
- Create: `frontend/src/scene/Trajectory.tsx`
- Create: `frontend/src/scene/UncertaintyEllipsoid.tsx`
- Create: `frontend/src/scene/renderer.ts`
- Create: `frontend/src/scene/replay.ts`
- Create: `frontend/src/scene/replay.test.ts`
- Create: `frontend/src/features/replay/ReplayView.tsx`
- Create: `frontend/src/features/replay/ReplayControls.tsx`
- Test: `frontend/src/features/replay/ReplayControls.test.tsx`

**Interfaces:**
- Consumes: bounded replay DTO with world, sensors, truth, observations, and estimates.
- Produces: `sampleReplay(replay, time) -> ReplayFrame`.
- Produces: replay-only association events joined by observation index/timestamp; positions/covariance interpolate continuously while discrete events are left-continuous.
- Produces: renderer lifecycle mode `webgpu | webgl2 | summary`, with a remounted canvas at each GPU-mode transition and accessible replay controls.

- [ ] **Step 1: Write failing replay interpolation and control tests**

```ts
it('interpolates positions but preserves discrete association state', () => {
  const frame = sampleReplay(twoFrameReplay, 0.5)
  expect(frame.truthPosition).toEqual([5, 0, 20])
  expect(frame.estimatePosition).toEqual([4.5, 0, 20])
  expect(frame.association).toEqual(twoFrameReplay.associations[0])
})
```

```tsx
it('supports keyboard playback and exposes current time', async () => {
  render(<ReplayControls duration={10} />)
  await userEvent.keyboard('{Space}')
  expect(screen.getByRole('button', { name: /pause/i })).toBeVisible()
  expect(screen.getByRole('slider', { name: /replay time/i })).toHaveAttribute('aria-valuemax', '10')
})
```

Also prove Space does not toggle playback when focus is in an input or slider, and unit-test all three renderer lifecycle modes with the GPU renderer mocked.

- [ ] **Step 2: Verify failures, implement replay sampling and controls, and verify pass**

- [ ] **Step 3: Implement the Three.js scene**

Use `three/webgpu` with React Three Fiber’s asynchronous renderer initialization. Keep all TypeGPU imports beneath the lazy capability boundary established in Task 8. Render simple procedural buildings, sensor pedestals, transparent coverage cones, truth as a thin amber evaluation path, estimate as a brighter cyan path, current UAV/estimate markers, observations, grid, compass, uncertainty ellipsoid from covariance eigenvectors, orbit camera, and selection tooltips. Avoid external 3D assets. The delivery bar is the base scene plus one capability-gated scan/trace effect; atmospheric noise, soft volumes, or extra uncertainty shading are optional only after fallback tests and the production build pass.

- [ ] **Step 4: Add renderer error boundary and fallback behavior**

If WebGPU initialization fails, transition to `webgl2`, verify WebGL 2 is actually available, and remount the canvas with a renderer-mode key before requesting `WebGPURenderer({ forceWebGL: true })`. If canvas initialization still fails, transition to `summary` and show a useful 2D replay summary without hiding analytical views. Never let a TypeGPU load or device error break the controls or summary.

- [ ] **Step 5: Verify tests, type checking, and production build**

Run: `npm --prefix frontend test -- --run`

Run: `npm --prefix frontend run typecheck`

Run: `npm --prefix frontend run build`

- [ ] **Step 6: Commit 3D replay**

```bash
git add frontend/src/scene frontend/src/features/replay
git commit -m "feat: visualize urban UAV tracking in 3D"
```

---

### Task 10: Monte Carlo analytics and sensor-ablation comparison

**Files:**
- Create: `frontend/src/features/analytics/AnalyticsView.tsx`
- Create: `frontend/src/features/analytics/MetricDistribution.tsx`
- Create: `frontend/src/features/analytics/FailureSummary.tsx`
- Create: `frontend/src/features/analytics/AnalyticsView.test.tsx`
- Create: `frontend/src/features/ablation/AblationView.tsx`
- Create: `frontend/src/features/ablation/AblationCard.tsx`
- Create: `frontend/src/features/ablation/AblationView.test.tsx`
- Modify: `frontend/src/app/App.tsx`

**Interfaces:**
- Consumes: aggregate and paired-ablation API results.
- Produces: detection, RMSE, availability, false-alarm, false-track, and ablation visualizations.

- [ ] **Step 1: Write failing analytics tests**

```tsx
it('shows censored detections separately from the distribution', () => {
  render(<AnalyticsView results={resultsWithTwoFailures} />)
  expect(screen.getByText('2 detection failures')).toBeVisible()
  expect(screen.getByLabelText(/detection time distribution/i)).toBeVisible()
})


it('describes ablation deltas against the paired full-system baseline', () => {
  render(<AblationView results={pairedResults} />)
  expect(screen.getByText(/without lidar/i)).toBeVisible()
  expect(screen.getByText(/median rmse change/i)).toBeVisible()
  expect(screen.getByText(/paired seeds/i)).toBeVisible()
})
```

- [ ] **Step 2: Verify failures, implement charts and comparison cards, and verify pass**

Use ECharts through a small owned wrapper. Include tabular values adjacent to charts, units on every metric, tooltips with sample/failure counts, and explicit “lower is better” or “higher is better” labels. Do not use 3D charts for statistical data.

- [ ] **Step 3: Integrate the four application views and responsive navigation**

Persist only non-authoritative UI preferences locally. Job/result state remains server-derived. Preserve usable layouts at 1024 px and 768 px widths.

- [ ] **Step 4: Verify frontend suite and production build**

Run: `npm --prefix frontend test -- --run`

Run: `npm --prefix frontend run typecheck`

Run: `npm --prefix frontend run build`

- [ ] **Step 5: Commit analytics**

```bash
git add frontend/src/features frontend/src/app/App.tsx
git commit -m "feat: present Monte Carlo and ablation analysis"
```

---

### Task 11: Capability-gated TypeGPU enhancement

**Files:**
- Create: `frontend/src/scene/typegpu/capabilities.ts`
- Create: `frontend/src/scene/typegpu/loadEnhancement.ts`
- Create: `frontend/src/scene/typegpu/TypeGpuEffects.ts`
- Create: `frontend/src/scene/typegpu/capabilities.test.ts`
- Create: `frontend/src/scene/typegpu/loadEnhancement.test.ts`
- Modify: `frontend/vite.config.ts`
- Modify: `frontend/src/scene/ReplayScene.tsx`

**Interfaces:**
- Consumes: display-only replay frame and sensor coverage data.
- Produces: `detectGpuEnhancement() -> Promise<EnhancementCapability>`.
- Produces: `loadEnhancement(capability) -> Promise<SceneEnhancement | null>`.

- [ ] **Step 1: Write failing capability and failure-isolation tests**

```ts
it('does not load TypeGPU when WebGPU is unavailable', async () => {
  const importer = vi.fn()
  expect(await loadEnhancement({ webGpu: false }, importer)).toBeNull()
  expect(importer).not.toHaveBeenCalled()
})


it('returns the standard scene when shader setup fails', async () => {
  const importer = () => Promise.reject(new Error('shader compilation failed'))
  await expect(loadEnhancement({ webGpu: true }, importer)).resolves.toBeNull()
})
```

- [ ] **Step 2: Verify failures, implement dynamic capability boundary, and verify pass**

Keep all TypeGPU imports inside the dynamically imported module so the fallback bundle does not initialize TypeGPU. Record a non-blocking diagnostic for the interface status panel.

- [ ] **Step 3: Add bounded TypeGPU visual effects**

Implement instanced observation particles, time-driven scan rings, soft procedural coverage boundaries, and subtle arid atmospheric noise. Limit effects using the replay’s bounded arrays and respect reduced-motion preferences. Do not implement browser-side tracking, metrics, or physical propagation.

- [ ] **Step 4: Verify fallback, bundle split, and production build**

Run: `npm --prefix frontend test -- --run`

Run: `npm --prefix frontend run build`

Inspect: `frontend/dist/assets` contains a separate TypeGPU enhancement chunk and the main bundle builds without warnings.

- [ ] **Step 5: Commit TypeGPU enhancement**

```bash
git add frontend/src/scene/typegpu frontend/src/scene/ReplayScene.tsx frontend/vite.config.ts
git commit -m "feat: enhance replay with optional TypeGPU effects"
```

---

### Task 12: Integrated serving, documentation, browser smoke test, and final verification

**Files:**
- Create: `frontend/playwright.config.ts`
- Create: `frontend/e2e/smoke.spec.ts`
- Create: `.gitignore`
- Create: `README.md`
- Modify: `server/app.py`
- Modify: `Makefile`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: built frontend, FastAPI service, CLI, test suites, and benchmark command.
- Produces: one-command development and production-like local workflows.

- [ ] **Step 1: Write the failing browser smoke test**

```ts
test('runs a tiny simulation and opens every result view', async ({ page }) => {
  await page.goto('/')
  await page.getByLabel('Sensor tier').selectOption('prototype')
  await page.getByLabel('Runs per sensor set').fill('2')
  await page.getByRole('button', { name: 'Launch simulation' }).click()
  await expect(page.getByText('Simulation complete')).toBeVisible({ timeout: 30_000 })
  for (const view of ['Mission overview', '3D replay', 'Monte Carlo analysis', 'Ablation comparison']) {
    await page.getByRole('link', { name: view }).click()
    await expect(page.getByRole('heading', { name: view })).toBeVisible()
  }
})
```

- [ ] **Step 2: Verify the smoke test fails before integrated static serving**

Run: `npm --prefix frontend run test:e2e`

Expected: failure because FastAPI does not yet serve the built frontend.

- [ ] **Step 3: Serve the built SPA without weakening API boundaries**

Mount Vite assets under `/assets`, return `index.html` for known client routes only, and leave `/api/*` and `/docs` behavior unchanged. Development continues to use Vite’s proxy to FastAPI.

- [ ] **Step 4: Write README and final run commands**

Document scope, mathematical state, metric definitions, synthetic-data warning, preset assumptions, architecture, install steps, and these commands:

```bash
make setup
make test
uavsim run --config prototype --seed 42 --output outputs/quick
uavsim campaign --config mid_tier --runs 10000 --workers auto --seed 42 --ablation all --output outputs/mid-tier-10k --yes
make dev
make build
uavsim benchmark --config prototype --sizes 100,1000,10000 --seed 42
```

Explain that `--runs 10000 --ablation all` performs 40,000 total simulations. Include expected output files and the local UI address.

- [ ] **Step 5: Run complete Python verification**

Run: `python -m pytest -q`

Run: `python -m ruff check src server tests`

Expected: all Python tests and lint checks pass with no warnings.

- [ ] **Step 6: Run complete frontend verification**

Run: `npm --prefix frontend test -- --run`

Run: `npm --prefix frontend run typecheck`

Run: `npm --prefix frontend run build`

Run: `npm --prefix frontend run test:e2e`

Expected: unit tests, type checking, production build, and browser smoke test pass.

- [ ] **Step 7: Run reproducibility and performance verification**

Run: `uavsim campaign --config prototype --runs 32 --workers 1 --seed 20260823 --ablation all --output work/repro-one`

Run: `uavsim campaign --config prototype --runs 32 --workers 2 --seed 20260823 --ablation all --output work/repro-two`

Run: `diff <(jq 'del(.runtime)' work/repro-one/aggregate.json) <(jq 'del(.runtime)' work/repro-two/aggregate.json)`

Run: `uavsim benchmark --config prototype --sizes 100,1000,10000 --seed 20260823`

Expected: the normalized aggregates are identical; benchmark reports wall time and peak resident memory for every size.

- [ ] **Step 8: Review scope and working tree**

Run: `git diff --check`

Run: `git status --short`

Confirm every changed file maps to this plan, generated outputs are ignored, no secret values exist, and no ROS 2/Gazebo/site-specific claims entered the implementation.

- [ ] **Step 9: Commit integrated delivery**

```bash
git add .gitignore README.md Makefile pyproject.toml server/app.py frontend/playwright.config.ts frontend/e2e/smoke.spec.ts
git commit -m "docs: complete simulator setup and verification"
```
