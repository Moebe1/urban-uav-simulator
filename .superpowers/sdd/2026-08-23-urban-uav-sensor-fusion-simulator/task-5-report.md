# Task 5 report: evaluator metrics and one-run orchestration

## Scope

Added evaluator-only association and metric contracts, deterministic
single-run orchestration, optional bounded replay data, and the Task 5 test
coverage. The tracker receives only `FusionObservation` values. Truth samples
and `Observation.is_clutter` remain outside fusion and are reattached to
`Tracker.last_associations` by each outcome's input index after processing.

`run_simulation` invokes the tracker at each truth timestamp, including empty
observation batches. It supports only the canonical per-run ablations:
`full`, `no_camera`, `no_acoustic`, and `no_lidar`; the latter three call
`SimulatorConfig.without` for their corresponding modality. `all` is rejected
because it is a campaign-level selection, not a single-run value.

`ReplayData` caps each tuple at 2,000 ordered elements. When downsampling is
needed, it uses evenly spaced source indexes while retaining the first and
last elements.

## Metric policy implemented

- Detection is the first confirmed, fixed-grid-aligned estimate whose 3D
  error is at most the configured valid-detection threshold; no detection is
  represented as `None`.
- RMSE uses all confirmed, aligned, tracker-returned estimates.
- Availability starts at valid detection and is zero without a valid
  detection; it counts timestamps with a confirmed returned estimate through
  scenario end.
- False-alarm rate counts only accepted associations labelled as clutter.
- A false track has confirmed estimates but no confirmed estimate within the
  valid-detection threshold.

## TDD evidence

1. RED: the new `tests/test_metrics.py` failed at collection because
   `uavsim.evaluation` did not exist. GREEN: all metric tests passed after the
   minimal metric contracts and evaluator implementation.
2. RED: the new `tests/test_simulation.py` failed at collection because
   `uavsim.simulation` did not exist. GREEN: the complete orchestration,
   fusion-boundary, fixed-clock, noise-free, and ablation-validation tests
   passed after implementation.

## Final verification

- `UV_CACHE_DIR=/private/tmp/uavsim-uv-cache uv run pytest tests/test_metrics.py tests/test_simulation.py -q` — 10 passed.
- `UV_CACHE_DIR=/private/tmp/uavsim-uv-cache uv run pytest -q` — 81 passed.
- `UV_CACHE_DIR=/private/tmp/uavsim-uv-cache uv run ruff check src/uavsim/evaluation src/uavsim/simulation.py tests/test_metrics.py tests/test_simulation.py` — passed.
- `git diff --check` — passed.

## Note

The sandbox cannot use the default user-level uv cache, so verification uses a
temporary cache under `/private/tmp`. Generated caches and `uv.lock` remain
untracked and uncommitted.

## Fix round 1: evaluator timing-input validation

RED: parameterized tests supplied zero, negative, `NaN`, and infinite values
for both `time_step_s` and `duration_s`. All eight failed before the fix: zero
values reached division by zero, while negative and non-finite values either
produced incorrect results or unrelated conversion errors.

GREEN: `evaluate_run` now rejects both invalid fields at entry with the
field-specific `ValueError` message `"<field> must be finite and greater than
zero"`, before any metric computation. The focused Task 5 suite passed 18
tests and Ruff passed after the change.
