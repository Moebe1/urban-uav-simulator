from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from uavsim.config import SimulatorConfig, load_config
from uavsim.evaluation import monte_carlo
from uavsim.evaluation.metrics import RunMetrics
from uavsim.evaluation.monte_carlo import ALL, CampaignRequest, aggregate_runs, run_campaign
from uavsim.simulation import run_simulation

CONFIG_DIR = Path(__file__).parents[1] / "configs"


@pytest.fixture()
def tiny_config() -> SimulatorConfig:
    return load_config(CONFIG_DIR / "prototype.yaml")


def test_campaign_pairs_run_ids_across_ablations(tiny_config: SimulatorConfig) -> None:
    """Catches campaigns omitting a run from one sensor-set comparison."""

    result = run_campaign(CampaignRequest(tiny_config, root_seed=9, runs=3, workers=1, ablations=ALL))

    assert {(run.ablation, run.run_id) for run in result.runs} == {
        (ablation, run_id) for ablation in ALL for run_id in range(3)
    }


def test_campaign_is_identical_across_worker_counts(tiny_config: SimulatorConfig) -> None:
    """Catches worker scheduling affecting campaign results or their retained replay."""

    sequential = run_campaign(CampaignRequest(tiny_config, 9, 2, 1, ALL))
    parallel = run_campaign(CampaignRequest(tiny_config, 9, 2, 2, ALL))

    assert sequential.without_runtime() == parallel.without_runtime()


def test_ablation_runs_share_the_same_truth_seed(tiny_config: SimulatorConfig) -> None:
    """Catches an ablation label entering trajectory seed derivation."""

    full = run_simulation(tiny_config, root_seed=9, run_id=1, ablation="full", keep_replay=True)
    no_camera = run_simulation(tiny_config, root_seed=9, run_id=1, ablation="no_camera", keep_replay=True)

    assert full.replay is not None
    assert no_camera.replay is not None
    assert full.replay.truth == no_camera.replay.truth


def test_aggregate_reports_failures_and_percentiles() -> None:
    """Catches censored detection times being treated as a zero-valued sample."""

    aggregate = aggregate_runs(_metrics_with_detection_times([1.0, 2.0, None]))["full"]

    assert aggregate.detection.failure_count == 1
    assert aggregate.detection.p50 == 1.5


def test_campaign_request_rejects_noncanonical_replay_pair(tiny_config: SimulatorConfig) -> None:
    """Catches retaining a replay that does not correspond to a requested worker run."""

    with pytest.raises(ValueError, match="replay_ablation"):
        CampaignRequest(tiny_config, 9, 2, 1, ("full",), replay_ablation="no_camera")


def test_campaign_cancellation_polls_and_stops_executor_without_waiting(
    tiny_config: SimulatorConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches cancellation waiting for a worker instead of returning from the parent promptly."""

    executor = _FakeExecutor(_FakeFuture())
    wait_timeouts: list[float | None] = []
    cancellation_checks = iter((False, True))
    monkeypatch.setattr(monte_carlo, "ProcessPoolExecutor", lambda **_: executor)
    monkeypatch.setattr(
        monte_carlo,
        "wait",
        lambda futures, timeout=None, return_when=None: wait_timeouts.append(timeout) or (set(), set(futures)),
    )

    with pytest.raises(monte_carlo.CampaignCancelled):
        monte_carlo._run_metrics(
            CampaignRequest(tiny_config, 9, 1, 1, ("full",)),
            [(0, "full")],
            progress=None,
            cancelled=lambda: next(cancellation_checks),
        )

    assert wait_timeouts == [0.1]
    assert executor.shutdown_calls == [(False, True)]
    assert executor.futures[0].cancelled


def test_campaign_worker_failure_stops_executor_without_waiting(
    tiny_config: SimulatorConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches worker failures losing their run context or waiting for unrelated pending work."""

    executor = _FakeExecutor(_FakeFuture(ValueError("bad worker")))
    monkeypatch.setattr(monte_carlo, "ProcessPoolExecutor", lambda **_: executor)
    monkeypatch.setattr(monte_carlo, "wait", lambda futures, **_: (set(futures), set()))

    with pytest.raises(monte_carlo.CampaignFailed) as caught:
        monte_carlo._run_metrics(
            CampaignRequest(tiny_config, 9, 1, 1, ("full",)),
            [(0, "full")],
            progress=None,
            cancelled=None,
        )

    assert (caught.value.run_id, caught.value.ablation, caught.value.category) == (0, "full", "ValueError")
    assert executor.shutdown_calls == [(False, True)]


def test_nonfinite_continuous_values_are_failures_in_aggregates_and_pairs() -> None:
    """Catches NaN or infinity being counted as paired samples rather than censored failures."""

    aggregate = aggregate_runs(_metrics_with_detection_times([1.0, float("nan"), float("inf")]))["full"]
    paired = monte_carlo._paired_deltas(
        _metrics(
            "full",
            [float("nan"), 1.0],
            [float("inf"), 1.0],
        )
        + _metrics("no_camera", [2.0, 3.0], [2.0, float("nan")])
    )["no_camera"]

    assert aggregate.detection.sample_count == 1
    assert aggregate.detection.failure_count == 2
    assert aggregate.detection_distribution.failure_count == 2
    assert paired.detection_time.sample_count == 1
    assert paired.detection_time.failure_count == 1
    assert paired.detection_failure_rate_delta == -0.5
    assert paired.position_rmse.sample_count == 0
    assert paired.position_rmse.failure_count == 2
    assert paired.rmse_failure_rate_delta == 0.0


def _metrics_with_detection_times(values: list[float | None]) -> tuple[RunMetrics, ...]:
    return _metrics("full", values, values)


def _metrics(
    ablation: str, detection_values: list[float | None], rmse_values: list[float | None]
) -> tuple[RunMetrics, ...]:
    return tuple(
        RunMetrics(
            run_id=index,
            ablation=ablation,
            detection_time_s=detection_value,
            position_rmse_m=rmse_values[index],
            track_availability=0.5,
            accepted_false_alarms_per_min=0.0,
            false_track=False,
        )
        for index, detection_value in enumerate(detection_values)
    )


class _FakeFuture:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.cancelled = False

    def result(self) -> RunMetrics:
        if self.error is not None:
            raise self.error
        raise AssertionError("pending fake future must not be resolved")

    def cancel(self) -> None:
        self.cancelled = True


class _FakeExecutor:
    def __init__(self, future: _FakeFuture) -> None:
        self.future = future
        self.futures: list[_FakeFuture] = []
        self.shutdown_calls: list[tuple[bool, bool]] = []

    def __enter__(self) -> _FakeExecutor:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def submit(self, *args: Any) -> _FakeFuture:
        self.futures.append(self.future)
        return self.future

    def shutdown(self, *, wait: bool, cancel_futures: bool = False) -> None:
        self.shutdown_calls.append((wait, cancel_futures))
