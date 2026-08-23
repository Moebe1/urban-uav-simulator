from __future__ import annotations

from pathlib import Path

import pytest

from uavsim.config import SimulatorConfig, load_config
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


def _metrics_with_detection_times(values: list[float | None]) -> tuple[RunMetrics, ...]:
    return tuple(
        RunMetrics(
            run_id=index,
            ablation="full",
            detection_time_s=value,
            position_rmse_m=value,
            track_availability=0.5,
            accepted_false_alarms_per_min=0.0,
            false_track=False,
        )
        for index, value in enumerate(values)
    )
