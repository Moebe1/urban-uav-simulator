from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.jobs import JobManager
from uavsim.evaluation.monte_carlo import CampaignCancelled, CampaignRequest, CampaignResult


def _request(**overrides: object) -> dict[str, object]:
    return {
        "preset": "prototype",
        "runs": 1,
        "seed": 42,
        "ablations": ["full"],
        "workers": 1,
        "replay_run_id": 0,
        "replay_ablation": "full",
        **overrides,
    }


def _wait_for_terminal_status(client: TestClient, job_id: str) -> dict[str, object]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(f"/api/runs/{job_id}")
        response.raise_for_status()
        status = response.json()
        if status["status"] in {"completed", "failed", "cancelled"}:
            return status
        time.sleep(0.02)
    raise AssertionError("job did not reach a terminal state")


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(JobManager(output_root=tmp_path))) as test_client:
        yield test_client


def test_job_progress_reaches_completed_with_bounded_results_and_replay(
    client: TestClient, tmp_path: Path
) -> None:
    """Catches a completed campaign leaking raw rows or unbounded replay data."""

    job_id = client.post("/api/runs", json=_request()).json()["job_id"]
    status = _wait_for_terminal_status(client, job_id)
    results = client.get(f"/api/runs/{job_id}/results")
    replay = client.get(f"/api/runs/{job_id}/replay")

    assert status["status"] == "completed"
    assert status["completed_runs"] == status["total_runs"] == 1
    assert (tmp_path / job_id / "aggregate.json").is_file()
    assert results.status_code == 200
    assert set(results.json()["aggregates"]["full"]) >= {"detection", "detection_distribution", "rmse"}
    assert "runs" not in results.json()
    assert replay.status_code == 200
    payload = replay.json()
    assert payload["run_id"] == 0
    assert payload["ablation"] == "full"
    assert any(item["modality"] == "camera" and item["camera_boresight_azimuth_rad"] is not None
               for node in payload["sensor_nodes"] for item in node["coverage"])
    assert all(len(payload[name]) <= 2_000 for name in ("truth", "observations", "estimates", "associations"))
    _assert_primitives(payload)


def test_replay_geometry_excludes_the_selected_ablated_modality(client: TestClient) -> None:
    """Catches replay coverage advertising sensors removed from the retained run."""

    job_id = client.post(
        "/api/runs",
        json=_request(ablations=["no_camera"], replay_ablation="no_camera"),
    ).json()["job_id"]
    _wait_for_terminal_status(client, job_id)

    payload = client.get(f"/api/runs/{job_id}/replay").json()

    assert payload["ablation"] == "no_camera"
    assert all("camera" not in node["modalities"] for node in payload["sensor_nodes"])
    assert all(
        coverage["modality"] != "camera"
        for node in payload["sensor_nodes"]
        for coverage in node["coverage"]
    )


def test_non_completed_results_and_missing_jobs_have_stable_errors(client: TestClient) -> None:
    """Catches a not-ready job being confused with a missing job."""

    job_id = client.post("/api/runs", json=_request(runs=2)).json()["job_id"]
    not_ready = client.get(f"/api/runs/{job_id}/results")
    missing = client.get("/api/runs/not-a-job")

    assert not_ready.status_code == 409
    assert not_ready.json()["code"] == "results_not_ready"
    assert missing.status_code == 404
    assert missing.json()["code"] == "job_not_found"


def test_cancellation_is_idempotent(tmp_path: Path) -> None:
    """Catches a repeated cancellation being treated as an invalid transition."""

    manager = JobManager(output_root=tmp_path, runner=_slow_runner)
    with TestClient(create_app(manager)) as client:
        job_id = client.post("/api/runs", json=_request(runs=2)).json()["job_id"]

        first = client.delete(f"/api/runs/{job_id}")
        second = client.delete(f"/api/runs/{job_id}")

    assert first.status_code == second.status_code == 202
    assert first.json()["status"] == second.json()["status"] == "cancelled"


def test_completed_job_rejects_cancellation_with_stable_error(client: TestClient) -> None:
    """Catches terminal jobs being silently rewritten as cancelled."""

    job_id = client.post("/api/runs", json=_request()).json()["job_id"]
    _wait_for_terminal_status(client, job_id)
    response = client.delete(f"/api/runs/{job_id}")

    assert response.status_code == 409
    assert response.json()["code"] == "job_terminal"


def _slow_runner(
    request: CampaignRequest,
    progress: Callable[[int, int], None],
    cancelled: Callable[[], bool],
) -> CampaignResult:
    while not cancelled():
        time.sleep(0.01)
    raise CampaignCancelled()


def _assert_primitives(value: object) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _assert_primitives(item)
    elif isinstance(value, list):
        for item in value:
            _assert_primitives(item)
    else:
        assert value is None or isinstance(value, (str, int, float, bool))


def test_replay_reports_the_replayed_runs_evaluated_metrics(client: TestClient) -> None:
    """Catches the replay view showing a trajectory with no link to its reported metrics."""

    job_id = client.post("/api/runs", json=_request()).json()["job_id"]
    _wait_for_terminal_status(client, job_id)
    payload = client.get(f"/api/runs/{job_id}/replay").json()

    assert payload["preset"] == "prototype"
    metrics = payload["run_metrics"]
    assert set(metrics) == {
        "detection_time_s",
        "position_rmse_m",
        "track_availability",
        "accepted_false_alarms_per_min",
        "false_track",
    }
    assert metrics["detection_time_s"] is None or metrics["detection_time_s"] >= 0.0
    assert 0.0 <= metrics["track_availability"] <= 1.0
    assert isinstance(metrics["false_track"], bool)

    diagnosis = payload["diagnosis"]
    assert set(diagnosis) == {"initialization", "episodes"}
    if diagnosis["initialization"] is not None:
        assert diagnosis["initialization"]["method"] in {"lidar", "bearings"}
    for episode in diagnosis["episodes"]:
        assert episode["start_s"] <= episode["end_s"]
        assert 0.0 <= episode["coast_fraction"] <= 1.0
