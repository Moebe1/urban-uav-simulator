from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.jobs import JobManager
from uavsim.evaluation.monte_carlo import CampaignCancelled, CampaignRequest, CampaignResult


def _pending_runner(
    request: CampaignRequest,
    progress: Callable[[int, int], None],
    cancelled: Callable[[], bool],
) -> CampaignResult:
    while not cancelled():
        time.sleep(0.01)
    raise CampaignCancelled()


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    manager = JobManager(output_root=tmp_path, runner=_pending_runner)
    with TestClient(create_app(manager)) as test_client:
        yield test_client


def test_run_request_accepts_named_preset_and_bounded_count(client: TestClient) -> None:
    """Catches accepting an unbounded request instead of a named preset."""

    response = client.post(
        "/api/runs",
        json={
            "preset": "prototype",
            "runs": 4,
            "seed": 42,
            "ablations": ["full"],
        },
    )

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert response.json()["total_runs"] == 4


def test_run_request_rejects_paths_and_excessive_count(client: TestClient) -> None:
    """Catches paths or campaign sizes escaping the fixed server policy."""

    request = {
        "seed": 42,
        "ablations": ["full"],
        "workers": 1,
        "replay_run_id": 0,
        "replay_ablation": "full",
    }

    assert client.post("/api/runs", json={**request, "preset": "../../secret", "runs": 1}).status_code == 422
    assert client.post("/api/runs", json={**request, "preset": "prototype", "runs": 10_001}).status_code == 422


def test_all_expands_to_canonical_ablations_at_the_api_boundary(client: TestClient) -> None:
    """Catches persisting the campaign-only all selector as a run ablation."""

    response = client.post(
        "/api/runs",
        json={"preset": "prototype", "runs": 1, "seed": 42, "ablations": ["all"]},
    )

    assert response.status_code == 202
    assert response.json()["ablations"] == ["full", "no_camera", "no_acoustic", "no_lidar"]
    assert response.json()["total_runs"] == 4


def test_configs_expose_named_summaries_without_paths(client: TestClient) -> None:
    """Catches a configuration summary leaking the manager's preset paths."""

    response = client.get("/api/configs")

    assert response.status_code == 200
    assert {item["name"] for item in response.json()} == {"prototype", "mid_tier", "deployment"}
    assert all("path" not in item for item in response.json())
