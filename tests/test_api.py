from __future__ import annotations

import os
import shutil
import subprocess
import time
import zipfile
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
    assert response.json()["ablations"] == ["full", "no_camera", "no_acoustic", "no_lidar", "no_rf"]
    assert response.json()["total_runs"] == 5


def test_configs_expose_named_summaries_without_paths(client: TestClient) -> None:
    """Catches a configuration summary leaking the manager's preset paths."""

    response = client.get("/api/configs")

    assert response.status_code == 200
    assert {item["name"] for item in response.json()} == {"prototype", "mid_tier", "deployment"}
    assert all("path" not in item for item in response.json())
    assert all(item["default_runs"] == 10 for item in response.json())


def test_openapi_declares_stable_job_errors(client: TestClient) -> None:
    """Catches runtime job errors being omitted from the generated API contract."""

    paths = client.get("/openapi.json").json()["paths"]
    expected = {
        ("/api/runs/{job_id}", "get"): {"404"},
        ("/api/runs/{job_id}/results", "get"): {"404", "409"},
        ("/api/runs/{job_id}/replay", "get"): {"404", "409"},
        ("/api/runs/{job_id}", "delete"): {"404", "409"},
    }

    for (path, method), status_codes in expected.items():
        responses = paths[path][method]["responses"]
        for status_code in status_codes:
            assert responses[status_code]["content"]["application/json"]["schema"] == {
                "$ref": "#/components/schemas/ErrorDTO"
            }


def test_uv_run_imports_project_and_server_from_repository_root() -> None:
    """Catches a packaged simulator that imports only through the server shim."""

    result = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-c",
            "import sys; before = sys.path.copy(); import uavsim; import server.app; "
            "assert sys.path == before; print('imports ok')",
        ],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "UV_CACHE_DIR": "/private/tmp/uavsim-uv-cache"},
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imports ok"


def test_built_wheel_contains_service_without_test_or_frontend_packages(tmp_path: Path) -> None:
    """Catches a distributable wheel that omits the Uvicorn service package."""

    source_root = Path(__file__).parents[1]
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy2(source_root / "pyproject.toml", project / "pyproject.toml")
    shutil.copytree(source_root / "uavsim", project / "uavsim", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(source_root / "server", project / "server", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(source_root / "configs", project / "configs", ignore=shutil.ignore_patterns("__pycache__"))

    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path / "wheel")],
        cwd=project,
        env={**os.environ, "UV_CACHE_DIR": "/private/tmp/uavsim-uv-cache"},
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    wheel = next((tmp_path / "wheel").glob("uavsim-*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        contents = set(archive.namelist())

    assert "uavsim/__init__.py" in contents
    assert "server/__init__.py" in contents
    assert "server/app.py" in contents
    assert "configs/prototype.yaml" in contents
    assert not any(path.startswith("tests/") for path in contents)
    assert not any(path.startswith("frontend/") for path in contents)


def test_built_frontend_serves_known_spa_routes_without_capturing_api_or_docs(tmp_path: Path) -> None:
    """Catches integrated serving that either misses SPA routes or masks API documentation."""

    frontend = tmp_path / "dist"
    assets = frontend / "assets"
    assets.mkdir(parents=True)
    (frontend / "index.html").write_text("<main>simulator shell</main>", encoding="utf-8")
    (assets / "app.js").write_text("console.log('simulator')", encoding="utf-8")
    manager = JobManager(output_root=tmp_path / "jobs", runner=_pending_runner)

    with TestClient(create_app(manager, frontend_dir=frontend)) as integrated:
        for route in ("/", "/replay", "/analytics", "/ablations"):
            response = integrated.get(route)
            assert response.status_code == 200
            assert "simulator shell" in response.text
        assert integrated.get("/assets/app.js").text == "console.log('simulator')"
        assert integrated.get("/api/configs").status_code == 200
        assert integrated.get("/docs").status_code == 200
        assert integrated.get("/not-a-client-route").status_code == 404
