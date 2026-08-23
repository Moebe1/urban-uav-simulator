"""FastAPI application exposing bounded local simulation jobs."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .jobs import JobManager, JobServiceError
from .models import ConfigSummaryDTO, ErrorDTO, JobDTO, ReplayDTO, ResultsDTO, RunRequest

_NOT_FOUND = {404: {"model": ErrorDTO}}
_NOT_FOUND_OR_NOT_READY = {404: {"model": ErrorDTO}, 409: {"model": ErrorDTO}}


def create_app(manager: JobManager | None = None, frontend_dir: Path | None = None) -> FastAPI:
    job_manager = manager or JobManager(output_root=Path("outputs"))
    built_frontend = frontend_dir or Path(__file__).resolve().parents[1] / "frontend" / "dist"

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            job_manager.shutdown()

    app = FastAPI(title="Urban UAV Sensor Fusion Simulator", lifespan=lifespan)

    @app.exception_handler(JobServiceError)
    async def job_error_handler(_, exc: JobServiceError) -> JSONResponse:
        status_code = 404 if exc.error.code == "job_not_found" else 409
        return JSONResponse(status_code=status_code, content=exc.error.model_dump())

    @app.get("/api/configs", response_model=list[ConfigSummaryDTO])
    def configs() -> list[ConfigSummaryDTO]:
        return job_manager.configs()

    @app.post("/api/runs", response_model=JobDTO, status_code=202)
    def start(request: RunRequest) -> JobDTO:
        return job_manager.start(request)

    @app.get("/api/runs/{job_id}", response_model=JobDTO, responses=_NOT_FOUND)
    def get(job_id: str) -> JobDTO:
        return job_manager.get(job_id)

    @app.get("/api/runs/{job_id}/results", response_model=ResultsDTO, responses=_NOT_FOUND_OR_NOT_READY)
    def results(job_id: str) -> ResultsDTO:
        return job_manager.results(job_id)

    @app.get("/api/runs/{job_id}/replay", response_model=ReplayDTO, responses=_NOT_FOUND_OR_NOT_READY)
    def replay(job_id: str) -> ReplayDTO:
        return job_manager.replay(job_id)

    @app.delete("/api/runs/{job_id}", response_model=JobDTO, status_code=202, responses=_NOT_FOUND_OR_NOT_READY)
    def cancel(job_id: str) -> JobDTO:
        return job_manager.cancel(job_id)

    index = built_frontend / "index.html"
    assets = built_frontend / "assets"
    if index.is_file():
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="frontend-assets")

        def frontend_index() -> FileResponse:
            return FileResponse(index)

        for route in ("/", "/replay", "/analytics", "/ablations"):
            app.add_api_route(route, frontend_index, methods=["GET"], include_in_schema=False)

    return app


app = create_app()


__all__ = ["app", "create_app"]
