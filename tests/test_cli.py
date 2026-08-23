from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from uavsim.cli import app


def test_campaign_cli_states_total_before_running(tmp_path: Path) -> None:
    """Catches the CLI hiding the requested per-set and total campaign size."""

    result = CliRunner().invoke(
        app,
        [
            "campaign",
            "--config",
            "prototype",
            "--runs",
            "1",
            "--workers",
            "1",
            "--ablation",
            "all",
            "--output",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "1 runs per sensor set" in result.stdout
    assert "4 total runs" in result.stdout
    assert "root seed" in result.stdout.lower()
