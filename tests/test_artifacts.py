from __future__ import annotations

import json
from pathlib import Path

from uavsim.artifacts import write_campaign
from uavsim.config import load_config
from uavsim.evaluation.monte_carlo import ALL, CampaignRequest, run_campaign

CONFIG_DIR = Path(__file__).parents[1] / "configs"


def test_artifacts_are_atomic_and_replay_is_bounded(tmp_path: Path) -> None:
    """Catches partial campaign files and unbounded replay payloads."""

    config = load_config(CONFIG_DIR / "prototype.yaml")
    campaign_result = run_campaign(CampaignRequest(config, 9, 1, 1, ALL))

    output = write_campaign(campaign_result, tmp_path)

    assert (output / "aggregate.json").is_file()
    assert (output / "runs.csv").is_file()
    assert (output / "config.yaml").is_file()
    assert len(json.loads((output / "replay.json").read_text())["truth"]) <= 2_000
    assert not list(output.glob("*.tmp"))
