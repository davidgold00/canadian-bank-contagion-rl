"""The checked-in settings used by the historical research entry points."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

CONFIG_PATH = Path("configs/research-case.json")


@dataclass(frozen=True)
class ResearchConfig:
    """Paths are relative to the repository root, or absolute for isolated runs."""

    dataset: Path
    evaluation: Path
    current_case: Path
    production_url: str


def load_research_config(path: str | Path = CONFIG_PATH) -> ResearchConfig:
    """Load the active snapshot settings without importing scientific packages."""
    with Path(path).open(encoding="utf-8") as source:
        data = json.load(source)
    return ResearchConfig(
        dataset=Path(data["dataset"]),
        evaluation=Path(data["evaluation"]),
        current_case=Path(data["current_case"]),
        production_url=data["production_url"].rstrip("/"),
    )
