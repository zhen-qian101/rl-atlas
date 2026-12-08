"""Standardized JSON telemetry logger for rl-atlas experiments.

Every experiment writes a compact JSON report that can be loaded directly into
the Cloudflare-hosted rl-atlas web app (Experiments -> Telemetry Plotter) to
compare local RTX 5090 desktop runs against reference trajectories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class TelemetryRun:
    experiment_id: str
    title: str
    era: str
    algorithm: str
    device: str
    hyperparams: dict[str, Any]
    series_labels: dict[str, str]
    steps: list[dict[str, float | int]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def log(self, step: int, **metrics: float | int) -> None:
        row: dict[str, float | int] = {"step": int(step)}
        for key, value in metrics.items():
            row[key] = round(float(value), 6) if isinstance(value, float) else int(value)
        self.steps.append(row)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "experiment_id": self.experiment_id,
            "title": self.title,
            "era": self.era,
            "algorithm": self.algorithm,
            "device": self.device,
            "created_at": self.created_at,
            "hyperparams": self.hyperparams,
            "series_labels": self.series_labels,
            "summary": self.summary,
            "steps": self.steps,
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path
