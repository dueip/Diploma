"""
metrics_logger.py
=================

Per-step and per-episode metric recording for offline analysis.

For each physics step the logger captures:

    * sim_time, phase
    * object_xyz, dist_to_target
    * grip_force, ctrl_setpoint
    * volume_loss, max_local_strain, mean_local_strain, strain_energy
    * is_crushed, in_contact
    * reward + reward breakdown (if RL is active)

Outputs:

    * `<run_id>.csv` — one row per step (Pandas/Excel friendly).
    * `<run_id>.json` — episode summary: success flags, peak metrics, totals.

Aggregating CSVs across many runs gives the success-rate / mean-strain tables
shown in Section 2.9 of the thesis.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from success_checker import SuccessReport


# ---------------------------------------------------------------------------
# Per-episode summary
# ---------------------------------------------------------------------------

@dataclass
class EpisodeSummary:
    run_id: str
    steps: int = 0
    total_reward: float = 0.0
    success: bool = False
    reached: bool = False
    intact: bool = True
    lifted: bool = False
    held: bool = False
    placed: bool = False
    stable: bool = False
    released: bool = False
    peak_force: float = 0.0
    peak_volume_loss: float = 0.0
    peak_local_strain: float = 0.0
    peak_strain_energy: float = 0.0
    final_dist_to_target: float = 0.0
    final_height: float = 0.0
    object_class: str = "chips"
    target_force_setpoint: Optional[float] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "step", "sim_time", "phase",
    "obj_x", "obj_y", "obj_z",
    "dist_to_target",
    "grip_force", "ctrl_setpoint",
    "volume_loss", "mean_local_strain", "max_local_strain", "strain_energy",
    "is_crushed", "in_contact",
    "reached", "intact", "lifted", "held", "placed", "stable", "released",
    "object_speed", "object_bottom_height",
    "reward", "r_reach", "r_height", "r_force", "r_deform", "r_terminal",
]


class MetricsLogger:
    """Streaming CSV + summary JSON writer."""

    def __init__(
        self,
        run_id: str,
        out_dir: str = "./logs",
        object_class: str = "chips",
        target_force_setpoint: Optional[float] = None,
    ):
        self.run_id = run_id
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

        self.csv_path = os.path.join(self.out_dir, f"{run_id}.csv")
        self.json_path = os.path.join(self.out_dir, f"{run_id}.json")

        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        self._writer.writeheader()

        self.summary = EpisodeSummary(
            run_id=run_id,
            object_class=object_class,
            target_force_setpoint=target_force_setpoint,
        )

    # -- public -------------------------------------------------------------

    def log_step(
        self,
        step: int,
        sim_time: float,
        phase: str,
        success_report: SuccessReport,
        compression: Dict[str, float],
        contact_force: float,
        ctrl_setpoint: float,
        reward: float = 0.0,
        reward_breakdown: Optional[Dict[str, float]] = None,
    ) -> None:
        row = {
            "step": step,
            "sim_time": sim_time,
            "phase": phase,
            "obj_x": float(success_report.object_xyz[0]),
            "obj_y": float(success_report.object_xyz[1]),
            "obj_z": float(success_report.object_xyz[2]),
            "dist_to_target": success_report.dist_to_target_xy,
            "grip_force": float(contact_force),
            "ctrl_setpoint": float(ctrl_setpoint),
            "volume_loss": compression.get("volume_loss", 0.0),
            "mean_local_strain": compression.get("mean_local_strain", 0.0),
            "max_local_strain": compression.get("max_local_strain", 0.0),
            "strain_energy": compression.get("strain_energy", 0.0),
            "is_crushed": int(compression.get("is_crushed", False)),
            "in_contact": int(success_report.in_contact),
            "reached": int(success_report.reached),
            "intact": int(success_report.intact),
            "lifted": int(success_report.lifted),
            "held": int(success_report.held),
            "placed": int(success_report.placed),
            "stable": int(success_report.stable),
            "released": int(success_report.released),
            "object_speed": float(success_report.object_speed),
            "object_bottom_height": float(success_report.bottom_height),
            "reward": float(reward),
            "r_reach": (reward_breakdown or {}).get("reach", 0.0),
            "r_height": (reward_breakdown or {}).get("height", 0.0),
            "r_force": (reward_breakdown or {}).get("force", 0.0),
            "r_deform": (reward_breakdown or {}).get("deform", 0.0),
            "r_terminal": (reward_breakdown or {}).get("terminal", 0.0),
        }
        self._writer.writerow(row)

        # Update running summary
        s = self.summary
        s.steps = step
        s.total_reward += float(reward)
        s.success = bool(success_report.success)
        s.reached = bool(success_report.reached)
        s.intact = bool(success_report.intact)
        s.lifted = bool(success_report.lifted)
        s.held = bool(success_report.held)
        s.placed = bool(success_report.placed)
        s.stable = bool(success_report.stable)
        s.released = bool(success_report.released)
        s.peak_force = max(s.peak_force, float(contact_force))
        s.peak_volume_loss = max(s.peak_volume_loss, compression.get("volume_loss", 0.0))
        s.peak_local_strain = max(s.peak_local_strain, compression.get("max_local_strain", 0.0))
        s.peak_strain_energy = max(s.peak_strain_energy, compression.get("strain_energy", 0.0))
        s.final_dist_to_target = success_report.dist_to_target_xy
        s.final_height = success_report.height

    def close(self) -> EpisodeSummary:
        self._csv_file.close()
        with open(self.json_path, "w", encoding="utf-8") as fh:
            json.dump(self.summary.to_dict(), fh, indent=2)
        return self.summary


# ---------------------------------------------------------------------------
# Multi-run aggregation
# ---------------------------------------------------------------------------

def aggregate_summaries(json_paths: List[str]) -> Dict[str, Any]:
    """Aggregate a list of episode JSONs into a results table.

    Useful for Section 2.9: feed it all summaries from a sweep over
    target_force values or different objects, and get back per-bucket
    means and success rates ready for a thesis table.
    """
    rows = []
    for p in json_paths:
        with open(p, "r", encoding="utf-8") as fh:
            rows.append(json.load(fh))
    if not rows:
        return {}

    by_class: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_class.setdefault(r.get("object_class", "?"), []).append(r)

    aggregated: Dict[str, Any] = {}
    for cls, items in by_class.items():
        n = len(items)
        aggregated[cls] = {
            "n_episodes": n,
            "success_rate": np.mean([r["success"] for r in items]),
            "reached_rate": np.mean([r["reached"] for r in items]),
            "intact_rate": np.mean([r["intact"] for r in items]),
            "lifted_rate": np.mean([r["lifted"] for r in items]),
            "held_rate": np.mean([r["held"] for r in items]),
            "placed_rate": np.mean([r.get("placed", False) for r in items]),
            "stable_rate": np.mean([r.get("stable", False) for r in items]),
            "released_rate": np.mean([r.get("released", False) for r in items]),
            "mean_peak_force": float(np.mean([r["peak_force"] for r in items])),
            "mean_peak_local_strain": float(np.mean([r["peak_local_strain"] for r in items])),
            "mean_peak_volume_loss": float(np.mean([r["peak_volume_loss"] for r in items])),
            "mean_total_reward": float(np.mean([r["total_reward"] for r in items])),
        }
    return aggregated
