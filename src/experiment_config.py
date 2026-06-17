"""
experiment_config.py
====================

Single, serialisable description of one experiment run.

`ExperimentConfig` collects everything we want to choose for a run:

  * which object (asset key from assets_catalog),
  * which controller (force / crush / rl),
  * controller-specific parameters (target force, RL checkpoint),
  * success criterion parameters (target zone, hold steps, ...),
  * domain randomization toggles,
  * episode length, viewer mode, output paths.

A configuration round-trips to/from YAML (or JSON if PyYAML is unavailable),
so both the GUI launcher and the headless sweep runner can build, save, and
load it in the same way.

A handful of presets are included that match the experiments described in
the thesis:

  - default                — single chips bag, force controller, viewer on.
  - chips_baseline_crush   — chips bag, original position-only controller.
  - chips_force_4n         — chips bag, force=4 N (the demo).
  - bread_force_3n         — bread loaf, force=3 N.
  - stress_test            — soft organ + small force (likely fail).
  - sim_to_real_eval       — full DR + force controller.

All presets are written into `presets/<name>.yaml` on first import.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional

try:
    import yaml
    _HAS_YAML = True
except Exception:  # pragma: no cover
    _HAS_YAML = False


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    # --- identity ---
    name: str = "default"
    notes: str = ""

    # --- object ---
    asset_key: str = "chips"
    asset_overrides: Dict[str, Any] = field(default_factory=dict)
    # ^ e.g. {"young_modulus": 2e3} — override one parameter without editing
    #   the catalogue.  Useful for parameter sweeps.

    # --- controller ---
    controller: str = "force"          # 'force' | 'crush' | 'rl'
    target_force: float = 4.0          # used when controller == 'force'
    rl_checkpoint: Optional[str] = None  # path to .zip; used when controller == 'rl'

    # --- sensors ---
    sensor_mode: str = "auto"          # 'touch' | 'contact' | 'auto'
    # 'touch'   — use MuJoCo <touch> sensors (low-noise, requires XML sites)
    # 'contact' — aggregate mj_contactForce (works on any scene)
    # 'auto'    — touch if available, else contact

    # --- grasp pose selection ---
    grasp_planner: str = "pca"         # 'pca' (PCA-heuristic) | 'top' (legacy argmax-z)
    hover_offset_z: float = -0.01      # vertical offset above object centroid (m)
    grasp_z_offset: Optional[float] = None
    # Override asset.finger_offset_above_centroid for the scripted pre-grasp.

    # --- RL action space (for diagnostic / curriculum use) ---
    action_mode: str = "full"          # 'full' | 'lift' | 'lift_learn_force' | 'grasp_height_lift_force' | 'lift_xy_force' | 'lift_fixed_force' | 'force_only'
    debug_print_reward_every: int = 0  # 0 = off; e.g. 50 prints every 50 env-steps

    # --- success criterion ---
    target_xyz: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.50])
    target_radius: float = 0.10
    min_lift_height: float = 0.50
    hold_steps: int = 20
    placement_height_margin: float = 0.015
    stable_linear_speed: float = 0.01
    release_force_threshold: float = 0.5

    # --- compression thresholds ---
    crush_volume_loss_override: Optional[float] = None
    crush_local_strain_override: Optional[float] = None
    crush_strain_energy_override: Optional[float] = None

    # --- domain randomization ---
    randomize: bool = False
    randomize_visual: bool = True
    randomize_physics: bool = True
    randomize_pose: bool = True
    seed: int = 0

    # --- episode / runtime ---
    max_steps: int = 5000
    headless: bool = False
    log_dir: str = "./logs"
    run_id: Optional[str] = None       # auto-generated if None

    # --- reward weights (only used in RL training; ignored in baseline) ---
    reach_weight: float = 1.0
    height_bonus: float = 80.0
    lift_speed_bonus: float = 150.0
    lift_speed_cap: float = 0.0
    alpha_force: float = 0.05
    beta_deform: float = 100.0
    crush_penalty: float = -100000.0
    success_bonus: float = 50.0

    # ----------------------------------------------------------------------
    # serialisation
    # ----------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        # Drop unknown keys to remain forwards-compatible across schema changes
        known = {f.name for f in fields(cls)}
        cleaned = {k: v for k, v in d.items() if k in known}
        return cls(**cleaned)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        d = self.to_dict()
        with open(path, "w", encoding="utf-8") as fh:
            if _HAS_YAML and path.endswith((".yml", ".yaml")):
                yaml.safe_dump(d, fh, sort_keys=False, allow_unicode=True)
            else:
                json.dump(d, fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        if _HAS_YAML and path.endswith((".yml", ".yaml")):
            d = yaml.safe_load(text) or {}
        else:
            d = json.loads(text)
        cfg = cls.from_dict(d)
        if not cfg.name or cfg.name == "default":
            cfg.name = os.path.splitext(os.path.basename(path))[0]
        return cfg


# ---------------------------------------------------------------------------
# Presets — also describe the thesis experiments
# ---------------------------------------------------------------------------

def _preset_default() -> ExperimentConfig:
    return ExperimentConfig(
        name="default",
        notes="Sensible default: chips bag, force-controlled, viewer on.",
        asset_key="chips",
        controller="force",
        target_force=4.0,
    )

def _preset_baseline_crush() -> ExperimentConfig:
    return ExperimentConfig(
        name="chips_baseline_crush",
        notes="Original 'crush by position' baseline — illustrates the failure mode "
              "described in Section 2.5 of the thesis.",
        asset_key="chips",
        controller="crush",
    )

def _preset_chips_force() -> ExperimentConfig:
    return ExperimentConfig(
        name="chips_force_4n",
        notes="The good demo: chips bag, force-controlled at 4 N.",
        asset_key="chips",
        controller="force",
        target_force=4.0,
    )

def _preset_bread() -> ExperimentConfig:
    return ExperimentConfig(
        name="bread_force_3n",
        notes="Bread loaf at 3 N — different object class, same controller.",
        asset_key="apple",
        controller="force",
        target_force=3.5,
    )

def _preset_stress() -> ExperimentConfig:
    return ExperimentConfig(
        name="stress_test",
        notes="Soft organ + low force + tight thresholds — most failures here are "
              "informative for debugging the metric stack.",
        asset_key="organ",
        controller="force",
        target_force=2.0,
        crush_local_strain_override=0.20,
    )

def _preset_sim_to_real() -> ExperimentConfig:
    return ExperimentConfig(
        name="sim_to_real_eval",
        notes="Domain randomization on, headless, 50 episodes per object — "
              "matches Section 2.8 of the thesis.",
        asset_key="chips",
        controller="force",
        target_force=4.0,
        randomize=True,
        randomize_visual=True,
        randomize_physics=True,
        randomize_pose=True,
        headless=True,
        max_steps=4000,
    )

def _preset_chips_legacy() -> ExperimentConfig:
    """Reproduces the *exact* baseline behaviour from the original chipsmodel.xml.

    Uses the legacy 'top' grasp planner (argmax-z + fixed orientation) instead
    of PCA, which empirically gave the wrong yaw on this particular mesh.
    Use this preset to reproduce the working, low-target-force grasp results
    while debugging the new code paths.
    """
    return ExperimentConfig(
        name="chips_legacy",
        notes="Legacy reproduction: 'top' grasp planner, force=4N, no DR. "
              "Matches the original chipsmodel.xml behaviour bit-for-bit.",
        asset_key="chips",
        controller="force",
        target_force=4.0,
        grasp_planner="top",
        grasp_z_offset=-0.010,
    )

def _preset_apple() -> ExperimentConfig:
    return ExperimentConfig(
        name="apple_force",
        notes="Apple at 30 N — test on a different object class.",
        asset_key="apple",
        controller="force",
        target_force=30.0,
    )

def _preset_plush() -> ExperimentConfig:
    return ExperimentConfig(
        name="plush_force",
        notes="Plush toy at 2.5 N — test on a different object class.",
        asset_key="plush",
        controller="force",
        target_force=30.0,
    )

def _preset_banana_force() -> ExperimentConfig:
    return ExperimentConfig(
        name="banana_force",
        notes="Banana at 3 N — elongated fragile-food test case.",
        asset_key="banana",
        controller="force",
        target_force=3.0,
    )

PRESET_BUILDERS = {
    "default": _preset_default,
    "chips_baseline_crush": _preset_baseline_crush,
    "chips_force_4n": _preset_chips_force,
    "chips_legacy": _preset_chips_legacy,
    "bread_force_3n": _preset_bread,
    "stress_test": _preset_stress,
    "sim_to_real_eval": _preset_sim_to_real,
    "apple_force": _preset_apple,
    "plush_force": _preset_plush,
    "banana_force": _preset_banana_force,
}


def list_presets() -> List[ExperimentConfig]:
    return [b() for b in PRESET_BUILDERS.values()]


def get_preset(name: str) -> ExperimentConfig:
    if name not in PRESET_BUILDERS:
        raise KeyError(f"Unknown preset '{name}'. Known: {sorted(PRESET_BUILDERS)}")
    return PRESET_BUILDERS[name]()


def write_all_presets(out_dir: str = "presets") -> List[str]:
    """Write all presets to YAML/JSON files. Useful first-run setup."""
    os.makedirs(out_dir, exist_ok=True)
    ext = ".yaml" if _HAS_YAML else ".json"
    paths = []
    for cfg in list_presets():
        path = os.path.join(out_dir, cfg.name + ext)
        cfg.save(path)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true", help="List preset names.")
    p.add_argument("--show", type=str, default=None,
                   help="Pretty-print one preset to stdout.")
    p.add_argument("--write-all", type=str, default=None,
                   help="Directory to write all presets into.")
    a = p.parse_args()

    if a.list:
        for cfg in list_presets():
            print(f"  {cfg.name:<24}  {cfg.notes}")

    if a.show:
        cfg = get_preset(a.show)
        if _HAS_YAML:
            print(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True))
        else:
            print(json.dumps(cfg.to_dict(), indent=2))

    if a.write_all:
        paths = write_all_presets(a.write_all)
        for p_ in paths:
            print(f"  wrote {p_}")
