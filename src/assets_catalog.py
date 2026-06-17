"""
assets_catalog.py
=================

Catalogue of deformable objects used in the experiments.

Each entry describes one *object class*: which mesh to use, what material
parameters to apply, and what damage thresholds make sense for it.  The
catalogue is the single source of truth for "what objects exist in the
project" — every other component (scene builder, GUI menu, sweep runner,
results tables) reads from here.

Adding a new object: append a `DeformableAsset(...)` entry.  The mesh file
must exist in `meshes/` (or wherever `mesh_dir` points); everything else is
just numbers.

Material parameters follow the scale used in DefGraspSim
[Huang et al., RA-L 2022, Fig. 3]:
    silicones / soft tissues   E ~ 10²–10³ Pa
    food (bread, fruit)        E ~ 10³–10⁴ Pa
    paper, plastic film        E ~ 10⁴–10⁶ Pa
    rigid plastics             E > 10⁶ Pa

For deformable robotics tasks E is usually capped at ~10⁵ Pa so the
simulation stays numerically stable at standard timesteps (~2 ms).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Asset description
# ---------------------------------------------------------------------------

@dataclass
class DeformableAsset:
    """All metadata needed to spawn one deformable object in a scene."""

    # Identity
    key: str                    # short identifier, used in CLI / GUI / file names
    display_name: str           # human-readable label, used in menus
    mesh_file: str              # path to the .obj surface mesh, relative to mesh_dir
    description: str = ""       # one-line tooltip / blurb

    # Geometry
    flex_dim: int = 3           # 3 = tetrahedral volume, 2 = surface, 1 = rope
    flex_radius: float = 0.006  # element characteristic size (m)
    initial_pos: Tuple[float, float, float] = (0.3, 0.0, 0.08)
    initial_quat: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
    total_mass: float = 1.0     # kg, distributed across vertices

    # Material (FEM co-rotational)
    young_modulus: float = 1e3  # Pa
    poisson_ratio: float = 0.35
    damping: float = 0.05

    # Contact
    friction: float = 1.0       # tangential friction coefficient
    self_collide: bool = True   # turn off for cheap rough demos

    # Damage thresholds (used by CompressionMonitor)
    crush_volume_loss: float = 0.20
    crush_local_strain: float = 0.40
    crush_strain_energy: float = 1.5

    # Default control parameters known to work for this object
    suggested_target_force: float = 4.0  # N — sane starting point
    suggested_target_zone: Tuple[float, float, float] = (0.5, 0.5, 0.50)

    # Grasp geometry — controls where the gripper descends to relative
    # to the object centroid in the DESCEND phase.  Positive values place
    # the EE above the centroid (good for thick / tall objects); negative
    # values place it below (rarely needed).  For thin flat objects like
    # a chips bag lying flat, +0.015 m keeps the pads in the upper half
    # of the bag and keeps them clear of the table.
    finger_offset_above_centroid: float = 0.015

    # Tags — useful for filtering ("show me all soft objects")
    tags: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Catalogue (extend by appending entries)
# ---------------------------------------------------------------------------

CATALOG: Dict[str, DeformableAsset] = {

    "chips": DeformableAsset(
        key="chips",
        display_name="Chips bag",
        mesh_file="chips-pack-scaled-down.obj",
        description="Thin polymer pouch with brittle contents — the canonical hard case.",
        flex_dim=3,
        flex_radius=0.006,
        initial_pos=(0.3, 0.0, 0.03),
        initial_quat=(0.5, -0.5, 0.5, 0.5),
        # NOTE: total_mass is the *flex* mass (distributed across vertices).
        # The body's rigid inertial mass is set to 10× flex_mass inside
        # scene_builder.py, matching the original chipsmodel.xml ratio
        # that was tuned for the adaptive force controller.
        total_mass=1.0,
        young_modulus=1e3,
        poisson_ratio=0.35,
        damping=0.05,
        friction=1.6,
        crush_volume_loss=0.30,
        crush_local_strain=0.80,
        crush_strain_energy=1.5,
        suggested_target_force=40.0,
        tags=["food", "packaged", "fragile"],
    ),
    "apple": DeformableAsset(
        key="apple",
        display_name="Apple",
        mesh_file="apple.obj",
        description="Round fruit with a firm exterior and soft interior.",
        flex_dim=3,
        flex_radius=0.006,
        initial_pos=(0.3, 0.0, 0.03),
        initial_quat=(0.5, -0.5, 0.5, 0.5),
        # NOTE: total_mass is the *flex* mass (distributed across vertices).
        # The body's rigid inertial mass is set to 10× flex_mass inside
        # scene_builder.py, matching the original chipsmodel.xml ratio
        # that was tuned for the adaptive force controller.
        total_mass=1.0,
        young_modulus=1e3,
        poisson_ratio=0.35,
        damping=0.05,
        friction=1.6,
        crush_volume_loss=0.30,
        crush_local_strain=0.80,
        crush_strain_energy=1.5,
        suggested_target_force=40.0,
        tags=["food", "packaged", "fragile"],
    ),

    "toilet_paper": DeformableAsset(
        key="toilet_paper",
        display_name="Toilet paper roll",
        mesh_file="toilet_paper_roll.obj",
        description="Cylinder with a stiff cardboard core and a soft rolled outer.",
        flex_dim=3,
        flex_radius=0.008,
        initial_pos=(0.3, 0.0, 0.10),
        initial_quat=(0.707, 0.707, 0.0, 0.0),  # cylinder lying on its side
        total_mass=0.25,
        young_modulus=5e3,
        poisson_ratio=0.30,
        damping=0.05,
        friction=1.5,
        crush_volume_loss=0.10,
        crush_local_strain=0.25,
        crush_strain_energy=1.0,
        suggested_target_force=6.0,
        tags=["household", "cylindrical"],
    ),

    "plush": DeformableAsset(
        key="plush",
        display_name="Plush toy",
        mesh_file="pou_abstracted.obj",
        description="Homogeneous very soft body, recovers shape easily.",
        flex_dim=3,
        flex_radius=0.010,
        initial_pos=(0.3, 0.0, 0.10),
        initial_quat=(1.0, 0.0, 0.0, 0.0),
        total_mass=0.15,
        young_modulus=1.0,
        poisson_ratio=0.1,
        damping=0.05,
        friction=1,
        crush_volume_loss=0.40,
        crush_local_strain=0.60,
        crush_strain_energy=2.0,
        suggested_target_force=2.5,
        tags=["toy", "soft"],
    ),

    "bread": DeformableAsset(
        key="bread",
        display_name="Bread loaf",
        mesh_file="bread_loaf.obj",
        description="Elasto-plastic — partial recovery, residual deformation possible.",
        flex_dim=3,
        flex_radius=0.008,
        initial_pos=(0.3, 0.0, 0.09),
        initial_quat=(1.0, 0.0, 0.0, 0.0),
        total_mass=0.4,
        young_modulus=2e3,
        poisson_ratio=0.35,
        damping=0.10,
        friction=1.0,
        crush_volume_loss=0.15,
        crush_local_strain=0.30,
        crush_strain_energy=1.2,
        suggested_target_force=3.5,
        tags=["food", "fragile"],
    ),

    "banana": DeformableAsset(
        key="banana",
        display_name="Banana",
        mesh_file="banana.obj",
        description="Elongated, anisotropic — peel is stiffer than flesh.",
        flex_dim=2,
        flex_radius=0.007,
        initial_pos=(0.3, 0.0, 0.08),
        initial_quat=(1.0, 0.0, 0.0, 0.0),
        total_mass=0.15,
        young_modulus=1e3,
        poisson_ratio=0.20,
        damping=0.08,
        friction=0.8,
        self_collide=False,
        crush_volume_loss=0.18,
        crush_local_strain=0.35,
        crush_strain_energy=1.3,
        suggested_target_force=3.0,
        tags=["food", "fragile"],
    ),

    # Concept asset — for the "operating room" scenario the supervisor mentioned
    "organ": DeformableAsset(
        key="organ",
        display_name="Organ (concept)",
        mesh_file="organ_blob.obj",
        description="Hydrogel-like — very soft, vicous, intentionally hard to grasp.",
        flex_dim=3,
        flex_radius=0.008,
        initial_pos=(0.3, 0.0, 0.08),
        initial_quat=(1.0, 0.0, 0.0, 0.0),
        total_mass=0.3,
        young_modulus=8e2,
        poisson_ratio=0.45,
        damping=0.15,
        friction=0.6,
        crush_volume_loss=0.10,
        crush_local_strain=0.20,
        crush_strain_energy=0.8,
        suggested_target_force=2.0,
        tags=["medical", "soft", "fragile"],
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def list_assets() -> List[DeformableAsset]:
    """All assets sorted by key for stable ordering in menus."""
    return [CATALOG[k] for k in sorted(CATALOG.keys())]


def get_asset(key: str) -> DeformableAsset:
    if key not in CATALOG:
        raise KeyError(
            f"Unknown asset '{key}'. Known: {sorted(CATALOG.keys())}"
        )
    return CATALOG[key]


def filter_by_tag(tag: str) -> List[DeformableAsset]:
    return [a for a in list_assets() if tag in a.tags]


def assets_summary() -> str:
    """Pretty-print the catalogue for the CLI."""
    lines = []
    lines.append(f"{'key':<14} {'display name':<22} {'E (Pa)':>10}  "
                 f"{'ν':>5}  {'τ_strain':>9}  description")
    lines.append("-" * 100)
    for a in list_assets():
        lines.append(
            f"{a.key:<14} {a.display_name:<22} "
            f"{a.young_modulus:>10.2e}  "
            f"{a.poisson_ratio:>5.2f}  "
            f"{a.crush_local_strain:>9.2f}  "
            f"{a.description}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(assets_summary())
