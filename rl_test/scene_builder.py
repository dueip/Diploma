"""
scene_builder.py
================

Generates a ready-to-load MuJoCo scene XML for a chosen DeformableAsset.

Why we do this at runtime
-------------------------
The original `chipsmodel.xml` hard-codes one specific object (the chips bag)
together with all the surrounding scene infrastructure (table, light, target
zone marker).  When we want to swap in a different deformable object we
either need:

  (a) one XML per object — duplicates the scene boilerplate everywhere; or
  (b) one parameterised template + a small generator — single source of
      truth for the scene, single source of truth for materials.

This module implements (b).  It reads the asset description from
`assets_catalog.py`, fills in the placeholders in `templates/scene.xml.tpl`,
and writes the resulting XML to disk.  `pick_mink.py` then loads the
generated file just like before.

Usage
-----
    >>> from assets_catalog import get_asset
    >>> from scene_builder import build_scene_xml
    >>> path = build_scene_xml(get_asset("chips"))
    >>> # path is now ready to feed to mujoco.MjModel.from_xml_path

The generated XML is written to `generated_scenes/<key>.xml`. Re-generation
is cheap, so we always overwrite.
"""

from __future__ import annotations

import os
from string import Template
from typing import Optional

from assets_catalog import DeformableAsset


# ---------------------------------------------------------------------------
# XML template
# ---------------------------------------------------------------------------

# The template uses string.Template's $key syntax — simple, no Jinja
# dependency.  All scene boilerplate lives here; only the flex block and a
# few numeric parameters change between objects.

SCENE_TEMPLATE = Template(r"""<mujoco model="dom_${asset_key}">
    <include file="${scene_include}"/>
    <option timestep="0.002" integrator="implicitfast"
            solver="Newton" cone="elliptic" impratio="5" noslip_iterations="20"/>

    <asset>
      <texture type="skybox" builtin="gradient" rgb1=".3 .5 .7" rgb2="0 0 0"
               width="512" height="512"/>
      <texture name="${asset_key}_tex" type="2d" file="${texture_file}"/>
      <material name="${asset_key}_mat" texture="${asset_key}_tex"
                specular="0.5" shininess="0.5"/>
    </asset>

    <visual>
      <scale contactwidth="20" contactheight="10" jointlength="30" jointwidth="1"/>
      <map force="0.1" zfar="30"/>
      <rgba haze="0.15 0.25 0.35 1"/>
      <quality shadowsize="1024"/>
      <global offwidth="800" offheight="800"/>
    </visual>

    <worldbody>
      <body name="table" pos="0.5 0.5 0.1">
        <geom name="table_top"
              type="box"
              size="0.4 0.25 0.02"
              rgba="0.55 0.35 0.2 1"
              friction="1.2 0.8 0.5"
              condim="3"/>

        <site name="target_zone"
              pos="0 0 0.05"
              size="0.10 0.10 0.001"
              type="cylinder"
              rgba="0.2 0.8 0.2 0.3"/>

        <geom name="table_leg1" type="box" size="0.02 0.02 0.2"
              pos="0.35 0.2 -0.2" rgba="0.3 0.2 0.1 1"/>
        <geom name="table_leg2" type="box" size="0.02 0.02 0.2"
              pos="-0.35 0.2 -0.2" rgba="0.3 0.2 0.1 1"/>
        <geom name="table_leg3" type="box" size="0.02 0.02 0.2"
              pos="0.35 -0.2 -0.2" rgba="0.3 0.2 0.1 1"/>
        <geom name="table_leg4" type="box" size="0.02 0.02 0.2"
              pos="-0.35 -0.2 -0.2" rgba="0.3 0.2 0.1 1"/>
      </body>

      <body name="pack" pos="${pos_x} ${pos_y} ${pos_z}"
            quat="${quat_w} ${quat_x} ${quat_y} ${quat_z}">
        <freejoint/>
        <inertial pos="0 0 0" mass="${body_mass}" diaginertia="0.00001 0.00001 0.00001"/>
        <flexcomp
          name="pack"
          type="mesh"
          file="${mesh_file}"
          material="${asset_key}_mat"
          radius="${flex_radius}"
          mass="${flex_mass}"
          dim="${flex_dim}"
          origin="0 0 0">
          <elasticity young="${young_modulus}" poisson="${poisson_ratio}"
                      damping="${damping}"/>
          <edge equality="true" damping="${damping}"/>
          <contact internal="${internal_contact}" selfcollide="${self_collide}"
                   friction="${friction} 0.1 0.05"
                   condim="3" contype="1" margin="0.002" gap="0"/>
        </flexcomp>
      </body>
    </worldbody>

    <sensor>
      <touch name="left_pad_touch"  site="left_pad_site"/>
      <touch name="right_pad_touch" site="right_pad_site"/>
    </sensor>

    <keyframe>
      <key name="home"
           qpos="0 0 0 -1.57079 0 1.57079 -0.7853  0.04 0.04
                 ${pos_x} ${pos_y} ${pos_z}  ${quat_w} ${quat_x} ${quat_y} ${quat_z}"
           ctrl="0 0 0 -1.57079 0 1.57079 -0.7853 0.04"/>
    </keyframe>
</mujoco>
""")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Absolute path to the franka_emika_panda examples folder — mjx_scene.xml
# lives there, so generated XMLs placed here can include it without any
# directory prefix.
DEFAULT_OUTPUT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "mink", "examples", "franka_emika_panda")
)
DEFAULT_SCENE_INCLUDE = "mjx_scene.xml"
DEFAULT_PANDA_INCLUDE = "mjx_panda.xml"
DEFAULT_TEXTURE_FILE = "assets/tex.png"


def _xml_path(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/")


def _prepare_local_scene_include(output_dir: str, scene_include: str) -> str:
    """Create local include files when output_dir differs from the Panda XML dir."""
    if os.path.abspath(output_dir) == os.path.abspath(DEFAULT_OUTPUT_DIR):
        return scene_include

    os.makedirs(output_dir, exist_ok=True)

    panda_src = os.path.join(DEFAULT_OUTPUT_DIR, DEFAULT_PANDA_INCLUDE)
    panda_dst = os.path.join(output_dir, "mjx_panda_abs.xml")
    with open(panda_src, "r", encoding="utf-8") as fh:
        panda_xml = fh.read()
    panda_xml = panda_xml.replace(
        'meshdir="assets"',
        f'meshdir="{_xml_path(os.path.join(DEFAULT_OUTPUT_DIR, "assets"))}"',
    )
    with open(panda_dst, "w", encoding="utf-8") as fh:
        fh.write(panda_xml)

    scene_src = os.path.join(DEFAULT_OUTPUT_DIR, scene_include)
    scene_dst = os.path.join(output_dir, "mjx_scene_abs.xml")
    with open(scene_src, "r", encoding="utf-8") as fh:
        scene_xml = fh.read()
    scene_xml = scene_xml.replace(
        f'<include file="{DEFAULT_PANDA_INCLUDE}"/>',
        f'<include file="{_xml_path(panda_dst)}"/>',
    )
    with open(scene_dst, "w", encoding="utf-8") as fh:
        fh.write(scene_xml)
    return _xml_path(scene_dst)


def build_scene_xml(
    asset: DeformableAsset,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    scene_include: str = DEFAULT_SCENE_INCLUDE,
    texture_file: Optional[str] = None,
    overrides: Optional[dict] = None,
    filename: Optional[str] = None,
) -> str:
    """Render the scene XML for `asset` and return the path to the file.

    Parameters
    ----------
    asset :
        The DeformableAsset describing the object.
    output_dir :
        Where to write the generated XML.  Created if absent.
    scene_include :
        Path (relative to the generated file) to the base scene with
        the robot — defaults to mjx_scene.xml from the existing project.
    texture_file :
        Optional path override for the surface texture; defaults to the
        original chips texture.
    overrides :
        Optional dict of asset-level overrides — handy when the GUI tweaks
        E or ν without editing the catalogue itself.  Keys must match
        DeformableAsset attribute names.

    Returns
    -------
    str
        Absolute path to the generated XML, suitable for
        `mujoco.MjModel.from_xml_path`.
    """
    overrides = overrides or {}

    # apply overrides into a working copy of the asset's parameters
    #
    # NOTE on mass split:
    #   * body_mass goes into <inertial mass=...> on the freejoint body.
    #     This is the rigid-body mass used by MuJoCo for kinematics around
    #     the freejoint.
    #   * flex_mass goes into <flexcomp mass=...> and is distributed
    #     across all flex vertices.  This is the mass of the deformable
    #     content itself.
    #
    # The original chipsmodel.xml used body_mass = 10 and flex_mass = 1,
    # which are the values empirically tuned to work well with the adaptive
    # force controller.  We preserve that ratio by default: body_mass is
    # 10× flex_mass, where flex_mass = asset.total_mass.
    flex_mass = asset.total_mass
    body_mass = asset.total_mass * 10.0
    scene_include = _prepare_local_scene_include(output_dir, scene_include)

    mesh_file = asset.mesh_file
    if not os.path.isabs(mesh_file):
        mesh_file = os.path.join(DEFAULT_OUTPUT_DIR, "assets", mesh_file)

    texture = texture_file or DEFAULT_TEXTURE_FILE
    if not os.path.isabs(texture):
        texture = os.path.join(DEFAULT_OUTPUT_DIR, texture)

    include = scene_include
    if not os.path.isabs(include):
        include = os.path.join(DEFAULT_OUTPUT_DIR, include)

    params = dict(
        asset_key=asset.key,
        scene_include=include,
        texture_file=texture,
        mesh_file=mesh_file,
        flex_dim=asset.flex_dim,
        flex_radius=asset.flex_radius,
        total_mass=asset.total_mass,
        body_mass=body_mass,
        flex_mass=flex_mass,
        young_modulus=asset.young_modulus,
        poisson_ratio=asset.poisson_ratio,
        damping=asset.damping,
        friction=asset.friction,
        internal_contact=("true" if asset.self_collide else "false"),
        self_collide=("bvh" if asset.self_collide else "none"),
        pos_x=asset.initial_pos[0],
        pos_y=asset.initial_pos[1],
        pos_z=asset.initial_pos[2],
        quat_w=asset.initial_quat[0],
        quat_x=asset.initial_quat[1],
        quat_y=asset.initial_quat[2],
        quat_z=asset.initial_quat[3],
    )
    for k, v in overrides.items():
        if k in params:
            params[k] = v

    xml = SCENE_TEMPLATE.substitute(params)

    os.makedirs(output_dir, exist_ok=True)
    fname = filename if filename is not None else f"{asset.key}.xml"
    path = os.path.abspath(os.path.join(output_dir, fname))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return path


# ---------------------------------------------------------------------------
# CLI for sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from assets_catalog import get_asset, list_assets

    p = argparse.ArgumentParser(description="Generate a scene XML for a catalogued asset.")
    p.add_argument("--asset", default="chips",
                   help="Asset key (run with --list to see options).")
    p.add_argument("--list", action="store_true",
                   help="List all available assets and exit.")
    p.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR)
    a = p.parse_args()

    if a.list:
        for asset in list_assets():
            print(f"  {asset.key:<14} {asset.display_name}")
        raise SystemExit(0)

    asset = get_asset(a.asset)
    path = build_scene_xml(asset, output_dir=a.out_dir)
    print(f"[scene] generated  {path}")
    print(f"        from asset '{asset.display_name}'")
    print(f"        E={asset.young_modulus:.2e} Pa, ν={asset.poisson_ratio:.2f}")
