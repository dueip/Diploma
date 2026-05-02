"""
fix_flex_uvs.py
===============
Rebuilds the texcoord string for a dim=3 <flexcomp> by matching MuJoCo's
internal vertex ordering back to OBJ vertex positions.

Problem: dim=3 tetrahedralises the mesh, reordering surface vertices and
adding new interior vertices. A texcoord array written in OBJ order ends up
mapped to the wrong vertices inside MuJoCo.

Solution:
  1. Load the compiled model and read model.flex_vert (rest-pose positions in
     body-local frame, same space as the OBJ).
  2. For each MuJoCo vertex, find the nearest OBJ vertex by Euclidean distance.
     - Small distance (<threshold) → surface vertex → use that OBJ's UV.
     - Large distance → interior tet vertex (never visible) → use (0.5, 0.5).
  3. Print the correctly-ordered texcoord string ready to paste into the XML.

Run from any directory:
    python fix_flex_uvs.py
"""

import os
import numpy as np
import mujoco

# ── paths ──────────────────────────────────────────────────────────────────
XML_DIR  = r"D:\MujocoDiploa\mink\examples\franka_emika_panda"
XML_FILE = os.path.join(XML_DIR, "chipsmodelsecond.xml")
OBJ_FILE = os.path.join(XML_DIR, "assets", "chips-pack-scaled-down.obj")

# ── load model (chdir so relative includes/assets resolve) ─────────────────
_orig = os.getcwd()
os.chdir(XML_DIR)
try:
    model = mujoco.MjModel.from_xml_path(XML_FILE)
finally:
    os.chdir(_orig)

flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "pack")
if flex_id < 0:
    raise RuntimeError("Flex 'pack' not found in model.")

# flex_vert is stored flat; nflexvert is total across all flexes.
# For a single-flex model this is the full array.
n_mj = model.nflexvert
mj_verts = model.flex_vert.reshape(-1, 3).copy()  # (n_mj, 3) body-local

print(f"MuJoCo flex vertices : {n_mj}")
rng = lambda a: (a.min(), a.max())
print(f"  x {rng(mj_verts[:,0])}  y {rng(mj_verts[:,1])}  z {rng(mj_verts[:,2])}")

# ── parse OBJ ──────────────────────────────────────────────────────────────
obj_verts, obj_uvs, vert_to_uv = [], [], {}
with open(OBJ_FILE, 'r', encoding='utf-8', errors='ignore') as fh:
    for line in fh:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'v':
            obj_verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == 'vt':
            obj_uvs.append((float(parts[1]), float(parts[2])))
        elif parts[0] == 'f':
            for token in parts[1:]:
                segs = token.split('/')
                vi = int(segs[0]) - 1
                if len(segs) > 1 and segs[1]:
                    vert_to_uv[vi] = int(segs[1]) - 1

obj_pos = np.array(obj_verts)  # (n_obj, 3)
n_obj   = len(obj_verts)
print(f"\nOBJ vertices         : {n_obj}, UV-mapped: {len(vert_to_uv)}")
print(f"  x {rng(obj_pos[:,0])}  y {rng(obj_pos[:,1])}  z {rng(obj_pos[:,2])}")

# ── adaptive surface threshold ─────────────────────────────────────────────
# Surface vertices match OBJ positions exactly; interior tet verts don't.
# Use 0.5% of the bounding-box diagonal as the cutoff.
bbox_diag = float(np.linalg.norm(obj_pos.max(axis=0) - obj_pos.min(axis=0)))
THRESHOLD = 0.005 * bbox_diag
print(f"\nBBox diagonal        : {bbox_diag:.6f} m")
print(f"Surface threshold    : {THRESHOLD:.6f} m")

# ── build texcoord in MuJoCo's vertex order ────────────────────────────────
parts_out  = []
n_surface  = 0
n_interior = 0
n_missing  = 0
max_surface_dist = 0.0

for mv in mj_verts:
    dists = np.linalg.norm(obj_pos - mv, axis=1)
    ni    = int(np.argmin(dists))
    d     = float(dists[ni])

    if d < THRESHOLD:
        n_surface += 1
        max_surface_dist = max(max_surface_dist, d)
        if ni in vert_to_uv:
            u, v = obj_uvs[vert_to_uv[ni]]
            v = 1.0 - v          # Blender V-origin=bottom → MuJoCo V-origin=top
            parts_out.append(f"{u:.5f} {v:.5f}")
        else:
            n_missing += 1
            parts_out.append("0.50000 0.50000")
    else:
        n_interior += 1
        parts_out.append("0.50000 0.50000")  # interior — never rendered

print(f"\nSurface matched      : {n_surface}  (max dist {max_surface_dist:.2e} m)")
print(f"Interior (tet-only)  : {n_interior}")
print(f"Surface w/o UV       : {n_missing}")

texcoord_str = " ".join(parts_out)
print(f'\ntexcoord="{texcoord_str}"')
