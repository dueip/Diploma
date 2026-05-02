import mujoco
import numpy as np

_XML = "mink/examples/franka_emika_panda/bread.xml"

model = mujoco.MjModel.from_xml_path(_XML)
data  = mujoco.MjData(model)
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

print(f"nq={model.nq}  nv={model.nv}  nflex={model.nflex}")
print(f"flex verts: {model.nflexvert}  flex elem: {model.nflexelem}")
print(f"Apple body initial pos: {data.flexvert_xpos.mean(axis=0).round(4)}")
print()

prev_time = 0.0
prev_qacc = data.qacc.copy()
prev_qvel = data.qvel.copy()

for step in range(500):
    prev_time = data.time
    mujoco.mj_step(model, data)

    max_qacc = float(np.nanmax(np.abs(data.qacc)))
    max_qvel = float(np.nanmax(np.abs(data.qvel)))
    vz = data.flexvert_xpos[:, 2]

    print(f"t={data.time:.4f}  max|qacc|={max_qacc:.2e}  max|qvel|={max_qvel:.2e}"
          f"  vz=[{vz.min():.3f}, {vz.max():.3f}]  ncon={data.ncon}")

    # Detect reset: time went backwards
    if data.time < prev_time - 1e-9:
        print()
        print(f"=== RESET DETECTED after step {step} (was t={prev_time:.4f}, now t={data.time:.4f}) ===")
        print(f"  qacc BEFORE step (computed by mj_forward):")
        print(f"    arm[0:7]:     {qacc_before[:7].round(2)}")
        print(f"    fingers[7:9]: {qacc_before[7:9].round(2)}")
        print(f"    freejnt[9:15]: {qacc_before[9:15].round(2)}")
        if len(qacc_before) > 15:
            flex = qacc_before[15:]
            print(f"    flex[15+]:    max={np.nanmax(np.abs(flex)):.3e}  argmax={np.nanargmax(np.abs(flex))}")
        print(f"  qvel at crash: max={np.nanmax(np.abs(prev_qvel)):.3e}")
        print(f"  flex vert z range: [{vz.min():.4f}, {vz.max():.4f}]")
        print(f"  ncon at crash: {data.ncon}")
        for i in range(data.ncon):
            c = data.contact[i]
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"geom{c.geom1}"
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"geom{c.geom2}"
            print(f"    contact[{i}]: {g1} <-> {g2}  dist={c.dist:.5f}")
        break

    prev_qvel = data.qvel.copy()
else:
    print("Ran all steps without reset — stable!")
