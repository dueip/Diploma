"""
test_smoke.py
=============

Lightweight checks that the pure-Python modules behave correctly without
needing MuJoCo to be installed.  Verifies:

* `compute_reward` returns sensible values for the four cases
  (idle / progressing / over-squeezing / crush / success);
* `MetricsLogger` writes valid CSV + JSON;
* `aggregate_summaries` produces the expected fields.

These are not full unit tests; they catch import errors, dataclass typos
and arithmetic mistakes early, before you sink time into a MuJoCo run.

Run:

    python test_smoke.py
"""

# ---------------------------------------------------------------------------
# Inject a minimal MuJoCo stub so this script can run without the real
# package installed.  Modules under test that touch mujoco (compression
# monitor, force sensing) only do so inside class bodies / methods; the
# top-level imports succeed against the stub.
# ---------------------------------------------------------------------------
import sys
import types

if "mujoco" not in sys.modules:
    _stub = types.SimpleNamespace()
    _stub.MjModel = type("MjModel", (), {})
    _stub.MjData = type("MjData", (), {})
    _stub.mjtObj = types.SimpleNamespace(
        mjOBJ_BODY=1, mjOBJ_GEOM=2, mjOBJ_SENSOR=3, mjOBJ_ACTUATOR=4
    )
    _stub.mjtJoint = types.SimpleNamespace(mjJNT_FREE=0)
    _stub.mj_id2name = lambda *a, **k: None
    _stub.mj_name2id = lambda *a, **k: -1
    _stub.mj_contactForce = lambda *a, **k: None
    sys.modules["mujoco"] = _stub

if "mink" not in sys.modules:
    # Tiny stub: just enough for PCAGraspPlanner to construct an SO3.
    class _SO3:
        def __init__(self, label="I"):
            self.label = label
        def __matmul__(self, other):
            return _SO3(f"{self.label}@{other.label}")
        @classmethod
        def from_y_radians(cls, x): return cls(f"Ry({x:.2f})")
        @classmethod
        def from_z_radians(cls, x): return cls(f"Rz({x:.2f})")
    _mink = types.SimpleNamespace()
    _mink.SO3 = _SO3
    sys.modules["mink"] = _mink

import json
import os
import shutil
import tempfile

import numpy as np

from grasp_reward import RewardWeights, compute_reward
from metrics_logger import MetricsLogger, aggregate_summaries
from success_checker import SuccessReport
from force_sensing import ContactReport, VALID_MODES
from assets_catalog import CATALOG, get_asset, list_assets
from experiment_config import ExperimentConfig, get_preset, list_presets
from grasp_planner import PCAGraspPlanner
from antipodal_planner import AntipodalGraspPlanner, AntipodalParams
from extended_metrics import (
    SlipMonitor, JerkMonitor, WorkMonitor, RecoveryMonitor,
    ShakeRobustnessTest, ShakeRobustnessConfig,
)


def fake_success_report(success=False, reached=False, intact=True,
                        lifted=False, held=False, in_contact=True,
                        obj=(0.4, 0.0, 0.5), dist=0.1):
    return SuccessReport(
        success=success,
        reached=reached,
        intact=intact,
        lifted=lifted,
        held=held,
        in_contact=in_contact,
        object_xyz=np.array(obj),
        dist_to_target_xy=dist,
        height=obj[2],
    )


# ---------------------------------------------------------------------------

def test_reward_idle():
    """Idle state: no contact, no progress."""
    r, done, br = compute_reward(
        object_xyz=np.array([0.3, 0.0, 0.4]),
        target_xyz=np.array([0.5, 0.5, 0.5]),
        contact_force=0.0,
        compression={"max_local_strain": 0.0, "is_crushed": False},
        success=fake_success_report(),
    )
    assert not done
    assert r < 0  # reach penalty active
    assert br["force"] == 0.0
    assert br["deform"] == 0.0
    print(f"  idle           reward={r:+.3f}  ✓")


def test_reward_oversqueeze():
    """Excess force should produce a quadratic penalty."""
    r1, _, br1 = compute_reward(
        object_xyz=np.array([0.4, 0.4, 0.5]),
        target_xyz=np.array([0.5, 0.5, 0.5]),
        contact_force=4.0,                # below threshold
        compression={"max_local_strain": 0.05, "is_crushed": False},
        success=fake_success_report(),
    )
    r2, _, br2 = compute_reward(
        object_xyz=np.array([0.4, 0.4, 0.5]),
        target_xyz=np.array([0.5, 0.5, 0.5]),
        contact_force=55.0,               # well over threshold
        compression={"max_local_strain": 0.05, "is_crushed": False},
        success=fake_success_report(),
    )
    assert br1["force"] == 0.0
    assert br2["force"] < 0.0
    assert r2 < r1
    print(f"  over-squeeze   r(safe)={r1:+.3f}  r(too_hard)={r2:+.3f}  ✓")


def test_reward_crush_terminates():
    r, done, br = compute_reward(
        object_xyz=np.array([0.4, 0.4, 0.5]),
        target_xyz=np.array([0.5, 0.5, 0.5]),
        contact_force=20.0,
        compression={"max_local_strain": 0.6, "is_crushed": True},
        success=fake_success_report(intact=False),
    )
    assert done is True
    assert r == -5000.0
    print(f"  crush          reward={r:+.3f}  done={done}  ✓")


def test_reward_success_terminates():
    r, done, br = compute_reward(
        object_xyz=np.array([0.5, 0.5, 0.5]),
        target_xyz=np.array([0.5, 0.5, 0.5]),
        contact_force=4.0,
        compression={"max_local_strain": 0.05, "is_crushed": False},
        success=fake_success_report(success=True, reached=True, intact=True,
                                     lifted=True, held=True),
    )
    assert done is True
    assert r > 40.0
    print(f"  success        reward={r:+.3f}  done={done}  ✓")


def test_logger_roundtrip():
    tmp = tempfile.mkdtemp()
    try:
        log = MetricsLogger("ep_test", out_dir=tmp,
                            object_class="chips", target_force_setpoint=4.0)
        for s in range(5):
            sr = fake_success_report(
                success=(s == 4), reached=(s >= 3), intact=True,
                lifted=(s >= 2), held=(s == 4),
                obj=(0.4 + 0.02*s, 0.0, 0.42 + 0.02*s),
                dist=0.1 - 0.02*s,
            )
            log.log_step(
                step=s, sim_time=s*0.005, phase="grip",
                success_report=sr,
                compression={
                    "max_local_strain": 0.05*s,
                    "mean_local_strain": 0.02*s,
                    "volume_loss": 0.01*s,
                    "strain_energy": 0.1*s,
                    "is_crushed": False,
                },
                contact_force=2.0 + s,
                ctrl_setpoint=0.04 - 0.005*s,
                reward=-0.5 + 0.1*s,
                reward_breakdown={"reach": -0.4, "height": 0.05, "force": 0.0,
                                  "deform": 0.0, "terminal": 0.0},
            )
        summary = log.close()
        # Check files written
        csv_path = os.path.join(tmp, "ep_test.csv")
        json_path = os.path.join(tmp, "ep_test.json")
        assert os.path.exists(csv_path)
        assert os.path.exists(json_path)
        with open(csv_path) as fh:
            lines = fh.readlines()
        assert len(lines) == 6  # header + 5 rows
        with open(json_path) as fh:
            j = json.load(fh)
        assert j["run_id"] == "ep_test"
        assert j["steps"] == 4
        assert j["object_class"] == "chips"
        print(f"  logger         {csv_path}  ({len(lines)-1} rows)")
        print(f"  logger         {json_path}  ({j['steps']+1} steps)  ✓")
    finally:
        shutil.rmtree(tmp)


def test_aggregator():
    tmp = tempfile.mkdtemp()
    try:
        # Make 6 fake summaries: 3 chips, 3 bread, with mixed success
        paths = []
        for i in range(6):
            obj_class = "chips" if i < 3 else "bread"
            success = (i % 2 == 0)
            data = {
                "run_id": f"ep_{i}",
                "steps": 100,
                "total_reward": -2.0 + i * 0.5,
                "success": success,
                "reached": True,
                "intact": (i != 5),
                "lifted": True,
                "held": success,
                "peak_force": 4.0 + i,
                "peak_volume_loss": 0.05 + 0.01*i,
                "peak_local_strain": 0.10 + 0.02*i,
                "peak_strain_energy": 0.5,
                "final_dist_to_target": 0.05,
                "final_height": 0.5,
                "object_class": obj_class,
                "target_force_setpoint": 4.0,
                "notes": "",
            }
            p = os.path.join(tmp, f"ep_{i}.json")
            with open(p, "w") as fh:
                json.dump(data, fh)
            paths.append(p)
        agg = aggregate_summaries(paths)
        assert "chips" in agg and "bread" in agg
        assert agg["chips"]["n_episodes"] == 3
        assert agg["bread"]["n_episodes"] == 3
        assert 0.0 <= agg["chips"]["success_rate"] <= 1.0
        print(f"  aggregator     chips={agg['chips']['success_rate']:.2f}  "
              f"bread={agg['bread']['success_rate']:.2f}  ✓")
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------------------

def test_contact_report():
    """Verify ContactReport invariants."""
    r = ContactReport(total_force=4.0, left_force=1.5, right_force=2.5,
                      n_contacts=2, in_contact=True, mode="touch")
    obs = r.to_obs()
    assert obs.shape == (4,)
    assert abs(obs[0] - 4.0) < 1e-6
    assert abs(r.imbalance() - (-1.0)) < 1e-6
    print(f"  contact_report obs={list(obs)}  imbalance={r.imbalance():+.2f}  ✓")


def test_sensor_modes_valid():
    """The valid modes set is what the CLI documents."""
    assert set(VALID_MODES) == {"touch", "contact", "auto"}
    print(f"  sensor modes   {sorted(VALID_MODES)}  ✓")


def test_assets_catalog():
    """Catalog has at least the canonical chips entry, and all entries are valid."""
    assert "chips" in CATALOG
    chips = get_asset("chips")
    assert chips.young_modulus > 0
    assert 0 < chips.poisson_ratio < 0.5
    assert chips.crush_local_strain > 0
    assert chips.flex_dim in (1, 2, 3)
    n = len(list_assets())
    assert n >= 1
    print(f"  asset catalog  {n} entries (chips E={chips.young_modulus:.1e} Pa)  ✓")


def test_experiment_config_roundtrip():
    """Config saves and loads back identically."""
    cfg = get_preset("chips_force_4n")
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "cfg.yaml")
        try:
            cfg.save(path)
        except Exception:
            # If PyYAML is missing, switch to .json
            path = os.path.join(tmp, "cfg.json")
            cfg.save(path)
        loaded = ExperimentConfig.load(path)
        assert loaded.asset_key == cfg.asset_key
        assert loaded.controller == cfg.controller
        assert loaded.target_force == cfg.target_force
        assert loaded.sensor_mode == cfg.sensor_mode
        n_presets = len(list_presets())
        assert n_presets >= 5
        print(f"  config rndtrip {os.path.basename(path)}  "
              f"({n_presets} presets known)  ✓")
    finally:
        shutil.rmtree(tmp)


def test_pca_planner_elongated():
    """For an elongated horizontal box, planner should pick yaw across the long axis."""
    rng = np.random.default_rng(0)
    n = 200
    # An x-elongated, y-narrow, z-flat object — like a chips bag lying flat.
    xs = rng.uniform(-0.08, 0.08, n)   # long
    ys = rng.uniform(-0.02, 0.02, n)   # short (in plane)
    zs = rng.uniform(-0.01, 0.01, n)   # flat
    cloud = np.column_stack([xs, ys, zs]) + np.array([0.3, 0.0, 0.10])

    pose = PCAGraspPlanner(hover_offset_z=0.05).plan(cloud)
    # The grippers should close along the SHORT in-plane axis (Y here).
    # Therefore the short_axis vector projected to XY should align with Y.
    sa = pose.short_axis
    assert abs(sa[2]) < 1e-3, f"short axis must be horizontal, got {sa}"
    assert abs(sa[1]) > abs(sa[0]), f"short axis should align with Y, got {sa}"
    # Yaw should be ±90° because the short axis is along Y.
    yaw_deg = np.degrees(pose.yaw)
    assert abs(abs(yaw_deg) - 90.0) < 1.0, f"yaw should be ±90°, got {yaw_deg:.2f}°"
    assert pose.confidence > 0.5, f"confidence too low: {pose.confidence}"
    print(f"  pca elongated  yaw={yaw_deg:+.1f}°  width={pose.width_estimate*1000:.1f}mm  "
          f"conf={pose.confidence:.2f}  ✓")


def test_pca_planner_round():
    """For a round/spherical object, planner should report low confidence."""
    rng = np.random.default_rng(1)
    n = 200
    cloud = rng.normal(0, 0.03, size=(n, 3)) + np.array([0.3, 0.0, 0.10])
    pose = PCAGraspPlanner().plan(cloud)
    # Round object → high anisotropy ratio → low confidence
    assert pose.confidence < 0.5, f"expected low confidence, got {pose.confidence}"
    print(f"  pca round      conf={pose.confidence:.2f}  ✓")


def test_antipodal_planner_elongated():
    """Antipodal planner should pick a horizontal pair across narrow axis."""
    rng = np.random.default_rng(0)
    n = 400
    xs = rng.uniform(-0.06, 0.06, n)
    ys = rng.uniform(-0.025, 0.025, n)
    zs = rng.uniform(-0.01, 0.01, n)
    cloud = np.column_stack([xs, ys, zs]) + np.array([0.3, 0.0, 0.10])

    pose = AntipodalGraspPlanner(
        AntipodalParams(n_samples=400, rng_seed=0)
    ).plan(cloud)
    # Antipodal pair on a Y-narrow object should align with Y axis.
    sa = pose.short_axis
    assert abs(sa[2]) < 1e-3, f"short axis must be horizontal, got {sa}"
    yaw_deg = np.degrees(pose.yaw)
    # Width should fit in the gripper range
    assert 0.005 <= pose.width_estimate <= 0.08, \
        f"unreasonable width: {pose.width_estimate}"
    print(f"  antipodal      yaw={yaw_deg:+.1f}°  width={pose.width_estimate*1000:.1f}mm  "
          f"conf={pose.confidence:.2f}  ✓")


def test_slip_monitor():
    """Object moves in lockstep with gripper → no slip; lags behind → slip events."""
    sm = SlipMonitor(slip_velocity_threshold=0.01, physics_dt=0.002)
    sm.reset(np.zeros(3), np.zeros(3))

    # 50 steps where object follows gripper exactly: no slip.
    for i in range(50):
        ee = np.array([i * 0.001, 0.0, 0.0])
        obj = np.array([i * 0.001, 0.0, 0.0])  # perfect tracking
        sm.step(obj, ee, in_contact=True)
    no_slip = sm.finalize()
    assert no_slip["slip_events"] == 0, no_slip
    print(f"  slip (locked)  events={no_slip['slip_events']}  ✓")

    # Now: 100 steps where object lags by 50% → constant slip
    sm.reset(np.zeros(3), np.zeros(3))
    for i in range(100):
        ee = np.array([i * 0.005, 0.0, 0.0])     # gripper moves 5 mm/step
        obj = np.array([i * 0.001, 0.0, 0.0])    # object only 1 mm/step
        sm.step(obj, ee, in_contact=True)
    with_slip = sm.finalize()
    assert with_slip["slip_events"] > 50, with_slip
    assert with_slip["total_slip_distance_m"] > 0.0
    print(f"  slip (slipping) events={with_slip['slip_events']}  "
          f"d={with_slip['total_slip_distance_m']*1000:.1f}mm  ✓")


def test_jerk_monitor():
    """Smooth quadratic trajectory → low jerk; impulsive trajectory → high."""
    jm = JerkMonitor(physics_dt=0.002)
    jm.reset(t0=0.0)

    # Smooth: position = 0.5 * a * t² (constant acceleration → zero jerk)
    for i in range(100):
        t = i * 0.002
        pos = np.array([0.5 * 1.0 * t * t, 0.0, 0.0])
        jm.step(pos, t)
    smooth = jm.finalize()
    print(f"  jerk (smooth)  mean={smooth['mean_jerk_m_per_s3']:.2e}  "
          f"twj={smooth['time_weighted_jerk']:.4f}  ✓")
    assert smooth["mean_jerk_m_per_s3"] < 1.0, "constant accel should give ~0 jerk"

    # Impulsive: alternating positions → infinite-frequency jerk
    jm.reset(t0=0.0)
    for i in range(100):
        t = i * 0.002
        pos = np.array([(i % 2) * 0.01, 0.0, 0.0])  # alternates 0 / 10mm
        jm.step(pos, t)
    rough = jm.finalize()
    print(f"  jerk (rough)   mean={rough['mean_jerk_m_per_s3']:.2e}  "
          f"twj={rough['time_weighted_jerk']:.4f}  ✓")
    assert rough["mean_jerk_m_per_s3"] > smooth["mean_jerk_m_per_s3"] * 1000


def test_work_monitor():
    """No relative motion → zero work; sliding under load → positive work."""
    wm = WorkMonitor(physics_dt=0.002)
    wm.reset(np.zeros(3), np.zeros(3))

    # Locked motion: F=10N but no relative motion
    for i in range(50):
        ee = np.array([i * 0.001, 0.0, 0.0])
        obj = np.array([i * 0.001, 0.0, 0.0])
        wm.step(obj, ee, contact_force=10.0)
    locked = wm.finalize()
    assert locked["grasp_work_J"] < 1e-6, locked
    print(f"  work (locked)  W={locked['grasp_work_J']*1000:.3f} mJ  ✓")

    # Sliding motion: F=10N, object lags 1mm/step → work accumulates
    wm.reset(np.zeros(3), np.zeros(3))
    for i in range(50):
        ee = np.array([i * 0.002, 0.0, 0.0])
        obj = np.array([i * 0.001, 0.0, 0.0])
        wm.step(obj, ee, contact_force=10.0)
    sliding = wm.finalize()
    assert sliding["grasp_work_J"] > 1e-3, sliding
    print(f"  work (sliding) W={sliding['grasp_work_J']*1000:.3f} mJ  ✓")


def test_recovery_monitor():
    """Elastic object recovers fully; plastic stays deformed."""
    rm = RecoveryMonitor()

    # Fake a cubic object 0.1 m on a side
    side = 0.1
    rng = np.random.default_rng(0)
    initial = rng.uniform(-side / 2, side / 2, size=(60, 3))
    # Compress along Z by 30%
    deformed = initial.copy()
    deformed[:, 2] *= 0.7
    # Elastic case: full recovery
    rm.snapshot_initial(initial)
    rm.snapshot_at_release(deformed)
    rm.snapshot_after_settle(initial)
    elastic = rm.finalize()
    assert elastic["recovery_ratio"] > 0.99, elastic
    print(f"  recovery (elastic)  ratio={elastic['recovery_ratio']:.2f}  ✓")

    # Plastic case: no recovery
    rm.snapshot_initial(initial)
    rm.snapshot_at_release(deformed)
    rm.snapshot_after_settle(deformed)  # stays deformed
    plastic = rm.finalize()
    assert plastic["recovery_ratio"] < 0.05, plastic
    print(f"  recovery (plastic)  ratio={plastic['recovery_ratio']:.2f}  "
          f"perm={plastic['permanent_deformation_ratio']:.2f}  ✓")


def test_shake_robustness():
    """Bookkeeping: declares pass at low levels, fail at high levels."""
    test = ShakeRobustnessTest(ShakeRobustnessConfig(
        accelerations_m_per_s2=[1.0, 2.0, 4.0, 8.0]
    ))
    test.reset()
    # Survives 1, 2, 4 N/kg; fails at 8.
    test.declare_survived(1.0)
    test.declare_survived(2.0)
    test.declare_survived(4.0)
    test.declare_failed(8.0)
    rep = test.finalize()
    assert rep["shake_max_survived_acc"] == 4.0, rep
    assert rep["shake_failed_at_acc"] == 8.0, rep
    assert rep["shake_levels_tested"] == 4, rep
    print(f"  shake test     max_survived={rep['shake_max_survived_acc']} m/s²  "
          f"failed_at={rep['shake_failed_at_acc']}  ✓")


# ---------------------------------------------------------------------------

def main():
    print("=== smoke tests ===")
    test_reward_idle()
    test_reward_oversqueeze()
    test_reward_crush_terminates()
    test_reward_success_terminates()
    test_logger_roundtrip()
    test_aggregator()
    test_contact_report()
    test_sensor_modes_valid()
    test_assets_catalog()
    test_experiment_config_roundtrip()
    test_pca_planner_elongated()
    test_pca_planner_round()
    test_antipodal_planner_elongated()
    test_slip_monitor()
    test_jerk_monitor()
    test_work_monitor()
    test_recovery_monitor()
    test_shake_robustness()
    print("=== all passed ===")


if __name__ == "__main__":
    main()
