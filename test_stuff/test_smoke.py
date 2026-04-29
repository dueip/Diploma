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

import json
import os
import shutil
import tempfile

import numpy as np

from grasp_reward import RewardWeights, compute_reward
from metrics_logger import MetricsLogger, aggregate_summaries
from success_checker import SuccessReport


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
        contact_force=12.0,               # well over threshold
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
    assert r == -50.0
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

def main():
    print("=== smoke tests ===")
    test_reward_idle()
    test_reward_oversqueeze()
    test_reward_crush_terminates()
    test_reward_success_terminates()
    test_logger_roundtrip()
    test_aggregator()
    print("=== all passed ===")


if __name__ == "__main__":
    main()
