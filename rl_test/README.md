# Deformable-Object Manipulation — Panda + flex bag

This project bundles the simulation, baseline, metrics, and RL training
infrastructure for a deformable-object pick-and-place task on a Franka
Panda arm in MuJoCo.

It builds on top of the original `pick_mink.py` IK script and extends it
with everything needed for a thesis-level evaluation:

- **adaptive force-controlled grasping** instead of "crush by position";
- **DefGraspSim-style compression metrics** on flex (tetrahedral) objects;
- **composite success criterion** (`reached ∧ intact ∧ lifted ∧ held`);
- **selectable sensing modality** (touch sensor vs contact-force aggregation);
- **multiple deformable assets** through a catalogue;
- **YAML / JSON configs** + named presets for reproducible runs;
- **Gymnasium environment + PPO training** for an RL policy;
- **sensor ablation tools** for the policy/baseline comparison.

## File map

| Layer | File | Role |
|---|---|---|
| Catalog | `assets_catalog.py` | All deformable objects + their material params |
| Catalog | `scene_builder.py` | Generates per-asset scene XML from a template |
| Config | `experiment_config.py` | Single dataclass; YAML round-trip; presets |
| Physics | `compression_monitor.py` | Volume loss / strain / strain energy on flex |
| Physics | `force_sensing.py` | Touch / contact / auto sensing modalities |
| Physics | `force_grip_controller.py` | Adaptive force loop + position-only baseline |
| Physics | `success_checker.py` | Composite reached/intact/lifted/held |
| Physics | `grasp_reward.py` | RL reward function |
| Physics | `domain_randomizer.py` | Visual / physics / pose randomization |
| Run | `pick_mink.py` | Single-episode runner (baseline & demo) |
| Run | `metrics_logger.py` | Per-step CSV + per-episode JSON |
| Run | `sweep_force.py` | Force-sweep experiment for Section 2.5 |
| Run | `plot_sweep.py` | Builds figures from sweep results |
| Calib | `flex_inspector.py` | Mesh statistics for Section 2.4 |
| Calib | `calibration.py` | Young's-modulus calibration to real measurements |
| RL | `dom_env.py` | Gymnasium env for SB3 |
| RL | `train_rl.py` | PPO training loop |
| RL | `eval_rl.py` | Evaluate a trained checkpoint |
| RL | `sensor_ablation.py` | Compare touch vs contact (baseline or policy) |
| Test | `test_smoke.py` | Pure-Python smoke test (no MuJoCo needed) |
| Scene | `chipsmodel.xml` | Scene with `<sensor><touch>` block |
| Scene | `PATCH_mjx_panda.txt` | Two `<site>` lines to add to mjx_panda.xml |

## Install

```bash
pip install mujoco>=3.1 mink numpy scipy gymnasium pyyaml matplotlib
# for RL:
pip install "stable-baselines3[extra]>=2.3" tensorboard
```

If you want touch sensors (recommended): apply the two-line patch from
`PATCH_mjx_panda.txt`. If you skip the patch, set `--sensor-mode contact`
to use force aggregation everywhere.

## Quick start

```bash
# smoke-test logic without running MuJoCo
python test_smoke.py

# list assets / presets
python assets_catalog.py
python experiment_config.py --list

# original "crush" baseline (reproduces the existing behaviour)
python pick_mink.py --controller crush

# new force-controlled baseline at 4 N, with touch sensors
python pick_mink.py --controller force --target-force 4 --sensor-mode touch

# the same but with contact-force aggregation instead of touch sensors
python pick_mink.py --controller force --target-force 4 --sensor-mode contact

# pick a different object
python pick_mink.py --asset bread --target-force 3.5
python pick_mink.py --asset plush --target-force 2.5

# load a preset
python pick_mink.py --preset stress_test

# sweep target force, build the U-shaped success curve for the thesis
python sweep_force.py --forces 1 2 3 4 5 7 10 15 20 --repeats 5
python plot_sweep.py logs/sweep_<timestamp>/results.csv
```

## RL workflow

```bash
# train PPO on chips, force sensing = touch, with DR
python train_rl.py \
    --preset chips_force_4n \
    --sensor-mode touch \
    --randomize \
    --total-steps 500000 \
    --n-envs 8 \
    --device cuda \
    --out runs/chips_touch_dr

# watch the best checkpoint
python eval_rl.py \
    --checkpoint runs/chips_touch_dr/checkpoints/best_model.zip \
    --episodes 10

# headless 100-episode evaluation for the thesis tables
python eval_rl.py \
    --checkpoint runs/chips_touch_dr/checkpoints/best_model.zip \
    --episodes 100 --headless --out logs/eval_chips_touch_dr

# sensor ablation — touch vs contact, on the SAME trained policy
python sensor_ablation.py \
    --checkpoint runs/chips_touch_dr/checkpoints/best_model.zip \
    --episodes 30 --modes touch contact
```

For tensorboard:
```bash
tensorboard --logdir runs/chips_touch_dr/tensorboard
```

## Sensor modes

The choice of sensing modality is a thesis-level variable:

| Mode | What it reads | Real-world analog | Required XML |
|---|---|---|---|
| `touch` | `<touch>` sensor data | tactile sensor on finger | sites + sensor block |
| `contact` | sum of `mj_contactForce` | F/T at wrist | nothing |
| `auto` | touch if available else contact | — | nothing |

For any thesis claim about the effect of sensing, run `sensor_ablation.py`
under each mode with the same policy / baseline and compare success rates.
This produces the kind of side-by-side table that goes straight into
Section 2.9.

## Caveats

- `strain_energy` in `compression_monitor.py` is a proxy via edge springs,
  not a continuum stress tensor. MuJoCo flex doesn't expose per-element
  Cauchy stress like Isaac Gym does. The proxy is monotonic in the true
  energy and is enough for thresholding; do not report it in absolute
  physical units.
- `is_crushed` is a sticky flag inside `SuccessChecker`: once damaged,
  always damaged. Intentional — broken object stays broken.
- `force_sensor.measure(...)` requires MuJoCo ≥ 3.1 for `data.contact[i].flex`;
  on older builds the contact-mode path silently reports zero force.
- Tetrahedralisation happens once at compile time inside MuJoCo. Mesh
  resolution is controlled by `flex_radius` in `assets_catalog.py`. Smaller
  radius → finer mesh → slower simulation.

## References

- Huang I. et al., DefGraspSim, IEEE RA-L 2022.
- Lin X. et al., SoftGym, CoRL 2020.
- Liu A. et al., FORTE, arXiv:2506.18960, 2025.
- Kim J. et al., Tac2Motion, arXiv:2509.17812, 2025.
- Schulman J. et al., PPO, arXiv:1707.06347, 2017.
- Müller M., Gross M., Interactive Virtual Materials, GI 2004.
- Hu Y. et al., Fast Tetrahedral Meshing in the Wild, ACM TOG 2020.
- MuJoCo Documentation, https://mujoco.readthedocs.io.
