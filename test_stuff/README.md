# Deformable-Object Manipulation: instrumentation for the Panda + chips bag

This package extends the existing IK-based pick-and-place script for the
chips-bag scene with:

- **adaptive force-controlled grasping** — replaces "crush by position" with
  a soft force-feedback loop (`force_grip_controller.py`);
- **compression metrics** — DefGraspSim-style deformation, volume-loss and
  strain-energy monitoring of the flex bag (`compression_monitor.py`);
- **success criterion** — composite `reached ∧ intact ∧ lifted ∧ held` flag
  with per-component reporting (`success_checker.py`);
- **contact-force sensing** — works with or without `<touch>` sensors
  (`force_sensing.py`);
- **reward function** — composite reward shaped exactly as Section 2.7.1 of
  the thesis (`grasp_reward.py`);
- **per-step CSV / per-episode JSON logging** (`metrics_logger.py`);
- **domain randomization** for sim-to-real (`domain_randomizer.py`);
- **force sweep + plotting tools** for the U-curve in Section 2.5
  (`sweep_force.py`, `plot_sweep.py`).

## File overview

| File | Purpose | Thesis section |
|---|---|---|
| `pick_mink.py` | Top-level run script; same state machine, instrumented | 2.5, 2.6 |
| `compression_monitor.py` | Deformation metrics for flex objects | 2.6.3 |
| `force_sensing.py` | Total grip force from contacts or touch sensors | 2.5, 2.6 |
| `force_grip_controller.py` | Adaptive force feedback + baseline crusher | 2.5 |
| `success_checker.py` | Composite success criterion | 2.6.2 |
| `grasp_reward.py` | RL reward function | 2.7.1 |
| `metrics_logger.py` | CSV/JSON logging | 2.9 |
| `domain_randomizer.py` | Visual / physics / pose perturbations | 2.8 |
| `sweep_force.py` | Force-sweep experiment runner | 2.5 |
| `plot_sweep.py` | Builds figures from sweep results | 2.5, 2.9 |
| `chipsmodel.xml` | Original scene + `<sensor><touch>` block | 2.4 |
| `PATCH_mjx_panda.txt` | Two `<site>` lines to add to mjx_panda.xml | 2.4 |

## Quick start

```bash
# original 'crush' baseline — reproduces the existing behaviour
python pick_mink.py --mode crush

# new force-controlled mode at 4 N
python pick_mink.py --mode force --target-force 4.0

# headless run with domain randomization
python pick_mink.py --mode force --target-force 4.0 --headless --randomize

# force sweep for the Section 2.5 plot
python sweep_force.py --forces 1 2 3 4 5 7 10 15 20 --repeats 5
python plot_sweep.py logs/sweep_<timestamp>/results.csv
```

## What you need to do once

The new `chipsmodel.xml` references touch sensors that need two `<site>` tags
in `mjx_panda.xml`. Open `PATCH_mjx_panda.txt` for the exact lines and
positions — it is two single-line additions to the two finger bodies.

If you would rather not touch `mjx_panda.xml`, you can either:

1. keep the original `chipsmodel.xml` and let `force_sensing.py` fall back
   to manual contact aggregation via `mj_contactForce` (works out of the
   box — the touch sensors are an optimisation, not a requirement); or
2. delete the `<sensor>` block from the new `chipsmodel.xml`.

## Output structure

Each run writes two files:

```
logs/<run_id>.csv      # one row per physics step
logs/<run_id>.json     # episode summary
```

The CSV contains everything you need for plots: time, phase, position of the
bag, distance to target, contact force, all four success components, all
three compression metrics, and the reward components. The JSON contains the
peak / final values that go into the Section 2.9 results tables.

## Thesis-side workflow

These scripts produce, in order:

1. **Section 2.5 figure** — run `sweep_force.py`, then `plot_sweep.py`.
   You get the U-shaped success-rate curve and the strain-vs-force curve.
2. **Section 2.6.4 thresholds** — eyeball the strain-vs-force curve, decide
   at what strain the bag visually deforms enough to count as "crushed",
   write that into `CompressionThresholds`.
3. **Section 2.9 main table** — once an RL policy is trained, run a
   matching sweep with `--mode rl`-equivalent (TBD) and aggregate the
   summary JSONs across episodes per object class.

## Caveats

- The `strain_energy` proxy in `compression_monitor.py` uses the flex's
  edge-spring stiffness, not a continuum-mechanics stress tensor. MuJoCo's
  flex API does not expose element-wise stress, unlike Isaac Gym used in
  DefGraspSim. The proxy is monotonic in true strain energy and is enough
  for thresholding; it should not be reported as physical strain energy
  in absolute units.
- `is_crushed` is a sticky flag inside `SuccessChecker` (it never recovers
  to True once an object is broken). This is intentional — once damaged,
  always damaged.
- The `force_sensor.measure(...)` path that uses `data.contact[i].flex` is
  correct for MuJoCo 3.x. On older versions of MuJoCo without a `flex`
  attribute on contacts, the function silently reports zero force; check
  your MuJoCo version with `python -c "import mujoco; print(mujoco.__version__)"`
  and upgrade to `>=3.1` if needed.

## References

- Huang I. et al., *DefGraspSim*, IEEE RA-L 2022.
- Lin X. et al., *SoftGym*, CoRL 2020.
- Liu A. et al., *FORTE*, arXiv:2506.18960, 2025.
- MuJoCo Documentation, https://mujoco.readthedocs.io.
- Schulman J. et al., *PPO*, arXiv:1707.06347, 2017.
