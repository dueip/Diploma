"""
sensor_ablation.py
==================

Compare two force-sensing modalities (`touch` vs `contact`) under
identical otherwise conditions.

Two complementary roles:

* **baseline ablation** (default): runs the *baseline* IK + adaptive force
  controller (no RL) under each sensor mode for N episodes, reporting
  success rate and peak force.  Answers the question: "is one sensor mode
  noticeably more accurate than the other for the open-loop scripted
  behaviour?"

* **policy ablation** (--checkpoint): loads a trained PPO model and
  evaluates it under each sensor mode.  This is the experiment that
  matters for the thesis: "does a policy trained with touch generalise
  to contact-only at test time, and vice versa?"

Outputs a side-by-side table, suitable for the thesis text:

    sensor_mode | success | reached | intact | held | mean_peak_force
    touch       |   0.84  |   0.94  |   0.97 | 0.91 |   4.21 N
    contact     |   0.78  |   0.93  |   0.93 | 0.85 |   4.45 N

This is the evidence you cite in the thesis when claiming that the choice
of sensor matters (or doesn't).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from typing import List, Optional

from experiment_config import ExperimentConfig, get_preset


def _run_baseline_episodes(exp: ExperimentConfig, sensor_mode: str,
                           n_episodes: int, max_steps: int,
                           log_dir: str) -> List[dict]:
    """Run N baseline episodes via pick_mink.run_episode in headless mode."""
    import pick_mink

    rows = []
    for ep in range(n_episodes):
        cfg = ExperimentConfig.from_dict(exp.to_dict())
        cfg.sensor_mode = sensor_mode
        cfg.headless = True
        cfg.max_steps = max_steps
        cfg.seed = ep
        cfg.run_id = f"baseline_{sensor_mode}_ep{ep:03d}"
        cfg.log_dir = log_dir

        pick_mink.run_episode(cfg)
        json_path = os.path.join(log_dir, cfg.run_id + ".json")
        with open(json_path, "r", encoding="utf-8") as fh:
            row = json.load(fh)
        row["sensor_mode"] = sensor_mode
        rows.append(row)
        print(f"  [{sensor_mode}] ep {ep:3d}: success={int(row['success'])}  "
              f"peak_force={row['peak_force']:.2f}N")
    return rows


def _run_policy_episodes(exp: ExperimentConfig, sensor_mode: str,
                         checkpoint: str, n_episodes: int) -> List[dict]:
    """Run N episodes of the trained policy under given sensor mode."""
    try:
        from stable_baselines3 import PPO
    except ImportError:
        raise SystemExit("Install stable-baselines3 first.")
    from dom_env import env_from_experiment_config

    rows = []
    cfg = ExperimentConfig.from_dict(exp.to_dict())
    cfg.sensor_mode = sensor_mode
    cfg.headless = True

    env = env_from_experiment_config(cfg, render=False)
    model = PPO.load(checkpoint, env=env)

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        terminated = truncated = False
        peak_strain = 0.0
        peak_force = 0.0
        info = {}
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            peak_strain = max(peak_strain, float(info.get("max_local_strain", 0.0)))
            peak_force = max(peak_force, float(info.get("force", 0.0)))
        rows.append({
            "sensor_mode": sensor_mode,
            "success": int(info.get("success", False)),
            "reached": int(info.get("reached", False)),
            "intact": int(info.get("intact", True)),
            "lifted": int(info.get("lifted", False)),
            "held": int(info.get("held", False)),
            "peak_strain": peak_strain,
            "peak_force": peak_force,
        })
        print(f"  [{sensor_mode}] ep {ep:3d}: success={rows[-1]['success']}  "
              f"peak_force={peak_force:.2f}N")
    env.close()
    return rows


def _summarise(rows: List[dict]) -> dict:
    if not rows:
        return {}
    n = len(rows)

    def _mean(field, default=0.0):
        vals = [r.get(field, default) for r in rows]
        return statistics.mean([float(v) for v in vals]) if vals else 0.0

    return {
        "n": n,
        "success_rate": _mean("success"),
        "reached_rate": _mean("reached"),
        "intact_rate": _mean("intact"),
        "lifted_rate": _mean("lifted"),
        "held_rate": _mean("held"),
        "mean_peak_force": _mean("peak_force"),
        "mean_peak_strain": _mean("peak_strain", 0.0)
            if any("peak_strain" in r for r in rows)
            else _mean("peak_local_strain", 0.0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="chips_force_4n")
    p.add_argument("--config", default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=4000,
                   help="Episode length cap for baseline mode.")
    p.add_argument("--checkpoint", default=None,
                   help="If given, run RL policy ablation instead of baseline.")
    p.add_argument("--out", default=None)
    p.add_argument("--modes", nargs="+", default=["touch", "contact"],
                   help="Which sensor modes to compare.")
    args = p.parse_args()

    if args.config:
        exp = ExperimentConfig.load(args.config)
    else:
        exp = get_preset(args.preset)

    out_dir = args.out or os.path.join(
        "logs", f"sensor_ablation_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(out_dir, exist_ok=True)
    print(f"[ablation] writing to {out_dir}")
    print(f"[ablation] modes      = {args.modes}")
    print(f"[ablation] episodes   = {args.episodes}")

    summaries = {}
    for mode in args.modes:
        print(f"\n--- {mode} ---")
        if args.checkpoint:
            rows = _run_policy_episodes(exp, mode, args.checkpoint, args.episodes)
        else:
            rows = _run_baseline_episodes(
                exp, mode, args.episodes, args.max_steps, out_dir,
            )
        summaries[mode] = _summarise(rows)

    # CSV side-by-side
    fields = ["sensor_mode", "n", "success_rate", "reached_rate",
              "intact_rate", "lifted_rate", "held_rate",
              "mean_peak_force", "mean_peak_strain"]
    csv_path = os.path.join(out_dir, "ablation.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for mode, s in summaries.items():
            w.writerow([mode] + [s.get(f, "") for f in fields[1:]])

    # Pretty
    print("\n" + "=" * 68)
    print(f"  {'mode':<10}{'n':>6}{'succ':>8}{'reach':>8}{'intact':>8}"
          f"{'held':>8}{'F̄ peak':>10}")
    print("-" * 68)
    for mode, s in summaries.items():
        print(f"  {mode:<10}{s['n']:>6}{s['success_rate']:>8.2f}"
              f"{s['reached_rate']:>8.2f}{s['intact_rate']:>8.2f}"
              f"{s['held_rate']:>8.2f}{s['mean_peak_force']:>10.2f}")
    print("=" * 68)
    print(f"\n[ablation] {csv_path}")


if __name__ == "__main__":
    main()
