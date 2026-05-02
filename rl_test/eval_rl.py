"""
eval_rl.py
==========

Load a trained PPO checkpoint and evaluate it on `PandaDeformableEnv`.

Two modes:

* **interactive** (default) — run `--episodes` episodes with the MuJoCo
  viewer, so you can watch the policy.

* **headless** (--headless) — run quickly without graphics, write per-
  episode summary JSONs to ``--out`` and an aggregated ``results.csv``.

Examples
--------
::

    # watch the best checkpoint do its thing
    python eval_rl.py --checkpoint runs/chips_*/checkpoints/best_model.zip

    # 100-episode headless eval for the thesis tables
    python eval_rl.py \\
        --checkpoint runs/chips_touch_dr/checkpoints/best_model.zip \\
        --episodes 100 --headless --out logs/eval_chips_touch
"""

from __future__ import annotations

import torch
import argparse
import csv
import json
import os
import time
from mujoco import viewer
from typing import Optional

import numpy as np

from experiment_config import ExperimentConfig, get_preset


def _import_sb3():
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise SystemExit(
            "Stable-Baselines3 is required.\n"
            "    pip install 'stable-baselines3[extra]>=2.3'\n"
            f"({exc})"
        )
    return PPO


def _resolve_config(args) -> ExperimentConfig:
    """Load ExperimentConfig either from a sibling config.yaml or from preset."""
    if args.config and os.path.isfile(args.config):
        return ExperimentConfig.load(args.config)
    # Try config.yaml in the run dir if --checkpoint points inside one
    ck = args.checkpoint
    if ck:
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(ck)))
        cfg_path = os.path.join(run_dir, "config.yaml")
        if os.path.isfile(cfg_path):
            return ExperimentConfig.load(cfg_path)
        cfg_path = os.path.join(run_dir, "config.json")
        if os.path.isfile(cfg_path):
            return ExperimentConfig.load(cfg_path)
    if args.preset:
        return get_preset(args.preset)
    return get_preset("chips_force_4n")


def _aggregate(rows):
    if not rows:
        return {}
    return {
        "n_episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "reached_rate": float(np.mean([r["reached"] for r in rows])),
        "intact_rate": float(np.mean([r["intact"] for r in rows])),
        "lifted_rate": float(np.mean([r["lifted"] for r in rows])),
        "held_rate": float(np.mean([r["held"] for r in rows])),
        "mean_peak_strain": float(np.mean([r["peak_strain"] for r in rows])),
        "mean_peak_force": float(np.mean([r["peak_force"] for r in rows])),
        "mean_episode_reward": float(np.mean([r["total_reward"] for r in rows])),
        "mean_episode_length": float(np.mean([r["length"] for r in rows])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to .zip model.")
    p.add_argument("--config", default=None,
                   help="ExperimentConfig YAML/JSON; auto-detected from run dir "
                        "if absent.")
    p.add_argument("--preset", default=None,
                   help="Fallback preset if no config is found.")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--deterministic", action="store_true",
                   help="Sample mean action instead of stochastic.")
    p.add_argument("--out", default=None,
                   help="Output directory; defaults to logs/eval_<timestamp>.")
    p.add_argument("--asset", default=None,
                   help="Override asset_key (run on a different object than "
                        "the policy was trained on — for generalisation tests).")
    p.add_argument("--sensor-mode", default=None,
                   choices=["touch", "contact", "auto"],
                   help="Override sensor mode.")
    args = p.parse_args()

    PPO = _import_sb3()
    exp = _resolve_config(args)
    if args.asset:
        exp.asset_key = args.asset
    if args.sensor_mode:
        exp.sensor_mode = args.sensor_mode

    out_dir = args.out or os.path.join(
        "logs", f"eval_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(out_dir, exist_ok=True)

    print(f"[eval] checkpoint = {args.checkpoint}")
    print(f"[eval] asset      = {exp.asset_key}")
    print(f"[eval] sensor     = {exp.sensor_mode}")
    print(f"[eval] out_dir    = {out_dir}")

    from dom_env import env_from_experiment_config
    env = env_from_experiment_config(exp, render=not args.headless)
    model = PPO.load(args.checkpoint, env=env)

    rows = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=1000 + ep)
        terminated = truncated = False
        total_reward = 0.0
        peak_strain = 0.0
        peak_force = 0.0
        length = 0
        last_info = info
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            total_reward += float(r)
            peak_strain = max(peak_strain, float(info.get("max_local_strain", 0.0)))
            peak_force = max(peak_force, float(info.get("force", 0.0)))
            length += 1
            last_info = info
            if not args.headless:
                env.render()

        row = {
            "ep": ep,
            "asset": exp.asset_key,
            "sensor_mode": last_info.get("sensor_mode", exp.sensor_mode),
            "success": int(last_info.get("success", False)),
            "reached": int(last_info.get("reached", False)),
            "intact": int(last_info.get("intact", True)),
            "lifted": int(last_info.get("lifted", False)),
            "held": int(last_info.get("held", False)),
            "peak_strain": peak_strain,
            "peak_force": peak_force,
            "total_reward": total_reward,
            "length": length,
        }
        rows.append(row)
        print(f"  ep {ep:>3d}: success={row['success']}  "
              f"R={row['total_reward']:+.2f}  "
              f"peak_strain={row['peak_strain']:.3f}  "
              f"len={row['length']}")

    env.close()

    # Per-episode CSV
    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Aggregated summary
    summary = _aggregate(rows)
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print()
    print(f"[eval] success rate      : {summary['success_rate']:.2%}")
    print(f"[eval] reached / intact  : {summary['reached_rate']:.2%} / "
          f"{summary['intact_rate']:.2%}")
    print(f"[eval] mean peak strain  : {summary['mean_peak_strain']:.3f}")
    print(f"[eval] mean peak force   : {summary['mean_peak_force']:.2f} N")
    print(f"[eval] {csv_path}")
    print(f"[eval] {summary_path}")


if __name__ == "__main__":
    main()
