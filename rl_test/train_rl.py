"""
train_rl.py
===========

PPO training entry point.

Trains a policy on `PandaDeformableEnv` with parameters specified through
an :class:`ExperimentConfig` (or one of the named presets).  Uses Stable-
Baselines3's PPO implementation, parallelised across N envs through
``SubprocVecEnv``.

Outputs (under ``--out`` directory):

    checkpoints/best_model.zip           # best model by eval-success rate
    checkpoints/final_model.zip          # last-iteration model
    checkpoints/<step>.zip               # periodic snapshots
    eval_log.csv                         # eval-time success/strain stats
    tensorboard/                         # TB scalars (loss, returns, ...)
    config.yaml                          # the resolved ExperimentConfig

Examples
--------
::

    # quick smoke run on the default chips preset
    python train_rl.py --preset chips_force_4n --total-steps 50000 --n-envs 4

    # full run with touch sensors and DR
    python train_rl.py --preset chips_force_4n \\
        --sensor-mode touch --randomize \\
        --total-steps 500000 --n-envs 16 \\
        --out runs/chips_touch_dr

Notes
-----
* Training is GPU-friendly: pass ``--device cuda``.
* Reproduce a run by re-loading ``config.yaml``:
    ``python train_rl.py --config runs/.../config.yaml``
"""

from __future__ import annotations

import torch
import argparse
import csv
import os
import time
from typing import Optional

import numpy as np

from experiment_config import ExperimentConfig, get_preset


# ---------------------------------------------------------------------------
# Lazy imports — keep the heavy deps out of module-import scope so the
# regular pick_mink.py and tests don't pay the cost.
# ---------------------------------------------------------------------------

def _import_sb3():
    try:
        import stable_baselines3 as sb3  # noqa: F401
        from stable_baselines3 import PPO, SAC
        from stable_baselines3.common.callbacks import (
            BaseCallback, EvalCallback, CheckpointCallback,
        )
        from stable_baselines3.common.vec_env import (
            DummyVecEnv, SubprocVecEnv, VecMonitor,
        )
    except ImportError as exc:
        raise SystemExit(
            "Stable-Baselines3 is required for train_rl.py.  Install with:\n"
            "    pip install 'stable-baselines3[extra]>=2.3'\n"
            f"(import failed: {exc})"
        )
    return (PPO, SAC, BaseCallback, EvalCallback, CheckpointCallback,
            DummyVecEnv, SubprocVecEnv, VecMonitor)


# ---------------------------------------------------------------------------
# Vectorised env factory
# ---------------------------------------------------------------------------

def _build_vec_env(exp_cfg: ExperimentConfig, n_envs: int,
                   subproc: bool, eval_mode: bool = False):
    """Build a vectorised env compatible with SB3.

    ``eval_mode=True`` disables DR so eval stats are comparable across
    training iterations.
    """
    PPO, SAC, _, _, _, DummyVecEnv, SubprocVecEnv, VecMonitor = _import_sb3()

    # Adapt cfg for eval if needed
    cfg = ExperimentConfig.from_dict(exp_cfg.to_dict())
    if eval_mode:
        cfg.randomize = False
    cfg.headless = True

    # Build constructors that capture cfg by value
    def _ctor(seed: int):
        cfg_local = ExperimentConfig.from_dict(cfg.to_dict())
        cfg_local.seed = seed

        def _factory():
            from dom_env import env_from_experiment_config
            env = env_from_experiment_config(cfg_local, render=False)
            return env
        return _factory

    factories = [_ctor(i) for i in range(n_envs)]
    if subproc and n_envs > 1:
        venv = SubprocVecEnv(factories)
    else:
        venv = DummyVecEnv(factories)
    return VecMonitor(venv)


# ---------------------------------------------------------------------------
# Custom callback: log success-rate breakdown to CSV
# ---------------------------------------------------------------------------

def _make_success_logger(csv_path: str):
    """Return a callback class that writes per-eval success stats."""
    PPO, SAC, BaseCallback, EvalCallback, CheckpointCallback, *_ = _import_sb3()

    class SuccessRateLogger(BaseCallback):
        def __init__(self):
            super().__init__()
            self._fh = open(csv_path, "w", newline="", encoding="utf-8")
            self._w = csv.writer(self._fh)
            self._w.writerow([
                "step", "ep_success", "ep_reached", "ep_intact",
                "ep_lifted", "ep_held", "ep_peak_strain",
                "ep_peak_volume_loss", "ep_peak_strain_energy",
                "ep_initial_height", "ep_peak_height", "ep_mean_height",
                "ep_final_height", "ep_lift_delta", "ep_dist_to_target_xy",
                "ep_grasp_z_offset", "ep_finger_center_rel_z",
                "ep_mean_finger_center_rel_z",
                "ep_peak_lift_speed", "ep_mean_lift_speed",
                "ep_peak_force", "ep_peak_target_force",
                "ep_mean_target_force", "ep_peak_gripper_ctrl",
                "ep_mean_gripper_ctrl", "ep_reward",
            ])

        def _on_step(self) -> bool:
            # Walk completed episodes from VecMonitor
            for info in self.locals.get("infos", []):
                if "episode" not in info:
                    continue
                ep = info["episode"]
                self._w.writerow([
                    self.num_timesteps,
                    int(info.get("success", False)),
                    int(info.get("reached", False)),
                    int(info.get("intact", True)),
                    int(info.get("lifted", False)),
                    int(info.get("held", False)),
                    float(info.get("max_local_strain", 0.0)),
                    float(info.get("volume_loss", 0.0)),
                    float(info.get("strain_energy", 0.0)),
                    float(info.get("initial_object_height", 0.0)),
                    float(info.get("peak_object_height", 0.0)),
                    float(info.get("mean_object_height", 0.0)),
                    float(info.get("object_height", 0.0)),
                    float(info.get("lift_delta", 0.0)),
                    float(info.get("dist_to_target_xy", 0.0)),
                    float(info.get("grasp_z_offset", 0.0)),
                    float(info.get("finger_center_rel_z", 0.0)),
                    float(info.get("mean_finger_center_rel_z", 0.0)),
                    float(info.get("peak_object_lift_speed", 0.0)),
                    float(info.get("mean_object_lift_speed", 0.0)),
                    float(info.get("peak_force", info.get("force", 0.0))),
                    float(info.get("peak_target_force", 0.0)),
                    float(info.get("mean_target_force", 0.0)),
                    float(info.get("peak_gripper_ctrl", 0.0)),
                    float(info.get("mean_gripper_ctrl", 0.0)),
                    float(ep["r"]),
                ])
                self._fh.flush()
            return True

        def _on_training_end(self) -> None:
            try:
                self._fh.close()
            except Exception:
                pass

    return SuccessRateLogger


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Train PPO or SAC on the deformable env.",
    )
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--preset", type=str, default="chips_force_4n")
    p.add_argument("--asset", type=str, default=None)
    p.add_argument("--sensor-mode", choices=["touch", "contact", "auto"], default=None)
    p.add_argument("--randomize", action="store_true", default=None)
    p.add_argument("--action-mode",
                   choices=[
                       "full", "lift", "lift_learn_force",
                       "grasp_height_lift_force", "lift_xy_force",
                       "lift_fixed_force", "force_only",
                   ],
                   default=None,
                   help="RL action space.  'full' (4D) is the default; 'lift' "
                        "(2D — Δz + force) is recommended for diagnosing "
                        "non-learning runs; 'lift_learn_force' adds the "
                        "fixed-force lift curriculum while learning force; "
                        "'grasp_height_lift_force' learns the scripted grasp "
                        "height before lifting; "
                        "'lift_xy_force' additionally unlocks XY transport "
                        "after lift; "
                        "'lift_fixed_force' (1D) tests vertical lift with "
                        "fixed asset force; 'force_only' (1D) is the "
                        "smallest sanity-check space.")
    p.add_argument("--debug-reward", type=int, default=0,
                   help="Print reward breakdown every N env-steps (default 0 = off). "
                        "Use to verify which component dominates the signal.")
    p.add_argument("--grasp-z-offset", type=float, default=None,
                   help="Override scripted grasp height relative to object centroid. "
                        "Try 0.0, -0.005, or -0.01 for lower wrap-around grips.")
    p.add_argument("--algo", choices=["ppo", "sac"], default="ppo",
                   help="RL algorithm.  PPO is on-policy and stable; SAC is "
                        "off-policy and more sample-efficient (used in SoftGym "
                        "for deformable manipulation).")
    p.add_argument("--n-envs", type=int, default=8,
                   help="Number of parallel environments (PPO benefits more).")
    p.add_argument("--total-steps", type=int, default=500_000)
    # PPO-specific
    p.add_argument("--n-steps", type=int, default=2048,
                   help="(PPO) Rollout length per env per update.")
    p.add_argument("--gae-lambda", type=float, default=0.95,
                   help="(PPO) GAE lambda.")
    p.add_argument("--clip-range", type=float, default=0.2,
                   help="(PPO) Clipped objective range ε.")
    p.add_argument("--ent-coef", type=float, default=0.01,
                   help="(PPO) Entropy coefficient.")
    # SAC-specific
    p.add_argument("--buffer-size", type=int, default=1_000_000,
                   help="(SAC) Replay buffer size.")
    p.add_argument("--tau", type=float, default=0.005,
                   help="(SAC) Target soft-update rate.")
    p.add_argument("--learning-starts", type=int, default=1000,
                   help="(SAC) Steps of random exploration before training.")
    # Shared
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--subproc", action="store_true",
                   help="Use SubprocVecEnv (true parallelism).  Off by default "
                        "because MuJoCo flex sims sometimes interact poorly "
                        "with multiprocessing — turn on if you need throughput.")
    p.add_argument("--out", type=str, default=None,
                   help="Run directory.  Default: runs/<algo>_<preset>_<timestamp>.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-freq", type=int, default=50_000)
    p.add_argument("--eval-freq", type=int, default=20_000)
    args = p.parse_args()

    # ---- resolve cfg -----------------------------------------------------
    if args.config:
        exp = ExperimentConfig.load(args.config)
    else:
        exp = get_preset(args.preset)
    if args.asset is not None:
        exp.asset_key = args.asset
    if args.sensor_mode is not None:
        exp.sensor_mode = args.sensor_mode
    if args.randomize:
        exp.randomize = True
    if args.action_mode is not None:
        exp.action_mode = args.action_mode
    if args.debug_reward > 0:
        exp.debug_print_reward_every = args.debug_reward
    if args.grasp_z_offset is not None:
        exp.grasp_z_offset = args.grasp_z_offset
    exp.controller = "rl"  # paper trail — this is an RL run
    exp.seed = args.seed

    # ---- output dir ------------------------------------------------------
    if args.out is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.out = os.path.join("runs", f"{args.algo}_{args.preset}_{ts}")
    os.makedirs(args.out, exist_ok=True)
    ckpt_dir = os.path.join(args.out, "checkpoints")
    tb_dir = os.path.join(args.out, "tensorboard")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)
    exp.save(os.path.join(args.out, "config.yaml"))

    print(f"[train] writing to {args.out}")
    print(f"[train] asset={exp.asset_key}  sensor={exp.sensor_mode}  "
          f"randomize={exp.randomize}")

    # ---- envs ------------------------------------------------------------
    PPO, SAC, _BaseCallback, EvalCallback, CheckpointCallback, *_ = _import_sb3()

    train_env = _build_vec_env(
        exp, n_envs=args.n_envs, subproc=args.subproc, eval_mode=False,
    )
    eval_env = _build_vec_env(
        exp, n_envs=1, subproc=False, eval_mode=True,
    )

    # ---- model -----------------------------------------------------------
    # Choose algorithm.  PPO and SAC have very different hyperparameter sets;
    # the CLI surfaces only the parameters relevant to whichever was chosen,
    # but the others are accepted with sensible defaults so configs stay
    # interchangeable between algorithms.
    if args.algo == "ppo":
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            device=args.device,
            seed=args.seed,
            tensorboard_log=tb_dir,
            verbose=1,
        )
        algo_name = "ppo"
    elif args.algo == "sac":
        # SAC is off-policy: it uses a replay buffer, doesn't need n_steps,
        # and learns an entropy coefficient automatically.  Recommended in
        # SoftGym [Lin et al., 2020] for deformable manipulation tasks.
        model = SAC(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            gamma=args.gamma,
            tau=args.tau,
            ent_coef="auto",          # SAC's auto-tuned entropy α
            learning_starts=args.learning_starts,
            train_freq=1,
            gradient_steps=1,
            device=args.device,
            seed=args.seed,
            tensorboard_log=tb_dir,
            verbose=1,
        )
        algo_name = "sac"
    else:
        raise ValueError(f"Unknown --algo {args.algo!r}")

    print(f"[train] algorithm = {algo_name.upper()}")

    # ---- callbacks -------------------------------------------------------
    SuccessLogger = _make_success_logger(os.path.join(args.out, "eval_log.csv"))
    cbs = [
        SuccessLogger(),
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1),
            save_path=ckpt_dir,
            name_prefix=algo_name,
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=ckpt_dir,
            n_eval_episodes=5,
            eval_freq=max(args.eval_freq // args.n_envs, 1),
            deterministic=True,
            verbose=0,
        ),
    ]

    # ---- train -----------------------------------------------------------
    try:
        model.learn(total_timesteps=args.total_steps, callback=cbs)
    except KeyboardInterrupt:
        print("\n[train] interrupted; saving current model")

    final_path = os.path.join(ckpt_dir, "final_model.zip")
    model.save(final_path)
    print(f"[train] saved final model -> {final_path}")
    print(f"[train] best model        -> {os.path.join(ckpt_dir, 'best_model.zip')}")
    print(f"[train] eval log          -> {os.path.join(args.out, 'eval_log.csv')}")
    print(f"[train] tensorboard       -> {tb_dir}")


if __name__ == "__main__":
    main()
