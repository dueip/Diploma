"""
sweep_force.py
==============

Force-sweep experiment for Section 2.5 of the thesis.

Runs the same pick-and-place task many times with different `target_force`
values, in headless mode, and aggregates the per-episode summaries into a
single results table (CSV + console plot).

The expected pattern is U-shaped:
* low forces → object slips, ``held`` fails;
* high forces → object is crushed, ``intact`` fails;
* sweet spot in the middle gives the highest success rate.

Each force value is repeated `--repeats` times to average out flex-collision
noise.  Domain randomization can be optionally enabled to make the curve
robust to small initial-condition perturbations.

Run::

    python sweep_force.py --forces 1 2 3 4 5 6 8 10 15 20 --repeats 5
    python sweep_force.py --forces 1 2 3 4 5 6 8 10 --repeats 10 --randomize

Output::

    logs/sweep_<timestamp>/
        ep_<force>_<rep>.csv          — per-step trace of every episode
        ep_<force>_<rep>.json         — per-episode summary
        results.csv                   — aggregated table
        results_table.txt             — console-formatted table
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import List

import numpy as np

import pick_mink   # imports the run loop


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--forces", type=float, nargs="+",
                   default=[1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0],
                   help="List of target_force values (N) to test.")
    p.add_argument("--repeats", type=int, default=5,
                   help="Episodes per force value.")
    p.add_argument("--max-steps", type=int, default=4000,
                   help="Max physics steps per episode.")
    p.add_argument("--randomize", action="store_true",
                   help="Apply domain randomization on each reset.")
    p.add_argument("--out", type=str, default=None,
                   help="Output directory; defaults to logs/sweep_<timestamp>.")
    p.add_argument("--headless", action="store_true", help="Run without rendering (overrides pick_mink.RunConfig.headless).")
    return p.parse_args()


def main():
    a = parse()
    out_dir = a.out or os.path.join("logs", f"sweep_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[sweep] writing to {out_dir}")
    print(f"[sweep] forces = {a.forces}, repeats = {a.repeats}")

    rows = []
    for f in a.forces:
        for r in range(a.repeats):
            run_id = f"ep_f{f:.1f}_r{r}"
            cfg = pick_mink.RunConfig(
                mode="force",
                target_force=float(f),
                max_steps=a.max_steps,
                headless=a.headless,
                randomize=a.randomize,
                log_dir=out_dir,
                run_id=run_id,
                seed=r,
            )
            try:
                pick_mink.run_episode(cfg)
            except Exception as exc:  # don't lose the whole sweep on a single error
                print(f"[sweep] FAILED {run_id}: {exc}")
                continue

            # Read summary back
            json_path = os.path.join(out_dir, f"{run_id}.json")
            with open(json_path, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
            summary["target_force"] = float(f)
            summary["repeat"] = r
            rows.append(summary)

    # ---- aggregate --------------------------------------------------------
    if not rows:
        print("[sweep] no successful episodes")
        return

    by_force = {}
    for row in rows:
        by_force.setdefault(row["target_force"], []).append(row)

    aggregated = []
    for f, items in sorted(by_force.items()):
        aggregated.append({
            "target_force": f,
            "n": len(items),
            "success_rate": float(np.mean([r["success"] for r in items])),
            "reached_rate": float(np.mean([r["reached"] for r in items])),
            "intact_rate": float(np.mean([r["intact"] for r in items])),
            "lifted_rate": float(np.mean([r["lifted"] for r in items])),
            "held_rate": float(np.mean([r["held"] for r in items])),
            "mean_peak_strain": float(np.mean([r["peak_local_strain"] for r in items])),
            "mean_peak_volume_loss": float(np.mean([r["peak_volume_loss"] for r in items])),
            "mean_peak_force": float(np.mean([r["peak_force"] for r in items])),
            "mean_total_reward": float(np.mean([r["total_reward"] for r in items])),
        })

    # CSV
    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(aggregated[0].keys()))
        w.writeheader()
        for r in aggregated:
            w.writerow(r)

    # Pretty text table
    txt_path = os.path.join(out_dir, "results_table.txt")
    with open(txt_path, "w", encoding="utf-8") as fh:
        header = (
            "target_force | n |  success | reached | intact | lifted |  held |"
            "  mean_strain | mean_vloss | mean_peakF |"
        )
        fh.write(header + "\n")
        fh.write("-" * len(header) + "\n")
        for r in aggregated:
            line = (
                f"  {r['target_force']:8.2f} N | {r['n']:2d} |  "
                f"{r['success_rate']:6.2f}  | {r['reached_rate']:6.2f}  | "
                f"{r['intact_rate']:5.2f}  | {r['lifted_rate']:5.2f}  | "
                f"{r['held_rate']:4.2f}  |   "
                f"{r['mean_peak_strain']:7.3f}    | "
                f"{r['mean_peak_volume_loss']:7.3f}    | "
                f"{r['mean_peak_force']:7.2f} N"
            )
            fh.write(line + "\n")
            print(line)

    print(f"\n[sweep] aggregated results:\n  {csv_path}\n  {txt_path}")


if __name__ == "__main__":
    main()
