"""
plot_sweep.py
=============

Builds the figures for the thesis from a sweep result CSV produced by
`sweep_force.py`.

Figure 1 — `success_breakdown.png`
    Stacked / line plot of subcomponent rates (reached, intact, lifted, held,
    overall success) vs target_force.  Shows the U-shape: low force → not
    held; high force → not intact.

Figure 2 — `compression_vs_force.png`
    Mean peak local strain and mean peak volume loss vs target_force, with
    horizontal damage thresholds drawn for reference.

Both figures are saved with publication-friendly styling: large fonts, no
gridlines clutter, single-column width.

Run::

    python plot_sweep.py logs/sweep_20260429_141500/results.csv

Or::

    python plot_sweep.py logs/sweep_20260429_141500/results.csv \
        --out figs/ --crush-strain 0.40 --crush-vloss 0.20
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def load_results(path: str) -> List[Dict[str, float]]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    rows.sort(key=lambda r: r["target_force"])
    return rows


def plot_breakdown(rows: List[Dict[str, float]], out_path: str) -> None:
    f = np.array([r["target_force"] for r in rows])
    success = np.array([r["success_rate"] for r in rows])
    reached = np.array([r["reached_rate"] for r in rows])
    intact = np.array([r["intact_rate"] for r in rows])
    lifted = np.array([r["lifted_rate"] for r in rows])
    held = np.array([r["held_rate"] for r in rows])

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.plot(f, reached, "o-", label="reached", linewidth=1.5, alpha=0.7)
    ax.plot(f, intact, "s-", label="intact", linewidth=1.5, alpha=0.7)
    ax.plot(f, lifted, "^-", label="lifted", linewidth=1.5, alpha=0.7)
    ax.plot(f, held, "v-", label="held", linewidth=1.5, alpha=0.7)
    ax.plot(f, success, "D-", label="success (all 4)", linewidth=2.5,
            color="black")

    ax.set_xlabel("Target grip force, N")
    ax.set_ylabel("Rate over repeats")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Success-rate decomposition vs target grip force")
    ax.legend(loc="lower center", ncol=3, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}")


def plot_compression(rows: List[Dict[str, float]], out_path: str,
                     crush_strain: float, crush_vloss: float) -> None:
    f = np.array([r["target_force"] for r in rows])
    strain = np.array([r["mean_peak_strain"] for r in rows])
    vloss = np.array([r["mean_peak_volume_loss"] for r in rows])

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.plot(f, strain, "o-", label="mean peak local strain", linewidth=1.8)
    ax.plot(f, vloss, "s-", label="mean peak volume loss", linewidth=1.8)
    ax.axhline(crush_strain, color="C0", linestyle="--", alpha=0.4,
               label=f"crush threshold (strain={crush_strain:.2f})")
    ax.axhline(crush_vloss, color="C1", linestyle="--", alpha=0.4,
               label=f"crush threshold (vloss={crush_vloss:.2f})")

    ax.set_xlabel("Target grip force, N")
    ax.set_ylabel("Compression metric value")
    ax.set_ylim(0, max(0.6, strain.max() * 1.2))
    ax.set_title("Compression metrics vs target grip force")
    ax.legend(loc="upper left", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", help="Path to results.csv produced by sweep_force.py")
    p.add_argument("--out", default=None, help="Output directory for figures")
    p.add_argument("--crush-strain", type=float, default=0.40,
                   help="Strain threshold to draw on the compression plot")
    p.add_argument("--crush-vloss", type=float, default=0.20,
                   help="Volume-loss threshold to draw on the compression plot")
    a = p.parse_args()

    rows = load_results(a.csv)
    if not rows:
        print("Empty results CSV.")
        return

    out_dir = a.out or os.path.dirname(os.path.abspath(a.csv))
    os.makedirs(out_dir, exist_ok=True)

    plot_breakdown(rows, os.path.join(out_dir, "success_breakdown.png"))
    plot_compression(rows, os.path.join(out_dir, "compression_vs_force.png"),
                     a.crush_strain, a.crush_vloss)


if __name__ == "__main__":
    main()
