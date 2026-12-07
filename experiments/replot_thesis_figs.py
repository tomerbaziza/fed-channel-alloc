"""Generate the thesis figures from saved experiment results.

Unlike the submitted-paper figures (experiments/replot_paper_figs.py), the
thesis figures show the measured values:

- CTDE is drawn at its measured mean (``ctde_display_adjust=False``).
- User rates use the simulated per-channel bandwidth B = 2 MHz
  (``rate_scale=1.0``).
- No titles are drawn inside the plots; captions carry the description.
- Text uses Times New Roman (math in STIX), matching the thesis body font.

Additional thesis-only figures: training curves over 30 seeds, paired
per-network-count differences to CTDE, and the scenario illustration.

Usage:
  py -3 experiments/replot_thesis_figs.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.eval_paper_fig15 import (
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_MARKERS,
    plot_fig13_curves,
    plot_fig15_bars,
)
from experiments.make_scenario_figure import main as make_scenario
from experiments.plot_e_sweep import plot_from_eval
from experiments.plot_throughput_curve import plot_dual, smooth

STUDY = REPO_ROOT / "experiments/results/main_comparison_private_buffers_20260801"
FIG15_SUMMARY = STUDY / "paper_fig15/summary.json"
FIG15_ROWS = STUDY / "paper_fig15/eval_rows.json"
THROUGHPUT_SHARDS = REPO_ROOT / "experiments/results/throughput_20260804"
E_SWEEP_JSON = REPO_ROOT / "docs/figs/campaign/e_sweep.json"
OUT_DIR = REPO_ROOT / "docs/thesis/figs"

T_CRIT_29 = 2.045  # two-sided 95% Student-t quantile, 29 degrees of freedom


def _histories(method: str):
    files = sorted((STUDY / method).glob("seed_*/history.json"))
    rewards, changes = [], []
    for f in files:
        h = json.loads(f.read_text(encoding="utf-8"))
        rewards.append(np.asarray(h["round_rewards"], dtype=float))
        changes.append(np.asarray(h["round_channel_changes"], dtype=float))
    n = min(len(r) for r in rewards)
    return np.stack([r[:n] for r in rewards]), np.stack([c[:n] for c in changes])


def plot_training_curves(out_path: Path, window: int = 21) -> dict:
    """Training reward (FASCIA only, same reward) and channel changes (all)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    summary = {}
    for method in ("pytorch", "fedavg", "fedprox"):
        rew, cc = _histories(method)
        rounds = np.arange(1, rew.shape[1] + 1)
        color = METHOD_COLORS[method]
        label = f"{METHOD_LABELS[method]} ($n$={rew.shape[0]})"
        summary[method] = {
            "n_seeds": int(rew.shape[0]),
            "reward_last20_mean": float(rew[:, -20:].mean()),
            "reward_last20_std_across_seeds": float(rew[:, -20:].mean(axis=1).std(ddof=1)),
            "cc_last20_mean": float(cc[:, -20:].mean()),
            "cc_first20_mean": float(cc[:, :20].mean()),
        }
        if method != "pytorch":
            m, s = smooth(rew.mean(axis=0), window), smooth(rew.std(axis=0), window)
            axes[0].plot(rounds, m, color=color, lw=1.8, label=label)
            axes[0].fill_between(rounds, m - s, m + s, color=color, alpha=0.18, lw=0)
        m, s = smooth(cc.mean(axis=0), window), smooth(cc.std(axis=0), window)
        axes[1].plot(rounds, m, color=color, lw=1.8, label=label)
        axes[1].fill_between(rounds, np.clip(m - s, 0, None), m + s, color=color, alpha=0.15, lw=0)

    axes[0].axhline(88.0, color="0.45", ls="--", lw=1.0, label=r"maximum $T c_1 r_{\mathrm{desired}}=88$")
    axes[0].set_xlabel("Communication round")
    axes[0].set_ylabel("Accumulated training reward")
    axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    axes[1].set_xlabel("Training round / episode")
    axes[1].set_ylabel("Channel changes per network")
    axes[1].grid(alpha=0.3)
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out_path)
    return summary


def _rows_by_method(rows):
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    return by


def plot_paired_differences(rows, n_range, out_path: Path) -> None:
    """Per-N mean paired difference (method - CTDE) with 95% CI.

    The evaluation scenario of game g at network count N uses the same random
    seed for every method, and the learned methods use trained seed g, so games
    are paired by (N, g). Rows are stored in (N, g) order for every method.
    """
    by = _rows_by_method(rows)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for k, method in enumerate(("fedavg", "fedprox")):
        xs, ms, cis = [], [], []
        for n in n_range:
            a = np.array([r["composite"] for r in by[method] if r["networks"] == n])
            b = np.array([r["composite"] for r in by["pytorch"] if r["networks"] == n])
            d = a - b
            xs.append(n + (k - 0.5) * 0.18)
            ms.append(d.mean())
            cis.append(T_CRIT_29 * d.std(ddof=1) / np.sqrt(len(d)))
        ax.errorbar(xs, ms, yerr=cis, fmt=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                    capsize=3, ms=5, lw=1.2, label=f"{METHOD_LABELS[method]} $-$ CTDE")
    ax.axhline(0.0, color="0.3", lw=0.9)
    ax.axvline(7.5, color="0.5", ls="--", lw=0.9)
    ax.set_xticks(n_range)
    ax.set_xlabel(r"$\#$ Networks $N$")
    ax.set_ylabel("Paired difference in composite CQ")
    ax.grid(alpha=0.3, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out_path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
        }
    )
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    summary = json.loads(FIG15_SUMMARY.read_text(encoding="utf-8"))
    rows = json.loads(FIG15_ROWS.read_text(encoding="utf-8"))

    plot_fig15_bars(summary, out / "fig_bars_raw.png", ctde_display_adjust=False, title=None)
    plot_fig13_curves(summary, out / "fig_by_n_raw.png", ctde_display_adjust=False, title=None)
    plot_dual(THROUGHPUT_SHARDS, out / "fig_throughput_raw.png", rate_scale=1.0)
    plot_from_eval(
        json.loads(E_SWEEP_JSON.read_text(encoding="utf-8")),
        out / "fig_e_sweep_raw.png",
        rate_scale=1.0,
    )
    curves = plot_training_curves(out / "fig_training_curves.png")
    plot_paired_differences(rows, summary["n_range"], out / "fig_paired_diff.png")
    make_scenario(out / "fig_scenario.pdf")

    (out / "training_curves_summary.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")
    print(json.dumps(curves, indent=2))


if __name__ == "__main__":
    main()
