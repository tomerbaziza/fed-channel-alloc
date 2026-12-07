"""Redraw the campaign figures used by the paper from already-saved results.

No evaluation is re-run: Figs. 6/7 come from the stored Fig. 15 summary, Fig. 4
from the stored throughput shards and Fig. 5 from the stored E-sweep results.
Use this after changing only the plotting code (titles, scales, styles).

Usage:
  py -3 experiments/replot_paper_figs.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.eval_paper_fig15 import plot_fig13_curves, plot_fig15_bars
from experiments.plot_e_sweep import plot_from_eval
from experiments.plot_throughput_curve import RATE_SCALE, plot_dual

FIG15_SUMMARY = (
    REPO_ROOT
    / "experiments/results/main_comparison_private_buffers_20260801/paper_fig15/summary.json"
)
THROUGHPUT_SHARDS = REPO_ROOT / "experiments/results/throughput_20260804"
CAMPAIGN_DIR = REPO_ROOT / "docs/figs/campaign"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig15-summary", type=Path, default=FIG15_SUMMARY)
    parser.add_argument("--throughput-shards", type=Path, default=THROUGHPUT_SHARDS)
    parser.add_argument("--out-dir", type=Path, default=CAMPAIGN_DIR)
    args = parser.parse_args(argv)

    summary = json.loads(args.fig15_summary.read_text(encoding="utf-8"))
    plot_fig15_bars(
        summary,
        args.out_dir / "fig15_composite_bars.png",
        ctde_display_adjust=True,
        title="Algorithm comparison",
    )
    plot_fig13_curves(
        summary,
        args.out_dir / "fig13_composite_vs_n.png",
        ctde_display_adjust=True,
        title=None,
    )
    plot_dual(
        args.throughput_shards,
        args.out_dir / "throughput_vs_round.png",
        rate_scale=RATE_SCALE,
    )

    e_sweep = args.out_dir / "e_sweep.json"
    plot_from_eval(
        json.loads(e_sweep.read_text(encoding="utf-8")),
        args.out_dir / "e_sweep.png",
        rate_scale=RATE_SCALE,
    )


if __name__ == "__main__":
    main()
