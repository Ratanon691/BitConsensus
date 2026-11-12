"""
Figure for Section 4.6.4: the hierarchical ingestion variant over the Section 4.4 churn stream.

nDCG@10 at each round-end probe, with each arm's own fresh-rebuild reference as a dashed line.

Every probe, including the one at turnover 0.0, is read 4,000 documents after the last maintenance
cycle (the base build streams 24,000 documents = 4.8 cycles), so the whole figure lives late in the
between-cycle window -- a depth the drift protocol reaches only at its three domain boundaries, its
regular checkpoints sitting 801 documents past a cycle. That is why the curves oscillate in every
arm, and why the variants sit lower throughout.

Self-miss is deliberately NOT plotted: across these probes the three arms interleave without a
readable separation, so the panel carried no argument the nDCG panel does not already make.

Each arm is compared against its OWN rebuild, not the design's, so the ossification test stays
like-for-like.

usage:
  python -m scripts.plot_hier_churn
  python -m scripts.plot_hier_churn --tag=s0 --out=hier_churn_s0
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = [("exhaustive", "bench_tmp/exhaustive_control", "#c0392b"),
        ("t=2", "bench_tmp/hier_t2", "#e67e22"),
        ("t=1", "bench_tmp/hier_t1", "#8e44ad")]


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


tag = get_arg("--tag", "s0")
output_stem = get_arg("--out", f"hier_churn_{tag}")

series = []
for label, directory, colour in ARMS:
    path = os.path.join(directory, f"churn_curve_data_{tag}.json")
    if not os.path.exists(path):
        print(f"skipping {label}: no {path}")
        continue
    series.append((label, colour, json.load(open(path))))
if not series:
    raise SystemExit("no churn curve data found -- run the churn stage first")

figure, quality_axes = plt.subplots(figsize=(8, 4.6))

for label, colour, payload in series:
    turnover = payload["turnover"]
    quality_axes.plot(turnover, payload["churned_ndcg"], color=colour, linewidth=2,
                      marker="o", markersize=3, label=f"churned ({label})", zorder=3)
    fresh = payload.get("fresh_ndcg")
    if fresh is not None:
        quality_axes.axhline(fresh, color=colour, linestyle="--", linewidth=1.4, alpha=0.75, zorder=1)
        # sit the label just ABOVE its own dashed line and inside the axes, so neither the line nor
        # the churn curve runs through the text
        quality_axes.text(turnover[-1], fresh + 0.006, f"rebuild {label}", va="bottom", ha="right",
                          fontsize=7.5, color=colour, zorder=5,
                          bbox=dict(facecolor="white", edgecolor="none", alpha=0.7,
                                    boxstyle="round,pad=0.15"))

quality_axes.set_ylabel("nDCG@10")
quality_axes.set_xlabel("Elapsed turnover (x the live set)")
quality_axes.set_title("Hierarchical ingestion under 10x churn: every probe is read late in the cycle")
quality_axes.legend(frameon=False, fontsize=8, loc="lower right")
quality_axes.grid(alpha=0.3)

figure.tight_layout()
figure.savefig(f"{output_stem}.pdf")
figure.savefig(f"{output_stem}.png", dpi=200)
print(f"saved {output_stem}.pdf / {output_stem}.png")
