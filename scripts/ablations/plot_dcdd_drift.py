"""
Figure for Section 4.6.2: the DCDD routing function over the Section 4.3 drift stream, against plain
normalised Hamming.

Three panels on a shared x-axis, because the lower two explain the upper one:
  top     -- whole-corpus fair nDCG@10 for both routers, with FAISS Flat as the difficulty reference
  middle  -- super-less base clusters outstanding at each checkpoint, that is, clusters spawned since
             the last maintenance cycle and not yet folded into the hierarchy
  bottom  -- total active base clusters, the cumulative record of how often routing failed to place a
             document in an existing cluster

The two routers agree to three decimals at every checkpoint where the geometric arm carries no
super-less clusters, and separate only where it does. The bottom panel is why that happens: plain
Hamming routing spawns 2.3x as many clusters over the stream, so it spends far more of the stream
carrying an inflated entry table.

The DCDD arm is the eff arm of the mask drift ablation -- proposed mask, proposed routing, same seed
and stream -- so nothing needed to be re-run for it.

usage:
  python -m scripts.ablations.plot_dcdd_drift
  python -m scripts.ablations.plot_dcdd_drift --seed=1 --out=dcdd_drift_s1
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DCDD_COLOUR = "#c0392b"
GEOMETRIC_COLOUR = "#2980b9"
REFERENCE_COLOUR = "#27ae60"


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


seed = get_arg("--seed", "0")
budget = get_arg("--budget", "5000")
output_stem = get_arg("--out", f"dcdd_drift_s{seed}")
dcdd_path = get_arg("--dcdd", f"bench_tmp/ablation_mask_drift_eff_s{seed}.json")
geometric_path = get_arg("--geometric", f"bench_tmp/ablation_dcdd_drift_geometric_s{seed}.json")
reference_path = get_arg("--reference", f"bench_tmp/exhaustive_control/drift_curve_data_s{seed}.json")

for path in (dcdd_path, geometric_path):
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")

arms = [("DCDD (proposed)", DCDD_COLOUR, json.load(open(dcdd_path))["checkpoints"]),
        ("normalised Hamming", GEOMETRIC_COLOUR, json.load(open(geometric_path))["checkpoints"])]

figure, (quality_axes, superless_axes, cluster_axes) = plt.subplots(
    3, 1, figsize=(8, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0, 1.1]})

if os.path.exists(reference_path):
    reference = json.load(open(reference_path))
    quality_axes.plot([x / 1000 for x in reference["x_docs"]],
                      reference["series"]["Flat (exact)"]["whole"], color=REFERENCE_COLOUR,
                      linewidth=1.8, linestyle="--", label="FAISS Flat (exact)", zorder=1)
    boundaries = [low for low, _ in reference.get("bounds", [])][1:]
    domains = reference.get("domains", [])
    bounds = reference.get("bounds", [])
else:
    boundaries, domains, bounds = [], [], []

for label, colour, rows in arms:
    x = [row["present"] / 1000 for row in rows]
    quality_axes.plot(x, [row["whole"][budget] for row in rows], color=colour, linewidth=2,
                      marker="o", markersize=3, label=label, zorder=3)
    superless_axes.plot(x, [row["super_less"] for row in rows], color=colour, linewidth=1.8,
                        marker="o", markersize=3, label=label)
    cluster_axes.plot(x, [row["base_clusters"] for row in rows], color=colour, linewidth=1.8,
                      marker="o", markersize=3, label=label)

for boundary in boundaries:
    for axes in (quality_axes, superless_axes, cluster_axes):
        axes.axvline(boundary / 1000, color="grey", linestyle=":", linewidth=1, zorder=0)
for index, name in enumerate(domains):
    if index < len(bounds):
        quality_axes.text(bounds[index][0] / 1000, quality_axes.get_ylim()[1], f" {name}",
                          va="top", ha="left", fontsize=8, color="grey")

quality_axes.set_ylabel("nDCG@10 (whole corpus, fair)")
quality_axes.set_title("Routing function over the drift stream: quality, and the structure behind it")
quality_axes.legend(frameon=False, fontsize=8, loc="lower left")
quality_axes.grid(alpha=0.3)

superless_axes.set_ylabel("super-less\nclusters")
superless_axes.grid(alpha=0.3)

cluster_axes.set_ylabel("base clusters")
cluster_axes.set_xlabel("Documents ingested (thousands)")
cluster_axes.grid(alpha=0.3)

figure.tight_layout()
figure.savefig(f"{output_stem}.pdf")
figure.savefig(f"{output_stem}.png", dpi=200)
print(f"saved {output_stem}.pdf / {output_stem}.png")
