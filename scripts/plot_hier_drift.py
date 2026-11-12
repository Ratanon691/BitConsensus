"""
Figure for Section 4.6.4: the hierarchical ingestion variant over the Section 4.3 drift stream.

Two panels on a shared x-axis, because the second explains the first:
  top    -- whole-corpus fair nDCG@10 for the exhaustive design and the pruned variants, with
             FAISS Flat as the intrinsic-difficulty reference
  bottom -- super-less base clusters outstanding at each checkpoint, i.e. clusters spawned since the
             last maintenance cycle and not yet folded into the hierarchy

Every dip in the top panel lines up with a spike in the bottom one: a super-less cluster is its own
retrieval entry point, and a sharp single-cluster centroid beats a blurry supercluster centroid for
one of the K=3 entry slots. Pruned ingestion spawns more clusters, so it spends more of the stream in
that degraded between-cycle state.

usage:
  python -m scripts.plot_hier_drift
  python -m scripts.plot_hier_drift --seed=1 --out=hier_drift_s1
  python -m scripts.plot_hier_drift --arms=exhaustive:bench_tmp/exhaustive_control,t=2:bench_tmp/hier_t2
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_ARMS = ("exhaustive:bench_tmp/exhaustive_control,"
                "t=2:bench_tmp/hier_t2,"
                "t=1:bench_tmp/hier_t1")
COLOURS = {"exhaustive": "#c0392b", "t=2": "#e67e22", "t=1": "#8e44ad"}
REFERENCE_COLOUR = "#27ae60"


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


seed = get_arg("--seed", "0")
output_stem = get_arg("--out", f"hier_drift_s{seed}")
arm_spec = get_arg("--arms", DEFAULT_ARMS)

arms = []
for entry in arm_spec.split(","):
    label, directory = entry.split(":", 1)
    path = os.path.join(directory, f"curve_bc_s{seed}.json")
    if not os.path.exists(path):
        print(f"skipping {label}: no {path}")
        continue
    arms.append((label, directory, json.load(open(path))))
if not arms:
    raise SystemExit("no arm data found -- run the drift stage first")

# FAISS Flat is the intrinsic-difficulty reference and is shared by every arm; take it from whichever
# arm has a rendered drift_curve_data file (the plot stage writes it even without matplotlib)
reference = None
for _label, directory, _rows in arms:
    path = os.path.join(directory, f"drift_curve_data_s{seed}.json")
    if os.path.exists(path):
        payload = json.load(open(path))
        reference = (payload["x_docs"], payload["series"]["Flat (exact)"]["whole"],
                     payload.get("domains", []), payload.get("bounds", []))
        break

figure, (quality_axes, superless_axes) = plt.subplots(
    2, 1, figsize=(8, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})

if reference:
    x_reference = [value / 1000 for value in reference[0]]
    quality_axes.plot(x_reference, reference[1], color=REFERENCE_COLOUR, linewidth=1.8,
                      linestyle="--", label="FAISS Flat (exact)", zorder=1)

for label, _directory, rows in arms:
    x = [row["present"] / 1000 for row in rows]
    quality_axes.plot(x, [row["whole"] for row in rows], color=COLOURS.get(label), linewidth=2,
                      marker="o", markersize=3, label=f"BitConsensus ({label})", zorder=3)
    superless_axes.plot(x, [row["super_less"] for row in rows], color=COLOURS.get(label),
                        linewidth=1.8, marker="o", markersize=3, label=label)

if reference and reference[3]:
    for lower, _upper in reference[3][1:]:
        for axes in (quality_axes, superless_axes):
            axes.axvline(lower / 1000, color="grey", linestyle=":", linewidth=1, zorder=0)
    for index, name in enumerate(reference[2]):
        quality_axes.text(reference[3][index][0] / 1000, quality_axes.get_ylim()[1], f" {name}",
                          va="top", ha="left", fontsize=8, color="grey")

quality_axes.set_ylabel("nDCG@10 (whole corpus, fair)")
quality_axes.set_title("Hierarchical ingestion over the drift stream: quality and its cause")
quality_axes.legend(frameon=False, fontsize=8, loc="lower left")
quality_axes.grid(alpha=0.3)

superless_axes.set_ylabel("super-less\nclusters")
superless_axes.set_xlabel("Documents ingested (thousands)")
superless_axes.grid(alpha=0.3)
superless_axes.legend(frameon=False, fontsize=8, ncol=len(arms))

figure.tight_layout()
figure.savefig(f"{output_stem}.pdf")
figure.savefig(f"{output_stem}.png", dpi=200)
print(f"saved {output_stem}.pdf / {output_stem}.png")
