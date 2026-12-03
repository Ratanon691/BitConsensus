"""
Figure for the drift mask ablation (Chapter 4.6.2.3): how quickly each mask lets the index absorb a
newly arriving domain, and what it leaves behind when it cannot.

Three stacked panels against stream position, both arms, mean over the seeds with a min-max band:
    1. newest-domain nDCG@10   the argument: how long newly arrived content stays unretrievable
    2. self-miss               reachability of the documents already held
    3. super-less clusters     clusters spawned by ingestion since the last maintenance cycle, i.e.
                               structure the hierarchy has not yet absorbed -- and, through the K=3
                               entry race, the route by which fragmentation becomes unreachability

Domain boundaries are marked, since the whole effect is anchored to them.

usage (run it where the result files are):
  python -m scripts.ablations.plot_mask_drift                 # budget 5000, seeds 0 1 2
  python -m scripts.ablations.plot_mask_drift --budget=1000 --seeds=0,1
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = "bench_tmp"
ARMS = [("eff", "Effect-size mask (proposed)", "#1f6f4a"),
        ("nbc", "NBC mask (legacy)", "#b03a2e")]


def get_arg(flag, default):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


budget = get_arg("--budget", "5000")
seeds = [int(s) for s in get_arg("--seeds", "0,1,2").split(",")]

loaded, domain_ends, domain_names = {}, [], []
for arm, _, _ in ARMS:
    runs = []
    for seed in seeds:
        path = f"{BENCH}/ablation_mask_drift_{arm}_s{seed}.json"
        if not os.path.exists(path):
            print(f"  missing {path} -- skipping this seed")
            continue
        payload = json.load(open(path))
        runs.append(payload["checkpoints"])
        if not domain_ends:
            domain_ends = [row["present"] for row in payload["checkpoints"] if row.get("domain_end")]
            domain_names = [row["domain_end"] for row in payload["checkpoints"] if row.get("domain_end")]
    if not runs:
        raise SystemExit(f"no result files for arm {arm}")
    loaded[arm] = runs
    print(f"  {arm}: {len(runs)} seed(s), {len(runs[0])} checkpoints")


def series(runs, extract):
    """Per checkpoint: (stream position, mean, min, max) across the seeds of one arm."""
    positions = [row["present"] for row in runs[0]]
    means, lows, highs = [], [], []
    for index in range(len(positions)):
        values = [extract(run[index]) for run in runs if extract(run[index]) is not None]
        if not values:
            means.append(None); lows.append(None); highs.append(None)
            continue
        means.append(sum(values) / len(values)); lows.append(min(values)); highs.append(max(values))
    return positions, means, lows, highs


def newest_domain(row):
    scores = row["per_domain"][budget]
    return scores[-1] if scores else None          # the domain currently arriving


def self_miss(row):
    return row["self_miss"][budget] * 100.0


def super_less(row):
    return row["super_less"]


plt.rcParams.update({"font.size": 10})
figure, panels = plt.subplots(3, 1, figsize=(7.4, 7.6), sharex=True, gridspec_kw={"hspace": 0.16})
extractors = [(newest_domain, "Newest domain\nnDCG@10"), (self_miss, "Self-miss (%)"),
              (super_less, "Super-less\nclusters")]

for panel, (extract, label) in zip(panels, extractors):
    for arm, arm_label, colour in ARMS:
        positions, means, lows, highs = series(loaded[arm], extract)
        drawn = [(p, m, lo, hi) for p, m, lo, hi in zip(positions, means, lows, highs) if m is not None]
        xs = [d[0] for d in drawn]
        panel.plot(xs, [d[1] for d in drawn], color=colour, linewidth=2.0, marker="o", markersize=3.0,
                   label=arm_label if panel is panels[0] else None)
        if len(loaded[arm]) > 1:
            panel.fill_between(xs, [d[2] for d in drawn], [d[3] for d in drawn], color=colour, alpha=0.18)
    for boundary in domain_ends[:-1]:              # the last boundary is the end of the stream
        panel.axvline(boundary, color="0.35", linestyle="--", linewidth=1.0)
    panel.set_ylabel(label)
    panel.grid(alpha=0.3)

panels[0].set_title(f"Absorbing a new domain: scan budget {budget} documents, "
                    f"mean of {len(seeds)} seeds (band = min-max)")
panels[0].legend(loc="lower left", frameon=False, fontsize=9)
for boundary, name in zip(domain_ends[:-1], domain_names[1:]):
    panels[0].annotate(f"{name} begins", xy=(boundary, panels[0].get_ylim()[1]),
                       xytext=(boundary + 1200, panels[0].get_ylim()[1] * 0.97),
                       fontsize=8, color="0.3")
panels[-1].set_xlabel("Documents ingested")

figure.tight_layout()
for extension in ("png", "pdf"):
    figure.savefig(f"mask_drift_absorption_b{budget}.{extension}", dpi=200)
print(f"saved mask_drift_absorption_b{budget}.png/.pdf")
