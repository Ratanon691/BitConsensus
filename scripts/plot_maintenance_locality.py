"""
plot_maintenance_locality.py  --  Figure for section 4.6, from the locality audit runs.

WHAT IT DRAWS
  Two panels on a shared cycle axis, because the two quantities differ by two orders of magnitude and
  sharing one linear axis would pin the lower series flat against the floor:

    top     CLUSTERS  -- the share of active base clusters a cycle pulls from the dirty queues
                         (inspected) against the share it creates, dissolves or changes in membership
                         (modified). Both as a percentage of the clusters active at the START of that
                         cycle.
    bottom  DOCUMENTS -- the share of the live corpus whose placement the cycle recomputed through the
                         assignment rule, on its own scale.

  Each series is the mean over seeds 0, 1 and 2 with a band at plus or minus one standard deviation.
  Dotted verticals mark the stream position at which each corpus domain begins, which is what explains
  the change in how much of the structure a cycle touches.

WHERE THE DATA COMES FROM
  Either the per-seed JSON files the audit writes, or -- because the reported runs were all launched
  with the same --out and overwrote one another -- the verbatim console log at
  maintenance_locality_runs.md. The log is parsed from tables 1, 2 and 3 of each run, which carry the
  raw counts, so the percentages here are recomputed from counts and do not inherit the denominator
  the script used at the time.

HOW TO RUN
  # from the committed run log (no dataset or re-run needed), onsets read from the corpus directories:
  python -m scripts.plot_maintenance_locality \
      --log=maintenance_locality_runs.md \
      --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming

  # from JSON files instead, with the onsets given explicitly (no dataset access needed):
  python -m scripts.plot_maintenance_locality \
      --json=maintenance_locality_s0.json,maintenance_locality_s1.json,maintenance_locality_s2.json \
      --onsets=android@0,english@22998,gaming@63219

  --out sets the basename; a PNG and a PDF are written. Omit --data and --onsets to draw no verticals.
"""
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


log_path      = get_arg("--log")
json_paths    = get_arg("--json")
data_spec     = get_arg("--data")
onsets_arg    = get_arg("--onsets")
output_base   = get_arg("--out", "maintenance_locality_s012")
warmup_count  = int(get_arg("--warmup", "40000"))

if not log_path and not json_paths:
    log_path = "maintenance_locality_runs.md"


# ------------------------------------------------------------------ reading the runs
def cycles_from_json(path):
    payload = json.load(open(path, encoding="utf-8"))
    rows = []
    for cycle in payload["cycles"]:
        structural = cycle["structural"]
        rows.append({
            "documents": cycle["stream_position"],
            "active_clusters": structural["active_clusters_before"],
            "dirty": cycle["dirty"]["dirty_union"],
            "modified": structural["clusters_structurally_touched"],
            "rule_scored": structural["documents_scored_by_assignment_rule"],
            "live_documents": structural["live_documents_after"],
        })
    return rows


def cycles_from_log(path):
    """Parse the verbatim console log: table 1 gives active/dirty, table 2 modified, table 3 the rule."""
    text = open(path, encoding="utf-8").read()
    runs = {}
    for heading, block in re.findall(r"^## Seed (\d+)\s*\n(.*?)(?=^## Seed |\Z)", text,
                                    re.S | re.M):
        inspect_rows, modify_rows, ledger_rows = {}, {}, {}

        inspect_table = re.search(r"1\. WHAT A CYCLE INSPECTS.*?\n(?:.*\n)?cycle.*?\n((?: .*\n)+)", block)
        for line in inspect_table.group(1).strip().split("\n"):
            parts = line.split()
            # cycle docs active learning mature union union% clean
            inspect_rows[int(parts[0])] = {"documents": int(parts[1]),
                                           "active_clusters": int(parts[2]),
                                           "dirty": int(parts[5])}

        modify_table = re.search(r"2\. WHAT A CYCLE MODIFIES.*?\n(?:.*\n)?cycle.*?\n((?: .*\n)+)", block)
        for line in modify_table.group(1).strip().split("\n"):
            parts = line.split()
            # cycle active created destroyed memb.chg touched touched% net
            modify_rows[int(parts[0])] = {"modified": int(parts[5])}

        ledger_table = re.search(r"3\. WHAT DECISION A CYCLE MAKES.*?\n(?:.*\n)?cycle.*?\n((?: .*\n)+)", block)
        for line in ledger_table.group(1).strip().split("\n"):
            parts = line.split()
            # cycle live_docs rule rule% split split% relabel relabel% untouched%
            ledger_rows[int(parts[0])] = {"live_documents": int(parts[1]), "rule_scored": int(parts[2])}

        rows = []
        for cycle in sorted(inspect_rows):
            row = {}
            row.update(inspect_rows[cycle])
            row.update(modify_rows[cycle])
            row.update(ledger_rows[cycle])
            rows.append(row)
        runs[int(heading)] = rows
    if not runs:
        raise SystemExit(f"no '## Seed N' blocks found in {path}")
    return runs


if json_paths:
    runs = {}
    for index, path in enumerate(json_paths.split(",")):
        payload = json.load(open(path.strip(), encoding="utf-8"))
        seed = payload.get("configuration", {}).get("seed", index)
        runs[seed] = cycles_from_json(path.strip())
else:
    runs = cycles_from_log(log_path)

seeds = sorted(runs)
cycle_counts = {len(rows) for rows in runs.values()}
if len(cycle_counts) != 1:
    raise SystemExit(f"runs disagree on the number of cycles: "
                     f"{ {s: len(runs[s]) for s in seeds} }")
cycle_count = cycle_counts.pop()
print(f"read {len(seeds)} run(s) (seeds {seeds}), {cycle_count} cycles each")


# ------------------------------------------------------------------ domain onsets
def domain_onsets():
    if onsets_arg:
        # accepts "0,22998,63219" or, to name the domains, "android@0,english@22998,gaming@63219"
        parsed = []
        for index, item in enumerate(onsets_arg.split(",")):
            if "@" in item:
                name, position = item.rsplit("@", 1)
                parsed.append((name.strip(), int(position)))
            else:
                parsed.append((f"domain {index + 1}", int(item)))
        return parsed
    if not data_spec or not data_spec.startswith("cqa:"):
        return []
    import torch
    onsets, start = [], 0
    for directory in data_spec[4:].split(","):
        name = directory.rstrip("/").split("/")[-1]
        count = torch.load(f"{directory}/packed_corpus.pt", weights_only=True).shape[0]
        onsets.append((name, start))
        start += count
    return onsets


onsets = domain_onsets()
if onsets:
    print("domain onsets at document positions: " + ", ".join(f"{n}@{p}" for n, p in onsets))
else:
    print("no domain onsets drawn (pass --data or --onsets)")


# ------------------------------------------------------------------ aggregate across seeds
def mean_and_deviation(values):
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, variance ** 0.5


def series(compute):
    means, deviations = [], []
    for index in range(cycle_count):
        values = [compute(runs[seed][index]) for seed in seeds]
        mean, deviation = mean_and_deviation(values)
        means.append(mean)
        deviations.append(deviation)
    return means, deviations


documents_axis = [sum(runs[seed][i]["documents"] for seed in seeds) / len(seeds)
                  for i in range(cycle_count)]

dirty_mean, dirty_deviation = series(lambda r: 100.0 * r["dirty"] / r["active_clusters"])
modified_mean, modified_deviation = series(lambda r: 100.0 * r["modified"] / r["active_clusters"])
rule_mean, rule_deviation = series(lambda r: 100.0 * r["rule_scored"] / r["live_documents"])

rule_totals = {seed: sum(row["rule_scored"] for row in runs[seed]) for seed in seeds}
print(f"assignment-rule invocations per build: {rule_totals}")


# ------------------------------------------------------------------ the figure
INSPECTED = "#1f4e79"
MODIFIED  = "#c2561a"
REROUTED  = "#7a1f5c"
ONSET     = "#6b6b6b"

figure, (clusters_axes, documents_axes) = plt.subplots(
    2, 1, figsize=(7.4, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.16})


def draw(axes, x, mean, deviation, colour, label, marker):
    axes.plot(x, mean, color=colour, linewidth=1.9, marker=marker, markersize=4.6,
              label=label, zorder=3)
    axes.fill_between(x, [m - d for m, d in zip(mean, deviation)],
                      [m + d for m, d in zip(mean, deviation)],
                      color=colour, alpha=0.16, linewidth=0, zorder=2)


draw(clusters_axes, documents_axis, dirty_mean, dirty_deviation, INSPECTED,
     "inspected (pulled from the dirty queues)", "o")
draw(clusters_axes, documents_axis, modified_mean, modified_deviation, MODIFIED,
     "modified (created, dissolved or membership changed)", "s")
draw(documents_axes, documents_axis, rule_mean, rule_deviation, REROUTED,
     "documents re-routed through orphan reassignment", "D")

for axes in (clusters_axes, documents_axes):
    for name, position in onsets:
        if position <= warmup_count or position >= max(documents_axis):
            continue
        axes.axvline(position, color=ONSET, linestyle=(0, (2, 3)), linewidth=1.1, zorder=1)
    axes.grid(axis="y", color="#d8d8d8", linewidth=0.6, zorder=0)
    axes.set_axisbelow(True)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)

# name the onsets once, along the top of the upper panel
top_limit = max(m + d for m, d in zip(dirty_mean, dirty_deviation)) * 1.16
clusters_axes.set_ylim(0, top_limit)
for name, position in onsets:
    if position <= warmup_count or position >= max(documents_axis):
        continue
    clusters_axes.annotate(f"{name} begins", xy=(position, top_limit),
                           xytext=(3, -11), textcoords="offset points",
                           fontsize=7.6, color=ONSET, rotation=90,
                           va="top", ha="left")

clusters_axes.set_ylabel("share of active base clusters (%)", fontsize=9)
clusters_axes.legend(fontsize=8, loc="upper right", frameon=False)
clusters_axes.set_title("What a maintenance cycle inspects, and what it changes", fontsize=10.5,
                        loc="left", pad=8)

documents_axes.set_ylabel("share of the live corpus (%)", fontsize=9)
documents_axes.set_xlabel("documents ingested at the cycle", fontsize=9)
documents_axes.legend(fontsize=8, loc="upper right", frameon=False)
documents_axes.set_ylim(bottom=0)
documents_axes.ticklabel_format(axis="x", style="plain")
documents_axes.set_xticks(documents_axis)
documents_axes.set_xticklabels([f"{int(v / 1000)}k" for v in documents_axis], fontsize=8)

# the contrast the panels exist to show, stated on the lower panel
worst = max(rule_mean)
documents_axes.annotate(f"peak {worst:.2f}% of the corpus",
                        xy=(documents_axis[rule_mean.index(worst)], worst),
                        xytext=(16, 14), textcoords="offset points", fontsize=8, color=REROUTED,
                        arrowprops=dict(arrowstyle="-", color=REROUTED, linewidth=0.8))

for axes in (clusters_axes, documents_axes):
    axes.tick_params(labelsize=8)

figure.align_ylabels((clusters_axes, documents_axes))
for extension in ("png", "pdf"):
    path = f"{output_base}.{extension}"
    figure.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}")
