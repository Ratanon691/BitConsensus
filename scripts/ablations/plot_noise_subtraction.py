"""
Figure for Section 3.4.1: Symmetric Noise Subtraction, and where its threshold lands.

Three panels on a shared axis. The top panel shows the method operating on data it has no labels
for; the lower two show, after the fact, what the labels would have said.

  top     -- the unlabelled mixture the method actually sees, the noise curve reconstructed by
             mirroring the right tail across the D/2 anchor, and the signal recovered by subtracting
             one from the other. This is the derivation in Section 3.4.1 made visible.
  middle  -- the coarse notion: same-subforum pairs against cross-subforum pairs, with the
             supervised equal-error threshold marked. This is the relatedness the warm-up threshold
             actually governs, and the panel where the heavy overlap is visible.
  bottom  -- the strict notion: pairs co-relevant to the same query against random pairs. Near
             paraphrases, so the distributions separate cleanly.

The Symmetric Noise Subtraction threshold is drawn in every panel at the same position, because it
is one threshold derived once without labels. Its landing between the two supervised references is
the point of the figure: stricter than topical similarity, looser than near-duplication.

Reads either the JSON the validation script saves, or the pasted CSV that
scripts.ablations.dump_noise_subtraction_csv prints -- so the run can happen on a host without matplotlib and
the figure can be produced somewhere else.

usage:
  python -m scripts.ablations.plot_noise_subtraction
  python -m scripts.ablations.plot_noise_subtraction --in=sns_dump.csv --out=sns_validation
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RELATED_COLOUR = "#c0392b"
UNRELATED_COLOUR = "#2980b9"
SNS_COLOUR = "#8e44ad"
EER_COLOUR = "#2c3e50"
MIXTURE_COLOUR = "#7f8c8d"


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


source = get_arg("--in", "noise_subtraction_validation.json")
output_stem = get_arg("--out", "sns_validation")
# the derivation panel is opt-in: the thesis figure shows only where the threshold lands
show_method = get_arg("--method", "0") not in ("0", "off", "false")
if not os.path.exists(source):
    raise SystemExit(f"missing {source} -- run the validation script, or paste its CSV dump here")


def load_json(path):
    report = json.load(open(path))
    dimensions = report["config"]["D"]
    x_values = list(range(dimensions + 1))
    curves = report.get("curves") or {}
    notions = []
    for label, body in report["notions"].items():
        if body.get("skipped"):
            continue
        notions.append({"label": label, "overlap": body["overlap"],
                        "eer": body["supervised_eer_threshold"],
                        "delta_bits": body["difference_bits"],
                        "delta_rel": body["difference_relative"],
                        "related": body["related_histogram"],
                        "unrelated": body["unrelated_histogram"]})
    return {"x": x_values, "curves": curves, "notions": notions,
            "sns": report["unsupervised_threshold"], "anchor": report["noise_anchor"]}


def load_csv(path):
    """Parse the pasted dump: metadata in leading '#' comments, then one binned table."""
    header, rows, columns = {}, [], None
    notions_meta = []
    for line in open(path):
        line = line.strip()
        if not line or line == "# end":
            continue
        if line.startswith("#"):
            if "notion=" in line:
                if "SKIPPED" in line:
                    continue
                entry = {"label": re.search(r"notion='([^']*)'", line).group(1)}
                for key in ("overlap", "eer", "delta_bits", "delta_rel"):
                    found = re.search(rf"\b{key}=([-\d.]+)", line)
                    if found:
                        entry[key] = (int(found.group(1)) if key in ("eer", "delta_bits")
                                      else float(found.group(1)))
                notions_meta.append(entry)
            else:
                for key, value in re.findall(r"(\w+)=([-\d.]+)", line):
                    header[key] = float(value) if "." in value else int(value)
            continue
        if columns is None:
            columns = line.split(",")
            continue
        rows.append([int(float(value)) for value in line.split(",")])

    if columns is None or not rows:
        raise SystemExit(f"{path} has no data table -- did the whole block get pasted?")
    column_of = {name: index for index, name in enumerate(columns)}
    x_values = [row[column_of["distance"]] for row in rows]

    def column(name):
        return [row[column_of[name]] for row in rows] if name in column_of else None

    curves = {name: column(name) for name in ("mixture", "noise_model", "signal_estimate")
              if column(name) is not None}
    notions = []
    for entry in notions_meta:
        short = entry["label"].split(" (")[0].lower()
        related, unrelated = column(f"{short}_related"), column(f"{short}_unrelated")
        if related and unrelated:
            notions.append({**entry, "related": related, "unrelated": unrelated})
    return {"x": x_values, "curves": curves, "notions": notions,
            "sns": int(header["sns_threshold"]), "anchor": int(header["noise_anchor"])}


data = load_csv(source) if source.lower().endswith(".csv") else load_json(source)
x_values, curves, notions = data["x"], data["curves"], data["notions"]
sns_threshold, anchor = data["sns"], data["anchor"]
if not notions and not curves:
    raise SystemExit("nothing to plot")


def trim(*series, tail=0.005):
    """
    Crop the shared x-range to where the mass actually is.

    Cropping at the first non-zero bucket would be dominated by two artefacts: the self-pairs on the
    matrix diagonal, which sit at distance 0 and are a property of counting every ordered pair, and
    the handful of near-identical judged documents far out in the left tail. Both are real but
    neither is what the figure is about, and keeping them squashes the region that matters into a
    third of the axis. Discarding a thousandth of the mass from each end removes them without
    hand-picking a cutoff.
    """
    low, high = x_values[-1], x_values[0]
    for values in series:
        total = sum(values)
        if total <= 0:
            continue
        running, first, last = 0, x_values[0], x_values[-1]
        for index, value in enumerate(values):
            running += value
            if running >= total * tail:
                first = x_values[index]
                break
        running = 0
        for index in range(len(values) - 1, -1, -1):
            running += values[index]
            if running >= total * tail:
                last = x_values[index]
                break
        low, high = min(low, first), max(high, last)
    pad = max((high - low) // 20, 10)
    return low - pad, high + pad


curves = curves if show_method else {}
panels = (1 if curves else 0) + len(notions)
figure, axes = plt.subplots(panels, 1, figsize=(8, 2.5 * panels + 0.8), sharex=True)
axes = list(axes) if panels > 1 else [axes]
ranges = []

if curves:
    method_axes = axes.pop(0)
    method_axes.fill_between(x_values, curves["mixture"], color=MIXTURE_COLOUR, alpha=0.30,
                             linewidth=0, label="observed mixture (unlabelled)")
    method_axes.plot(x_values, curves["noise_model"], color=UNRELATED_COLOUR, linewidth=1.6,
                     linestyle="--", label="noise model, mirrored about D/2")
    method_axes.fill_between(x_values, curves["signal_estimate"], color=RELATED_COLOUR, alpha=0.55,
                             linewidth=0, label="recovered signal (mixture − noise)")
    method_axes.set_ylabel("pairs")
    method_axes.set_title("Symmetric Noise Subtraction: the method, and where its threshold lands")
    method_axes.legend(frameon=False, fontsize=7.5, loc="upper left")
    method_axes.grid(alpha=0.3)
    ranges.append(trim(curves["mixture"], curves["signal_estimate"]))

for panel_axes, notion in zip(axes, notions):
    panel_axes.fill_between(x_values, notion["related"], color=RELATED_COLOUR, alpha=0.55,
                            linewidth=0, label="related pairs")
    panel_axes.fill_between(x_values, notion["unrelated"], color=UNRELATED_COLOUR, alpha=0.45,
                            linewidth=0, label="unrelated pairs")
    eer = notion["eer"]
    panel_axes.axvline(eer, color=EER_COLOUR, linestyle="--", linewidth=1.6, zorder=4)
    panel_axes.annotate(f"supervised EER {eer}", xy=(eer, panel_axes.get_ylim()[1] * 0.62),
                        xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                        fontsize=7.5, color=EER_COLOUR)
    # the gap between the unsupervised threshold and the supervised reference, made visible
    if "delta_bits" in notion:
        left, right = sorted((sns_threshold, eer))
        top = panel_axes.get_ylim()[1]
        panel_axes.axvspan(left, right, color=SNS_COLOUR, alpha=0.10, zorder=1)
        panel_axes.annotate("", xy=(left, top * 0.34), xytext=(right, top * 0.34), zorder=6,
                            arrowprops=dict(arrowstyle="<->", color=SNS_COLOUR, linewidth=1.3))
        panel_axes.text((left + right) / 2, top * 0.40,
                        f"{notion['delta_bits']:+d} bits ({notion['delta_rel']:.1%})", zorder=7,
                        ha="center", va="bottom", fontsize=8, color=SNS_COLOUR, fontweight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92,
                                  boxstyle="round,pad=0.22"))
    panel_axes.set_ylabel(f"{notion['label'].split(' (')[0]}\npairs")
    panel_axes.legend(frameon=False, fontsize=7.5, loc="upper left")
    panel_axes.grid(alpha=0.3)
    panel_axes.text(0.99, 0.06, f"overlap {notion['overlap']:.0%}", transform=panel_axes.transAxes,
                    ha="right", va="bottom", fontsize=8, color="#555555")
    ranges.append(trim(notion["related"], notion["unrelated"]))

# one threshold, derived once without labels -- drawn identically in every panel
for panel_axes in figure.axes:
    panel_axes.axvline(anchor, color="#999999", linestyle=":", linewidth=1.1, zorder=2)
    panel_axes.axvline(sns_threshold, color=SNS_COLOUR, linewidth=2.0, zorder=5)

figure.axes[0].annotate(f"D/2 = {anchor}", xy=(anchor, figure.axes[0].get_ylim()[1]),
                        xytext=(3, -3), textcoords="offset points", va="top", ha="left",
                        fontsize=7.5, color="#777777")
figure.axes[0].annotate(f"Symmetric Noise Subtraction {sns_threshold}",
                        xy=(sns_threshold, figure.axes[0].get_ylim()[1] * 0.80), xytext=(-6, 0),
                        textcoords="offset points", va="center", ha="right", fontsize=8.5,
                        color=SNS_COLOUR, fontweight="bold")

figure.axes[-1].set_xlim(min(start for start, _ in ranges), max(end for _, end in ranges))
figure.axes[-1].set_xlabel("Pairwise Hamming distance (bits)")

figure.tight_layout()
figure.savefig(f"{output_stem}.pdf")
figure.savefig(f"{output_stem}.png", dpi=200)
print(f"saved {output_stem}.pdf / {output_stem}.png")
