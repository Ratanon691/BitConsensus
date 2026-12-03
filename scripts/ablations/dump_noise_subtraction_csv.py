"""
Print the noise-subtraction validation as compact CSV, for hosts without matplotlib.

The saved JSON carries five distance histograms over D+1 = 5121 buckets, which is far too much to
paste. Nearly all of it is empty: every distribution lives inside a band a few hundred bits wide
around D/2. This crops to the occupied range and bins it, so the whole figure's worth of data fits
in a screenful that can be copied out and rendered elsewhere.

usage:
  python -m scripts.ablations.dump_noise_subtraction_csv
  python -m scripts.ablations.dump_noise_subtraction_csv --in=noise_subtraction_validation.json --bins=80
"""
import json
import os
import sys

DEFAULT_BINS = 80


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


source = get_arg("--in", "noise_subtraction_validation.json")
bin_count = int(get_arg("--bins", str(DEFAULT_BINS)))
if not os.path.exists(source):
    raise SystemExit(f"missing {source} -- run scripts.ablations.validate_noise_subtraction_script first")

report = json.load(open(source))
dimensions = report["config"]["D"]

series = {}
curves = report.get("curves") or {}
for name in ("mixture", "noise_model", "signal_estimate"):
    if name in curves:
        series[name] = curves[name]
for label, body in report["notions"].items():
    if body.get("skipped"):
        continue
    short = label.split(" (")[0].lower()
    series[f"{short}_related"] = body["related_histogram"]
    series[f"{short}_unrelated"] = body["unrelated_histogram"]
if not series:
    raise SystemExit("no histograms in this file -- re-run the validation script to save them")

# crop to where anything is non-zero, across every series at once
low, high = dimensions, 0
for values in series.values():
    present = [index for index, value in enumerate(values) if value > 0]
    if present:
        low, high = min(low, present[0]), max(high, present[-1])
width = max((high - low) // bin_count, 1)

print("# noise subtraction validation — paste this whole block")
print(f"# data={report['config']['data']} n={report['config']['n']} "
      f"sample={report['config']['sample']} pairs={report['config']['pair_budget']} "
      f"seed={report['config']['seed']} D={dimensions}")
print(f"# sns_threshold={report['unsupervised_threshold']} noise_anchor={report['noise_anchor']} "
      f"mixture_mean={report['mixture_mean']}")
for label, body in report["notions"].items():
    if body.get("skipped"):
        print(f"# notion={label!r} SKIPPED "
              f"(related {body['related_pairs']}, unrelated {body['unrelated_pairs']})")
        continue
    print(f"# notion={label!r} overlap={body['overlap']} eer={body['supervised_eer_threshold']} "
          f"miss={body['eer_miss_rate']} false={body['eer_false_rate']} "
          f"delta_bits={body['difference_bits']} delta_rel={body['difference_relative']} "
          f"related_mean={body['related']['mean']} unrelated_mean={body['unrelated']['mean']}")
print(f"# binned over [{low}, {high}] at {width} bits per bin")

names = list(series)
print("distance," + ",".join(names))
for start in range(low, high + 1, width):
    stop = min(start + width, high + 1)
    centre = (start + stop - 1) // 2
    totals = [sum(series[name][start:stop]) for name in names]
    if any(totals):
        print(f"{centre}," + ",".join(str(value) for value in totals))
print("# end")
