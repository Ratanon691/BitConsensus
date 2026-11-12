"""Recompute the correlations Section 4.4 cites, from the churn analysis files.

Section 4.4 reports two pairs of Pearson correlations for the maintained and the unmaintained index:
super-less cluster count against self-miss, and self-miss against nDCG@10. This script derives them
from the saved run logs so the numbers in the draft are traceable rather than remembered.

A churn analysis file holds two usable samples, and they are NOT interchangeable:

  pre-cycle states  -- cycles[*].before, the probe taken immediately before each natural maintenance
                       cycle. The maintained run has 80 of these (two cycles per round over 40
                       rounds). The unmaintained run has NONE: maintenance never fires, so no cycle
                       is logged.
  round-end states  -- per_round[*], one probe at the end of every churn round, 40 in each run. This
                       is the only sample the two runs share, so it is the only basis on which their
                       correlations can be compared like for like.

Read-only: nothing is rebuilt and no RNG is touched.

usage:
  python -m scripts.verify_churn_correlations
  python -m scripts.verify_churn_correlations bench_tmp/churn_analysis_s0.json bench_tmp/churn_analysis_s0_nomaint.json
"""
import json
import os
import sys

DEFAULT_PATHS = ["bench_tmp/churn_analysis_s0.json",
                 "bench_tmp/churn_analysis_s0_nomaint.json"]

METRIC_PAIRS = [("super_less", "self_miss"),
                ("super_less", "ndcg"),
                ("self_miss", "ndcg"),
                ("base", "ndcg")]


def pearson(first_series, second_series):
    count = len(first_series)
    if count < 3:
        return None
    first_mean = sum(first_series) / count
    second_mean = sum(second_series) / count
    covariance = sum((a - first_mean) * (b - second_mean)
                     for a, b in zip(first_series, second_series))
    first_spread = sum((a - first_mean) ** 2 for a in first_series) ** 0.5
    second_spread = sum((b - second_mean) ** 2 for b in second_series) ** 0.5
    if first_spread == 0 or second_spread == 0:
        return "undefined"          # one series is constant -- no correlation exists
    return covariance / (first_spread * second_spread)


def collect(states, metric_name):
    values = []
    for state in states:
        if state is None:
            return None
        value = state.get(metric_name)
        if value is None:
            return None
        values.append(float(value))
    return values


def report(label, states):
    if not states:
        print(f"  {label}: no states in this file")
        return
    print(f"  {label}  (n = {len(states)})")
    for first_name, second_name in METRIC_PAIRS:
        first_series = collect(states, first_name)
        second_series = collect(states, second_name)
        if first_series is None or second_series is None:
            print(f"     {first_name:>11} vs {second_name:<10} : not recorded")
            continue
        result = pearson(first_series, second_series)
        if result == "undefined":
            constant = first_name if len(set(first_series)) == 1 else second_name
            print(f"     {first_name:>11} vs {second_name:<10} : undefined "
                  f"({constant} is constant at {sorted(set(first_series if constant == first_name else second_series))[0]:g})")
        elif result is None:
            print(f"     {first_name:>11} vs {second_name:<10} : too few states")
        else:
            print(f"     {first_name:>11} vs {second_name:<10} : {result:+.2f}")
    # the spread matters: a correlation on a near-constant series is not a finding
    super_less_series = collect(states, "super_less")
    if super_less_series:
        ordered = sorted(super_less_series)
        print(f"     super-less range {ordered[0]:g} to {ordered[-1]:g}, "
              f"mean {sum(super_less_series)/len(super_less_series):.1f}, "
              f"{len(set(super_less_series))} distinct values")


paths = [argument for argument in sys.argv[1:] if not argument.startswith("--")] or DEFAULT_PATHS
missing = [path for path in paths if not os.path.exists(path)]
if missing:
    raise SystemExit("missing: " + ", ".join(missing))

for path in paths:
    payload = json.load(open(path))
    config = payload.get("config", {})
    print(f"\n=== {path} ===")
    print(f"  seed {config.get('seed')}, maintenance "
          f"{'OFF' if config.get('no_maintenance') else 'ON'}, "
          f"{config.get('rounds')} rounds x {config.get('churn_k')} operations")

    pre_cycle_states = [entry.get("before") for entry in payload.get("cycles", [])]
    pre_cycle_states = [state for state in pre_cycle_states if state is not None]
    report("pre-cycle states (cycles[*].before)", pre_cycle_states)
    report("round-end states (per_round[*])", payload.get("per_round", []))

print("\nNote: compare the two runs ONLY on the round-end sample. The maintained run's pre-cycle")
print("sample has no counterpart in the unmaintained run, which logs no cycles at all.\n")
