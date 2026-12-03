"""
Print the drift mask ablation results as one compact CSV, so the curves can be moved between machines
by copying text rather than files.

usage:
  python -m scripts.ablations.dump_mask_drift_csv              # scan budget 5000
  python -m scripts.ablations.dump_mask_drift_csv --budget=1000
"""
import glob
import json
import sys

budget = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--budget=")), "5000")


def fmt(value, places=4):
    return "" if value is None else round(value, places)


print(f"# scan budget {budget}")
print("arm,seed,present,domain_end,whole_ndcg,newest_ndcg,self_miss_pct,nn10_recall,"
      "clusters,supers,super_less,spawn_rate_per_1000,largest")
for path in sorted(glob.glob("bench_tmp/ablation_mask_drift_*.json")):
    payload = json.load(open(path))
    for row in payload["checkpoints"]:
        per_domain = row["per_domain"][budget]
        newest = per_domain[-1] if per_domain else None            # the domain currently arriving
        neighbours = row["neighbour_recall"][budget] if row.get("neighbour_recall") else None
        print(f"{payload['arm']},{payload['seed']},{row['present']},{row.get('domain_end') or ''},"
              f"{fmt(row['whole'][budget])},{fmt(newest)},"
              f"{round(row['self_miss'][budget] * 100, 2)},{fmt(neighbours)},"
              f"{row['base_clusters']},{row['superclusters']},{row['super_less']},"
              f"{fmt(row.get('spawn_rate_per_1000'), 2)},{row['largest']}")
