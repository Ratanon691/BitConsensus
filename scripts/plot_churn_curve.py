"""
plot_churn_curve.py — render the churn (deletion-resilience) figure from a self-contained
`churn_curve_data_s*.json`: the churned index's per-round retrieval quality across the churn
stream, with the fresh-rebuild quality drawn as a horizontal reference line.

    python -m scripts.plot_churn_curve [path/to/churn_curve_data_s0.json]

Outputs (next to the json): <stem>.pdf / .png
"""
import sys, os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "churn_curve_data_s0.json"
STEM = os.path.splitext(SRC)[0]
d = json.load(open(SRC))

x = d["turnover"]                 # cumulative turnover (x base set)
y = d["churned_ndcg"]
fresh = d["fresh_ndcg"]

plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(figsize=(7.2, 4.2))

# Fresh rebuild = the reference the churned index is judged against.
ax.axhline(fresh, color="#2c3e50", linestyle="--", linewidth=1.7, zorder=2,
           label=f"Fresh rebuild on surviving docs ({fresh:.3f})")
# Churned index quality over the churn stream (per-round, natural maintenance cadence).
ax.plot(x, y, color="#c0392b", linewidth=2.0, marker="o", markersize=3.5, zorder=5,
        label="Churned index (never rebuilt)")

ax.set_xlabel("Cumulative turnover  (× base set)")
ax.set_ylabel("nDCG@10")
ax.set_title("Retrieval quality under sustained insert / delete churn")
ax.set_xlim(0, max(x))
ax.set_ylim(d.get("ylim", [0.50, 0.61]))
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="lower left")

fig.tight_layout()
fig.savefig(f"{STEM}.pdf")
fig.savefig(f"{STEM}.png", dpi=200)
print(f"saved {STEM}.pdf / .png")
