"""
plot_drift_curve.py — render the thesis drift-curve figures from the self-contained
`drift_curve_data_s*.json` produced by drift_curve_script.py (its `plot` stage writes it).

This is the LOCAL renderer: it needs only that one downloaded file, not the bench_tmp/
intermediates that stay on JupyterHub. Iterate on styling/labels here without rerunning
the eval.

    python -m scripts.plot_drift_curve [path/to/drift_curve_data_s0.json]

Outputs (next to the json): <stem>_whole.pdf/.png and <stem>_perdomain.pdf/.png
"""
import sys, os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "drift_curve_data_s0.json"
STEM = os.path.splitext(SRC)[0]

data = json.load(open(SRC))
ckpts = data["x_docs"]; doms = data["domains"]; bounds = data["bounds"]; series = data["series"]
x = [c / 1000 for c in ckpts]                 # thousands of documents
dom_start = [b[0] / 1000 for b in bounds]

# Flat (exact) is the difficulty reference (green, dotted); BitConsensus warm red;
# graph baselines cool neutrals; the quantizer blue dashed.
STYLE = {
    "Flat (exact)":  dict(color="#27ae60", lw=1.6, marker="", ms=0, zorder=2, linestyle=":"),
    "BitConsensus":  dict(color="#c0392b", lw=2.4, marker="o", ms=3.5, zorder=5),
    "HNSW (float)":  dict(color="#2c3e50", lw=1.8, marker="s", ms=3.0, zorder=4),
    "HNSW (binary)": dict(color="#7f8c8d", lw=1.8, marker="^", ms=3.0, zorder=3),
    "IVF":           dict(color="#2980b9", lw=1.8, marker="D", ms=3.0, zorder=4, linestyle="--"),
}
ORDER = [a for a in ["Flat (exact)", "BitConsensus", "HNSW (float)", "HNSW (binary)", "IVF"]
         if a in series]   # tolerate JSONs produced before Flat was added
plt.rcParams.update({"font.size": 10})


def _domain_bands(ax):
    for b in dom_start[1:]:
        ax.axvline(b, color="0.6", linestyle=":", linewidth=1, zorder=1)
    y = ax.get_ylim()[1]
    left = ax.get_xlim()[0]              # the curve may start after warm-up, not at 0
    for e, name in enumerate(doms):
        ax.text(max(dom_start[e], left) + 0.6, y, name, va="top", ha="left", fontsize=8, color="0.45")


# ---- Figure 1: whole-corpus fair aggregate ----
fig, ax = plt.subplots(figsize=(7, 4.2))
for arm in ORDER:
    ax.plot(x, series[arm]["whole"], label=arm, **STYLE[arm])
ax.set_xlabel("Documents ingested (thousands)")
ax.set_ylabel("nDCG@10  (whole-corpus, fair aggregate)")
ax.set_title("Retrieval quality over the drift stream")
ax.grid(alpha=0.3)
ax.legend(frameon=False, ncol=2, loc="upper right")
_domain_bands(ax)
fig.tight_layout()
fig.savefig(f"{STEM}_whole.pdf"); fig.savefig(f"{STEM}_whole.png", dpi=200)
print(f"saved {STEM}_whole.pdf / .png")

# ---- Figure 2: per-domain subplots ----
fig2, axes = plt.subplots(1, len(doms), figsize=(4.2 * len(doms), 3.7), sharey=True)
if len(doms) == 1:
    axes = [axes]
for e, name in enumerate(doms):
    axc = axes[e]
    for arm in ORDER:
        y = [(row[e] if e < len(row) else None) for row in series[arm]["per_dom"]]
        xy = [(xi, yi) for xi, yi in zip(x, y) if yi is not None]
        if xy:
            axc.plot([p[0] for p in xy], [p[1] for p in xy], label=arm, **STYLE[arm])
    axc.set_title(f"queries: {name}")
    axc.set_xlabel("Documents ingested (thousands)")
    axc.grid(alpha=0.3)
axes[0].set_ylabel("nDCG@10  (per-domain, fair)")
axes[-1].legend(frameon=False, fontsize=8)
fig2.tight_layout()
fig2.savefig(f"{STEM}_perdomain.pdf"); fig2.savefig(f"{STEM}_perdomain.png", dpi=200)
print(f"saved {STEM}_perdomain.pdf / .png")
