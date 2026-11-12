"""Terminal inspector for Manager state (external dev tool — does not touch src/).

Works on checkpoints written by tools.manager_checkpoint:

    .venv/bin/python -m tools.inspect_state checkpoints/warmup_4k.pt
    .venv/bin/python -m tools.inspect_state ckpt.pt --labels dataset/AG_news/AG_news.json
    .venv/bin/python -m tools.inspect_state ckpt.pt --cluster 5      # per-cluster deep dive
    .venv/bin/python -m tools.inspect_state before.pt --diff after.pt

Every render function also takes a live Manager, so inside a script you can:

    from tools.inspect_state import full_report
    full_report(manager, labels=test_label)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from src.config import D, Z
from src.utils.NBC_health_func import batch_aggregated_health_cal
from src.utils.bitops import batch_unpacking_bits, single_unpacking_bits
from src.utils.distance_func import DCDD_abs


# ---------- helpers ----------

def _num(x):
    """None-safe float for values that may be python numbers or 0-dim tensors."""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.item()
    return float(x)


def _fmt(x, spec=".4f"):
    return "-" if x is None else format(_num(x), spec)


def active_base_ids(manager) -> list[int]:
    return [
        cid for cid in range(manager.max_base_cluster_idx)
        if manager.base_cluster_list[cid] is not None
        and cid not in manager.free_base_idx
        and int(manager.base_doc_count_tensor[cid]) > 0
    ]


def fresh_health(manager, ids: list[int]):
    """Recompute aggregated health from accumulators (stored values can be stale)."""
    if not ids:
        return torch.zeros(0)
    idx = torch.tensor(ids, dtype=torch.long, device=manager.device)
    H, _, _ = batch_aggregated_health_cal(
        manager.base_accumulator_matrix[idx],
        manager.base_doc_count_tensor[idx],
        Z, D,
    )
    return H


def label_rows(manager, labels, ids):
    """Per-cluster (purity, dominant_label) keyed by cluster id."""
    out = {}
    for cid in ids:
        counts = Counter(labels[i] for i in manager.base_cluster_list[cid].doc_ids_list)
        size = sum(counts.values())
        dom, dom_n = counts.most_common(1)[0]
        out[cid] = (dom_n / size, dom)
    return out


def hist_lines(values, bins=10, width=36):
    """Unicode bar histogram over a list of floats."""
    if not values:
        return ["(empty)"]
    lo, hi = min(values), max(values)
    if hi == lo:
        return [f"{lo:.4f} x{len(values)}"]
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        counts[min(int((v - lo) / step), bins - 1)] += 1
    peak = max(counts)
    lines = []
    for b, c in enumerate(counts):
        bar = "█" * max(1 if c else 0, round(c / peak * width))
        lines.append(f"{lo + b * step:8.4f}–{lo + (b + 1) * step:<8.4f} {bar} {c}")
    return lines


# ---------- report sections ----------

def constants_panel(console, manager, meta=None):
    lines = []
    if meta:
        lines.append(f"[dim]saved {meta['saved_at']}  device {meta['device']}  torch {meta['torch_version']}[/]")
        if meta.get("note"):
            lines.append(f"[dim]note: {meta['note']}[/]")
    lines.append(
        f"docs {manager.global_doc_count}   epoch_threshold {manager.epoch_threshold}   "
        f"doc_insertion {manager.doc_insertion}"
    )
    lines.append(
        f"M {_fmt(manager.M)}   epsilon {_fmt(manager.epsilon)}   sd_ref {_fmt(manager.sd_ref)}   "
        f"health_floor {_fmt(manager.health_floor)}"
    )
    nl, nsp, nst = _num(manager.Nlimit), _num(manager.Nsplit), _num(manager.Nstable)
    lines.append(
        f"Nstable {'-' if nst is None else int(nst)}   Nsplit {'-' if nsp is None else int(nsp)}   "
        f"Nlimit {'-' if nl is None else int(nl)}   "
        f"init_base_threshold {_fmt(manager.init_base_threshold, '.1f')}   "
        f"init_sup_threshold {_fmt(manager.init_sup_threshold, '.1f')}"
    )
    console.print(Panel("\n".join(lines), title="Manager constants", expand=False))


def overview_metrics(manager) -> dict:
    ids = active_base_ids(manager)
    cnt = manager.base_doc_count_tensor
    sizes = [int(cnt[c]) for c in ids]
    H = fresh_health(manager, ids)
    mature = int(sum(bool(manager.base_maturity_status_tensor[c]) for c in ids))
    return {
        "Docs ingested": manager.global_doc_count,
        "Active base clusters": len(ids),
        "Base HWM": manager.max_base_cluster_idx,
        "Active superclusters": manager.max_supercluster_idx - len(manager.free_sup_idx),
        "Mature clusters": mature,
        "Singletons": sizes.count(1),
        "Largest cluster": max(sizes) if sizes else 0,
        "Mature queue": len(manager.dirty_mature_queue),
        "Learning queue": len(manager.dirty_learning_queue),
        "Free base slots": len(manager.free_base_idx),
        "Free super slots": len(manager.free_sup_idx),
        "Orphan docs": len(manager.orphan_doc),
        "Health mean (fresh)": H.mean().item() if len(H) else float("nan"),
        "Health min (fresh)": H.min().item() if len(H) else float("nan"),
        "Health max (fresh)": H.max().item() if len(H) else float("nan"),
    }


def overview_table(console, manager):
    t = Table(title="State overview", show_header=False)
    for k, v in overview_metrics(manager).items():
        t.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(t)


def hierarchy_tree(console, manager, max_children=25):
    ids = set(active_base_ids(manager))
    root = Tree(f"[bold]{len(manager.top_down_map)} superclusters[/]")
    for sup_id in sorted(manager.top_down_map):
        children = [c for c in manager.top_down_map[sup_id] if c in ids]
        branch = root.add(f"super {sup_id}  ({len(children)} children)")
        for cid in sorted(children, key=lambda c: -int(manager.base_doc_count_tensor[c]))[:max_children]:
            size = int(manager.base_doc_count_tensor[cid])
            h = manager.base_aggregated_health_tensor[cid].item()
            mat = "M" if manager.base_maturity_status_tensor[cid] else "L"
            branch.add(f"base {cid:<4} [{mat}] size {size:<5} H {h:.3f}")
        if len(children) > max_children:
            branch.add(f"[dim]… +{len(children) - max_children} more[/]")
    console.print(root)


def cluster_table(console, manager, labels=None, top=30):
    ids = active_base_ids(manager)
    H_fresh = {cid: h.item() for cid, h in zip(ids, fresh_health(manager, ids))}
    purity = label_rows(manager, labels, ids) if labels else {}

    t = Table(title=f"Base clusters (largest first, top {top})")
    for col in ["id", "sup", "size", "mat", "H(st)", "H(fr)", "SD", "SS", "T_asn", "T_rtv"]:
        t.add_column(col, justify="right")
    if labels:
        t.add_column("pur", justify="right")
        t.add_column("dom")

    for cid in sorted(ids, key=lambda c: -int(manager.base_doc_count_tensor[c]))[:top]:
        sd = manager.base_mask_matrix[cid].sum().item() / D
        row = [
            str(cid),
            str(manager.bottom_up_map.get(cid, "-")),
            str(int(manager.base_doc_count_tensor[cid])),
            "M" if manager.base_maturity_status_tensor[cid] else "L",
            f"{manager.base_aggregated_health_tensor[cid].item():.3f}",
            f"{H_fresh[cid]:.3f}",
            f"{sd:.3f}",
            f"{manager.base_semantic_strength_tensor[cid].item():.3f}",
            f"{manager.base_cluster_assignment_threshold_tensor[cid].item():.3f}",
            f"{manager.base_cluster_retrieval_threshold_tensor[cid].item():.3f}",
        ]
        if labels:
            p, dom = purity[cid]
            row += [f"{p:.2f}", dom]
        t.add_row(*row)
    console.print(t)
    if labels:
        total = sum(int(manager.base_doc_count_tensor[c]) for c in ids)
        dominant = sum(purity[c][0] * int(manager.base_doc_count_tensor[c]) for c in ids)
        console.print(f"Overall purity: [bold]{dominant / total:.3f}[/] over {total} assigned docs\n")


def distributions(console, manager):
    ids = active_base_ids(manager)
    sizes = [float(manager.base_doc_count_tensor[c]) for c in ids]
    H = [h.item() for h in fresh_health(manager, ids)]
    console.print(Panel("\n".join(hist_lines(sizes)), title="Cluster size distribution", expand=False))
    console.print(Panel("\n".join(hist_lines(H)), title="Fresh health distribution", expand=False))


def cluster_deep_dive(console, manager, cid, labels=None):
    shell = manager.base_cluster_list[cid] if cid < manager.max_base_cluster_idx else None
    if shell is None or cid in manager.free_base_idx:
        console.print(f"[red]cluster {cid} is not active[/]")
        return
    doc_ids = shell.doc_ids_list
    idx = torch.tensor(doc_ids, dtype=torch.long, device=manager.device)
    docs = batch_unpacking_bits(manager.global_packed_doc_matrix[idx])
    centroid = single_unpacking_bits(manager.packed_base_centroid_matrix[cid])
    mask = manager.base_mask_matrix[cid]

    raw = (torch.bitwise_xor(docs, centroid).sum(dim=1).float() / D)
    t_assign = manager.base_cluster_assignment_threshold_tensor[cid].item()
    t_retrieve = manager.base_cluster_retrieval_threshold_tensor[cid].item()

    lines = [
        f"parent super {manager.bottom_up_map.get(cid, '-')}   size {len(doc_ids)}   "
        f"{'mature' if manager.base_maturity_status_tensor[cid] else 'learning'}",
        f"H stored {manager.base_aggregated_health_tensor[cid].item():.4f}   "
        f"SD {mask.sum().item() / D:.4f}   SS {manager.base_semantic_strength_tensor[cid].item():.4f}",
        f"T_assign {t_assign:.4f}   T_retrieve {t_retrieve:.4f}",
        "",
        f"raw Hamming (normalized) of members to own centroid:  "
        f"min {raw.min().item():.4f}  mean {raw.mean().item():.4f}  max {raw.max().item():.4f}",
    ]
    if manager.sd_ref is not None:
        scores = DCDD_abs(manager, docs, centroid, mask)
        pass_assign = (scores <= t_assign).float().mean().item()
        pass_retrieve = (scores <= t_retrieve).float().mean().item()
        lines += [
            f"DCDD_abs of members vs own centroid:                  "
            f"min {scores.min().item():.4f}  mean {scores.mean().item():.4f}  max {scores.max().item():.4f}",
            f"members that would pass their own gate:  T_assign {pass_assign:.0%}   T_retrieve {pass_retrieve:.0%}",
            "",
            "DCDD_abs distribution:",
            *hist_lines([s.item() for s in scores]),
        ]
    else:
        lines += ["", "(sd_ref not set — DCDD_abs unavailable, showing raw distances only)",
                  *hist_lines([r.item() for r in raw])]
    if labels:
        counts = Counter(labels[i] for i in doc_ids)
        lines += ["", "labels: " + "  ".join(f"{k}:{v}" for k, v in counts.most_common())]
    console.print(Panel("\n".join(lines), title=f"Base cluster {cid}", expand=False))


def diff_report(console, m_before, m_after, name_a="before", name_b="after"):
    a, b = overview_metrics(m_before), overview_metrics(m_after)
    t = Table(title=f"Diff: {name_a} → {name_b}")
    t.add_column("metric")
    t.add_column(name_a, justify="right")
    t.add_column(name_b, justify="right")
    t.add_column("delta", justify="right")
    for k in a:
        if isinstance(a[k], float):
            t.add_row(k, f"{a[k]:.4f}", f"{b[k]:.4f}", f"{b[k] - a[k]:+.4f}")
        else:
            t.add_row(k, str(a[k]), str(b[k]), f"{b[k] - a[k]:+d}")
    console.print(t)

    ids_a, ids_b = set(active_base_ids(m_before)), set(active_base_ids(m_after))
    born, died = sorted(ids_b - ids_a), sorted(ids_a - ids_b)
    console.print(f"clusters born: {born or 'none'}")
    console.print(f"clusters dissolved: {died or 'none'}")
    movers = sorted(
        ((c, int(m_before.base_doc_count_tensor[c]), int(m_after.base_doc_count_tensor[c]))
         for c in ids_a & ids_b),
        key=lambda r: -abs(r[2] - r[1]),
    )[:10]
    if movers:
        mt = Table(title="Biggest size movers (common clusters)")
        for col in ["id", name_a, name_b, "delta"]:
            mt.add_column(col, justify="right")
        for c, sa, sb in movers:
            mt.add_row(str(c), str(sa), str(sb), f"{sb - sa:+d}")
        console.print(mt)


def full_report(manager, labels=None, meta=None, top=30, console=None):
    console = console or Console()
    constants_panel(console, manager, meta)
    overview_table(console, manager)
    hierarchy_tree(console, manager)
    cluster_table(console, manager, labels=labels, top=top)
    distributions(console, manager)


# ---------- CLI ----------

def _load_labels(path):
    return [r["label_text"] for r in json.load(open(path))]


def main():
    p = argparse.ArgumentParser(description="Inspect a saved Manager checkpoint")
    p.add_argument("checkpoint", help="path to a .pt written by tools.manager_checkpoint")
    p.add_argument("--labels", help="dataset json with label_text per doc (indexed by doc_id)")
    p.add_argument("--cluster", type=int, help="deep dive into one base cluster")
    p.add_argument("--diff", help="second checkpoint: report deltas instead of full report")
    p.add_argument("--top", type=int, default=30, help="rows in the cluster table")
    args = p.parse_args()

    from tools.manager_checkpoint import load_manager, checkpoint_meta

    console = Console()
    manager = load_manager(args.checkpoint)
    labels = _load_labels(args.labels) if args.labels else None

    if args.diff:
        diff_report(console, manager, load_manager(args.diff),
                    name_a=args.checkpoint, name_b=args.diff)
    elif args.cluster is not None:
        constants_panel(console, manager, checkpoint_meta(args.checkpoint))
        cluster_deep_dive(console, manager, args.cluster, labels=labels)
    else:
        full_report(manager, labels=labels, meta=checkpoint_meta(args.checkpoint), top=args.top,
                    console=console)


if __name__ == "__main__":
    main()
