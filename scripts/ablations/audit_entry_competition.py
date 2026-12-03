"""
Does a super-less base cluster win a retrieval entry slot more often than its share of the entry
table would predict?

The claim this settles: Section 4.4 and 4.6.4 both explain degradation by saying super-less clusters
capture the K=3 entry slots. Two different effects can produce that, and they need separating:

  (a) COUNTING -- when 10 of 14 entries are super-less, ~3 x 10/14 = 2.1 slots go to them by
      arithmetic alone, whatever the centroids look like.
  (b) SHARPNESS -- a super-less entry is one base cluster, so its centroid is a tight consensus of
      a few hundred documents, while a supercluster centroid is a compression of hundreds of
      clusters and sits further from any individual query. If (b) is real, super-less entries win
      MORE than their share.

This measures the gap between the two. It loads a saved structure (no rebuild), ranks the entry
table by Hamming for a sample of queries -- each document's own vector, the same self-query probe the
self-miss metric uses -- and reports observed wins against the share-of-entries baseline. It also
reports how many documents sit behind each entry type, which is what makes a captured slot costly.

Read-only: nothing is mutated, and the build RNG is never touched.

usage:
  python -m scripts.ablations.audit_entry_competition bench_tmp/hier_t2/churn_structure_s0_base.pt
  python -m scripts.ablations.audit_entry_competition bench_tmp/exhaustive_control/drift_structure_s0_after_gaming.pt --k=3
  # compare two structures in one go:
  python -m scripts.ablations.audit_entry_competition a.pt b.pt
"""
import sys

import torch

from src.config import device
from src.utils.bitops import hamming_weight
from tools.manager_checkpoint import load_manager

SAMPLE = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--sample=")), "3000"))
K_OPEN = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--k=")), "3"))
SEED = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--seed=")), "42"))
paths = [a for a in sys.argv[1:] if not a.startswith("--")]
if not paths:
    raise SystemExit("give at least one saved structure (.pt)")


def audit(path):
    manager = load_manager(path, device=device)
    supercluster_ids = list(manager.top_down_map.keys())
    super_less_ids = list(manager.super_less_base_cluster)
    number_of_entries = len(supercluster_ids) + len(super_less_ids)
    if number_of_entries == 0:
        print(f"{path}: no entries"); return
    if not super_less_ids:
        print(f"\n=== {path} ===")
        print(f"  {len(supercluster_ids)} superclusters, 0 super-less -- nothing to compete, "
              f"this is a settled structure")
        return

    width = manager.global_packed_doc_matrix.shape[1]
    dtype = manager.global_packed_doc_matrix.dtype
    supercluster_centroids = (manager.packed_sup_centroid_matrix[
        torch.tensor(supercluster_ids, dtype=torch.int64, device=device)]
        if supercluster_ids else torch.empty((0, width), dtype=dtype, device=device))
    super_less_centroids = manager.packed_base_centroid_matrix[
        torch.tensor(super_less_ids, dtype=torch.int64, device=device)]
    entry_centroids = torch.cat([supercluster_centroids, super_less_centroids])
    is_super_less = torch.zeros(number_of_entries, dtype=torch.bool)
    is_super_less[len(supercluster_ids):] = True

    # documents reachable behind each entry -- what makes a captured slot expensive
    def documents_in(cluster_id):
        cluster = manager.base_cluster_list[cluster_id]
        return len(cluster.doc_ids_list) if cluster is not None else 0

    documents_per_supercluster = [sum(documents_in(child) for child in manager.top_down_map[s])
                                  for s in supercluster_ids]
    documents_per_super_less = [documents_in(b) for b in super_less_ids]

    # probe with each document's own vector: the same self-query the self-miss metric uses
    live_positions = [position for cluster_id in range(manager.max_base_cluster_idx)
                      if manager.base_cluster_list[cluster_id] is not None
                      for position in manager.base_cluster_list[cluster_id].doc_ids_list]
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    chosen = torch.randperm(len(live_positions), generator=generator)[:min(SAMPLE, len(live_positions))]
    probe_positions = torch.tensor([live_positions[i] for i in chosen.tolist()],
                                   dtype=torch.int64, device=device)

    # which entry is each document's HOME -- the supercluster over its primary base cluster, or its
    # own cluster when that cluster is super-less. A document is unreachable exactly when its home
    # entry loses every one of the K slots, so this generalises to any number of superclusters.
    entry_of_base = {}
    for entry_index, supercluster_id in enumerate(supercluster_ids):
        for child in manager.top_down_map[supercluster_id]:
            entry_of_base[child] = entry_index
    for offset, base_id in enumerate(super_less_ids):
        entry_of_base[base_id] = len(supercluster_ids) + offset
    home_entry_of_position = {}
    for cluster_id in range(manager.max_base_cluster_idx):
        cluster = manager.base_cluster_list[cluster_id]
        if cluster is None or cluster_id not in entry_of_base:
            continue
        for position in cluster.doc_ids_list:
            home_entry_of_position[position] = entry_of_base[cluster_id]

    super_less_wins = 0
    total_slots = 0
    nearest_is_super_less = 0
    home_opened = 0
    home_known = 0
    # split by the KIND of home entry: the claim under test is that the documents that go missing are
    # the ones behind a supercluster whose entry lost its slot, not the ones inside super-less clusters
    by_kind = {"supercluster": [0, 0], "super-less": [0, 0]}   # [opened, total]
    for start in range(0, probe_positions.shape[0], 256):
        block_positions = probe_positions[start:start + 256]
        block = manager.global_packed_doc_matrix[block_positions]
        distance = hamming_weight(torch.bitwise_xor(block.unsqueeze(1), entry_centroids.unsqueeze(0)))
        opened = torch.topk(distance, min(K_OPEN, number_of_entries), largest=False).indices
        flags = is_super_less.to(device)[opened]
        super_less_wins += int(flags.sum())
        total_slots += flags.numel()
        nearest_is_super_less += int(flags[:, 0].sum())
        opened_rows = opened.tolist()
        for row, position in enumerate(block_positions.tolist()):
            home = home_entry_of_position.get(position)
            if home is None:
                continue
            home_known += 1
            was_opened = home in opened_rows[row]
            home_opened += was_opened
            kind = "super-less" if home >= len(supercluster_ids) else "supercluster"
            by_kind[kind][0] += was_opened
            by_kind[kind][1] += 1

    probes = probe_positions.shape[0]
    share_of_entries = len(super_less_ids) / number_of_entries
    observed_share = super_less_wins / max(total_slots, 1)

    print(f"\n=== {path} ===")
    print(f"  entries: {len(supercluster_ids)} superclusters + {len(super_less_ids)} super-less "
          f"= {number_of_entries}; K={K_OPEN}; {probes} self-query probes")
    print(f"  documents behind an entry: supercluster median "
          f"{sorted(documents_per_supercluster)[len(documents_per_supercluster)//2]}, "
          f"super-less median {sorted(documents_per_super_less)[len(documents_per_super_less)//2]}")
    print(f"  super-less share of the entry table : {share_of_entries:6.1%}   <- the counting baseline")
    print(f"  super-less share of slots WON       : {observed_share:6.1%}")
    print(f"  ratio (won / expected by count)     : {observed_share/max(share_of_entries,1e-9):6.2f}x")
    print(f"  probes whose NEAREST entry is super-less: {nearest_is_super_less/max(probes,1):.1%}")
    reachable = home_opened / max(home_known, 1)
    print(f"  probes whose HOME entry won a slot  : {reachable:6.1%}   ({home_known} probes placed)")
    for kind in ("supercluster", "super-less"):
        opened, total = by_kind[kind]
        if total:
            print(f"     of those whose home is a {kind:<12}: {opened/total:6.1%} reached "
                  f"({total} probes, {total/max(home_known,1):.1%} of the sample)")
    print(f"  => PRIMARY-ONLY unreachable (home entry never opened): {1 - reachable:6.1%}")
    print(f"     This is an UPPER bound on the SOFT self-miss, not a floor: a document whose home")
    print(f"     entry loses can still be reached through a cluster holding it as a SECONDARY.")
    print(f"     Compare against the soft self-miss measured for this structure -- the gap is what")
    print(f"     secondary assignment recovers.")
    if observed_share > share_of_entries * 1.10:
        print("  -> super-less entries win MORE than their number predicts: a sharpness bias is real")
    elif observed_share < share_of_entries * 0.90:
        print("  -> super-less entries win LESS than their number predicts: no sharpness bias")
    else:
        print("  -> wins track the entry count: the damage is the COUNTING effect, "
              "not centroid sharpness. Do not claim sharpness.")


for path in paths:
    audit(path)
print()
