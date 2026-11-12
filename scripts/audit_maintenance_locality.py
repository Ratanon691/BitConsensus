"""
audit_maintenance_locality.py  --  is maintenance a LOCAL REPAIR or a GLOBAL RECONSTRUCTION?

WHAT QUESTION THIS ANSWERS
  The thesis claims BitConsensus keeps document placement correct "without ever reconstructing the
  index". That is an architectural assertion: no code path re-derives the partitioning and re-routes
  every document. This script turns it into a measurement by accounting, per natural maintenance
  cycle, for exactly how much of the structure the cycle inspects, modifies, and re-routes.

  The distinction the accounting has to preserve is INSPECTED vs MODIFIED. A cycle looks at every
  cluster that received a document -- which at a 5,000-insertion interval over ~800 clusters is
  almost all of them. That does not make it a rebuild. A rebuild is defined by REASSIGNMENT: running
  the assignment rule over the corpus again. So the script reports the two separately and never
  conflates them.

WHAT IT MEASURES, PER CYCLE

  1. THE DIRTY QUEUES, COUNTED       -- len(dirty_learning_queue), len(dirty_mature_queue), their
     NOT ASSUMED                        union, and that union as a fraction of active clusters. This
                                        is the honest number for "how much does a cycle inspect",
                                        replacing any arithmetic guess about arrival statistics.

  2. STRUCTURAL MODIFICATION         -- clusters created, destroyed, and (among survivors) changed in
                                        membership, each against the active cluster count. Attributed
                                        to the mechanism that did it: MU split, MH split, growth
                                        acceleration, absorption.

  3. PRIMARY RE-ROUTING              -- documents whose primary cluster changed, split into the two
                                        cases that are NOT the same claim:
                                          (a) re-routed through the assignment rule -- evicted to the
                                              orphan pool, then re-placed by doc_routing. This is the
                                              only figure that speaks to the rebuild claim.
                                          (b) reshuffled inside a split or a merge -- the document
                                              stayed in its own lineage; the cluster around it was
                                              restructured. Local surgery, not reassignment.

  4. CENTROID DISPLACEMENT           -- for clusters that survive a whole ingestion window, how many
     ACROSS AN INGESTION WINDOW         centroids move at all, and by how many bits when they do,
                                        measured between the close of one cycle and the opening of
                                        the next. The secondary-assignment scoping proposal rests on
                                        this premise being small; until now it was unmeasured.
                                        Displacement caused BY the cycle is reported separately, so
                                        ingestion drift and maintenance surgery do not get mixed.

  5. SECONDARY-SET CHURN             -- secondary_reassignment rewrites the secondary table for every
                                        document, every cycle. This counts how many documents'
                                        secondary sets actually CHANGE, which is the measure of how
                                        much of that global pass is wasted work.

HOW IT AVOIDS TOUCHING src/
  Nothing in src/ is modified. Structure is read from the Manager between cycles, and the maintenance
  primitives are wrapped in transparent pass-through counters installed on the module object
  (maintenance_func.MU_split and friends, live_ingestion.orphan_reassignment) -- each wrapper calls
  the real function and only records the orphan-pool delta around it. Cluster identity across cycles
  is tracked by object identity rather than by slot index, because free_base_idx recycles slots and a
  recycled slot is a different cluster.

BUILD PROTOCOL
  Identical to scripts/e33_redesign_eval_script.py, which produced the Chapter 4 static numbers:
  warm_up_pipeline on the first 40%, one maintenance_cycle, then the remainder streamed exactly as
  live_ingestion streams it -- doc_routing per document, and at the flat epoch_threshold from
  src/config.py a maintenance_cycle followed by secondary_reassignment. No forced settle and no
  end-of-build flush: the cycles measured are the ones production would run.

HOW TO RUN
  python -m scripts.audit_maintenance_locality \
      --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming \
      --n=100000 --seed=0 --out=maintenance_locality_s0.json

  local smoke test, no qrels needed:
  python -m scripts.audit_maintenance_locality --data=agnews --n=8000 --seed=0

SEEDING
  torch.manual_seed(seed) pins the engine's one unseeded source (the db-FPA anchor sampling inside
  derive_supercluster), so a whole build is reproducible from one seed.
"""
import sys
import json
import time
import torch

from src.config import D, device, epoch_threshold
from src.utils.bitops import hamming_weight


# ---------------------------------------------------------------- arguments
def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)

data_spec       = get_arg("--data", "cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming")
target_n        = int(get_arg("--n", "100000"))
seed            = int(get_arg("--seed", "0"))
warmup_fraction = float(get_arg("--warmup-fraction", "0.4"))
output_path     = get_arg("--out", f"maintenance_locality_s{get_arg('--seed', '0')}.json")

# SMOKE TESTS ONLY. The reported run must leave this alone so the cadence is the production one from
# src/config.py; a small corpus otherwise fires a single cycle and the between-cycle comparisons have
# nothing to compare against.
maintenance_interval = int(get_arg("--interval", str(epoch_threshold)))
if maintenance_interval != epoch_threshold:
    print(f"WARNING: maintenance interval overridden to {maintenance_interval} "
          f"(src/config.py epoch_threshold={epoch_threshold}). Smoke test only -- do not report these "
          f"numbers.", flush=True)


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def mean(values):
    return sum(values) / len(values) if values else 0.0


def percentile(sorted_values, fraction):
    if not sorted_values:
        return 0.0
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


# ---------------------------------------------------------------- data loading
def load_corpus(spec, n):
    """Only the corpus is needed here: this script counts structure, it does not score retrieval."""
    if spec == "agnews":
        packed = torch.load("dataset/AG_news/packed_10k.pt", weights_only=True)
        if isinstance(packed, dict):
            packed = packed.get("packed", next(iter(packed.values())))
        return packed[:n]

    if spec.startswith("cqa:"):
        directories = spec[4:].split(",")
        parts = [torch.load(f"{d}/packed_corpus.pt", weights_only=True) for d in directories]
        return torch.cat(parts)[:n]

    raise SystemExit(f"unknown --data={spec} (use agnews or cqa:dir1,dir2,...)")


# ---------------------------------------------------------------- structure snapshots
class ClusterIdentityRegistry:
    """Stable serial numbers for cluster OBJECTS.

    Slot indices are recycled through manager.free_base_idx, so slot 41 before a cycle and slot 41
    after it may be two unrelated clusters. BaseCluster is a slots dataclass and cannot carry a tag,
    so the object's own id() is the key -- and every object seen is kept alive in a list, because a
    collected object's id() may be handed to a later allocation.
    """

    def __init__(self):
        self.serial_by_object_id = {}
        self.objects_kept_alive = []

    def serial_of(self, cluster):
        key = id(cluster)
        serial = self.serial_by_object_id.get(key)
        if serial is None:
            serial = len(self.serial_by_object_id)
            self.serial_by_object_id[key] = serial
            self.objects_kept_alive.append(cluster)
        return serial


def active_slots(manager):
    return [slot for slot in range(manager.max_base_cluster_idx)
            if manager.base_cluster_list[slot] is not None
            and int(manager.base_doc_count_tensor[slot]) > 0]


def take_snapshot(manager, registry):
    """Everything about the structure that a later comparison needs, keyed by cluster serial."""
    slots = active_slots(manager)
    serials = []
    document_members_by_serial = {}
    primary_serial_by_document = {}

    for slot in slots:
        cluster = manager.base_cluster_list[slot]
        serial = registry.serial_of(cluster)
        serials.append(serial)
        member_documents = frozenset(cluster.doc_ids_list)
        document_members_by_serial[serial] = member_documents
        for document_id in member_documents:
            primary_serial_by_document[document_id] = serial

    slot_index_tensor = torch.tensor(slots, dtype=torch.int64, device=manager.device)
    centroid_matrix = manager.packed_base_centroid_matrix[slot_index_tensor].clone()
    row_by_serial = {serial: row for row, serial in enumerate(serials)}

    return {
        "serials": serials,
        "row_by_serial": row_by_serial,
        "centroid_matrix": centroid_matrix,
        "document_members_by_serial": document_members_by_serial,
        "primary_serial_by_document": primary_serial_by_document,
        "active_cluster_count": len(slots),
        "live_document_count": len(primary_serial_by_document),
    }


def compare_centroids(earlier_snapshot, later_snapshot):
    """Hamming displacement of every centroid that survives from one snapshot to the other."""
    shared_serials = [s for s in later_snapshot["serials"] if s in earlier_snapshot["row_by_serial"]]
    if not shared_serials:
        return {"clusters_compared": 0, "clusters_displaced": 0, "displaced_fraction": 0.0,
                "displacement_mean_bits": 0.0, "displacement_median_bits": 0.0,
                "displacement_p90_bits": 0.0, "displacement_max_bits": 0,
                "displacement_mean_bits_over_displaced": 0.0}

    earlier_rows = torch.tensor([earlier_snapshot["row_by_serial"][s] for s in shared_serials],
                               dtype=torch.int64, device=earlier_snapshot["centroid_matrix"].device)
    later_rows = torch.tensor([later_snapshot["row_by_serial"][s] for s in shared_serials],
                              dtype=torch.int64, device=later_snapshot["centroid_matrix"].device)

    difference = torch.bitwise_xor(earlier_snapshot["centroid_matrix"][earlier_rows],
                                  later_snapshot["centroid_matrix"][later_rows])
    # Bit counts are small exact integers; keep them as ints (MPS has no float64 anyway).
    displacement_bits = hamming_weight(difference).cpu().tolist()
    displaced = [bits for bits in displacement_bits if bits > 0]
    ordered = sorted(displacement_bits)

    return {
        "clusters_compared": len(displacement_bits),
        "clusters_displaced": len(displaced),
        "displaced_fraction": len(displaced) / len(displacement_bits),
        "displacement_mean_bits": mean(displacement_bits),
        "displacement_median_bits": percentile(ordered, 0.5),
        "displacement_p90_bits": percentile(ordered, 0.9),
        "displacement_max_bits": int(max(displacement_bits)),
        "displacement_mean_bits_over_displaced": mean(displaced),
    }


def compare_structure(before_snapshot, after_snapshot, recorder):
    """Cluster-level change, and a per-document ledger of WHICH DECISION the cycle made about each.

    "Changed primary cluster" is too coarse to carry the rebuild claim, because three different things
    produce it and only one of them is a reassignment:

      scored by the assignment rule  -- evicted to the orphan pool, then put through doc_routing, which
                                        scores the document by DCDD against every candidate centroid.
                                        This is the rebuild operation, applied to individual documents.
      scored by a split bisection    -- the document's cluster was split, and the document was scored
                                        against two anchors drawn from that cluster's OWN members. A
                                        placement decision, but one whose blast radius is a single
                                        cluster; it never consults the rest of the index.
      relabelled without any scoring -- growth acceleration and absorption merge clusters by adding
                                        accumulators and concatenating member lists. The document's
                                        cluster identifier changes; nothing about the document is
                                        examined.
    """
    before_serials = set(before_snapshot["serials"])
    after_serials = set(after_snapshot["serials"])
    surviving = before_serials & after_serials

    membership_changed = sum(
        1 for serial in surviving
        if before_snapshot["document_members_by_serial"][serial]
        != after_snapshot["document_members_by_serial"][serial])

    before_primary = before_snapshot["primary_serial_by_document"]
    after_primary = after_snapshot["primary_serial_by_document"]
    documents_present_throughout = before_primary.keys() & after_primary.keys()

    changed_primary = {document_id for document_id in documents_present_throughout
                       if before_primary[document_id] != after_primary[document_id]}

    evicted = recorder.documents_evicted_to_orphan_pool
    scored_by_split = recorder.documents_scored_by_split_bisection - evicted
    relabelled_only = changed_primary - evicted - scored_by_split
    # An evicted document can be re-placed into a cluster that kept its identity, so the eviction set
    # is not a subset of changed_primary; both are reported so the two are never confused.
    evicted_and_returned_home = evicted - changed_primary

    live_documents = max(after_snapshot["live_document_count"], 1)
    # Denominator is the cluster count at the START of the cycle: "of the structure that existed,
    # how much did the cycle change". Using the post-cycle count would divide by a total the cycle
    # itself moved.
    active_clusters = max(before_snapshot["active_cluster_count"], 1)
    touched = len(after_serials - before_serials) + len(before_serials - after_serials) + membership_changed

    return {
        "active_clusters_before": before_snapshot["active_cluster_count"],
        "active_clusters_after": after_snapshot["active_cluster_count"],
        "clusters_created": len(after_serials - before_serials),
        "clusters_destroyed": len(before_serials - after_serials),
        "clusters_surviving": len(surviving),
        "clusters_membership_changed": membership_changed,
        "clusters_structurally_touched": touched,
        "clusters_structurally_touched_fraction": touched / active_clusters,
        "live_documents_after": after_snapshot["live_document_count"],
        "documents_evicted_to_orphan_pool": len(evicted),
        "documents_scored_by_assignment_rule": len(evicted),
        "documents_scored_by_assignment_rule_fraction": len(evicted) / live_documents,
        "documents_scored_by_split_bisection": len(scored_by_split),
        "documents_scored_by_split_bisection_fraction": len(scored_by_split) / live_documents,
        "documents_relabelled_without_scoring": len(relabelled_only),
        "documents_relabelled_without_scoring_fraction": len(relabelled_only) / live_documents,
        "documents_untouched": live_documents - len(evicted) - len(scored_by_split) - len(relabelled_only),
        "documents_untouched_fraction": (live_documents - len(evicted) - len(scored_by_split)
                                         - len(relabelled_only)) / live_documents,
        "documents_evicted_but_replaced_in_same_cluster": len(evicted_and_returned_home),
        "documents_primary_changed_total": len(changed_primary),
        "documents_primary_changed_total_fraction": len(changed_primary) / live_documents,
    }


# ---------------------------------------------------------------- transparent mechanism counters
class MechanismRecorder:
    """Pass-through wrappers that record what each maintenance primitive did, per cycle.

    maintenance_cycle resolves MU_split, MH_split, growth_acceleration and absorption from the
    maintenance_func module namespace, and imports orphan_reassignment from live_ingestion inside its
    own body, so replacing the module attributes intercepts every call without editing src/. Each
    wrapper calls the real function and records only what happened around it.

    Three things are recorded:
      * the orphan-pool delta per mechanism, which attributes every eviction to its cause;
      * the member set of every cluster a split actually committed on, which is the set of documents
        scored against split anchors;
      * the number of doc_routing calls, a hard count of how many times the assignment rule ran. In a
        global rebuild this would equal the corpus size.
    """

    def __init__(self, manager):
        self.manager = manager
        self.reset()
        self._original = {}

    def reset(self):
        self.counts = {"MU_split_calls": 0, "MH_split_calls": 0,
                       "MH_split_committed": 0, "growth_acceleration_candidate_pairs": 0,
                       "absorption_calls": 0, "assignment_rule_invocations": 0}
        self.orphans_by_mechanism = {"MU_split": 0, "MH_split": 0,
                                     "growth_acceleration": 0, "absorption": 0}
        self.documents_evicted_to_orphan_pool = set()
        self.documents_scored_by_split_bisection = set()
        self.largest_single_operation_documents = 0

    def _note_operation_size(self, member_count):
        self.largest_single_operation_documents = max(self.largest_single_operation_documents,
                                                     member_count)

    def install(self):
        import src.utils.maintenance_func as maintenance_module
        import src.utils.live_ingestion as ingestion_module

        self._original = {
            ("maintenance", "MU_split"): maintenance_module.MU_split,
            ("maintenance", "MH_split"): maintenance_module.MH_split,
            ("maintenance", "growth_acceleration"): maintenance_module.growth_acceleration,
            ("maintenance", "absorption"): maintenance_module.absorption,
            ("ingestion", "orphan_reassignment"): ingestion_module.orphan_reassignment,
            ("ingestion", "doc_routing"): ingestion_module.doc_routing,
        }

        def members_of(manager, cluster_id):
            cluster = manager.base_cluster_list[cluster_id]
            return list(cluster.doc_ids_list) if cluster is not None else []

        def wrap_split(real_function, mechanism_name, call_key, committed_key=None):
            """A split scores its own members against two anchors, so its members are 'scored'."""
            def wrapped(manager, cluster_id, *rest, **keywords):
                self.counts[call_key] += 1
                members_before = members_of(manager, cluster_id)
                orphans_before = set(manager.orphan_doc)
                result = real_function(manager, cluster_id, *rest, **keywords)
                new_orphans = set(manager.orphan_doc) - orphans_before
                self.orphans_by_mechanism[mechanism_name] += len(new_orphans)
                self.documents_evicted_to_orphan_pool |= new_orphans
                # MH_split returns None when it aborts and leaves the cluster untouched; MU_split
                # always scores its members, whether or not either half is committed. An aborted
                # MH_split has still READ its members, so this undercounts computational cost by
                # design -- the ledger records decisions made about documents, not bytes examined.
                committed = (result is not None) or (committed_key is None)
                if committed:
                    self.documents_scored_by_split_bisection.update(members_before)
                    self._note_operation_size(len(members_before))
                    if committed_key is not None:
                        self.counts[committed_key] += 1
                return result
            return wrapped

        maintenance_module.MU_split = wrap_split(
            self._original[("maintenance", "MU_split")], "MU_split", "MU_split_calls")
        maintenance_module.MH_split = wrap_split(
            self._original[("maintenance", "MH_split")], "MH_split", "MH_split_calls",
            "MH_split_committed")

        real_absorption = self._original[("maintenance", "absorption")]

        def counted_absorption(manager, *rest, **keywords):
            self.counts["absorption_calls"] += 1
            orphans_before = set(manager.orphan_doc)
            result = real_absorption(manager, *rest, **keywords)
            new_orphans = set(manager.orphan_doc) - orphans_before
            self.orphans_by_mechanism["absorption"] += len(new_orphans)
            self.documents_evicted_to_orphan_pool |= new_orphans
            return result

        maintenance_module.absorption = counted_absorption

        real_growth_acceleration = self._original[("maintenance", "growth_acceleration")]

        def counted_growth_acceleration(manager, cluster_a_tensor, cluster_b_tensor, *rest, **keywords):
            # These are CANDIDATE pairs from the triage, not merges performed: the function skips a
            # pair whose clusters were already consumed by an earlier merge in the same pass.
            self.counts["growth_acceleration_candidate_pairs"] += int(cluster_a_tensor.numel())
            orphans_before = set(manager.orphan_doc)
            result = real_growth_acceleration(manager, cluster_a_tensor, cluster_b_tensor, *rest, **keywords)
            new_orphans = set(manager.orphan_doc) - orphans_before
            self.orphans_by_mechanism["growth_acceleration"] += len(new_orphans)
            self.documents_evicted_to_orphan_pool |= new_orphans
            return result

        maintenance_module.growth_acceleration = counted_growth_acceleration

        real_orphan_reassignment = self._original[("ingestion", "orphan_reassignment")]

        def recording_orphan_reassignment(manager, *rest, **keywords):
            # The real function clears manager.orphan_doc, so capture the set on the way in.
            self.documents_evicted_to_orphan_pool |= set(manager.orphan_doc)
            return real_orphan_reassignment(manager, *rest, **keywords)

        ingestion_module.orphan_reassignment = recording_orphan_reassignment

        real_doc_routing = self._original[("ingestion", "doc_routing")]

        def counted_doc_routing(*arguments, **keywords):
            self.counts["assignment_rule_invocations"] += 1
            return real_doc_routing(*arguments, **keywords)

        ingestion_module.doc_routing = counted_doc_routing

    def uninstall(self):
        import src.utils.maintenance_func as maintenance_module
        import src.utils.live_ingestion as ingestion_module
        for (module_key, name), function in self._original.items():
            module = maintenance_module if module_key == "maintenance" else ingestion_module
            setattr(module, name, function)


def count_secondary_set_changes(before_table, after_table, live_document_count):
    """How many documents' secondary sets a global secondary_reassignment actually changed."""
    rows = min(live_document_count, before_table.shape[0], after_table.shape[0])
    if rows <= 0:
        return {"documents_compared": 0, "secondary_set_changed": 0, "secondary_set_changed_fraction": 0.0}
    before_sorted, _ = torch.sort(before_table[:rows].to(torch.int64), dim=1)
    after_sorted, _ = torch.sort(after_table[:rows].to(torch.int64), dim=1)
    changed = int((before_sorted != after_sorted).any(dim=1).sum().item())
    return {"documents_compared": rows,
            "secondary_set_changed": changed,
            "secondary_set_changed_fraction": changed / rows}


# ---------------------------------------------------------------- the instrumented build
def build_and_audit(packed_corpus):
    from src.manager import Manager
    from src.utils.warm_up_func import warm_up_pipeline
    import src.utils.maintenance_func as maintenance_module
    import src.utils.live_ingestion as ingestion_module

    torch.manual_seed(seed)
    packed_on_device = packed_corpus.to(device)
    warmup_count = int(warmup_fraction * packed_on_device.shape[0])
    manager = Manager()
    registry = ClusterIdentityRegistry()
    recorder = MechanismRecorder(manager)
    recorder.install()

    print(f"building index (warm-up {warmup_count} -> maintenance -> stream "
          f"{packed_on_device.shape[0] - warmup_count}, flat interval {maintenance_interval}) on {device}...")
    warm_up_pipeline(manager, packed_on_device[:warmup_count])
    recorder.reset()
    maintenance_module.maintenance_cycle(manager)

    cycles = []
    snapshot_after_previous_cycle = take_snapshot(manager, registry)
    documents_at_previous_cycle = int(manager.global_doc_count)
    build_started = time.perf_counter()

    for packed_doc in packed_on_device[warmup_count:]:
        if manager.free_doc_idx:
            doc_id = manager.free_doc_idx.pop()
            manager.global_packed_doc_matrix[doc_id] = packed_doc
        else:
            manager.resize_buffer()
            manager.global_packed_doc_matrix[manager.global_doc_count] = packed_doc
            doc_id = manager.global_doc_count
            manager.global_doc_count += 1
        ingestion_module.doc_routing(manager, packed_doc, doc_id)
        manager.doc_insertion += 1

        if manager.doc_insertion < maintenance_interval:
            continue

        # ---- a natural maintenance cycle is about to fire ----
        stream_position = int(manager.global_doc_count)
        dirty_learning = set(manager.dirty_learning_queue)
        dirty_mature = set(manager.dirty_mature_queue)
        snapshot_before = take_snapshot(manager, registry)
        ingestion_window_displacement = compare_centroids(snapshot_after_previous_cycle, snapshot_before)
        secondary_table_before = manager.secondary_base_idx_tensor[:stream_position].clone()

        recorder.reset()
        sync(); cycle_started = time.perf_counter()
        maintenance_module.maintenance_cycle(manager)
        sync(); maintenance_ms = (time.perf_counter() - cycle_started) * 1000.0

        snapshot_after = take_snapshot(manager, registry)
        structural = compare_structure(snapshot_before, snapshot_after, recorder)
        cycle_displacement = compare_centroids(snapshot_before, snapshot_after)

        sync(); secondary_started = time.perf_counter()
        maintenance_module.secondary_reassignment(manager)
        sync(); secondary_ms = (time.perf_counter() - secondary_started) * 1000.0
        secondary_churn = count_secondary_set_changes(
            secondary_table_before, manager.secondary_base_idx_tensor,
            min(stream_position, secondary_table_before.shape[0]))

        active_before = max(snapshot_before["active_cluster_count"], 1)
        cycles.append({
            "cycle": len(cycles) + 1,
            "stream_position": stream_position,
            "documents_ingested_this_window": stream_position - documents_at_previous_cycle,
            "maintenance_ms": maintenance_ms,
            "secondary_reassignment_ms": secondary_ms,
            "dirty": {
                "dirty_learning": len(dirty_learning),
                "dirty_mature": len(dirty_mature),
                "dirty_union": len(dirty_learning | dirty_mature),
                "active_clusters": snapshot_before["active_cluster_count"],
                "dirty_union_fraction": len(dirty_learning | dirty_mature) / active_before,
                "clean_clusters": snapshot_before["active_cluster_count"]
                                  - len(dirty_learning | dirty_mature),
            },
            "structural": structural,
            "mechanisms": {**recorder.counts,
                           "orphans_by_mechanism": dict(recorder.orphans_by_mechanism),
                           "largest_single_operation_documents": recorder.largest_single_operation_documents},
            "ingestion_window_centroid_displacement": ingestion_window_displacement,
            "maintenance_centroid_displacement": cycle_displacement,
            "secondary_churn": secondary_churn,
        })
        print(f"  cycle {len(cycles):>2} @ {stream_position:>6} docs | "
              f"dirty {cycles[-1]['dirty']['dirty_union']:>4}/{snapshot_before['active_cluster_count']:>4} "
              f"({cycles[-1]['dirty']['dirty_union_fraction']:.1%}) | "
              f"clusters touched {structural['clusters_structurally_touched']:>3} "
              f"({structural['clusters_structurally_touched_fraction']:.1%}) | "
              f"rule-scored {structural['documents_scored_by_assignment_rule']:>4} "
              f"({structural['documents_scored_by_assignment_rule_fraction']:.3%}) | "
              f"centroids moved in window {ingestion_window_displacement['clusters_displaced']:>4}"
              f"/{ingestion_window_displacement['clusters_compared']:>4} "
              f"({ingestion_window_displacement['displaced_fraction']:.1%})", flush=True)

        manager.doc_insertion = 0
        snapshot_after_previous_cycle = take_snapshot(manager, registry)
        documents_at_previous_cycle = stream_position

    build_seconds = time.perf_counter() - build_started
    recorder.uninstall()
    # NATURAL end state: no forced settle and no end-of-build flush.
    return manager, cycles, build_seconds


# ---------------------------------------------------------------- run
packed_corpus = load_corpus(data_spec, target_n)
print(f"data={data_spec} | corpus {tuple(packed_corpus.shape)} | device={device} | seed={seed}")
manager, cycles, build_seconds = build_and_audit(packed_corpus)

if not cycles:
    raise SystemExit(f"no maintenance cycle fired: the stream after warm-up is shorter than the "
                     f"maintenance interval {maintenance_interval}. Raise --n.")


def report_table(title, header, rows):
    print(f"\n{title}")
    print("-" * len(title))
    print(header)
    for row in rows:
        print(row)


print(f"\nbuild finished in {build_seconds:.1f} s | "
      f"{int(manager.global_doc_count)} documents | {len(cycles)} natural maintenance cycles")

report_table(
    "1. WHAT A CYCLE INSPECTS -- the dirty queues, counted",
    f"{'cycle':>5} {'docs':>7} {'active':>7} {'learning':>9} {'mature':>7} {'union':>6} "
    f"{'union %':>8} {'clean':>6}",
    [f"{c['cycle']:>5} {c['stream_position']:>7} {c['dirty']['active_clusters']:>7} "
     f"{c['dirty']['dirty_learning']:>9} {c['dirty']['dirty_mature']:>7} "
     f"{c['dirty']['dirty_union']:>6} {c['dirty']['dirty_union_fraction']:>7.1%} "
     f"{c['dirty']['clean_clusters']:>6}" for c in cycles])

report_table(
    "2. WHAT A CYCLE MODIFIES -- structural change against the active cluster count",
    f"{'cycle':>5} {'active':>7} {'created':>8} {'destroyed':>10} {'memb.chg':>9} "
    f"{'touched':>8} {'touched %':>10} {'net':>5}",
    [f"{c['cycle']:>5} {c['structural']['active_clusters_after']:>7} "
     f"{c['structural']['clusters_created']:>8} {c['structural']['clusters_destroyed']:>10} "
     f"{c['structural']['clusters_membership_changed']:>9} "
     f"{c['structural']['clusters_structurally_touched']:>8} "
     f"{c['structural']['clusters_structurally_touched_fraction']:>9.1%} "
     f"{c['structural']['active_clusters_after'] - c['structural']['active_clusters_before']:>+5}"
     for c in cycles])

report_table(
    "3. WHAT DECISION A CYCLE MAKES ABOUT EACH DOCUMENT -- the ledger that carries the rebuild claim",
    f"{'cycle':>5} {'live docs':>10} {'rule':>6} {'rule %':>8} {'split':>7} {'split %':>8} "
    f"{'relabel':>8} {'relabel %':>10} {'untouched %':>12}",
    [f"{c['cycle']:>5} {c['structural']['live_documents_after']:>10} "
     f"{c['structural']['documents_scored_by_assignment_rule']:>6} "
     f"{c['structural']['documents_scored_by_assignment_rule_fraction']:>7.4%} "
     f"{c['structural']['documents_scored_by_split_bisection']:>7} "
     f"{c['structural']['documents_scored_by_split_bisection_fraction']:>7.2%} "
     f"{c['structural']['documents_relabelled_without_scoring']:>8} "
     f"{c['structural']['documents_relabelled_without_scoring_fraction']:>9.2%} "
     f"{c['structural']['documents_untouched_fraction']:>11.2%}" for c in cycles])
print("  rule    = evicted to the orphan pool and put back through doc_routing: the assignment rule,")
print("            scored against every candidate centroid. A rebuild would score every document here.")
print("  split   = scored against two anchors drawn from the document's OWN cluster (MU or MH split).")
print("  relabel = cluster identifier changed by a merge that added accumulators; document not examined.")

report_table(
    "4. WHICH MECHANISM ACTED, AND HOW BIG ITS LARGEST OPERATION WAS",
    f"{'cycle':>5} {'MU calls':>9} {'MH calls':>9} {'MH commit':>10} {'GA cand':>8} "
    f"{'MU orph':>8} {'abs orph':>9} {'rule calls':>11} {'largest op':>11}",
    [f"{c['cycle']:>5} {c['mechanisms']['MU_split_calls']:>9} {c['mechanisms']['MH_split_calls']:>9} "
     f"{c['mechanisms']['MH_split_committed']:>10} "
     f"{c['mechanisms']['growth_acceleration_candidate_pairs']:>8} "
     f"{c['mechanisms']['orphans_by_mechanism']['MU_split']:>8} "
     f"{c['mechanisms']['orphans_by_mechanism']['absorption']:>9} "
     f"{c['mechanisms']['assignment_rule_invocations']:>11} "
     f"{c['mechanisms']['largest_single_operation_documents']:>11}" for c in cycles])
print("  GA cand    = candidate pairs handed to growth acceleration, not merges performed.")
print("  rule calls = doc_routing invocations inside the cycle: a hard operation count, not an inference.")
print("  largest op = the most documents any single split examined. A rebuild's one operation examines N.")

report_table(
    "5. CENTROID DISPLACEMENT OVER AN INGESTION WINDOW (surviving clusters, cycle close -> next open)",
    f"{'cycle':>5} {'docs in':>8} {'compared':>9} {'moved':>6} {'moved %':>8} {'mean':>7} "
    f"{'median':>7} {'p90':>6} {'max':>5} {'mean|moved':>11}",
    [f"{c['cycle']:>5} {c['documents_ingested_this_window']:>8} "
     f"{c['ingestion_window_centroid_displacement']['clusters_compared']:>9} "
     f"{c['ingestion_window_centroid_displacement']['clusters_displaced']:>6} "
     f"{c['ingestion_window_centroid_displacement']['displaced_fraction']:>7.1%} "
     f"{c['ingestion_window_centroid_displacement']['displacement_mean_bits']:>7.1f} "
     f"{c['ingestion_window_centroid_displacement']['displacement_median_bits']:>7.1f} "
     f"{c['ingestion_window_centroid_displacement']['displacement_p90_bits']:>6.0f} "
     f"{c['ingestion_window_centroid_displacement']['displacement_max_bits']:>5} "
     f"{c['ingestion_window_centroid_displacement']['displacement_mean_bits_over_displaced']:>11.1f}"
     for c in cycles])

report_table(
    "6. CENTROID DISPLACEMENT CAUSED BY THE CYCLE ITSELF (surviving clusters, before -> after)",
    f"{'cycle':>5} {'compared':>9} {'moved':>6} {'moved %':>8} {'mean':>7} {'p90':>6} {'max':>5}",
    [f"{c['cycle']:>5} {c['maintenance_centroid_displacement']['clusters_compared']:>9} "
     f"{c['maintenance_centroid_displacement']['clusters_displaced']:>6} "
     f"{c['maintenance_centroid_displacement']['displaced_fraction']:>7.1%} "
     f"{c['maintenance_centroid_displacement']['displacement_mean_bits']:>7.1f} "
     f"{c['maintenance_centroid_displacement']['displacement_p90_bits']:>6.0f} "
     f"{c['maintenance_centroid_displacement']['displacement_max_bits']:>5}" for c in cycles])

report_table(
    "7. GLOBAL SECONDARY RECOMPUTE -- how much of the pass changes anything",
    f"{'cycle':>5} {'compared':>9} {'changed':>8} {'changed %':>10} {'ms':>8}",
    [f"{c['cycle']:>5} {c['secondary_churn']['documents_compared']:>9} "
     f"{c['secondary_churn']['secondary_set_changed']:>8} "
     f"{c['secondary_churn']['secondary_set_changed_fraction']:>9.1%} "
     f"{c['secondary_reassignment_ms']:>8.0f}" for c in cycles])


# ---------------------------------------------------------------- the headline
def summarise(cycles):
    return {
        "cycles": len(cycles),
        "dirty_union_fraction_mean": mean([c["dirty"]["dirty_union_fraction"] for c in cycles]),
        "dirty_union_fraction_min": min(c["dirty"]["dirty_union_fraction"] for c in cycles),
        "dirty_union_fraction_max": max(c["dirty"]["dirty_union_fraction"] for c in cycles),
        "clusters_touched_fraction_mean": mean([c["structural"]["clusters_structurally_touched_fraction"]
                                                for c in cycles]),
        "clusters_touched_fraction_max": max(c["structural"]["clusters_structurally_touched_fraction"]
                                             for c in cycles),
        "rule_scored_mean": mean([c["structural"]["documents_scored_by_assignment_rule"] for c in cycles]),
        "rule_scored_fraction_mean": mean(
            [c["structural"]["documents_scored_by_assignment_rule_fraction"] for c in cycles]),
        "rule_scored_fraction_max": max(
            c["structural"]["documents_scored_by_assignment_rule_fraction"] for c in cycles),
        "rule_scored_total": sum(c["structural"]["documents_scored_by_assignment_rule"] for c in cycles),
        "assignment_rule_invocations_total": sum(c["mechanisms"]["assignment_rule_invocations"]
                                                 for c in cycles),
        "split_scored_fraction_mean": mean(
            [c["structural"]["documents_scored_by_split_bisection_fraction"] for c in cycles]),
        "relabelled_fraction_mean": mean(
            [c["structural"]["documents_relabelled_without_scoring_fraction"] for c in cycles]),
        "untouched_fraction_mean": mean([c["structural"]["documents_untouched_fraction"] for c in cycles]),
        "largest_single_operation_documents_max": max(
            c["mechanisms"]["largest_single_operation_documents"] for c in cycles),
        "documents_primary_changed_fraction_max": max(
            c["structural"]["documents_primary_changed_total_fraction"] for c in cycles),
        "ingestion_window_displaced_fraction_mean": mean(
            [c["ingestion_window_centroid_displacement"]["displaced_fraction"] for c in cycles]),
        "ingestion_window_displacement_mean_bits": mean(
            [c["ingestion_window_centroid_displacement"]["displacement_mean_bits"] for c in cycles]),
        "ingestion_window_displacement_p90_bits_mean": mean(
            [c["ingestion_window_centroid_displacement"]["displacement_p90_bits"] for c in cycles]),
        "ingestion_window_displaced_fraction_min": min(
            c["ingestion_window_centroid_displacement"]["displaced_fraction"] for c in cycles),
        # A median of zero means over half the surviving centroids did not move a single bit, which is
        # what decides whether a displacement cache can prune the secondary recompute.
        "ingestion_window_cycles_with_zero_median": sum(
            1 for c in cycles
            if c["ingestion_window_centroid_displacement"]["displacement_median_bits"] == 0),
        "secondary_changed_fraction_mean": mean([c["secondary_churn"]["secondary_set_changed_fraction"]
                                                 for c in cycles]),
        "secondary_changed_fraction_min": min(c["secondary_churn"]["secondary_set_changed_fraction"]
                                              for c in cycles),
    }


summary = summarise(cycles)
documents_built = int(manager.global_doc_count)

print("\nHEADLINE")
print("--------")
print(f"  inspected : a cycle pulls {summary['dirty_union_fraction_mean']:.1%} of active clusters from the dirty queues on")
print(f"              average, between {summary['dirty_union_fraction_min']:.1%} and {summary['dirty_union_fraction_max']:.1%}. Uniform arrivals over this many")
print(f"              clusters would make almost every one of them dirty, so a figure below that")
print(f"              means arrivals CONCENTRATE: a minority of clusters absorbs the stream.")
print(f"  modified  : {summary['clusters_touched_fraction_mean']:.1%} of active clusters are created, destroyed or change")
print(f"              membership per cycle (worst cycle {summary['clusters_touched_fraction_max']:.1%}).")
print(f"  re-routed : the assignment rule ran {summary['assignment_rule_invocations_total']} times across all {summary['cycles']} cycles, on")
print(f"              {summary['rule_scored_mean']:.1f} documents per cycle -- {summary['rule_scored_fraction_mean']:.4%} of the live corpus on average,")
print(f"              worst cycle {summary['rule_scored_fraction_max']:.4%}. A global rebuild at this scale would invoke it")
print(f"              {documents_built} times per cycle.")
print(f"  bounded   : a further {summary['split_scored_fraction_mean']:.2%} of documents per cycle are scored inside their own")
print(f"              cluster's split, and {summary['relabelled_fraction_mean']:.2%} are relabelled by a merge without being")
print(f"              examined; {summary['untouched_fraction_mean']:.2%} are left alone entirely. No single operation")
print(f"              ever examined more than {summary['largest_single_operation_documents_max']} documents.")
print(f"  premise   : {summary['ingestion_window_displaced_fraction_mean']:.1%} of surviving centroids move during an ingestion window")
print(f"              (best cycle {summary['ingestion_window_displaced_fraction_min']:.1%}), by {summary['ingestion_window_displacement_mean_bits']:.1f} bits on average out of D={D},")
print(f"              p90 {summary['ingestion_window_displacement_p90_bits_mean']:.0f}. A cycle whose MEDIAN displacement is zero bits is one where over")
print(f"              half the centroids did not move at all, and so is the case a displacement")
print(f"              cache prunes: {summary['ingestion_window_cycles_with_zero_median']} of {summary['cycles']} cycles here. This is the premise the")
print(f"              secondary-assignment scoping proposal rests on.")
print(f"  waste     : the global secondary recompute changes {summary['secondary_changed_fraction_mean']:.1%} of documents' secondary sets")
print(f"              on average, as little as {summary['secondary_changed_fraction_min']:.1%} in a cycle; the rest of the pass rewrites")
print(f"              what was already correct.")

payload = {
    "configuration": {"data": data_spec, "n": target_n, "seed": seed, "device": str(device),
                      "warmup_fraction": warmup_fraction, "epoch_threshold": epoch_threshold,
                      "maintenance_interval": maintenance_interval,
                      "D": D, "documents_built": documents_built,
                      "build_seconds": build_seconds},
    "summary": summary,
    "cycles": cycles,
}
with open(output_path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
print(f"\nwrote {output_path}")
