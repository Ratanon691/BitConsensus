"""
Print every hierarchical-variant result as compact CSV, so the numbers can be moved off the VM by
copying console text rather than transferring files (and so figures can be rebuilt on a machine that
has matplotlib).

Reads bench_tmp/exhaustive_control/, bench_tmp/hier_t1/, bench_tmp/hier_t2/ -- whatever exists.

usage:
  python -m scripts.dump_hier_variant_csv                  # the summary tables
  python -m scripts.dump_hier_variant_csv --full           # + per-round churn and per-domain drift
  python -m scripts.dump_hier_variant_csv --only=drift     # one section (static|speed|batch|memory|drift|churn)
"""
import glob
import json
import os
import sys

ARM_DIRECTORIES = ["bench_tmp/exhaustive_control", "bench_tmp/hier_t1", "bench_tmp/hier_t2"]
full = "--full" in sys.argv
only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)


def arm_name(directory):
    base = os.path.basename(directory)
    return "exhaustive" if base == "exhaustive_control" else base.replace("hier_t", "t=")


def read(directory, name):
    path = os.path.join(directory, name)
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception as error:
        print(f"# could not read {path}: {error}")
        return None


def number(value, places=4):
    return "" if value is None else round(value, places)


def section(title):
    if only and only != title:
        return False
    print(f"\n# ---- {title} ----")
    return True


def at(mapping, *keys):
    """Walk nested dicts, tolerating json's string keys for what were integers."""
    current = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key, current.get(str(key)))
        if current is None:
            return None
    return current


# ------------------------------------------------------------------ 4.2 static
if section("static"):
    print("arm,seed,ndcg,recall,mrr,pct_ceiling,scanned_per_query,self_miss,base_clusters,"
          "superclusters,super_less,largest,median,capture,coloc,silhouette,"
          "routing_ms_mean,routing_ms_first10,routing_ms_last10,maintenance_cycles,maintenance_ms")
    for directory in ARM_DIRECTORIES:
        for path in sorted(glob.glob(os.path.join(directory, "static_s*.json"))):
            payload = json.load(open(path))
            seed = os.path.basename(path).split("_s")[1].split(".")[0]
            quality = at(payload, "quality", 3, "soft") or {}
            structure = payload.get("structure") or {}
            ingestion = payload.get("ingestion") or {}
            query_less = payload.get("query_less") or {}
            print(f"{arm_name(directory)},{seed},{number(quality.get('ndcg'))},"
                  f"{number(quality.get('recall'))},{number(quality.get('mrr'))},"
                  f"{number(quality.get('percent_of_ceiling'))},"
                  f"{number(quality.get('scanned_per_query'), 0)},"
                  f"{number(at(payload, 'self_miss', 3, 'soft'))},"
                  f"{structure.get('base_clusters')},{structure.get('superclusters')},"
                  f"{structure.get('super_less')},{structure.get('largest_cluster')},"
                  f"{structure.get('median_cluster')},{number(query_less.get('capture'))},"
                  f"{number(query_less.get('coloc'))},{number(query_less.get('silhouette_margin'))},"
                  f"{number(ingestion.get('routing_ms_mean'), 2)},"
                  f"{number(ingestion.get('routing_ms_first10'), 2)},"
                  f"{number(ingestion.get('routing_ms_last10'), 2)},"
                  f"{ingestion.get('maintenance_cycles')},"
                  f"{number(ingestion.get('maintenance_ms_mean'), 0)}")

# ------------------------------------------------------------------ 4.5.2 speed
if section("speed"):
    print("arm,device,base_clusters,routing_ms_mean,routing_ms_p99,routing_ms_first10,routing_ms_last10,"
          "routing_docs_per_sec,stream_docs_per_sec,maintenance_cycles,maintenance_sec_per_cycle,"
          "maintenance_share,warmup_sec,stream_sec,build_sec,retrieval_ms,retrieval_ms_p99,"
          "queries_per_sec,scanned_per_query")
    for directory in ARM_DIRECTORIES:
        for path in sorted(glob.glob(os.path.join(directory, "speed_*_s*.json"))):
            payload = json.load(open(path))
            retrieval = payload.get("retrieval") or {}
            ingestion = payload.get("ingestion") or {}
            maintenance = payload.get("maintenance") or {}
            build = payload.get("build") or {}
            print(f"{arm_name(directory)},{payload.get('device')},{payload.get('active_base_clusters')},"
                  f"{number(ingestion.get('routing_mean_ms'), 2)},{number(ingestion.get('routing_p99_ms'), 2)},"
                  f"{number(ingestion.get('routing_first10_ms'), 2)},{number(ingestion.get('routing_last10_ms'), 2)},"
                  f"{number(ingestion.get('routing_docs_per_second'), 0)},"
                  f"{number(ingestion.get('stream_docs_per_second_including_maintenance'), 0)},"
                  f"{maintenance.get('cycles')},{number(maintenance.get('mean_seconds'), 2)},"
                  f"{number(maintenance.get('share_of_stream'), 3)},"
                  f"{number(build.get('warmup_seconds'), 1)},{number(build.get('stream_seconds'), 1)},"
                  f"{number(build.get('full_build_seconds'), 1)},{number(retrieval.get('mean_ms'), 2)},"
                  f"{number(retrieval.get('p99_ms'), 2)},{number(retrieval.get('queries_per_second'), 0)},"
                  f"{number(retrieval.get('scanned_docs_per_query'), 0)}")

# ------------------------------------------------------------------ 4.5.2 batching
if section("batch"):
    print("arm,device,batch,ms_per_query,queries_per_sec,scanned_per_query,gathered_mb,peak_mb")
    for directory in ARM_DIRECTORIES:
        for path in sorted(glob.glob(os.path.join(directory, "batch_retrieval_*_s*.json"))):
            payload = json.load(open(path))
            for size, row in sorted((payload.get("results") or {}).items(), key=lambda kv: int(kv[0])):
                print(f"{arm_name(directory)},{payload.get('device')},{size},"
                      f"{number(row.get('ms_per_query'), 2)},{number(row.get('queries_per_second'), 0)},"
                      f"{number(row.get('scanned_docs_per_query'), 0)},"
                      f"{number(row.get('gathered_block_mb'), 1)},{number(row.get('peak_allocated_mb'), 1)}")

# ------------------------------------------------------------------ 4.5.1 memory
if section("memory"):
    print("arm,documents,base_clusters,superclusters,allocated_mb,data_only_mb,tensors_data_only_mb,"
          "non_tensor_mb,primary_ids,secondary_ids")
    for directory in ARM_DIRECTORIES:
        payload = read(directory, "memory_s0.json")
        if payload:
            print(f"{arm_name(directory)},{payload.get('documents')},{payload.get('base_clusters')},"
                  f"{payload.get('superclusters')},{number(payload.get('allocated_mb'), 2)},"
                  f"{number(payload.get('data_only_mb'), 2)},{number(payload.get('tensors_data_only_mb'), 2)},"
                  f"{number(payload.get('non_tensor_mb'), 3)},{payload.get('primary_doc_ids')},"
                  f"{payload.get('secondary_doc_ids')}")

# ------------------------------------------------------------------ 4.3 drift
if section("drift"):
    print("# BitConsensus checkpoints")
    print("arm,present,whole_ndcg,self_miss,base_clusters,superclusters,super_less," + ",".join(
        f"domain{i}_ndcg" for i in range(3)))
    for directory in ARM_DIRECTORIES:
        payload = read(directory, "curve_bc_s0.json")
        if not payload:
            continue
        for row in payload:
            per_domain = (row.get("per_dom") or []) + [None, None, None]
            print(f"{arm_name(directory)},{row['present']},{number(row.get('whole'))},"
                  f"{number(row.get('self_miss'))},{row.get('base_clusters')},"
                  f"{row.get('superclusters')},{row.get('super_less')},"
                  + ",".join(str(number(v)) for v in per_domain[:3]))

    # the figure inputs: every arm of the drift plot, whole-corpus curve
    for directory in ARM_DIRECTORIES:
        payload = read(directory, "drift_curve_data_s0.json")
        if not payload:
            continue
        print(f"\n# figure series ({arm_name(directory)}) -- whole-corpus nDCG@10")
        print("x_docs," + ",".join(payload.get("domains", [])) + " <- domain starts: "
              + ",".join(str(b[0]) for b in payload.get("bounds", [])))
        print("index," + ",".join(payload["series"].keys()))
        for position, x in enumerate(payload["x_docs"]):
            print(f"{x}," + ",".join(str(number(series["whole"][position]))
                                     for series in payload["series"].values()))
        if full:
            for domain_index, domain in enumerate(payload.get("domains", [])):
                print(f"\n# figure series ({arm_name(directory)}) -- per-domain nDCG@10: {domain}")
                print("x_docs," + ",".join(payload["series"].keys()))
                for position, x in enumerate(payload["x_docs"]):
                    values = []
                    for series in payload["series"].values():
                        row = series["per_dom"][position]
                        values.append(str(number(row[domain_index])) if domain_index < len(row) else "")
                    print(f"{x}," + ",".join(values))

# ------------------------------------------------------------------ 4.4 churn
if section("churn"):
    print("arm,tag,ndcg,recall,mrr,ceiling,self_miss,base,supers,super_less,giant,capture,coloc,silhouette")
    for directory in ARM_DIRECTORIES:
        for path in sorted(glob.glob(os.path.join(directory, "churn_analysis_*.json"))):
            payload = json.load(open(path))
            run_tag = (payload.get("config") or {}).get("tag", "?")
            for row in payload.get("rows") or []:
                structural = row.get("structural") or {}
                print(f"{arm_name(directory)},{run_tag}:{row.get('tag')},{number(row.get('ndcg'))},"
                      f"{number(row.get('recall'))},{number(row.get('mrr'))},{number(row.get('ceiling'))},"
                      f"{number(row.get('self_miss'))},{row.get('base')},{row.get('supers')},"
                      f"{row.get('super_less')},{row.get('giant')},{number(structural.get('capture'))},"
                      f"{number(structural.get('coloc'))},{number(structural.get('sil_margin'))}")

    print("\n# churn curve (Figure 4.3 input)")
    print("arm,tag,turnover,churned_ndcg,churned_recall,churned_self_miss,fresh_ndcg")
    for directory in ARM_DIRECTORIES:
        for path in sorted(glob.glob(os.path.join(directory, "churn_curve_data_*.json"))):
            payload = json.load(open(path))
            run_tag = os.path.basename(path)[len("churn_curve_data_"):-len(".json")]
            for position, turnover in enumerate(payload.get("turnover", [])):
                print(f"{arm_name(directory)},{run_tag},{number(turnover, 2)},"
                      f"{number(payload['churned_ndcg'][position])},"
                      f"{number(payload['churned_recall'][position])},"
                      f"{number(payload['churned_self_miss'][position])},"
                      f"{number(payload.get('fresh_ndcg'))}")

    if full:
        print("\n# churn per-cycle probes (before / after each natural maintenance cycle)")
        print("arm,tag,cycle,docs,before_ndcg,after_ndcg,before_self_miss,after_self_miss,"
              "before_base,after_base,before_super_less,after_super_less")
        for directory in ARM_DIRECTORIES:
            for path in sorted(glob.glob(os.path.join(directory, "churn_analysis_*.json"))):
                payload = json.load(open(path))
                run_tag = (payload.get("config") or {}).get("tag", "?")
                for index, entry in enumerate(payload.get("cycles") or []):
                    before, after = entry.get("before") or {}, entry.get("after") or {}
                    print(f"{arm_name(directory)},{run_tag},{index},{entry.get('documents', '')},"
                          f"{number(before.get('ndcg'))},{number(after.get('ndcg'))},"
                          f"{number(before.get('self_miss'))},{number(after.get('self_miss'))},"
                          f"{before.get('base')},{after.get('base')},"
                          f"{before.get('super_less')},{after.get('super_less')}")

print("\n# end")
