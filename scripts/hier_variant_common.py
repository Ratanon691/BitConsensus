"""
Shared machinery for re-running the Chapter 4 experiments on the HIERARCHICAL ingestion path
(the bonus variant of Section 4.6.4), with the harness held byte-for-byte identical.

THE FAIRNESS RULE THIS MODULE ENFORCES
--------------------------------------
Nothing here re-implements an experiment. Each wrapper EXECUTES the original Chapter 4 script --
the same file that produced the numbers in the chapter -- through runpy, with the same command
line. The only difference between the two runs is one integer read by Manager.__init__:

    src.manager.ingestion_mode   0 = exhaustive (every active base cluster is scored)
                                 1 = hierarchical (open the t nearest entry points first,
                                     score only the base clusters underneath them)

Every script in Chapter 4 routes documents through `live_ingestion.doc_routing` (directly, or via
`live_ingestion`, which calls it), and every one of them constructs its Manager fresh. So flipping
that one attribute before the script runs switches the ingestion path for the whole experiment --
warm-up, stream, orphan re-routing and the fresh-rebuild control alike -- and leaves the build
protocol, the retrieval path, the metrics, the seeding and the checkpoint cadence untouched.

`src/` is NEVER modified. The attribute is patched in the imported module namespace, and
src/config.py keeps its shipped default of 0, so the exhaustive path stays the default everywhere
else.

WHY THE OUTPUT FILES ARE MOVED
------------------------------
The Chapter 4 scripts write to fixed paths (bench_tmp/static_s0.json, churn_curve_data_s0.json, ...).
A hierarchical run would overwrite the exhaustive results that the chapter cites. So each run is
bracketed: every file the script is known to write is copied aside first, and afterwards any file
the run actually created or modified is moved into bench_tmp/hier_t<t>/ and the original put back
exactly as it was. Files the run did not touch are left alone.
"""
import glob
import json
import os
import runpy
import shutil
import sys
import tempfile

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_arg(flag, default=None):
    return next((argument.split("=", 1)[1] for argument in sys.argv
                 if argument.startswith(flag + "=")), default)


def forwarded_flags(consumed_flags):
    """Every command-line argument except the wrapper's own, handed to the Chapter 4 script untouched."""
    return [argument for argument in sys.argv[1:]
            if argument.split("=", 1)[0] not in consumed_flags]


CONTROL_DIRECTORY = os.path.join("bench_tmp", "exhaustive_control")


def destination_directory(entry_points):
    """One directory per t, so a t=1 run never overwrites a t=2 run."""
    path = os.path.join("bench_tmp", f"hier_t{entry_points}")
    os.makedirs(path, exist_ok=True)
    return path


def selected_mode():
    mode = get_arg("--mode", "hierarchical")
    if mode not in ("hierarchical", "exhaustive"):
        raise SystemExit("--mode must be hierarchical (the variant) or exhaustive (the control run)")
    return mode


def select_ingestion_mode(mode, entry_points):
    """Set up the run and return the directory its output belongs in.

    --mode=exhaustive is the CONTROL ARM: the same Chapter 4 script, through the same wrapper, with
    nothing patched. Its result should match the chapter's own run bit for bit at the same seed on
    the same device; if it does not, the wrapper is doing something and no comparison against it is
    worth anything. Run it once per experiment before reading any hierarchical delta.
    """
    if mode == "hierarchical":
        enable_hierarchical_ingestion(entry_points)
        install_routing_counters()
        return destination_directory(entry_points)
    print("[ingestion = EXHAUSTIVE control] the ingestion path is not patched -- src runs exactly as "
          "shipped. This arm exists to prove the wrapper itself does not alter the result.")
    install_routing_counters()
    os.makedirs(CONTROL_DIRECTORY, exist_ok=True)
    return CONTROL_DIRECTORY


ARCHIVE_PREFIX = "chapter4_"


def archived_name(path):
    """Where scripts/archive_chapter4_results.py renames a Chapter 4 result to."""
    directory, name = os.path.split(path)
    return os.path.join(directory, ARCHIVE_PREFIX + name)


def first_existing(*paths):
    return next((path for path in paths if path and os.path.exists(path)), None)


def baseline_for(mode, result_basename, chapter4_path):
    """Which file this run is compared against, and what to call it in the report.

    A hierarchical run prefers the exhaustive control from this same wrapper when it exists -- same
    host, same session shape, so timings and structure are like for like. Failing that it takes the
    chapter's own result, under the archived name first (archive_chapter4_results.py renames it out
    of the way so nothing can overwrite it) and then the canonical one. A control run skips the
    control directory: comparing against the chapter's file IS the check.
    """
    candidates = []
    if mode == "hierarchical":
        candidates.append((os.path.join(CONTROL_DIRECTORY, result_basename), "exhaustive control"))
    candidates.append((archived_name(chapter4_path), "chapter 4 run"))
    candidates.append((chapter4_path, "chapter 4 run"))
    for path, label in candidates:
        if os.path.exists(path):
            return path, label
    return chapter4_path, "chapter 4 run"


def print_control_verdict(differing_metrics):
    """After a control run: say plainly whether the wrapper changed anything."""
    if not differing_metrics:
        print("\n  CONTROL PASSED: every metric compared matches the Chapter 4 run exactly. The wrapper "
              "changes nothing; a hierarchical delta measured against it is real.")
    else:
        print(f"\n  CONTROL: {len(differing_metrics)} metric(s) differ from the Chapter 4 run -> "
              f"{', '.join(differing_metrics)}")
        print("  Structural and quality metrics MUST match exactly at the same seed, corpus and device. "
              "Timings and throughput are expected to drift on a shared host. If a structural or "
              "quality row differs, find out why before trusting any hierarchical delta -- the usual "
              "causes are a different seed, a different corpus slice, a different device, or src "
              "changes since the chapter's run.")


# ---------------------------------------------------------------- the one variable
def enable_hierarchical_ingestion(entry_points):
    """Switch the ingestion path to hierarchical for every Manager built from here on.

    Manager.__init__ reads the module-level names `ingestion_mode` and `num_super_entry` that
    src/manager.py imported from src/config.py, so those are the names that have to change -- a
    later edit of src.config would be read by nobody. Nothing in src/ is written to disk.
    """
    import src.config
    import src.manager
    import src.utils.live_ingestion as live_ingestion_module

    if not hasattr(live_ingestion_module, "hierarchical_doc_routing"):
        raise SystemExit("src/utils/live_ingestion.py has no hierarchical_doc_routing: this src predates "
                         "the hierarchical ingestion path. `git pull` and re-run.")
    if not hasattr(live_ingestion_module, "doc_routing"):
        raise SystemExit("src/utils/live_ingestion.py has no doc_routing dispatcher: this src predates "
                         "the hierarchical ingestion path.")
    if not hasattr(src.manager, "ingestion_mode") or not hasattr(src.manager, "num_super_entry"):
        raise SystemExit("src/manager.py does not import ingestion_mode / num_super_entry from src/config.py: "
                         "the hierarchical path cannot be selected.")
    if src.config.ingestion_mode != 0:
        print(f"  WARNING: src/config.py ships ingestion_mode={src.config.ingestion_mode}, not 0. "
              f"The EXHAUSTIVE baseline runs would also be hierarchical -- set it back to 0.")

    src.manager.ingestion_mode = 1
    src.manager.num_super_entry = entry_points
    print(f"[ingestion = HIERARCHICAL] t = {entry_points} entry points opened per document; only the base "
          f"clusters under them are scored. Retrieval, maintenance, seeding and metrics are unchanged.")
    print(f"  (src/config.py default stays ingestion_mode={src.config.ingestion_mode}; "
          f"the switch lives in this process only, src/ is not written)")


routing_calls = {"exhaustive": 0, "hierarchical": 0, "installed": False}


def install_routing_counters():
    """Count which routing path every document actually took.

    This is the hard proof of what ran: the Manager attribute says what was CONFIGURED, these say
    what was EXECUTED, and some Chapter 4 scripts keep their Manager in a function local where no
    attribute can be read back. Both arms are wrapped identically, so the per-call overhead (a
    Python frame against an 8-21 ms routing call) cancels between them.
    """
    if routing_calls["installed"]:
        return
    import src.utils.live_ingestion as live_ingestion_module
    real_exhaustive = live_ingestion_module.exhaustive_doc_routing
    real_hierarchical = live_ingestion_module.hierarchical_doc_routing

    def counted_exhaustive(*arguments, **keywords):
        routing_calls["exhaustive"] += 1
        return real_exhaustive(*arguments, **keywords)

    def counted_hierarchical(*arguments, **keywords):
        routing_calls["hierarchical"] += 1
        return real_hierarchical(*arguments, **keywords)

    live_ingestion_module.exhaustive_doc_routing = counted_exhaustive
    live_ingestion_module.hierarchical_doc_routing = counted_hierarchical
    routing_calls["installed"] = True


def confirm_mode(mode, namespace):
    """Prove what actually ran: the routing calls the run made, and the mode on any Manager left behind."""
    expected_path = "hierarchical" if mode == "hierarchical" else "exhaustive"
    unexpected_path = "exhaustive" if mode == "hierarchical" else "hierarchical"
    taken, not_taken = routing_calls[expected_path], routing_calls[unexpected_path]
    print(f"  routing calls: {expected_path} {taken}, {unexpected_path} {not_taken}")
    if not_taken:
        raise SystemExit(f"{not_taken} document(s) took the {unexpected_path} path under --mode={mode}: "
                         f"the run is not what it claims")
    if not taken:
        raise SystemExit(f"no document took the {expected_path} routing path: nothing was ingested, or "
                         f"the script bypasses live_ingestion.doc_routing")

    expected_attribute = 1 if mode == "hierarchical" else 0
    for value in namespace.values():
        actual = getattr(value, "ingestion_mode", None)
        if actual is not None and hasattr(value, "base_cluster_list"):
            entry_points = getattr(value, "num_super_entry", None)
            if actual != expected_attribute:
                raise SystemExit(f"the built index reports ingestion_mode={actual}, expected "
                                 f"{expected_attribute} for --mode={mode}")
            print(f"  verified on the built index: ingestion_mode={actual}"
                  + (f", num_super_entry={entry_points}" if actual == 1 else ""))
            return


# ---------------------------------------------------------------- run one Chapter 4 script verbatim
def _stat_of(path):
    status = os.stat(path)
    return (status.st_mtime_ns, status.st_size)


def _snapshot(patterns):
    state = {}
    for pattern in patterns:
        for path in glob.glob(pattern):
            state[path] = _stat_of(path)
    return state


def run_chapter4_script(module_name, script_argv, output_patterns, destination, stage_in=None):
    """Execute a Chapter 4 script exactly as `python -m <module_name> <script_argv>` would.

    output_patterns : globs for every file the script is known to write. Existing matches are copied
                      aside before the run; matches the run created or modified are moved into
                      `destination` afterwards and the originals restored.
    stage_in        : {canonical_path: source_path} copied into place before the run, for scripts
                      that read a previous stage's output from a fixed path (the drift plot stage).
    Returns the script's module namespace.
    """
    patterns = list(output_patterns) + list(stage_in or {})
    before = _snapshot(patterns)
    backup_directory = tempfile.mkdtemp(prefix="chapter4_exhaustive_")
    backups = {}
    for path in before:
        backup = os.path.join(backup_directory, path.replace(os.sep, "__"))
        shutil.copy2(path, backup)
        backups[path] = backup

    for canonical_path, source_path in (stage_in or {}).items():
        if not os.path.exists(source_path):
            raise SystemExit(f"missing {source_path}: run the earlier stage of this variant first")
        os.makedirs(os.path.dirname(canonical_path) or ".", exist_ok=True)
        shutil.copy2(source_path, canonical_path)

    saved_argv = list(sys.argv)
    sys.argv = [module_name.replace(".", "/") + ".py"] + list(script_argv)
    print(f"\n>>> running the Chapter 4 script verbatim: python -m {module_name} {' '.join(script_argv)}\n")
    try:
        namespace = runpy.run_module(module_name, run_name="__main__")
    finally:
        sys.argv = saved_argv
        moved = []
        for pattern in output_patterns:
            for path in sorted(glob.glob(pattern)):
                if before.get(path) == _stat_of(path):
                    continue                      # this run never touched it: it is not our result
                target = os.path.join(destination, os.path.basename(path))
                shutil.move(path, target)
                moved.append(target)
        # put the exhaustive results back, byte for byte: every path this run relocated, overwrote,
        # or had a previous stage's file copied into.
        for path, backup in backups.items():
            if not os.path.exists(path) or _stat_of(path) != before.get(path):
                shutil.copy2(backup, path)
        for canonical_path in (stage_in or {}):   # staged in but nothing was there before: leave nothing behind
            if canonical_path not in backups and os.path.exists(canonical_path):
                os.remove(canonical_path)
        shutil.rmtree(backup_directory, ignore_errors=True)
        if moved:
            print(f"\nthis run's output -> {destination}")
            for target in moved:
                print(f"  {target}")
        else:
            print("\n(the run produced no output file)")
    return namespace


# ---------------------------------------------------------------- comparison printing
def read_json(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception:
        return None


def missing_baseline_note(path):
    print(f"\n(no exhaustive result at {path} -- nor at {archived_name(path)} -- to compare against. "
          f"Run this wrapper with --mode=exhaustive, or the Chapter 4 script itself, at the same seed "
          f"and on the same corpus.)")


def _render(value, format_spec):
    """Never let a formatting mismatch kill a run whose result file is already on disk."""
    if value is None:
        return "-"
    try:
        return format(value, format_spec)
    except (ValueError, TypeError):
        return str(value)


def print_comparison(title, rows, baseline_label="baseline", this_label="this run"):
    """rows: (metric, baseline_value, this_value, format_spec). Values may be None.
    Returns the metrics whose two values are not equal, for the control-run verdict."""
    print(f"\n================ {title} ================")
    print(f"  {'metric':<34} | {baseline_label:>18} | {this_label:>14} | {'delta':>10}")
    print("  " + "-" * 84)
    differing = []
    for metric, baseline_value, this_value, format_spec in rows:
        if isinstance(baseline_value, (int, float)) and isinstance(this_value, (int, float)):
            # a spec that already carries a sign (e.g. "+.4f") must not get a second one
            delta_spec = format_spec if format_spec.startswith("+") else "+" + format_spec
            delta = _render(this_value - baseline_value, delta_spec)
            if baseline_value != this_value:
                differing.append(metric)
        else:
            delta = "-"
        print(f"  {metric:<34} | {_render(baseline_value, format_spec):>18} | "
              f"{_render(this_value, format_spec):>14} | {delta:>10}")
    return differing


def at_key(mapping, key):
    """json turns integer keys into strings; accept either spelling."""
    if not isinstance(mapping, dict):
        return None
    return mapping.get(key, mapping.get(str(key)))
