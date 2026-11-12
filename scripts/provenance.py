"""
Shared provenance guard for every evaluation script.

Prints which src the run is using (git commit + any uncommitted src changes) and checks that the
final proposed design is in place before anything is built:
  - maintenance_cycle ends with a second derive_supercluster (clusters created by orphan
    re-routing are folded into superclusters instead of staying super-less)
  - resize_buffer keeps the base accumulator int16 when the base-cluster buffer grows
A run on stale src stops immediately instead of producing numbers from the wrong code.
"""
import inspect
import os
import re
import subprocess

import torch

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_output(*arguments):
    try:
        return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True,
                              cwd=REPOSITORY_ROOT).stdout.strip()
    except Exception:
        return None


def check_design_provenance():
    """Print the src commit + design checks; stop on stale src. Returns a dict for result files."""
    from src.config import D, PACKED_DIM, Cmax, epoch_threshold, secondary_cap, secondary_margin
    from src.manager import Manager
    from src.utils.maintenance_func import maintenance_cycle

    commit_hash = git_output("rev-parse", "--short", "HEAD") or "unknown"
    uncommitted_src = git_output("status", "--porcelain", "src/") or ""
    has_end_of_cycle_derive = inspect.getsource(maintenance_cycle).count("derive_supercluster(manager)") == 2
    resize_keeps_int16 = re.search(r"new_base_accumulator_matrix\s*=\s*torch\.zeros\([^\n]*torch\.int16",
                                   inspect.getsource(Manager.resize_buffer)) is not None

    print(f"src commit {commit_hash} | uncommitted src changes: "
          f"{'YES -> ' + uncommitted_src.replace(chr(10), ', ') if uncommitted_src else 'none'}")
    print(f"design checks: end-of-cycle derive_supercluster = {has_end_of_cycle_derive} | "
          f"accumulator stays int16 on buffer growth = {resize_keeps_int16}")
    if not (has_end_of_cycle_derive and resize_keeps_int16):
        raise SystemExit("STALE src: this is not the final proposed design. `git pull` and re-run.")
    print(f"design config: D={D} PACKED_DIM={PACKED_DIM} Cmax={Cmax} epoch_threshold={epoch_threshold} "
          f"secondary_cap={secondary_cap} secondary_margin={secondary_margin}")
    return {"commit": commit_hash, "uncommitted_src": uncommitted_src,
            "epoch_threshold": epoch_threshold, "secondary_cap": secondary_cap,
            "secondary_margin": secondary_margin, "D": D, "Cmax": Cmax}


def assert_int16_accumulator(manager):
    """After a build or a checkpoint load: the accumulator must still be int16 (catches stale checkpoints)."""
    if manager.base_accumulator_matrix.dtype != torch.int16:
        raise SystemExit(f"accumulator is {manager.base_accumulator_matrix.dtype}, expected int16 "
                         f"-> stale src or a checkpoint built by old code")
