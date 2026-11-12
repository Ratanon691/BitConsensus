"""Save/load a full Manager state to disk (external dev tool — does not touch src/).

Warm-up takes minutes and maintenance is stochastic, so freezing a validated
Manager to a checkpoint lets every ingestion/retrieval experiment start from
the exact same state in seconds, and makes runs comparable.

Usage (in-process, e.g. right after warm_up_pipeline in a script):
    from tools.manager_checkpoint import save_manager, load_manager
    save_manager(manager, "checkpoints/warmup_4k.pt", note="post-maintenance, purity 0.818")
    manager = load_manager("checkpoints/warmup_4k.pt")

Only load checkpoints you created yourself: files are pickled with
weights_only=False, which executes arbitrary code from untrusted files.
"""
from __future__ import annotations

import datetime
import os

import torch

from src.config import D, PACKED_DIM
from src.manager import Manager

FORMAT_VERSION = 1

# Big pre-allocated matrices are saved trimmed to their high-water mark; the
# value is the Manager attribute holding the number of live rows.
_TRIM_ROWS = {
    "global_packed_doc_matrix": "global_doc_count",
    "secondary_base_idx_tensor": "global_doc_count",
    "packed_base_centroid_matrix": "max_base_cluster_idx",
    "base_accumulator_matrix": "max_base_cluster_idx",
    "base_mask_matrix": "max_base_cluster_idx",
    "base_doc_count_tensor": "max_base_cluster_idx",
    "base_semantic_strength_tensor": "max_base_cluster_idx",
    "base_aggregated_health_tensor": "max_base_cluster_idx",
    "base_cluster_assignment_threshold_tensor": "max_base_cluster_idx",
    "base_cluster_retrieval_threshold_tensor": "max_base_cluster_idx",
    "base_maturity_status_tensor": "max_base_cluster_idx",
    "packed_sup_centroid_matrix": "max_supercluster_idx",
    "sup_accumulator_matrix": "max_supercluster_idx",
    "sup_mask_matrix": "max_supercluster_idx",
    "sup_children_count_tensor": "max_supercluster_idx",
}

# On load, each trimmed matrix is re-allocated at its saved buffer size.
_BUFFER_OF = {
    "global_doc_count": "global_doc_buffer",
    "max_base_cluster_idx": "base_cluster_buffer",
    "max_supercluster_idx": "supercluster_buffer",
}

# Rows above the high-water mark are refilled with the matrix's own "empty" value.
# It is 0 for every matrix except the secondary map, where -1 means "no secondary
# assigned" and 0 would silently read as "secondary is cluster 0".
_EMPTY_FILL = {
    "secondary_base_idx_tensor": -1,
}


def save_manager(manager: Manager, path: str, note: str = "") -> str:
    """Serialize every Manager attribute to `path`. Returns the path written."""
    tensors = {}
    others = {}
    for name, val in vars(manager).items():
        if name == "device":
            continue
        if name in _TRIM_ROWS:
            rows = int(getattr(manager, _TRIM_ROWS[name]))
            tensors[name] = val[:rows].detach().cpu().clone()
        elif isinstance(val, torch.Tensor):
            # unknown tensor attribute added after this tool was written — keep whole
            tensors[name] = val.detach().cpu().clone()
        else:
            # scalars, sets, dicts, cluster shells — pickled as-is by torch.save
            others[name] = val
    state = {
        "format_version": FORMAT_VERSION,
        "meta": {
            "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "note": note,
            "torch_version": torch.__version__,
            "D": D,
            "PACKED_DIM": PACKED_DIM,
            "device": str(manager.device),
        },
        "tensors": tensors,
        "others": others,
    }
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(state, path)
    return path


def load_manager(path: str, device: str | torch.device | None = None) -> Manager:
    """Reconstruct a Manager from a checkpoint written by save_manager."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    meta = state["meta"]
    if meta["D"] != D or meta["PACKED_DIM"] != PACKED_DIM:
        raise ValueError(
            f"checkpoint was saved with D={meta['D']}, PACKED_DIM={meta['PACKED_DIM']} "
            f"but current config has D={D}, PACKED_DIM={PACKED_DIM}"
        )

    manager = Manager()
    if device is not None:
        manager.device = torch.device(device)
    dev = manager.device

    # restore plain attributes first so buffer sizes / row counts are in place
    for name, val in state["others"].items():
        if isinstance(val, torch.Tensor):
            val = val.to(dev)
        setattr(manager, name, val)

    for name, saved in state["tensors"].items():
        current = getattr(manager, name, None)
        if name in _TRIM_ROWS and current is not None:
            buffer_rows = int(getattr(manager, _BUFFER_OF[_TRIM_ROWS[name]]))
            full = torch.full((buffer_rows, *current.shape[1:]), _EMPTY_FILL.get(name, 0),
                              dtype=current.dtype, device=dev)
            full[: saved.shape[0]] = saved.to(dev)
            setattr(manager, name, full)
        else:
            setattr(manager, name, saved.to(dev))
    return manager


def checkpoint_meta(path: str) -> dict:
    """Read just the metadata block of a checkpoint."""
    return torch.load(path, map_location="cpu", weights_only=False)["meta"]
