"""Round-trip test for tools.manager_checkpoint (save -> load -> identical Manager)."""
import torch

from src.config import PACKED_DIM
from src.manager import Manager
from tools.manager_checkpoint import _TRIM_ROWS, checkpoint_meta, load_manager, save_manager


def _synthetic_manager(n_docs=20, n_clusters=4):
    torch.manual_seed(0)
    m = Manager()
    m.init_base_threshold = 2200.0
    m.init_sup_threshold = 2400.0
    m.M, m.epsilon, m.sd_ref, m.sd_min = 4.0, 0.1, 0.2, 0.05
    m.Nlimit, m.Nsplit, m.Nstable = 260, 130, 65
    m.health_floor = 0.01

    packed = torch.randint(-2**62, 2**62, (n_docs, PACKED_DIM), dtype=torch.int64, device=m.device)
    m.global_packed_doc_matrix[:n_docs] = packed
    m.global_doc_count = n_docs

    docs_per = n_docs // n_clusters
    for c in range(n_clusters):
        first = c * docs_per
        base = m.spawn_base_cluster(packed[first], first)
        for i in range(first + 1, first + docs_per):
            m.bundling(base.base_cluster_id, packed[i], i)
        m.cal_base_centroid(base.base_cluster_id)

    m.base_maturity_status_tensor[0] = True
    m.dirty_mature_queue.add(0)
    m.orphan_doc.add(n_docs - 1)
    m.doc_insertion = 7
    return m


def test_roundtrip(tmp_path):
    m1 = _synthetic_manager()
    path = str(tmp_path / "ckpt.pt")
    save_manager(m1, path, note="roundtrip")
    m2 = load_manager(path)

    # every tensor attribute identical over the full buffer (live rows AND zero tail)
    for name in vars(m1):
        v1 = getattr(m1, name)
        if isinstance(v1, torch.Tensor):
            v2 = getattr(m2, name)
            assert v1.shape == v2.shape and v1.dtype == v2.dtype, name
            assert torch.equal(v1.cpu(), v2.cpu()), name

    # scalars, queues, maps
    for name in ["global_doc_count", "doc_insertion", "epoch_threshold", "max_base_cluster_idx",
                 "max_supercluster_idx", "M", "epsilon", "sd_ref", "sd_min", "Nlimit", "Nsplit",
                 "Nstable", "health_floor", "init_base_threshold", "init_sup_threshold",
                 "global_doc_buffer", "base_cluster_buffer", "supercluster_buffer",
                 "dirty_learning_queue", "dirty_mature_queue", "free_base_idx", "free_doc_idx",
                 "super_less_base_cluster", "orphan_doc", "top_down_map", "bottom_up_map"]:
        assert getattr(m1, name) == getattr(m2, name), name

    # cluster shells
    assert len(m1.base_cluster_list) == len(m2.base_cluster_list)
    for c1, c2 in zip(m1.base_cluster_list, m2.base_cluster_list):
        assert (c1 is None) == (c2 is None)
        if c1 is not None:
            assert c1.base_cluster_id == c2.base_cluster_id
            assert c1.doc_ids_list == c2.doc_ids_list
            assert c1.secondary_doc_ids_list == c2.secondary_doc_ids_list
    # Superclusters hold no object shell: their state is the sup_* matrices,
    # compared in the tensor loop above, plus top_down_map / bottom_up_map.

    assert checkpoint_meta(path)["note"] == "roundtrip"


def test_loaded_manager_still_operates(tmp_path):
    """A restored Manager must accept new docs exactly like the original."""
    m1 = _synthetic_manager()
    path = str(tmp_path / "ckpt.pt")
    save_manager(m1, path)
    m2 = load_manager(path)

    torch.manual_seed(1)
    new_doc = torch.randint(-2**62, 2**62, (PACKED_DIM,), dtype=torch.int64, device=m2.device)
    for m in (m1, m2):
        m.bundling(0, new_doc, m.global_doc_count)
        m.cal_base_centroid(0)
    assert torch.equal(m1.packed_base_centroid_matrix[0].cpu(), m2.packed_base_centroid_matrix[0].cpu())
    assert int(m1.base_doc_count_tensor[0]) == int(m2.base_doc_count_tensor[0])
    assert m1.dirty_learning_queue == m2.dirty_learning_queue


def test_trim_rows_cover_all_manager_matrices():
    """If a new big matrix is added to Manager, force a decision about trimming it."""
    m = Manager()
    known = set(_TRIM_ROWS)
    for name, val in vars(m).items():
        if isinstance(val, torch.Tensor) and val.dim() >= 1 and val.shape[0] >= 100:
            assert name in known, f"new Manager matrix '{name}' — add it to _TRIM_ROWS"
