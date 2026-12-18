from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.manager import Manager

def delete_doc(manager: Manager, doc_id):
    target_cluster_id = None
    for cluster in manager.base_cluster_list:
        if cluster is None:
            continue
        if doc_id in cluster.doc_ids_list:
            target_cluster_id = cluster.base_cluster_id
        if doc_id in cluster.secondary_doc_ids_list:
            cluster.secondary_doc_ids_list.remove(doc_id)
    manager.secondary_base_idx_tensor[doc_id] = -1

    if target_cluster_id is None:
        raise ValueError(f'doc # {doc_id} was not found')
    
    target_cluster = manager.doc_deletion(target_cluster_id, manager.global_packed_doc_matrix[doc_id], doc_id)

    if target_cluster is not None:
        manager.cal_base_centroid(target_cluster_id)

    return target_cluster_id
    