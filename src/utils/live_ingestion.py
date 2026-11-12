from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.manager import Manager

import torch
from src.utils.distance_func import DCDD_abs
from src.utils.bitops import single_unpacking_bits, batch_unpacking_bits
from src.config import D, secondary_margin, secondary_cap, epoch_threshold
from src.utils.bitops import hamming_weight
from src.utils.maintenance_func import maintenance_cycle, secondary_reassignment

def control_loop(manager: Manager):
    epoch_floor = 1000
    if manager.doc_insertion >= manager.epoch_threshold:
        rho = maintenance_cycle(manager)
        if rho <= 0.01:
            manager.epoch_threshold += 1000
        elif rho <= 0.05:
            pass
        else:
            manager.epoch_threshold = int(max(epoch_floor, manager.epoch_threshold * 0.5))
            secondary_reassignment(manager)
        manager.doc_insertion = 0

def doc_routing(manager: Manager, packed_doc_vec, doc_id):
    if manager.ingestion_mode == 0:
        exhaustive_doc_routing(manager, packed_doc_vec, doc_id)
    else:
        hierarchical_doc_routing(manager, packed_doc_vec, doc_id, t_cluster_super=manager.num_super_entry)

def exhaustive_doc_routing(manager: Manager, packed_doc_vec: torch.Tensor, doc_id: int):
    active_base_ids = [base_cluster for base_cluster in range(manager.max_base_cluster_idx)
                       if manager.base_cluster_list[base_cluster] is not None and int(manager.base_doc_count_tensor[base_cluster]) > 0]
    active_base_ids_tensor = torch.tensor(active_base_ids, dtype = torch.int32, device = manager.device)
    active_packed_base_centroid_matrix = manager.packed_base_centroid_matrix[active_base_ids_tensor]
    active_base_mask_matrix = manager.base_mask_matrix[active_base_ids_tensor]
    unpacked_doc_vec = single_unpacking_bits(packed_doc_vec, D)
    unpacked_centroid_matrix = batch_unpacking_bits(active_packed_base_centroid_matrix, D)
    unsorted_DCDD_score_tensor = DCDD_abs(manager, unpacked_doc_vec, unpacked_centroid_matrix, active_base_mask_matrix, D)
    passing_mask = unsorted_DCDD_score_tensor <= manager.base_cluster_assignment_threshold_tensor[active_base_ids_tensor]
    if not passing_mask.any():
        new_cluster = manager.spawn_base_cluster(packed_doc_vec, doc_id)
        primary_cluster_idx = new_cluster.base_cluster_id
    
    else:
        passing_score_tensor = unsorted_DCDD_score_tensor[passing_mask]
        eligible_base_cluster = active_base_ids_tensor[passing_mask]
        primary_cluster_idx = eligible_base_cluster[torch.argmin(passing_score_tensor)].item()
        manager.bundling(primary_cluster_idx, packed_doc_vec, doc_id)
        manager.cal_base_centroid(primary_cluster_idx)

    xor_result = torch.bitwise_xor(packed_doc_vec, manager.packed_base_centroid_matrix)
    ham_dist_tensor = hamming_weight(xor_result)
    primary_dist = ham_dist_tensor[primary_cluster_idx]
    secondary_threshold = primary_dist * (1 + secondary_margin)
    active_cluster_ham_dist = ham_dist_tensor[active_base_ids_tensor]
    secondary_passing_mask = active_cluster_ham_dist <= secondary_threshold
    secondary_passing_mask &= (active_base_ids_tensor != primary_cluster_idx)
    secondary_candidate_global_idx = active_base_ids_tensor[secondary_passing_mask]
    secondary_candidate_dist = active_cluster_ham_dist[secondary_passing_mask]

    num_secondary = min(secondary_cap - 1, secondary_candidate_global_idx.numel())
    if num_secondary > 0:
        secondary_within_proximity = torch.topk(secondary_candidate_dist, num_secondary, largest = False).indices
        secondary_idxs = secondary_candidate_global_idx[secondary_within_proximity]
        manager.secondary_base_idx_tensor[doc_id, : num_secondary] = secondary_idxs.to(manager.secondary_base_idx_tensor.device, manager.secondary_base_idx_tensor.dtype)
        for secondary_idx in secondary_idxs.tolist():
            manager.base_cluster_list[secondary_idx].secondary_doc_ids_list.append(doc_id)

def hierarchical_doc_routing(manager: Manager, packed_doc_vec: torch.Tensor, doc_id: int, t_cluster_super: int):
    active_sup_idx_tensor = torch.tensor(list(manager.top_down_map.keys()), dtype=torch.int64, device=manager.device)
    num_sup = len(active_sup_idx_tensor)
    super_centroid_matrix = manager.packed_sup_centroid_matrix[active_sup_idx_tensor]
    super_less_base_cluster_idx = torch.tensor(list(manager.super_less_base_cluster), dtype = torch.int32, device = manager.device)
    super_less_centroid_matrix = manager.packed_base_centroid_matrix[super_less_base_cluster_idx]
    entry_packed_centroid_candidate_matrix = torch.cat([super_centroid_matrix, super_less_centroid_matrix])

    xor_result_super = torch.bitwise_xor(packed_doc_vec, entry_packed_centroid_candidate_matrix)
    ham_dist_tensor = hamming_weight(xor_result_super)
    entry_point_candidate_idx = torch.topk(ham_dist_tensor, min(t_cluster_super, len(ham_dist_tensor)), largest = False).indices
    super_less_mask = entry_point_candidate_idx >= num_sup

    children_idx_list = []
    for i, id in enumerate(entry_point_candidate_idx):
        if super_less_mask[i] == False:
                entry_point_super_global_id = active_sup_idx_tensor[id.item()].item()
                children_idx = manager.top_down_map[entry_point_super_global_id]
                active_base_ids = [base_cluster for base_cluster in children_idx
                if manager.base_cluster_list[base_cluster] is not None and int(manager.base_doc_count_tensor[base_cluster]) > 0]

                children_idx_list.extend(active_base_ids)
        else:
            children_idx_list.append(super_less_base_cluster_idx[id - num_sup].item())

    active_base_ids_tensor = torch.tensor(list(set(children_idx_list)), dtype = torch.int32, device = manager.device)
    active_packed_base_centroid_matrix = manager.packed_base_centroid_matrix[active_base_ids_tensor]
    active_base_mask_matrix = manager.base_mask_matrix[active_base_ids_tensor]
    unpacked_doc_vec = single_unpacking_bits(packed_doc_vec, D)
    unpacked_centroid_matrix = batch_unpacking_bits(active_packed_base_centroid_matrix, D)
    unsorted_DCDD_score_tensor = DCDD_abs(manager, unpacked_doc_vec, unpacked_centroid_matrix, active_base_mask_matrix, D)
    passing_mask = unsorted_DCDD_score_tensor <= manager.base_cluster_assignment_threshold_tensor[active_base_ids_tensor]
    if not passing_mask.any():
        new_cluster = manager.spawn_base_cluster(packed_doc_vec, doc_id)
        primary_cluster_idx = new_cluster.base_cluster_id
    else:
        passing_score_tensor = unsorted_DCDD_score_tensor[passing_mask]
        eligible_base_cluster = active_base_ids_tensor[passing_mask]
        primary_cluster_idx = eligible_base_cluster[torch.argmin(passing_score_tensor)].item()
        manager.bundling(primary_cluster_idx, packed_doc_vec, doc_id)
        manager.cal_base_centroid(primary_cluster_idx)

    xor_result = torch.bitwise_xor(packed_doc_vec, manager.packed_base_centroid_matrix)
    ham_dist_tensor = hamming_weight(xor_result)
    primary_dist = ham_dist_tensor[primary_cluster_idx]
    secondary_threshold = primary_dist * (1 + secondary_margin)
    active_cluster_ham_dist = ham_dist_tensor[active_base_ids_tensor]
    secondary_passing_mask = active_cluster_ham_dist <= secondary_threshold
    secondary_passing_mask &= (active_base_ids_tensor != primary_cluster_idx)
    secondary_candidate_global_idx = active_base_ids_tensor[secondary_passing_mask]
    secondary_candidate_dist = active_cluster_ham_dist[secondary_passing_mask]
    num_secondary = min(secondary_cap - 1, secondary_candidate_global_idx.numel())
    if num_secondary > 0:
        secondary_within_proximity = torch.topk(secondary_candidate_dist, num_secondary, largest = False).indices
        secondary_idxs = secondary_candidate_global_idx[secondary_within_proximity]
        manager.secondary_base_idx_tensor[doc_id, : num_secondary] = secondary_idxs.to(manager.secondary_base_idx_tensor.device, manager.secondary_base_idx_tensor.dtype)
        for secondary_idx in secondary_idxs.tolist():
            manager.base_cluster_list[secondary_idx].secondary_doc_ids_list.append(doc_id)


# def live_ingestion(manager: Manager, packed_doc_matrix: torch.Tensor):
#     for packed_doc_vec in packed_doc_matrix:
#         if manager.free_doc_idx:
#             doc_id = manager.free_doc_idx.pop()
#             manager.global_packed_doc_matrix[doc_id] = packed_doc_vec
#         else:
#             manager.resize_buffer()
#             manager.global_packed_doc_matrix[manager.global_doc_count] = packed_doc_vec
#             doc_id = manager.global_doc_count
#             manager.global_doc_count += 1
#         exhaustive_doc_routing(manager, packed_doc_vec, doc_id)
#         manager.doc_insertion += 1
#         if manager.doc_insertion >= epoch_threshold:
#             maintenance_cycle(manager)
#             secondary_reassignment(manager)
#             manager.doc_insertion = 0

def live_ingestion(manager: Manager, packed_doc_matrix: torch.Tensor):
    for packed_doc_vec in packed_doc_matrix:
        if manager.free_doc_idx:
            doc_id = manager.free_doc_idx.pop()
            manager.global_packed_doc_matrix[doc_id] = packed_doc_vec
        else:
            manager.resize_buffer()
            manager.global_packed_doc_matrix[manager.global_doc_count] = packed_doc_vec
            doc_id = manager.global_doc_count
            manager.global_doc_count += 1
        doc_routing(manager, packed_doc_vec, doc_id)
        manager.doc_insertion += 1
        if manager.doc_insertion >= epoch_threshold:
            maintenance_cycle(manager)
            secondary_reassignment(manager)
            manager.doc_insertion = 0

def orphan_reassignment(manager: Manager):
    orphan_id = list(manager.orphan_doc)
    manager.orphan_doc.clear()
    for doc_id in orphan_id:
        packed_doc_vec = manager.global_packed_doc_matrix[doc_id]
        doc_routing(manager, packed_doc_vec, doc_id)
