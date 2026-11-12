from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.manager import Manager

import torch
import math
from src.utils.warm_up_func import all_to_all_hamming_dist_matrix
from src.utils.bitops import hamming_weight, batch_unpacking_bits, packing_bits, packing_bits_batch, single_unpacking_bits
from src.config import D, Cmax, secondary_margin, secondary_cap
from src.utils.NBC_health_func import batch_aggregated_health_cal, batch_eff_mask_creation, batch_signal_density_cal, batch_semantic_strength_cal
from src.utils.distance_func import norm_mask_dist_cal, DCDD_abs
from src.utils.warm_up_func import batch_threshold_cal, global_base_cluster_threshold_cal

def triage_dirty_mature_queue(manager: Manager) -> torch.Tensor:
    if manager.dirty_mature_queue:
        dirty_matured_idx_tensor = torch.tensor(list(manager.dirty_mature_queue), device = manager.device)
        dirty_matured_accumulator_matrix = manager.base_accumulator_matrix[dirty_matured_idx_tensor]
        dirty_matured_doc_count_tensor = manager.base_doc_count_tensor[dirty_matured_idx_tensor]
        eff_mask_matrix, significant_bit_count_tensor = batch_eff_mask_creation(dirty_matured_accumulator_matrix, dirty_matured_doc_count_tensor, manager.M, manager.Nstable)
        manager.base_mask_matrix[dirty_matured_idx_tensor] = eff_mask_matrix 
        sd_tensor = batch_signal_density_cal(significant_bit_count_tensor, D)

        ss_tensor = batch_semantic_strength_cal(eff_mask_matrix, dirty_matured_accumulator_matrix, dirty_matured_doc_count_tensor, significant_bit_count_tensor)
        manager.base_semantic_strength_tensor[dirty_matured_idx_tensor] = ss_tensor
        dirty_aggregated_health_tensor = sd_tensor * ss_tensor
        manager.base_aggregated_health_tensor[dirty_matured_idx_tensor] = dirty_aggregated_health_tensor

        MU_idx_mask = dirty_aggregated_health_tensor < manager.health_floor
        MU_idx_tensor = dirty_matured_idx_tensor[MU_idx_mask]

        MH_idx_mask = ~MU_idx_mask
        MH_overgrown_mask = dirty_matured_doc_count_tensor >= manager.Nsplit
        MH_split_mask = MH_idx_mask & MH_overgrown_mask

        MH_overgrown_idx_tensor = dirty_matured_idx_tensor[MH_split_mask]

        manager.dirty_mature_queue.clear()
        return MU_idx_tensor, MH_overgrown_idx_tensor
    
    else:
        empty_tensor = torch.empty(0, dtype = torch.int64, device = manager.device)
        return empty_tensor, empty_tensor


def db_FPA(manager: Manager, cluster_id: int) -> tuple[int,int]:
    target_cluster = manager.base_cluster_list[cluster_id]
    target_cluster_doc_global_idx_tensor = target_cluster.doc_ids_list
    doc_matrix = manager.global_packed_doc_matrix[target_cluster_doc_global_idx_tensor]
    num_doc = doc_matrix.shape[0]
    sample_size = min(num_doc, 300)
    sample_indices = torch.randperm(num_doc, device = manager.device)[ : sample_size]
    sample_packed_doc_matrix = doc_matrix[sample_indices]
    distance_matrix = all_to_all_hamming_dist_matrix(sample_packed_doc_matrix)
    avg_dist_tensor = torch.mean(distance_matrix.to(torch.float32), dim = 0)
    dense_value_tensor, dense_indices_tensor = torch.topk(avg_dist_tensor, int(sample_size * 0.5), largest = False)
    anchor_1_idx = dense_indices_tensor[0]
    furthest_relative_idx = torch.argmax(distance_matrix[anchor_1_idx][dense_indices_tensor], dim = 0).item()
    anchor_2_idx = dense_indices_tensor[furthest_relative_idx]
    global_anchor_1_idx = target_cluster_doc_global_idx_tensor[sample_indices[anchor_1_idx].item()]
    global_anchor_2_idx = target_cluster_doc_global_idx_tensor[sample_indices[anchor_2_idx].item()]
    return global_anchor_1_idx, global_anchor_2_idx

def MU_split(manager: Manager, cluster_id: int):
    parent_H = manager.base_aggregated_health_tensor[cluster_id]
    anchor_1_idx, anchor_2_idx = db_FPA(manager, cluster_id)
    anchor_1_doc = manager.global_packed_doc_matrix[anchor_1_idx]
    anchor_2_doc = manager.global_packed_doc_matrix[anchor_2_idx]
    stacked_anchors_3d = torch.stack([anchor_1_doc, anchor_2_doc]).unsqueeze(0)
    target_cluster = manager.base_cluster_list[cluster_id]
    target_cluster_doc_global_idx_tensor = torch.tensor(target_cluster.doc_ids_list, dtype = torch.int64, device = manager.device)
    doc_matrix = manager.global_packed_doc_matrix[target_cluster_doc_global_idx_tensor]
    doc_matrix_3d = doc_matrix.unsqueeze(1)
    xor_result = torch.bitwise_xor(stacked_anchors_3d, doc_matrix_3d)
    distance_matrix = hamming_weight(xor_result)
    min_dist, chosen_anchor_idx = torch.min(distance_matrix, dim = 1)
    anchor_1_mask = chosen_anchor_idx == 0
    anchor_2_mask = ~anchor_1_mask
    survived_doc_mask = min_dist <= manager.init_base_threshold
    irrelevant_doc_mask = ~survived_doc_mask
    irrelevant_global_doc_idx_list = target_cluster_doc_global_idx_tensor[irrelevant_doc_mask]
    manager.orphan_doc.update(irrelevant_global_doc_idx_list.tolist())
    anchor_1_doc_local_idx = anchor_1_mask & survived_doc_mask
    anchor_1_doc_global_idx = target_cluster_doc_global_idx_tensor[anchor_1_doc_local_idx]
    anchor_1_packed_doc_matrix = manager.global_packed_doc_matrix[anchor_1_doc_global_idx]
    anchor_1_unpacked_doc_matrix = batch_unpacking_bits(anchor_1_packed_doc_matrix, D)
    anchor_1_accumulator = torch.sum(anchor_1_unpacked_doc_matrix, dim = 0).unsqueeze(0)
    anchor_1_doc_count = torch.tensor([anchor_1_packed_doc_matrix.shape[0]], dtype = torch.int32, device = manager.device)
    anchor_1_H, anchor_1_mask, anchor_1_ss = batch_aggregated_health_cal(anchor_1_accumulator, anchor_1_doc_count, manager.M, manager.Nstable, D)
    anchor_1_H = anchor_1_H.item()             
    anchor_1_mask = anchor_1_mask.squeeze(0)
    anchor_1_ss = anchor_1_ss.item()    
    is_a1_matured = anchor_1_doc_count >= manager.Nstable
    commit_a1 = (is_a1_matured and (anchor_1_H >= manager.health_floor)) or (not is_a1_matured and anchor_1_H >= parent_H)
    if not commit_a1:
        manager.orphan_doc.update(anchor_1_doc_global_idx.tolist())
    else:
        manager.packed_base_centroid_matrix[cluster_id] = packing_bits((anchor_1_accumulator.squeeze(0) > (anchor_1_doc_count * 0.5)).to(torch.bool))
        manager.base_accumulator_matrix[cluster_id] = anchor_1_accumulator
        manager.base_mask_matrix[cluster_id] = anchor_1_mask
        manager.base_doc_count_tensor[cluster_id] = anchor_1_doc_count
        manager.base_semantic_strength_tensor[cluster_id] = anchor_1_ss
        manager.base_aggregated_health_tensor[cluster_id] = anchor_1_H
        target_cluster.doc_ids_list = anchor_1_doc_global_idx.tolist()
        manager.base_maturity_status_tensor[cluster_id] = is_a1_matured  

    anchor_2_doc_local_idx = anchor_2_mask & survived_doc_mask
    anchor_2_doc_global_idx = target_cluster_doc_global_idx_tensor[anchor_2_doc_local_idx]
    anchor_2_packed_doc_matrix = manager.global_packed_doc_matrix[anchor_2_doc_global_idx]
    anchor_2_unpacked_doc_matrix = batch_unpacking_bits(anchor_2_packed_doc_matrix, D)
    anchor_2_accumulator = torch.sum(anchor_2_unpacked_doc_matrix, dim = 0).unsqueeze(0)
    anchor_2_doc_count = torch.tensor([anchor_2_packed_doc_matrix.shape[0]], dtype = torch.int32, device = manager.device)
    anchor_2_H, anchor_2_mask, anchor_2_ss = batch_aggregated_health_cal(anchor_2_accumulator, anchor_2_doc_count, manager.M, manager.Nstable, D)
    is_a2_matured = anchor_2_doc_count >= manager.Nstable
    commit_a2 = (is_a2_matured and (anchor_2_H >= manager.health_floor)) or (not is_a2_matured and anchor_2_H >= parent_H)
    if not commit_a2:
        manager.orphan_doc.update(anchor_2_doc_global_idx.tolist())
    else:
        if commit_a2 and not commit_a1:
            manager.packed_base_centroid_matrix[cluster_id] = packing_bits((anchor_2_accumulator.squeeze(0) > (anchor_2_doc_count * 0.5)).to(torch.bool))
            manager.base_accumulator_matrix[cluster_id] = anchor_2_accumulator
            manager.base_mask_matrix[cluster_id] = anchor_2_mask
            manager.base_doc_count_tensor[cluster_id] = anchor_2_doc_count
            manager.base_semantic_strength_tensor[cluster_id] = anchor_2_ss
            manager.base_aggregated_health_tensor[cluster_id] = anchor_2_H
            target_cluster.doc_ids_list = anchor_2_doc_global_idx.tolist()
            manager.base_maturity_status_tensor[cluster_id] = is_a2_matured

        elif commit_a2 and commit_a1:
            manager.resize_buffer()
            parent_supercluster_id = manager.bottom_up_map[cluster_id]
            new_base_cluster = manager.register_new_split_children(anchor_2_accumulator, anchor_2_packed_doc_matrix, anchor_2_mask, anchor_2_ss, anchor_2_H, anchor_2_doc_global_idx.tolist(), parent_supercluster_id)
            new_cluster_id = new_base_cluster.base_cluster_id
            manager.base_maturity_status_tensor[new_cluster_id] = is_a2_matured

    if not commit_a1 and not commit_a2:
        manager.orphan_doc.update(target_cluster_doc_global_idx_tensor.tolist())
        parent_supercluster_id = manager.bottom_up_map[cluster_id]
        manager.top_down_map[parent_supercluster_id].remove(cluster_id)
        del manager.bottom_up_map[cluster_id]
        manager.base_cluster_list[cluster_id] = None
        manager.base_doc_count_tensor[cluster_id] = 0      
        manager.free_base_idx.add(cluster_id)
        manager.base_maturity_status_tensor[cluster_id] = False
        manager.dirty_learning_queue.discard(cluster_id)


def MH_split(manager: Manager, cluster_id: int):
    parent_id = manager.bottom_up_map[cluster_id]
    legacy_mask = manager.base_mask_matrix[cluster_id]
    splitting_cluster = manager.base_cluster_list[cluster_id]
    splitting_cluster_doc_global_idx_tensor = torch.tensor(splitting_cluster.doc_ids_list, dtype = torch.int64, device = manager.device)
    packed_cluster_doc_matrix = manager.global_packed_doc_matrix[splitting_cluster_doc_global_idx_tensor]
    unpacked_cluster_doc_matrix = batch_unpacking_bits(packed_cluster_doc_matrix, D)
    unpacked_cluster_doc_matrix_3d = unpacked_cluster_doc_matrix.unsqueeze(1)

    global_anchor_1_idx, global_anchor_2_idx = db_FPA(manager, cluster_id)

    anchor_1_doc = manager.global_packed_doc_matrix[global_anchor_1_idx]
    anchor_2_doc = manager.global_packed_doc_matrix[global_anchor_2_idx]

    stacked_anchor_matrix_2d = torch.stack([anchor_1_doc, anchor_2_doc])
    unpacked_stacked_anchor_matrix_3d = batch_unpacking_bits(stacked_anchor_matrix_2d, D).unsqueeze(0)
    norm_mask_dist_tensor = norm_mask_dist_cal(unpacked_stacked_anchor_matrix_3d, unpacked_cluster_doc_matrix_3d, legacy_mask)
    min_dist, chosen_anchor = torch.min(norm_mask_dist_tensor, dim = 1)
    anchor_1_mask = chosen_anchor == 0
    anchor_2_mask = ~anchor_1_mask
    
    anchor_1_doc_global_idx = splitting_cluster_doc_global_idx_tensor[anchor_1_mask]
    anchor_1_unpack_doc_matrix = unpacked_cluster_doc_matrix[anchor_1_mask]
    anchor_1_accumulator = torch.sum(anchor_1_unpack_doc_matrix, dim = 0).unsqueeze(0)
    anchor_1_doc_count = torch.tensor([anchor_1_unpack_doc_matrix.shape[0]], dtype = torch.int32, device = manager.device)
    anchor_1_H, anchor_1_mask, anchor_1_ss = batch_aggregated_health_cal(anchor_1_accumulator, anchor_1_doc_count, manager.M, manager.Nstable, D)
    is_a1_matured = anchor_1_doc_count >= manager.Nstable


    anchor_2_doc_global_idx = splitting_cluster_doc_global_idx_tensor[anchor_2_mask]
    anchor_2_unpack_doc_matrix = unpacked_cluster_doc_matrix[anchor_2_mask]
    anchor_2_accumulator = torch.sum(anchor_2_unpack_doc_matrix, dim = 0).unsqueeze(0)
    anchor_2_doc_count = torch.tensor([anchor_2_unpack_doc_matrix.shape[0]], dtype = torch.int32, device = manager.device)
    anchor_2_H, anchor_2_mask, anchor_2_ss = batch_aggregated_health_cal(anchor_2_accumulator, anchor_2_doc_count, manager.M, manager.Nstable, D)
    is_a2_matured = anchor_2_doc_count >= manager.Nstable

    # if none of the anchor clusters is matured = abort            
    if not (is_a1_matured or is_a2_matured):
        return 

    # if a1 is matured but not healthy = abort
    if is_a1_matured and not (anchor_1_H >= manager.health_floor):
        return 

    # if a2 is matured but not healthy = abort
    if is_a2_matured and not (anchor_2_H >= manager.health_floor):
        return
    
    #commit split
    manager.resize_buffer()
    manager.base_cluster_list[cluster_id] = None
    manager.top_down_map[parent_id].remove(cluster_id)
    del manager.bottom_up_map[cluster_id]
    manager.free_base_idx.add(cluster_id)
    a1_cluster = manager.register_new_split_children(anchor_1_accumulator, anchor_1_unpack_doc_matrix, anchor_1_mask, anchor_1_ss, anchor_1_H, anchor_1_doc_global_idx.tolist(), parent_id)
    manager.base_maturity_status_tensor[a1_cluster.base_cluster_id] = is_a1_matured
    a2_cluster = manager.register_new_split_children(anchor_2_accumulator, anchor_2_unpack_doc_matrix, anchor_2_mask, anchor_2_ss, anchor_2_H, anchor_2_doc_global_idx.tolist(), parent_id)
    manager.base_maturity_status_tensor[a2_cluster.base_cluster_id] = is_a2_matured
    return [a1_cluster.base_cluster_id, a2_cluster.base_cluster_id]

def learning_queue_GA_triage(manager: Manager) -> list[tuple[int, int]]:
    """
    Evaluates Growth Acceleration (GA) merges.
    Goal: Find sibling clusters where J(child_A, child_B) > max(J(child_A, parent_A), J(child_B, parent_B))
    
    Shape Glossary:
    N_dirty : Total number of clusters pulled from the dirty queue.
    N       : Total number of VALID candidate clusters (non-empty masks).
    D       : Number of bits in the mask.
    M       : Max dictionary key + 1 (used for the fast GPU lookup array).

    Index Glossary:
    [GLOBAL ID]   : The absolute ID number of a cluster in the Manager system (e.g., Cluster 5042).
    [LOCAL INDEX] : The relative 0-based coordinate within these temporary matrices (e.g., Row 5).
    [MASK/VALUE]  : Contains math values, boolean flags, or mask bits (not an ID or Index).
    """
    if not manager.dirty_learning_queue:
        empty = torch.empty(0, dtype=torch.int64, device=manager.device)
        return empty, empty

    # PHASE 1: QUEUE FILTERING (Isolate non-empty masks)
    dirty_idx_list = [i for i in manager.dirty_learning_queue if manager.base_cluster_list[i] is not None]
    if not dirty_idx_list:
        empty = torch.empty(0, dtype=torch.int64, device=manager.device)
        return empty, empty    
    dirty_idx_tensor = torch.tensor(dirty_idx_list, dtype = torch.int32, device = manager.device)  # shape: [N_dirty] | Content: [GLOBAL ID]
    
    base_mask_matrix, base_mask_popcount_tensor = batch_eff_mask_creation(manager.base_accumulator_matrix[dirty_idx_tensor],
                                                                    manager.base_doc_count_tensor[dirty_idx_tensor],
                                                                    manager.M,
                                                                    0)
    candidate_mask = base_mask_popcount_tensor > 0                                               # shape: [N_dirty] | Content: [MASK/VALUE] (Boolean)
    candidate_idx_tensor = dirty_idx_tensor[candidate_mask]                                      # shape: [N] | Content: [GLOBAL ID] (Valid Candidates)
    
    if candidate_idx_tensor.numel() == 0:
        empty = torch.empty(0, dtype=torch.int64, device=manager.device)
        return empty, empty
    
    # Cast to float here so the GPU can use matrix multiplication later
    candidate_mask_matrix = base_mask_matrix[candidate_mask].to(torch.float32)           # shape: [N, D] | Content: [MASK/VALUE]


    # PHASE 2: Create look up tensor
    max_children = max(manager.bottom_up_map.keys())
    
    # Create array where Index = [GLOBAL ID] of Child, Value = [GLOBAL ID] of Parent
    lookup_tensor = torch.full((max_children + 1,), -1, dtype = torch.int32, device = manager.device) # shape: [M] | Content: [GLOBAL ID] (Parent IDs)
    children_id_tensor = torch.tensor(list(manager.bottom_up_map.keys()), dtype = torch.int32 , device = manager.device) # Content: [GLOBAL ID]
    parent_id_tensor = torch.tensor(list(manager.bottom_up_map.values()), dtype = torch.int32, device = manager.device)  # Content: [GLOBAL ID]
    lookup_tensor[children_id_tensor] = parent_id_tensor                                         # shape: [M] | Content: [GLOBAL ID]

    candidate_parent_id_tensor = lookup_tensor[candidate_idx_tensor]                             # shape: [N] | Content: [GLOBAL ID] (Parent IDs)
    # [PARKED: super-mask GA] The child-to-PARENT super Jaccard is COMMENTED OUT, not deleted.
    #   Why now: sup_mask_matrix is never populated (always empty) -> child_parent_jaccard is always 0,
    #   so today it is a no-op and the master condition below just uses `0` (behaviour-preserving).
    #   To REVIVE (post-A1 experiment): derive a real super mask from base ACCUMULATORS (reliability scales
    #   with total docs, not #children), then re-enable every `# [PARKED: super-mask GA]` line below and
    #   restore the master condition to `> child_parent_max_sim`.
    #   KEEP (live, not parked): same_parent_mask -- the super *scoping*.
    # parent_mask_matrix = manager.sup_mask_matrix[candidate_parent_id_tensor].to(torch.float32) # [PARKED: super-mask GA]


    # PHASE 3: JACCARD MATH (Jaccard = Intersection / Union)
    candidate_mask_popcount_tensor = base_mask_popcount_tensor[candidate_mask]                   # shape: [N] | Content: [MASK/VALUE]
    # parent_mask_popcount_tensor = torch.sum(parent_mask_matrix, dim = 1)   # [PARKED: super-mask GA]

    # --- 3A: Child-to-Child (All-to-All 2D Grid) ---
    # Intersection: Matrix multiplication forces every row to check every column (we already cast the mask to float)
    child_child_jaccard_numerator_matrix = torch.matmul(candidate_mask_matrix, candidate_mask_matrix.T) # shape: [N, N] | Content: [MASK/VALUE]

    # Union: (|A| + |B|) - |A intersect B|. Unsqueeze triggers broadcasting into a grid.
    child_child_jaccard_denominator_matrix = (candidate_mask_popcount_tensor.unsqueeze(0) + candidate_mask_popcount_tensor.unsqueeze(1) - child_child_jaccard_numerator_matrix).clamp(min = 1e-7) # shape: [N, N] | Content: [MASK/VALUE]
    child_child_jaccard_sim_tensor = child_child_jaccard_numerator_matrix * torch.reciprocal(child_child_jaccard_denominator_matrix)  # shape: [N, N] | Content: [MASK/VALUE]

    # [PARKED: super-mask GA] --- 3B: Child-to-Parent (1-to-1 Aligned 1D List) ---
    # # Intersection: Element-wise '*' keeps it 1-to-1, sum() crushes the D dimension.
    # child_parent_jaccard_numerator_tensor = torch.sum(candidate_mask_matrix * parent_mask_matrix, dim = 1) # shape: [N] | Content: [MASK/VALUE]
    #
    # # Union: (|A| + |B|) - |A intersect B|
    # child_parent_jaccard_denominator_tensor = (candidate_mask_popcount_tensor + parent_mask_popcount_tensor - child_parent_jaccard_numerator_tensor).clamp(min = 1e-7)  # shape: [N] | Content: [MASK/VALUE]
    # child_parent_jaccard_sim_tensor = child_parent_jaccard_numerator_tensor * torch.reciprocal(child_parent_jaccard_denominator_tensor)  # shape: [N] | Content: [MASK/VALUE]


    # PHASE 4: SIBLING MATCHMAKING (Building the final condition grids)
    # Expand 1D arrays into N x N grids so they can overlay the Child-to-Child grid
    # child_parent_max_sim = torch.maximum(child_parent_jaccard_sim_tensor.unsqueeze(0), child_parent_jaccard_sim_tensor.unsqueeze(1)) # [PARKED: super-mask GA]
    
    # Checks if [GLOBAL ID] == [GLOBAL ID] across the grid(same parent)
    same_parent_mask = candidate_parent_id_tensor.unsqueeze(0) == candidate_parent_id_tensor.unsqueeze(1) # shape: [N, N] | Content: [MASK/VALUE] (Boolean)

    # Wipe out the diagonal (self-comparisons) and lower triangle (duplicates)
    n = candidate_idx_tensor.shape[0]
    upper_triangle_mask = torch.triu(torch.ones(n, n, dtype = torch.bool, device = manager.device), diagonal = 1) # shape: [N, N] | Content: [MASK/VALUE] (Boolean)

    # Master Condition: Apply all rules together
    # [PARKED: super-mask GA] parent bar disabled (super mask empty) -> use 0. Original preserved below for revival:
    # valid_GA_mask = (child_child_jaccard_sim_tensor > child_parent_max_sim) & same_parent_mask & upper_triangle_mask # shape: [N, N] | Content: [MASK/VALUE] (Boolean)
    valid_GA_mask = (child_child_jaccard_sim_tensor > 0) & same_parent_mask & upper_triangle_mask # shape: [N, N] | Content: [MASK/VALUE] (Boolean)


    # PHASE 5: EXTRACTION (Matrix coordinates back to Global IDs)
    # Extract the local matrix coordinates where the master condition is True
    row_indices, col_indices = torch.nonzero(valid_GA_mask, as_tuple = True)                     # shape: [P] | Content: [LOCAL INDEX] (0 to N-1)
    
    # Translate [LOCAL INDEX] back to the manager's [GLOBAL ID] using the candidate list
    eligible_cluster_a_idx_tensor = candidate_idx_tensor[row_indices]                                       # shape: [P] | Content: [GLOBAL ID]
    eligible_cluster_b_idx_tensor = candidate_idx_tensor[col_indices]                                       # shape: [P] | Content: [GLOBAL ID]

    return eligible_cluster_a_idx_tensor, eligible_cluster_b_idx_tensor

def growth_acceleration(manager: Manager, eligible_cluster_a_idx_tensor: torch.Tensor, eligible_cluster_b_idx_tensor: torch.Tensor):
    if eligible_cluster_a_idx_tensor.numel() == 0 :
        return
    
    doc_count_tensor_a = manager.base_doc_count_tensor[eligible_cluster_a_idx_tensor]  # 1d tensor
    doc_count_tensor_b = manager.base_doc_count_tensor[eligible_cluster_b_idx_tensor]  # 1d tensor

    accumulator_a = manager.base_accumulator_matrix[eligible_cluster_a_idx_tensor]  # 2d tensor
    accumulator_b = manager.base_accumulator_matrix[eligible_cluster_b_idx_tensor]  #2d tensor

    expected_noise_floor_a_tensor = doc_count_tensor_a * 0.5  # 1d tensor
    expected_noise_floor_b_tensor = doc_count_tensor_b * 0.5  # 1d tensor

    safe_sqrt_a = torch.sqrt(doc_count_tensor_a.to(torch.float32)).clamp(1)  # 1d tensor
    safe_sqrt_b = torch.sqrt(doc_count_tensor_b.to(torch.float32)).clamp(1)  # 1d tensor

    norm_factor_tensor_a = torch.reciprocal(safe_sqrt_a) * 2  # 1d tensor
    norm_factor_tensor_b = torch.reciprocal(safe_sqrt_b) * 2  # 1d tensor

    NBC_a_tensor = torch.abs(accumulator_a - expected_noise_floor_a_tensor.unsqueeze(1)) * norm_factor_tensor_a.unsqueeze(1)  # 2d tensor
    NBC_b_tensor = torch.abs(accumulator_b - expected_noise_floor_b_tensor.unsqueeze(1)) * norm_factor_tensor_b.unsqueeze(1)  # 2d tensor

    avg_NBC_a = torch.sum(NBC_a_tensor, dim = 1) / D  # 1d tensor
    avg_NBC_b = torch.sum(NBC_b_tensor, dim = 1) / D  # 1d tensor

    #Weighted expected confidence
    inv_ab_doc_count = torch.reciprocal(doc_count_tensor_a + doc_count_tensor_b)
    WEC_tensor = ((doc_count_tensor_a * avg_NBC_a) + (doc_count_tensor_b * avg_NBC_b)) * inv_ab_doc_count

    #compute actual confidence of the merge
    accumulator_c = accumulator_a + accumulator_b
    doc_count_c = doc_count_tensor_a + doc_count_tensor_b
    expected_noise_floor_c = doc_count_c * 0.5
    safe_sqrt_c = torch.sqrt(doc_count_c.to(torch.float32)).clamp(1)
    norm_factor_c = torch.reciprocal(safe_sqrt_c) * 2

    NBC_c = torch.abs(accumulator_c - expected_noise_floor_c.unsqueeze(1)) * norm_factor_c.unsqueeze(1)
    actual_NBC_c = torch.sum(NBC_c, dim = 1) / D

    #filtering valid clusters for merge
    valid_merge_mask = actual_NBC_c >= WEC_tensor
    valid_idx_a = eligible_cluster_a_idx_tensor[valid_merge_mask]
    valid_idx_b = eligible_cluster_b_idx_tensor[valid_merge_mask]
    valid_c = actual_NBC_c[valid_merge_mask]
    valid_accumulator_c = accumulator_c[valid_merge_mask]
    valid_doc_count_c = doc_count_c[valid_merge_mask]
    if valid_idx_a.numel() == 0:
        return

    sorted_NBC_idx_tensor = torch.argsort(valid_c, descending = True)
    sorted_idx_a = valid_idx_a[sorted_NBC_idx_tensor]
    sorted_idx_b = valid_idx_b[sorted_NBC_idx_tensor]

    list_a = sorted_idx_a.tolist()
    list_b = sorted_idx_b.tolist()
    list_c = sorted_NBC_idx_tensor.tolist()

    seen = set()
    best_merge_a_idx = []
    best_merge_b_idx = []
    merge_conf_result_idx = []
    for i in range(len(list_a)):
        id_a = list_a[i]
        id_b = list_b[i]
        id_c = list_c[i]
        if id_a in seen or id_b in seen:
            continue
        best_merge_a_idx.append(id_a)
        best_merge_b_idx.append(id_b)
        merge_conf_result_idx.append(id_c)
        seen.add(id_a)
        seen.add(id_b)
        #cluster A absorb B
        manager.base_cluster_list[id_a].doc_ids_list.extend(manager.base_cluster_list[id_b].doc_ids_list)
        parent_b = manager.bottom_up_map[id_b]

        manager.top_down_map[parent_b].remove(id_b)
        del manager.bottom_up_map[id_b]
        manager.free_base_idx.add(id_b)
        manager.base_cluster_list[id_b] = None
        manager.dirty_learning_queue.discard(id_b)
        manager.dirty_mature_queue.discard(id_b)

    best_merge_a_idx_tensor = torch.tensor(best_merge_a_idx, dtype = torch.int64, device = manager.device)
    merge_row_idx_tensor = torch.tensor(merge_conf_result_idx, dtype = torch.int64, device = manager.device)

    #update cluster states in manager
    H_tensor, mask_matrix, ss_tensor = batch_aggregated_health_cal(valid_accumulator_c[merge_row_idx_tensor], valid_doc_count_c[merge_row_idx_tensor], manager.M, manager.Nstable, D)
    manager.base_aggregated_health_tensor[best_merge_a_idx_tensor] = H_tensor
    manager.base_mask_matrix[best_merge_a_idx_tensor] = mask_matrix
    manager.base_semantic_strength_tensor[best_merge_a_idx_tensor] = ss_tensor
    manager.packed_base_centroid_matrix[best_merge_a_idx_tensor] = packing_bits_batch((valid_accumulator_c[merge_row_idx_tensor] > (valid_doc_count_c[merge_row_idx_tensor].unsqueeze(1) * 0.5)).to(torch.bool))
    manager.base_accumulator_matrix[best_merge_a_idx_tensor] = valid_accumulator_c[merge_row_idx_tensor]
    manager.base_doc_count_tensor[best_merge_a_idx_tensor] = valid_doc_count_c[merge_row_idx_tensor]
    manager.base_maturity_status_tensor[best_merge_a_idx_tensor] = (valid_doc_count_c[merge_row_idx_tensor] >= manager.Nstable)
    manager.base_cluster_assignment_threshold_tensor[best_merge_a_idx_tensor], manager.base_cluster_retrieval_threshold_tensor[best_merge_a_idx_tensor] = batch_threshold_cal(manager, ss_tensor, H_tensor, valid_doc_count_c[merge_row_idx_tensor])
    matured_mask = manager.base_maturity_status_tensor[best_merge_a_idx_tensor]
    for a_id in best_merge_a_idx_tensor[matured_mask].tolist():
        manager.dirty_learning_queue.discard(a_id)
        manager.dirty_mature_queue.add(a_id)

def absorption(manager: Manager):
    if len(manager.dirty_learning_queue) == 0:
        return
    
    dirty_cluster_id_list = list(manager.dirty_learning_queue)

    for learning_id in dirty_cluster_id_list:
        if learning_id not in manager.bottom_up_map:
            continue
        parent_id = manager.bottom_up_map[learning_id]
        children_ids_list = manager.top_down_map[parent_id]
        children_ids_tensor = torch.tensor(children_ids_list, dtype = torch.int32, device = manager.device)
        children_H = manager.base_aggregated_health_tensor[children_ids_list]
        children_doc_count = manager.base_doc_count_tensor[children_ids_list]
        healthy_mask = children_H >= manager.health_floor
        matured_mask = children_doc_count >= manager.Nstable
        MH_mask = healthy_mask & matured_mask & (children_ids_tensor != learning_id)
        MH_children_ids_tensor =  children_ids_tensor[MH_mask]
        
        if len(MH_children_ids_tensor) < 1:
            continue
        learning_centroid = single_unpacking_bits(manager.packed_base_centroid_matrix[learning_id], D)
        MH_centroid_matrix = batch_unpacking_bits(manager.packed_base_centroid_matrix[MH_children_ids_tensor], D)
        MH_mask_matrix = manager.base_mask_matrix[MH_children_ids_tensor]
        learning_cluster = manager.base_cluster_list[learning_id]
        learning_doc_ids_list = learning_cluster.doc_ids_list
        learning_packed_doc_matrix = manager.global_packed_doc_matrix[learning_doc_ids_list]
        learning_unpacked_doc_matrix = batch_unpacking_bits(learning_packed_doc_matrix, D)
        DCDD_score_tensor = DCDD_abs(manager, learning_centroid, MH_centroid_matrix, MH_mask_matrix, D)
        min_DCDD_tensor, best_local_idx = torch.topk(DCDD_score_tensor, k = min(3, len(DCDD_score_tensor)), largest = False)
        global_MH_ids = MH_children_ids_tensor[best_local_idx]
        MH_threshold = manager.base_cluster_assignment_threshold_tensor[global_MH_ids]
        suitable_MH_mask = min_DCDD_tensor <= MH_threshold
        suitable_MH_ids = global_MH_ids[suitable_MH_mask]
        
        if len(suitable_MH_ids) < 1:
            continue

        learning_doc_ids_tensor = torch.tensor(learning_doc_ids_list, dtype = torch.int32, device = manager.device)

        absorbed_doc = set()
        for MH_id in suitable_MH_ids:
            MH_centroid = single_unpacking_bits(manager.packed_base_centroid_matrix[MH_id], D)
            MH_mask = manager.base_mask_matrix[MH_id]
            doc_DCDD_tensor = DCDD_abs(manager, learning_unpacked_doc_matrix, MH_centroid, MH_mask, D)
            passed_doc_mask = doc_DCDD_tensor <= manager.base_cluster_assignment_threshold_tensor[MH_id]
            passed_packed_doc_matrix = learning_packed_doc_matrix[passed_doc_mask]

            passed_doc_id_tensor = learning_doc_ids_tensor[passed_doc_mask]

            for doc_vec, doc_id in zip(passed_packed_doc_matrix, passed_doc_id_tensor):
                if doc_id.item() in absorbed_doc:
                    continue
                manager.bundling(MH_id.item(), doc_vec, doc_id.item())
                absorbed_doc.add(doc_id.item())

            manager.cal_base_centroid(MH_id.item())
        
        orphan_doc_ids = set(learning_doc_ids_list) - absorbed_doc
        manager.orphan_doc.update(orphan_doc_ids)
        
        supercluster_parent_id = manager.bottom_up_map[learning_id]
        manager.top_down_map[supercluster_parent_id].remove(learning_id)
        del manager.bottom_up_map[learning_id]
        manager.base_cluster_list[learning_id] = None
        manager.base_doc_count_tensor[learning_id] = 0
        manager.free_base_idx.add(learning_id)
        manager.base_maturity_status_tensor[learning_id] = False
        manager.dirty_learning_queue.discard(learning_id)

def derive_supercluster(manager: Manager):
    active_base_ids = [base_cluster for base_cluster in range(manager.max_base_cluster_idx)
                       if manager.base_cluster_list[base_cluster] is not None and int(manager.base_doc_count_tensor[base_cluster]) > 0]

    num_anchor_required = int(math.ceil(len(active_base_ids) / Cmax))
    active_base_ids_tensor = torch.tensor(active_base_ids, dtype = torch.int32, device = manager.device)
    active_base_centroid_matrix = manager.packed_base_centroid_matrix[active_base_ids_tensor]
    distance_matrix = all_to_all_hamming_dist_matrix(active_base_centroid_matrix) 

    avg_dist_tensor = torch.mean(distance_matrix.to(torch.float32), dim = 0)
    dense_value_tensor, dense_indices_tensor = torch.topk(avg_dist_tensor, max(int(len(active_base_ids) * 0.5), 1), largest = False)
    anchor_ids_list = []
    anchor_1_idx = dense_indices_tensor[0].item()
    anchor_ids_list.append(anchor_1_idx)

    
    current_num_anchor = len(anchor_ids_list)
    for i in range(num_anchor_required - current_num_anchor):
        dist_to_anchor_tensor = distance_matrix[torch.tensor(anchor_ids_list, dtype = torch.int32, device = manager.device)]
        min_dist_val_tensor, min_dist_idx_tensor = torch.min(dist_to_anchor_tensor, dim = 0)
        valid_candidate_dist_tensor = min_dist_val_tensor[dense_indices_tensor]
        new_anchor_local_idx = torch.argmax(valid_candidate_dist_tensor)
        new_anchor_idx = dense_indices_tensor[new_anchor_local_idx].item()
        anchor_ids_list.append(new_anchor_idx)

    base_to_anchor_dist_tensor = distance_matrix[ : , anchor_ids_list]
    closest_anchor_idx_tensor = torch.argmin(base_to_anchor_dist_tensor, dim = 1)
    anchor_accumulator_matrix = torch.zeros((len(anchor_ids_list), D), dtype = torch.int32, device = manager.device)
    active_base_cluster_accumulator = manager.base_accumulator_matrix[active_base_ids_tensor].to(torch.int32)
    anchor_accumulator_matrix.index_add_(0, closest_anchor_idx_tensor, active_base_cluster_accumulator)
    children_doc_count_tensor = manager.base_doc_count_tensor[active_base_ids_tensor]
    anchor_doc_count_tensor = torch.zeros(len(anchor_ids_list), dtype = torch.int32, device = manager.device)
    anchor_doc_count_tensor.index_add_(0, closest_anchor_idx_tensor, children_doc_count_tensor)
    super_centroid_matrix = anchor_accumulator_matrix > (anchor_doc_count_tensor.unsqueeze(1) * 0.5)
    manager.packed_sup_centroid_matrix[ : len(anchor_ids_list)] = packing_bits_batch(super_centroid_matrix)
    
    manager.top_down_map = {}
    manager.bottom_up_map = {}
    manager.super_less_base_cluster = set()
    manager.max_supercluster_idx = len(anchor_ids_list)
    for super_id in range(len(anchor_ids_list)):
        children_global_id = active_base_ids_tensor[closest_anchor_idx_tensor == super_id]
        manager.top_down_map[super_id] = children_global_id.tolist()
        for i, child_id in enumerate(children_global_id.tolist()):
            manager.bottom_up_map[child_id] = super_id

def secondary_reassignment(manager: Manager):
    manager.secondary_base_idx_tensor[ : manager.global_doc_count] = -1
    active_base_ids = [base_cluster for base_cluster in range(manager.max_base_cluster_idx)
                       if manager.base_cluster_list[base_cluster] is not None and int(manager.base_doc_count_tensor[base_cluster]) > 0]
    active_base_ids_tensor = torch.tensor(active_base_ids, dtype = torch.int32, device = manager.device)
    active_base_cluster_list = [manager.base_cluster_list[i] for i in active_base_ids]
    packed_active_base_centroid = manager.packed_base_centroid_matrix[active_base_ids_tensor].unsqueeze(0)
    for base_cluster in active_base_cluster_list:
        base_cluster.secondary_doc_ids_list = []

    for i, base_cluster in enumerate(active_base_cluster_list):
        doc_ids_tensor = torch.tensor(base_cluster.doc_ids_list, dtype = torch.int64, device = manager.device)
        packed_doc_matrix = manager.global_packed_doc_matrix[doc_ids_tensor].unsqueeze(1)
        xor_result = torch.bitwise_xor(packed_doc_matrix, packed_active_base_centroid) #[N_packed_doc, 1, packed_dim] XOR [1, N_active_base, packed_dim]
        ham_dist_doc_x_centroid_2d = hamming_weight(xor_result)
        primary_dist = ham_dist_doc_x_centroid_2d[ : , i] #dist to own cluster
        relative_dist_threshold = primary_dist * (1 + secondary_margin)
        relative_dist_passing_mask = ham_dist_doc_x_centroid_2d <= relative_dist_threshold[ : , None]
        relative_dist_passing_mask[ : , i] = False

        #[N_doc, cluster] if pass: real dist, if fail: D + 1 at each element
        masked_dist_for_ranking = torch.where(relative_dist_passing_mask, ham_dist_doc_x_centroid_2d, D + 1)

        #[N_doc, cluster], [N_doc, cluster]
        nearest_secondary_dist_tensor_2d, nearest_secondary_centroids_ids_tensor_2d = torch.topk(masked_dist_for_ranking, min(secondary_cap - 1, ham_dist_doc_x_centroid_2d.shape[1] - 1), dim = 1, largest = False)
        secondary_clusters_global_ids_tensor = active_base_ids_tensor[nearest_secondary_centroids_ids_tensor_2d]
        real_dist_mask = nearest_secondary_dist_tensor_2d <= D
        valid_secondary_cluster_ids = torch.where(real_dist_mask, secondary_clusters_global_ids_tensor, -1)          #valid_secondary_cluster_ids = [N_doc, 2] -> each row is doc_id each element is the secondary cluster_id
        manager.secondary_base_idx_tensor[doc_ids_tensor] = valid_secondary_cluster_ids.to(torch.int16)
        secondary_cluster_ids_nested_list = valid_secondary_cluster_ids.tolist()

        for doc_id, nested_secondary_cluster_ids_list in zip(base_cluster.doc_ids_list, secondary_cluster_ids_nested_list):
            for secondary_cluster_id in nested_secondary_cluster_ids_list:
                if secondary_cluster_id != -1:
                    manager.base_cluster_list[secondary_cluster_id].secondary_doc_ids_list.append(doc_id)
                

def maintenance_cycle(manager: Manager):
    from src.utils.live_ingestion import orphan_reassignment
    derive_supercluster(manager)
    if manager.dirty_learning_queue:
        dirty_learning_idx_tensor = torch.tensor(list(manager.dirty_learning_queue), dtype = torch.int32, device = manager.device)
        dirty_learning_accumulator = manager.base_accumulator_matrix[dirty_learning_idx_tensor]
        dirty_learning_doc_count = manager.base_doc_count_tensor[dirty_learning_idx_tensor]
        dirty_learning_H, dirty_learning_mask, dirty_learning_ss = batch_aggregated_health_cal(dirty_learning_accumulator, dirty_learning_doc_count, manager.M, manager.Nstable, D)
        manager.base_aggregated_health_tensor[dirty_learning_idx_tensor] = dirty_learning_H
        manager.base_mask_matrix[dirty_learning_idx_tensor] = dirty_learning_mask
        manager.base_semantic_strength_tensor[dirty_learning_idx_tensor] = dirty_learning_ss

    dirty_matured_count = len(manager.dirty_mature_queue)
    MU_idx_tensor, MH_overgrown_idx_tensor = triage_dirty_mature_queue(manager)
    MU_idx_list = MU_idx_tensor.tolist()
    dirty_MU_count = len(MU_idx_list)
    to_be_split_cluster_idx_list = MH_overgrown_idx_tensor.tolist()
    
    if dirty_matured_count > 0:
        rho = dirty_MU_count / dirty_matured_count
    else:
        rho = 0.0
    for idx in MU_idx_list:
        MU_split(manager, idx)

    split_iteration = 0
    split_iteration_cap = int(manager.global_doc_count / manager.Nstable)
    while len(to_be_split_cluster_idx_list) > 0 and split_iteration < split_iteration_cap:
        split_iteration += 1
        current_cluster_idx = to_be_split_cluster_idx_list.pop()
        split_children = MH_split(manager, current_cluster_idx)
        if split_children is None:
            continue
        for child_idx in split_children:
            if manager.base_doc_count_tensor[child_idx] >= manager.Nsplit:
                to_be_split_cluster_idx_list.append(child_idx)
    if to_be_split_cluster_idx_list:
        print(f"split cap hit, {len(to_be_split_cluster_idx_list)}pending split left")
        manager.dirty_mature_queue.update(to_be_split_cluster_idx_list)


    eligible_cluster_a_idx_tensor, eligible_cluster_b_idx_tensor = learning_queue_GA_triage(manager)
    
    growth_acceleration(manager, eligible_cluster_a_idx_tensor, eligible_cluster_b_idx_tensor)
    absorption(manager)
    global_base_cluster_threshold_cal(manager, manager.Nstable)
    orphan_reassignment(manager)
    derive_supercluster(manager)

    return rho
