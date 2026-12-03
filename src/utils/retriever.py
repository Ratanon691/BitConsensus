from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.manager import Manager

import torch
from src.utils.distance_func import DCDD_abs
from src.utils.bitops import hamming_weight,single_unpacking_bits, batch_unpacking_bits
from src.config import D

#old code don't use the batch version
# def batch_retriever(manager: Manager, packed_queries: torch.Tensor, k_clusters: int = 3):
#     result = []
#     active_sup_idx_tensor = torch.tensor(list(manager.top_down_map.keys()), dtype=torch.int32, device=manager.device)
#     for packed_query in packed_queries:
#         xor_result = torch.bitwise_xor(packed_query, manager.packed_sup_centroid_matrix[active_sup_idx_tensor])
#         ham_dist_tensor = hamming_weight(xor_result)
#         entry_point_supercluster_idx = torch.topk(ham_dist_tensor, min(k_clusters, len(ham_dist_tensor)), largest = False)
#         entry_point_supercluster_global_id = active_sup_idx_tensor[entry_point_supercluster_idx]
#         children_idx_tensor = torch.tensor(manager.top_down_map[entry_point_supercluster_global_id], dtype = torch.int64, device = manager.device)
#         children_centroid_matrix = manager.packed_base_centroid_matrix[children_idx_tensor]
#         unpacked_children_centroid = batch_unpacking_bits(children_centroid_matrix)
#         children_mask_matrix = manager.base_mask_matrix[children_idx_tensor]
#         unpacked_query = single_unpacking_bits(packed_query)

#         unsorted_DCDD_tensor = DCDD_abs(manager, unpacked_query, unpacked_children_centroid, children_mask_matrix, D)
#         DCDD_scores, best_local_cluster_ids = torch.topk(unsorted_DCDD_tensor, min(k_clusters,len(unsorted_DCDD_tensor)), largest = False)
#         best_global_cluster_id = children_idx_tensor[best_local_cluster_ids]
#         doc_ids = []
#         for cluster_idx in best_global_cluster_id:
#             doc_ids.extend(manager.base_cluster_list[cluster_idx.item()].doc_ids_list)
#         doc_ids_tensor = torch.tensor(doc_ids,dtype = torch.int64, device = manager.device)
#         packed_candidate_doc_matrix = manager.global_packed_doc_matrix[doc_ids_tensor]
#         doc_level_xor_result = torch.bitwise_xor(packed_query, packed_candidate_doc_matrix)
#         unsorted_doc_ham_dist_tensor = hamming_weight(doc_level_xor_result)
#         sorted_doc_ham_dist_tensor, doc_idx = torch.sort(unsorted_doc_ham_dist_tensor)
#         ranked_doc_ids = doc_ids_tensor[doc_idx]
#         result.append((ranked_doc_ids, sorted_doc_ham_dist_tensor))
#     return result

def retriever(manager: Manager, packed_queries: torch.Tensor, k_cluster: int = 3):
    result = []
    active_sup_idx_tensor = torch.tensor(list(manager.top_down_map.keys()), dtype=torch.int64, device=manager.device)
    num_sup = len(active_sup_idx_tensor)
    super_centroid_matrix = manager.packed_sup_centroid_matrix[active_sup_idx_tensor]
    super_less_base_cluster_idx = torch.tensor(list(manager.super_less_base_cluster), dtype = torch.int32, device = manager.device)
    super_less_centroid_matrix = manager.packed_base_centroid_matrix[super_less_base_cluster_idx]
    entry_packed_centroid_candidate_matrix = torch.cat([super_centroid_matrix, super_less_centroid_matrix])

    for packed_query in packed_queries:
        xor_result_super = torch.bitwise_xor(packed_query, entry_packed_centroid_candidate_matrix)
        ham_dist_tensor = hamming_weight(xor_result_super)
        entry_point_candidate_idx = torch.topk(ham_dist_tensor, min(k_cluster, len(ham_dist_tensor)), largest = False).indices
        super_less_mask = entry_point_candidate_idx >= num_sup
        

        candidate_doc_id = []
        for i, id in enumerate(entry_point_candidate_idx):
            if super_less_mask[i] == True:
                candidate_doc_id.extend(manager.base_cluster_list[super_less_base_cluster_idx[id.item() - num_sup].item()].doc_ids_list)
                candidate_doc_id.extend(manager.base_cluster_list[super_less_base_cluster_idx[id.item() - num_sup].item()].secondary_doc_ids_list)
            
            else:
                entry_point_super_global_id = active_sup_idx_tensor[id]
                children_idx_tensor = torch.tensor(manager.top_down_map[entry_point_super_global_id.item()], dtype = torch.int32, device = manager.device)
                children_packed_centroid_matrix = manager.packed_base_centroid_matrix[children_idx_tensor]
                base_xor_result = torch.bitwise_xor(packed_query, children_packed_centroid_matrix)
                base_ham_dist = hamming_weight(base_xor_result)
                candidate_base_idx = torch.topk(base_ham_dist, min(k_cluster, len(base_ham_dist)), largest = False).indices
                children_global_idx_tensor = children_idx_tensor[candidate_base_idx]

                for child_idx in children_global_idx_tensor:
                    candidate_doc_id.extend(manager.base_cluster_list[child_idx.item()].doc_ids_list)
                    candidate_doc_id.extend(manager.base_cluster_list[child_idx.item()].secondary_doc_ids_list)
        candidate_doc_id = list(set(candidate_doc_id))
        candidate_doc_id_tensor = torch.tensor(candidate_doc_id, dtype = torch.int32, device = manager.device)
        candidate_doc_vec_matrix = manager.global_packed_doc_matrix[candidate_doc_id_tensor]
        doc_xor_result = torch.bitwise_xor(packed_query, candidate_doc_vec_matrix)
        doc_ham_dist_tensor = hamming_weight(doc_xor_result)
        sorted_doc_ham_dist_tensor, doc_ids = torch.sort(doc_ham_dist_tensor)
        ranked_doc_ids = candidate_doc_id_tensor[doc_ids]
        result.append((ranked_doc_ids, sorted_doc_ham_dist_tensor))

    return result
