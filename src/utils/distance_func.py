from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.manager import Manager

import torch
from src.config import D

# def DCDD_routing(manager: Manager,
#                  unpacked_doc_tensor: torch.Tensor,
#                  unpacked_centroid_matrix: torch.Tensor,
#                  mask_matrix: torch.Tensor,
#                  children_count_tensor: torch.Tensor,
#                  aggregated_health_tensor: torch.Tensor,
#                  stability_threshold: float,
#                  D: int = D) -> torch.Tensor:
#     """
#     Calculates the Document-Centroid Divergence Distance (DCDD) to perform 
#     hybrid geometric and semantic similarity scoring.

#     DCDD dynamically transitions from a global geometric search (Raw Hamming) 
#     to a specialized semantic search (Masked Hamming) as a cluster matures. 
#     It acts as a penalty function where the lowest score represents the "closest" match.

#     Formula:
#         DCDD = (alpha * norm_mask_dist) + ((1 - alpha) * norm_hamming_dist) + beta

#     Args:
#         manager (Manager): The parent manager containing global hyperparameters, 
#             specifically the Semantic Resolution Margin (M).
#         unpacked_doc_tensor (torch.Tensor): 1D tensor representing the input document.
#         unpacked_centroid_matrix (torch.Tensor): 2D tensor of cluster centroids (C x D).
#         mask_matrix (torch.Tensor): 2D tensor of significant bits (C x D).
#         children_count_tensor (torch.Tensor): 1D tensor tracking the maturity of each cluster 
#             (doc count for base clusters, children count for superclusters).
#         aggregated_health_tensor (torch.Tensor): 1D tensor of cluster health (SD * SS).
#         stability_threshold (float): The threshold for full maturity (e.g., Nstable or Cmax).
#         D (int): Dimensionality of the hypervector space.

#     Returns:
#         tuple[torch.Tensor, torch.Tensor]:
#             - best_local_idx (torch.Tensor): The index of the cluster with the lowest DCDD.
#             - norm_mask_dist_tensor (torch.Tensor): The masked distance scores for all clusters.

#     Note:
#         - alpha: Linearly interpolates from 0.0 to 1.0 based on maturity 
#           (children_count / stability_threshold).
#         - beta: A negative bias applied to mature, healthy clusters to favor established 
#           "Semantic Sovereignty" over new or noisy clusters.
#     """
# #norm mask dist
#     # popcount(doc_vec XOR centroid AND cluster's mask) / popcount(cluster's mask)
#     xor_result = torch.bitwise_xor(unpacked_doc_tensor, unpacked_centroid_matrix)
#     semantic_gating_result = torch.bitwise_and(xor_result, mask_matrix)
#     raw_semantic_distance = torch.sum(semantic_gating_result, dim = 1)
#     mask_dist_norm_factor_tensor = torch.sum(mask_matrix, dim = 1).clamp(1)
#     norm_mask_dist_tensor = torch.reciprocal(mask_dist_norm_factor_tensor) * raw_semantic_distance

# #norm hamming dist
#     # (popcount(doc_vec XOR centroid)) * (1/D)
#     ham_dist_norm_factor_tensor = 1 / D
#     raw_ham_dist_tensor = torch.sum(xor_result, dim = 1)
#     norm_ham_dist_tensor = raw_ham_dist_tensor * ham_dist_norm_factor_tensor
# #alpha
#     # min( (doc_count / Nstable), 1)
#     size_factor = children_count_tensor / stability_threshold
#     alpha_tensor = torch.clamp(size_factor, max = 1)
# #beta 
#     #clamp(1 - (doc_count / Nstable), -1.0, 0.0) * (H * M)
#     beta_tensor = torch.clamp(1 - size_factor, -1.0, 0.0) * (aggregated_health_tensor * manager.M)
# #put together
#     #DCDD_routing = (alpha * norm_mask_dist) + ((1 - alpha) * norm_hamming_dist) + beta
#     DCDD_score_tensor = (alpha_tensor * norm_mask_dist_tensor) + ((1 - alpha_tensor) * norm_ham_dist_tensor) + beta_tensor
#     best_local_idx = torch.argmin(DCDD_score_tensor)
# #should return idx of the best cluster, norm_mask_dist
#     return best_local_idx

def DCDD_abs(manager: Manager,
                 unpacked_doc_vec: torch.Tensor,
                 unpacked_centroid_matrix: torch.Tensor,
                 mask_matrix: torch.Tensor,
                 D: int = D) -> torch.Tensor:
#norm mask dist
    # popcount(doc_vec XOR centroid AND cluster's mask) / popcount(cluster's mask)
    if mask_matrix.dim() == 1:
        mask_matrix = mask_matrix.unsqueeze(0)
    
    doc_hv = unpacked_doc_vec  # 1d tensor
    centroid_matrix = unpacked_centroid_matrix  # 2d tensor
    xor_result = torch.bitwise_xor(doc_hv, centroid_matrix)
    semantic_gating_result = torch.bitwise_and(xor_result, mask_matrix)
    raw_semantic_distance = torch.sum(semantic_gating_result, dim = 1)
    mask_dist_norm_factor_tensor = torch.sum(mask_matrix, dim = 1).clamp(min = 1)
    norm_mask_dist_tensor = torch.reciprocal(mask_dist_norm_factor_tensor) * raw_semantic_distance

#norm hamming dist
    # (popcount(doc_vec XOR centroid)) * (1/D)
    ham_dist_norm_factor_tensor = 1 / D
    raw_ham_dist_tensor = torch.sum(xor_result, dim = 1)
    norm_ham_dist_tensor = raw_ham_dist_tensor * ham_dist_norm_factor_tensor
#alpha
    sd_tensor = torch.sum(mask_matrix, dim = 1) / D
    alpha_tensor = torch.clamp(sd_tensor / manager.sd_ref, max = 1)
#put together
    #DCDD_routing = (alpha * norm_mask_dist) + ((1 - alpha) * norm_hamming_dist) + beta
    unsorted_DCDD_score_tensor = (alpha_tensor * norm_mask_dist_tensor) + ((1 - alpha_tensor) * norm_ham_dist_tensor)
    return unsorted_DCDD_score_tensor



def norm_mask_dist_cal(unpacked_anchor_vector: torch.Tensor,
                       unpacked_doc_matrix: torch.Tensor,
                       legacy_mask: torch.Tensor) -> torch.Tensor:
    xor_result = torch.bitwise_xor(unpacked_anchor_vector, unpacked_doc_matrix)
    semantic_gating_result = torch.bitwise_and(xor_result, legacy_mask)
    raw_semantic_distance = torch.sum(semantic_gating_result, dim = -1)
    mask_dist_norm_factor = torch.clamp(torch.sum(legacy_mask), min = 1)
    norm_mask_dist = raw_semantic_distance / mask_dist_norm_factor
    return norm_mask_dist


