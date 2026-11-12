from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.manager import Manager
    
import torch
import math
from src.utils.bitops import hamming_weight
from src.config import D, hub_size, Cmax, Z
from src.utils.NBC_health_func import batch_NBC_mask_creation, batch_semantic_strength_cal, derive_health_floor, batch_aggregated_health_cal

def all_to_all_hamming_dist_matrix(packed_doc_bi_hv_matrix: torch.Tensor) -> torch.Tensor:
    """
    Calculates the all-to-all Hamming distance matrix for a batch of packed hypervectors.
    Input shape: [N, Packed_Dim] (e.g., [3000, 80])
    Output shape: [N, N] (e.g., [3000, 3000])
    Args: 
        packed_doc_bi_hv_matrix: 2d tensor of packed document vectors

    Returns:
        distance_matrix: 2d tensor containing the computed hamming distances.
    """
    #unsqueeze the tensors to perform tensor boardcasting for bitwise xor
    col_tensor = packed_doc_bi_hv_matrix.unsqueeze(1)  # shape [N,1,80]
    row_tensor = packed_doc_bi_hv_matrix.unsqueeze(0)  # shape [1,N,80]

    xor_result_tensor_3d = torch.bitwise_xor(col_tensor, row_tensor)
    distance_matrix = hamming_weight(xor_result_tensor_3d)
    return distance_matrix


def symmetry_noise_subtraction(distance_matrix: torch.Tensor, D: int = D) -> int:
    """
    Derives an initial threshold using Symmetric Noise Subtraction (SNS).

    This algorithm estimates the signal distribution (pairwise distances between related documents)
    by subtracting the noise distribution (pairwise distances between unrelated documents) from the original mixed distribution.

    How it works:
    * We model the noise distribution by anchoring the mean at D/2 (property of orthogonality in high-dimensional space).
    * Distances exceeding D/2 are assumed to be pure noise.
    * Due to the Central Limit Theorem, we treat the noise distribution as Gaussian.
    * We mirror the right tail (pure noise) to reconstruct the left tail.
    * Finally, we subtract this modeled noise from the original distribution to isolate the signal and find its mean.
    
    The initial geometric threshold for clusters is set as the midpoint between the signal and noise distributions.

    Args:
        distance_matrix: 2d tensor containing the computed distances.
        D: dimensionality of the space.

    Returns:
        initial_threshold: geometric threshold (hamming distance) to be used in the clustering in the warm up phase
    """
    # The mean of the noise is fixed at half the dimensionality
    mu_noise = D // 2
    
    distance_vec = distance_matrix.flatten()
    distance_frequencies_count = torch.bincount(distance_vec, minlength = D + 1)
    
    # Isolate the right tail (pure noise)
    noise_right_tail_frequencies = distance_frequencies_count[mu_noise:]
    
    # Reconstruct the left tail by mirroring the right tail
    # Using [1:] prevents duplicating the midpoint peak during concatenation
    noise_left_tail_recon = torch.flip(noise_right_tail_frequencies[1:], dims=[0])
    full_noise_dist_model = torch.cat((noise_left_tail_recon, noise_right_tail_frequencies), dim=0)
    
    # Subtract noise model to isolate signal, clamping at 0 (negative pairs are impossible)
    signal_dist_est = torch.clamp(distance_frequencies_count - full_noise_dist_model, min=0)

    # Calculate the weighted average of the signal
    # Explicitly setting the device prevents PyTorch cross-hardware errors
    distance_weight_tensor = torch.arange(D + 1, device = distance_matrix.device)
    weighted_distance_value = torch.sum(distance_weight_tensor * signal_dist_est).item()
    signal_freq_count = torch.sum(signal_dist_est).item()

    # Failsafe for zero signal (pure noise input)
    if signal_freq_count == 0:
        return mu_noise
    
    # Calculate the center of mass of the signal
    scaling_factor = 1 / signal_freq_count
    mu_signal = int(weighted_distance_value * scaling_factor)
    
    # Final threshold is the exact midpoint between the signal and noise means
    initial_threshold = int((mu_signal + mu_noise) * 0.5)
    
    return initial_threshold


def warm_up_ingestion(manager: Manager, packed_doc_bi_hv_matrix: torch.Tensor):
    """
    decoupling the supercluster from doc assignment
    """
    for packed_doc_bi_hv in packed_doc_bi_hv_matrix:
        manager.resize_buffer()
        manager.global_packed_doc_matrix[manager.global_doc_count] = packed_doc_bi_hv
        manager.global_doc_count += 1

        #---case 1: no base cluster existed yet
        if not manager.max_base_cluster_idx:
            manager.spawn_base_cluster(packed_doc_bi_hv, manager.global_doc_count - 1)
            continue
        
        packed_base_centroid = manager.packed_base_centroid_matrix[ : manager.max_base_cluster_idx]
        xor_result = torch.bitwise_xor(packed_doc_bi_hv, packed_base_centroid)
        hamming_dist_tensor = hamming_weight(xor_result)
        min_dist = torch.min(hamming_dist_tensor)
        min_dist_idx = torch.argmin(hamming_dist_tensor)
        
        #---case 2: base cluster already existed
        if manager.max_base_cluster_idx:

            #---case 2A: doc pass the threshold -> assign to that base cluster
            if min_dist.item() <= manager.init_base_threshold:
                global_base_cluster_idx = min_dist_idx.item()
                manager.bundling(global_base_cluster_idx, packed_doc_bi_hv, manager.global_doc_count - 1)
                manager.cal_base_centroid(global_base_cluster_idx)
                continue
            
            #---case 2B: doc fail the threshold -> spawn new base cluster
            else:
                manager.spawn_base_cluster(packed_doc_bi_hv, manager.global_doc_count - 1)
                continue



def stable_hub_selection(manager: Manager, hub_size: int = hub_size) -> torch.Tensor:
    active_base_cluster_doc_count_tensor = manager.base_doc_count_tensor[ : manager.max_base_cluster_idx]
    stable_hub_indices_tensor = torch.nonzero(active_base_cluster_doc_count_tensor >= hub_size).flatten()
    return stable_hub_indices_tensor

def derive_epsilon(manager: Manager, stable_hub_indices_tensor: torch.Tensor, Z: float = Z) -> float:
    hub_size_tensor = manager.base_doc_count_tensor[stable_hub_indices_tensor]
    avg_hub_size = torch.mean(hub_size_tensor.to(torch.float))
    manager.epsilon = (Z / torch.sqrt(avg_hub_size)).item()
    return manager.epsilon

def derive_M(manager: Manager, stable_hub_indices_tensor: torch.Tensor, Z: float = Z) -> float:
    hub_accumulator_matrix = manager.base_accumulator_matrix[stable_hub_indices_tensor]
    hub_doc_count_tensor = manager.base_doc_count_tensor[stable_hub_indices_tensor]
    hub_NBC_mask_matrix, hub_significant_bit_count_tensor = batch_NBC_mask_creation(hub_accumulator_matrix, hub_doc_count_tensor, Z)
    Pz = 1 - math.erf(Z / math.sqrt(2))

    # Step 2: Expected baseline of falsely polarized bits in an average random cluster (Noise Mean)
    e_false_pol_bits = D * Pz

    # Step 3: Natural fluctuation of this noise across different clusters (Noise Standard Deviation)
    sigma_noise = math.sqrt(e_false_pol_bits * (1 - Pz))

    # Step 4: The Safety Bound. We calculate the absolute maximum number of bits that could flip by luck.
    # A cluster MUST have more polarized bits than this to be considered structurally valid.
    mpb = e_false_pol_bits + (Z * sigma_noise)

    # Step 5: Convert this absolute bit requirement into a density ratio
    manager.sd_min = mpb / D
    manager.sd_ref = max(torch.median((hub_significant_bit_count_tensor / D)), manager.sd_min)
    hub_semantic_strength_tensor = batch_semantic_strength_cal(hub_NBC_mask_matrix, hub_accumulator_matrix, hub_doc_count_tensor, hub_significant_bit_count_tensor)
    mean_semantic_strength = torch.mean(hub_semantic_strength_tensor.to(torch.float32)).item()
    std_semantic_strength = torch.std(hub_semantic_strength_tensor.to(torch.float32)).item()
    epsilon = derive_epsilon(manager, stable_hub_indices_tensor, Z)
    manager.M = max(mean_semantic_strength - std_semantic_strength, epsilon)
    return manager.M

def cal_Ns(manager: Manager, M:float, Z: float = Z, D: int = D) -> int:
    manager.Nlimit = D
    manager.Nstable = ((Z * 0.5) / M) ** 2
    manager.Nsplit = (manager.Nlimit * manager.Nstable) ** 0.5
    return manager.Nlimit, manager.Nsplit, manager.Nstable

def global_base_cluster_threshold_cal(manager: Manager, stability_threshold: int) -> torch.Tensor:
    #T_assign
    #compute semantic domain boundary
    #strict 
    T_semantic_strict_tensor = 0.5 - (manager.base_semantic_strength_tensor[ : manager.max_base_cluster_idx] * 0.5)
    #lenient
    T_semantic_lenient_tensor = (T_semantic_strict_tensor + 0.5) * 0.5

    #compute geometric domain boundary
    #strict -> need mu related pairwise distance from init threshold
    inv_dim = 1.0 / D
    T_geo_strict = ((manager.init_base_threshold * 2) - (D * 0.5)) * inv_dim
    #lenient
    T_geo_lenient = (T_geo_strict + 0.5) * 0.5

    #compute gamma -> cluster health, target health
    inv_denominator = 1.0 / (1.0 - manager.health_floor)
    gamma_tensor = torch.clamp((manager.base_aggregated_health_tensor[ : manager.max_base_cluster_idx] - manager.health_floor) * inv_denominator , 0.0, 1.0)
    gamma_tensor = 1 - gamma_tensor
    #compute Tcurrent -> for each domain T_lenient - gamma *(T_lenient - T_strict)
    T_semantic_current_tensor = T_semantic_lenient_tensor - gamma_tensor * (T_semantic_lenient_tensor - T_semantic_strict_tensor)
    T_geo_current_tensor = T_geo_lenient - gamma_tensor * (T_geo_lenient - T_geo_strict)
        
    #alpha
    size_factor_tensor = manager.base_doc_count_tensor[ : manager.max_base_cluster_idx].float() * (1.0 / stability_threshold)
    alpha_tensor = torch.clamp(size_factor_tensor, max = 1)
    #put together
    manager.base_cluster_assignment_threshold_tensor[: manager.max_base_cluster_idx] = (alpha_tensor * T_semantic_current_tensor) + ((1 - alpha_tensor) * T_geo_current_tensor)

    #T_retrieve
    manager.base_cluster_retrieval_threshold_tensor[: manager.max_base_cluster_idx] = (alpha_tensor * T_semantic_lenient_tensor) + ((1 - alpha_tensor) * T_geo_lenient)

def batch_threshold_cal(manager: Manager,
                        ss_tensor: torch.Tensor,
                        H_tensor: torch.Tensor,
                        doc_count_tensor: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor]:
    T_semantic_strict_tensor = 0.5 - (ss_tensor * 0.5)
    T_semantic_lenient_tensor = (T_semantic_strict_tensor + 0.5) * 0.5

    inv_dim = 1.0 / D
    T_geo_strict = ((manager.init_base_threshold * 2) - (D * 0.5)) * inv_dim
    T_geo_lenient = (T_geo_strict + 0.5) * 0.5

    inv_denominator = 1.0 / (1.0 - manager.health_floor)
    gamma_tensor = torch.clamp((H_tensor - manager.health_floor) * inv_denominator , 0.0, 1.0)
    gamma_tensor = 1 - gamma_tensor
    T_semantic_current_tensor = T_semantic_lenient_tensor - gamma_tensor * (T_semantic_lenient_tensor - T_semantic_strict_tensor)
    T_geo_current_tensor = T_geo_lenient - gamma_tensor * (T_geo_lenient - T_geo_strict)
        
    size_factor_tensor = doc_count_tensor.float() * (1.0 / manager.Nstable)
    alpha_tensor = torch.clamp(size_factor_tensor, max = 1)
    base_cluster_assignment_threshold_tensor = (alpha_tensor * T_semantic_current_tensor) + ((1 - alpha_tensor) * T_geo_current_tensor)

    base_cluster_retrieval_threshold_tensor = (alpha_tensor * T_semantic_lenient_tensor) + ((1 - alpha_tensor) * T_geo_lenient)
    return base_cluster_assignment_threshold_tensor, base_cluster_retrieval_threshold_tensor

def warm_up_learning_queue_promotion(manager: Manager):
    promotion_mask = manager.base_doc_count_tensor[ : manager.max_base_cluster_idx] >= manager.Nstable
    manager.base_maturity_status_tensor[ : manager.max_base_cluster_idx] = promotion_mask
    eligible_promotion_idx_tensor = torch.nonzero(promotion_mask, as_tuple = True)[0].tolist()
    manager.dirty_learning_queue.difference_update(eligible_promotion_idx_tensor)
    manager.dirty_mature_queue.update(eligible_promotion_idx_tensor)

def warm_up_pipeline(manager: Manager, warm_up_packed_hv: torch.Tensor):
    from src.utils.maintenance_func import derive_supercluster
    sample_doc_hv = warm_up_packed_hv[: 1000]
    warm_up_dist_matrix = all_to_all_hamming_dist_matrix(sample_doc_hv)
    manager.init_base_threshold = symmetry_noise_subtraction(warm_up_dist_matrix, D)
    warm_up_ingestion(manager, warm_up_packed_hv)
    derive_supercluster(manager)
    stable_hub_indices_tensor = stable_hub_selection(manager, hub_size)
    manager.epsilon = derive_epsilon(manager, stable_hub_indices_tensor, Z)
    manager.M = derive_M(manager, stable_hub_indices_tensor, Z)
    manager.Nlimit, manager.Nsplit, manager.Nstable = cal_Ns(manager, manager.M, Z, D)
    derive_health_floor(manager, manager.M, D, Z)
    accumulator_matrix = manager.base_accumulator_matrix[ : manager.max_base_cluster_idx]
    aggregated_health_tensor, mask_matrix, semantic_strength_tensor = batch_aggregated_health_cal(accumulator_matrix, manager.base_doc_count_tensor[ : manager.max_base_cluster_idx], manager.M, manager.Nstable, D)
    manager.base_aggregated_health_tensor[ : manager.max_base_cluster_idx] = aggregated_health_tensor
    manager.base_mask_matrix[ : manager.max_base_cluster_idx] = mask_matrix
    manager.base_semantic_strength_tensor[ : manager.max_base_cluster_idx] = semantic_strength_tensor
    warm_up_learning_queue_promotion(manager)
    global_base_cluster_threshold_cal(manager, manager.Nstable)
    return manager