from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.manager import Manager
    
import torch
import math
from src.config import Z, D
from src.manager import Manager
#---vectorized function for fast batch operation---
def  batch_NBC_mask_creation(cluster_accumulator_matrix: torch.Tensor,
                             doc_count_tensor: torch.Tensor,
                             Z:float = Z) -> tuple[torch.Tensor,torch.Tensor]:
    """
    create NBC mask for batch of clusters using vectorized operation
    NBC mask:  contains 1s in the dimension that has higher confidence than statistical significant multiplier Z (NBC > Z) otherwise = 0
    to serve as cluster's semantic signature vector(Sparse Distributed Representation)

    Args:
        cluster_accumulator_matrix: 2d tensor contains cluster's accumulators (1 row = 1 cluster)
        doc_count_tensor: 1d tensor contains document count of each cluster
        Z: statistical significant multiplier (hyperparameter)
    Return:
        mask_matrix: 2D boolean tensor of the NBC mask (1 row = 1 cluster)
        significant_bit_count_tensor: 1D tensor contains the count of significantly polarized dimensions per cluster
    """
    #unsqueeze to align tensor dimension for broadcasting (2d)
    doc_count_tensor_2d = doc_count_tensor.unsqueeze(1)

    #create noise floor and normalize factor tensors(2d)
    expected_noise_floor_tensor = doc_count_tensor_2d * 0.5

    #prevent the case that the cluster is empty (doc_count == 0) 
    safe_sqrt_2d = torch.sqrt(doc_count_tensor_2d.to(torch.float32)).clamp(1)
    norm_factor_tensor = torch.reciprocal(safe_sqrt_2d) * 2

    #calculate NBC values vector and create NBC mask for each cluster
    NBC_value_matrix = torch.abs(cluster_accumulator_matrix - expected_noise_floor_tensor) * norm_factor_tensor
    mask_matrix = NBC_value_matrix >= Z

    #count the significantly polarized dimension of each cluster
    significant_bit_count_tensor = torch.sum(mask_matrix, 1)
    return mask_matrix, significant_bit_count_tensor

def batch_eff_mask_creation(cluster_accumulator_matrix: torch.Tensor,
                            doc_count_tensor: torch.Tensor,
                            M: float,
                            Nstable: int):
    """
    calculate the effect size of polarization in each dim comparing to noise floor of 0.5 while decoupled from cluster's size
    to remove size bias
    formula:
        eff_value = |p - 0.5| * 2
        where p is accumulator_bit_value / doc_count
    to construct an eff mask we use M (trust region margin derived from dataset itself) as reference point instead of Z
    eff_mask -> eff_value > M : 1 otherwise 0
    """
    doc_count_tensor_2d = doc_count_tensor.unsqueeze(1).to(torch.float32)
    norm_accumulator = cluster_accumulator_matrix.to(torch.float32) / doc_count_tensor_2d.clamp(min = 1)
    eff_value = torch.abs(norm_accumulator - 0.5) * 2
    eff_mask = (eff_value >= M) & (doc_count_tensor_2d >= Nstable)
    significant_bit_count_tensor = torch.sum(eff_mask, 1)
    return eff_mask, significant_bit_count_tensor

def batch_signal_density_cal(significant_bit_count_tensor: torch.Tensor, D: int = D) -> torch.Tensor:
    """
    calculate signal density: proportion of our significantly polarized dimensions(SDR) out of original dimension D
    Args:
        significant_bit_count_tensor: 1d tensor contains the count of significantly polarized dimension of each cluster
        D: dimensionality of the space
    Returns:
        signal_density_tensor: 1d tensor contains signal density of each cluster
    """
    norm_factor = 1 / D
    signal_density_tensor = significant_bit_count_tensor * norm_factor
    return signal_density_tensor


def batch_semantic_strength_cal(eff_mask_matrix: torch.Tensor,
                                cluster_accumulator_matrix: torch.Tensor,
                                doc_count_tensor: torch.Tensor,
                                significant_bit_count_tensor: torch.Tensor) -> torch.Tensor:
    """
    calculate semantic strength: average polarization magnitude of the significantly polarized dimensions of the cluster accumulator
    measuring coherency of the semantic alignment of the document in the cluster
    Args:
        mask_matrix: 2D boolean tensor of the NBC mask (1 row = 1 cluster)
        cluster_accumulator_matrix: 2d tensor contains cluster's accumulators (1 row = 1 cluster)
        doc_count_tensor: 1d tensor contains document count of each cluster
        significant_bit_count_tensor: 1D tensor contains the count of significantly polarized dimensions per cluster
    Returns:
        semantic_strength_tensor: 1d tensor contains semantic strength value of each cluster
    """
    #unsqueeze to align the dimension for tensor broadcasting
    doc_count_tensor_2d = doc_count_tensor.unsqueeze(1)
    significant_bit_count_tensor_2d = significant_bit_count_tensor.unsqueeze(1)
    
    #prevent the case that the cluster is empty (doc_count == 0) which will pose the error of divide by 0 down the line
    safe_doc_count_tensor_2d = doc_count_tensor_2d.to(torch.float32).clamp(1)
    norm_factor_tensor = torch.where(doc_count_tensor_2d > 0, 1 / safe_doc_count_tensor_2d, 0.0)
    normalized_accumulator_matrix = cluster_accumulator_matrix * norm_factor_tensor

    #calculate the polarization degree of the whole vector
    polarization_degree_tensor = torch.abs(normalized_accumulator_matrix - 0.5) * 2
    significant_polarization_tensor = torch.where(eff_mask_matrix, polarization_degree_tensor, 0.0)
    significant_polarization_sum_tensor_2d = torch.sum(significant_polarization_tensor, 1, keepdim = True)

    #if none of the dimension is significantly polarized, then the semantic strength of that cluster is 0
    semantic_strength_tensor = torch.where(significant_bit_count_tensor_2d > 0, significant_polarization_sum_tensor_2d / significant_bit_count_tensor_2d, 0.0).squeeze(1)
    return semantic_strength_tensor

def batch_aggregated_health_cal(cluster_accumulator_matrix: torch.Tensor,
                                doc_count_tensor: torch.Tensor,
                                M: float,
                                Nstable: int,
                                D: int = D) -> torch.Tensor:
    """
    aggregated health: cluster's health evaluation metric base upon cluster's accumulator polarization which represent semantic coherent of the documents in the cluster
    calculated from signal density * semantic strength
    Args:
        cluster_accumulator_matrix: 2d tensor contains cluster's accumulators (1 row = 1 cluster)
        doc_count_tensor: 1d tensor contains document count of each cluster
        Z: statistical significant multiplier (hyperparameter)
        D: dimensionality of the space
    Returns:
        aggregated_health_tensor: 1d tensor contains aggregated health value of each cluster
    """
    eff_mask_matrix, significant_bit_count_tensor = batch_eff_mask_creation(cluster_accumulator_matrix, doc_count_tensor,M , Nstable)
    signal_density_tensor = batch_signal_density_cal(significant_bit_count_tensor, D)
    semantic_strength_tensor = batch_semantic_strength_cal(eff_mask_matrix, cluster_accumulator_matrix, doc_count_tensor, significant_bit_count_tensor)
    aggregated_health_tensor = signal_density_tensor * semantic_strength_tensor
    return aggregated_health_tensor, eff_mask_matrix, semantic_strength_tensor

def derive_health_floor(manager: Manager, M, D: int = D, Z: float = Z) -> float:
    """
    Derives the baseline target health threshold required for a cluster to be valid.

        The target health serves as the absolute mathematical floor for cluster validity,
        calculated as the product of the minimum acceptable quantity of information 
        and its minimum quality: health_floor = min_SD * min_SS. 
        
        Any cluster falling below this threshold is statistically indistinguishable 
        from stochastic noise and is flagged as Unhealthy.

        Mathematical Breakdown:
        
        1. Minimum Acceptable Signal Density (min_SD)
           Proves that the quantity of polarized dimensions definitively exceeds the 
           high-dimensional noise floor by modeling false-positive bits as a binomial distribution.
           
           * P_z: Probability of a single bit polarizing purely by random chance.
             Calculated using the standard normal tail probability: 1 - erf(Z / sqrt(2)).
           * mu_noise: Expected baseline of falsely polarized bits in a random cluster (D * P_z).
           * sigma_noise: Natural fluctuation/standard deviation of binomial noise 
             sqrt(D * P_z * (1 - P_z)).
           * min_polarized_bits: Safety bound defining the maximum bits that could flip 
             due to blind luck at a Z-confidence level (mu_noise + Z * sigma_noise).
           * min_SD: The absolute density ratio floor (min_polarized_bits / D).

        2. Minimum Acceptable Semantic Strength (min_SS)
           Guarantees the structural quality of the consensus among the significant bits.
           
           * Polarization Scale: Measures a bit's alignment magnitude relative to pure 
             randomness (0.5), scaled to a [0.0, 1.0] range: |BitSum/n - 0.5| * 2.
           * Trust Region Margin (M): The absolute minimum distance from 0.5 required for 
             a bit to be considered structural consensus rather than a stochastic fluke. 
             The lowest raw probability boundary is exactly at (0.5 + M).
           * Min Bit Polarization: Substituted into the scale formula, the lowest individual 
             bit polarization equals: |(0.5 + M) - 0.5| * 2 = 2M.
           * min_SS: The mathematical worst-case scenario where every single significant bit 
             barely survives at the exact margin boundary, setting the average floor to 2 * M.
        Args:
            stable_hub_indices_tensor: 1D tensor containing indices of mature/stable clusters.
            D: dimensionality of the space.
            Z: statistical significance multiplier threshold (hyperparameter).

        Returns:
            health_floor: The health floor (float) used for evaluate and triage cluster health.
    """
        
    # --- PART 1: Derive Minimum Signal Density (SD) ---
    
    # Step 1: Probability of a single bit polarizing purely by random chance (stochastic noise)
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

    # --- PART 2: Derive Minimum Semantic Strength (SS) ---
    
    # Step 6: The worst-case valid cluster has all its surviving bits sitting exactly at the margin
    ss_min = M * 2
    # --- PART 3: Final Aggregate Health ---
    
    # Combine minimum quantity (SD) and minimum quality (SS) to lock in the absolute health floor
    manager.health_floor = manager.sd_min * ss_min
    
    return manager.health_floor