import torch
from src.config import device, PACKED_DIM, D, secondary_cap, ingestion_mode, num_super_entry
from src.clusters import BaseCluster
from src.utils.bitops import packing_bits, single_unpacking_bits, batch_unpacking_bits

class Manager:
    def __init__(self):
        self.device = device
        self.global_doc_count = 0
        self.global_doc_buffer = 100000
        self.base_cluster_buffer = 500
        self.supercluster_buffer = 100
        self.doc_insertion = 0
        self.epoch_threshold = 5000
        self.dirty_learning_queue = set()
        self.dirty_mature_queue = set()
        self.free_base_idx = set()
        self.free_doc_idx = set()
        self.orphan_doc = set()
        self.super_less_base_cluster = set()
        self.Nlimit = None
        self.Nsplit = None
        self.Nstable = None
        self.health_floor = None
        self.M = None
        self.epsilon = None
        self.sd_min = None
        self.sd_ref = None
        self.ingestion_mode = ingestion_mode
        self.num_super_entry = num_super_entry

        #---base cluster---
        self.max_base_cluster_idx = 0
        self.base_cluster_list = []
        self.init_base_threshold = None

        #---super cluster---
        self.max_supercluster_idx = 0


        #---cluster mapping---
        self.top_down_map = {}
        self.bottom_up_map = {}

        #---pre-allocate memory---
            #global doc matrix
        self.global_packed_doc_matrix = torch.zeros((self.global_doc_buffer, PACKED_DIM), dtype = torch.int64, device = self.device)

            #base cluster
        self.packed_base_centroid_matrix = torch.zeros((self.base_cluster_buffer, PACKED_DIM), dtype = torch.int64, device = self.device)
        self.base_accumulator_matrix = torch.zeros((self.base_cluster_buffer, D), dtype = torch.int16, device = self.device)
        self.base_mask_matrix = torch.zeros((self.base_cluster_buffer, D), dtype = torch.bool, device = self.device)
        self.base_doc_count_tensor = torch.zeros(self.base_cluster_buffer, dtype = torch.int32, device = self.device)
        self.base_semantic_strength_tensor = torch.zeros(self.base_cluster_buffer, dtype = torch.float32, device = self.device)
        self.base_aggregated_health_tensor = torch.zeros(self.base_cluster_buffer, dtype = torch.float32, device = self.device)
        self.base_cluster_assignment_threshold_tensor = torch.zeros(self.base_cluster_buffer, dtype = torch.float32, device = self.device)
        self.base_cluster_retrieval_threshold_tensor = torch.zeros(self.base_cluster_buffer, dtype = torch.float32, device = self.device)
        self.base_maturity_status_tensor = torch.zeros(self.base_cluster_buffer, dtype = torch.bool, device = self.device)
        self.secondary_base_idx_tensor = torch.full((self.global_doc_buffer, secondary_cap - 1), -1, dtype = torch.int16, device = self.device)

            #supercluster
        self.packed_sup_centroid_matrix = torch.zeros((self.supercluster_buffer, PACKED_DIM), dtype = torch.int64, device = self.device)


    def resize_buffer(self):
        """
        double the size of the pre-allocated memory blocks for matrices and tensor in manager class when they're full
        """
        if self.global_doc_count >= self.global_doc_buffer:
            new_doc_buffer = self.global_doc_buffer * 2
            new_global_doc_matrix = torch.zeros((new_doc_buffer, PACKED_DIM), dtype = torch.int64, device = self.device)
            new_global_doc_matrix[ : self.global_doc_count] = self.global_packed_doc_matrix[ : self.global_doc_count]
            self.global_packed_doc_matrix = new_global_doc_matrix
            self.global_doc_buffer = new_doc_buffer

            new_secondary_base_idx_tensor = torch.full((new_doc_buffer, secondary_cap - 1), -1, dtype = torch.int16, device = self.device)
            new_secondary_base_idx_tensor[ : self.global_doc_count] = self.secondary_base_idx_tensor[ : self.global_doc_count]
            self.secondary_base_idx_tensor = new_secondary_base_idx_tensor


        if self.max_base_cluster_idx >= self.base_cluster_buffer:
            new_base_cluster_buffer = self.base_cluster_buffer * 2

            new_packed_base_centroid_matrix = torch.zeros((new_base_cluster_buffer, PACKED_DIM), dtype = torch.int64, device = self.device)
            new_packed_base_centroid_matrix[ : self.max_base_cluster_idx] = self.packed_base_centroid_matrix[ : self.max_base_cluster_idx]
            self.packed_base_centroid_matrix = new_packed_base_centroid_matrix

            new_base_cluster_doc_count_tensor = torch.zeros(new_base_cluster_buffer, dtype = torch.int32, device = self.device)
            new_base_cluster_doc_count_tensor[ : self.max_base_cluster_idx] = self.base_doc_count_tensor[ : self.max_base_cluster_idx]
            self.base_doc_count_tensor = new_base_cluster_doc_count_tensor
            
            new_base_accumulator_matrix = torch.zeros((new_base_cluster_buffer, D), dtype = torch.int16, device = self.device)
            new_base_accumulator_matrix[ : self.max_base_cluster_idx] = self.base_accumulator_matrix[ : self.max_base_cluster_idx]
            self.base_accumulator_matrix = new_base_accumulator_matrix

            new_base_mask_matrix = torch.zeros((new_base_cluster_buffer, D), dtype = torch.bool, device = self.device)
            new_base_mask_matrix[ : self.max_base_cluster_idx] = self.base_mask_matrix[ : self.max_base_cluster_idx]
            self.base_mask_matrix = new_base_mask_matrix

            new_base_semantic_strength_tensor = torch.zeros(new_base_cluster_buffer, dtype = torch.float32, device = self.device)
            new_base_semantic_strength_tensor[ : self.max_base_cluster_idx] = self.base_semantic_strength_tensor[ : self.max_base_cluster_idx]
            self.base_semantic_strength_tensor = new_base_semantic_strength_tensor

            new_base_aggregated_health_tensor = torch.zeros(new_base_cluster_buffer, dtype = torch.float32, device = self.device)
            new_base_aggregated_health_tensor[ : self.max_base_cluster_idx] = self.base_aggregated_health_tensor[ : self.max_base_cluster_idx]
            self.base_aggregated_health_tensor = new_base_aggregated_health_tensor

            new_base_cluster_assignment_threshold_tensor = torch.zeros(new_base_cluster_buffer, dtype = torch.float32, device = self.device)
            new_base_cluster_assignment_threshold_tensor[ : self.max_base_cluster_idx] = self.base_cluster_assignment_threshold_tensor[ : self.max_base_cluster_idx]
            self.base_cluster_assignment_threshold_tensor = new_base_cluster_assignment_threshold_tensor
            
            new_base_cluster_retrieval_threshold_tensor = torch.zeros(new_base_cluster_buffer, dtype = torch.float32, device = self.device)
            new_base_cluster_retrieval_threshold_tensor[ : self.max_base_cluster_idx] = self.base_cluster_retrieval_threshold_tensor[ : self.max_base_cluster_idx]
            self.base_cluster_retrieval_threshold_tensor = new_base_cluster_retrieval_threshold_tensor

            new_base_maturity_status_tensor = torch.zeros(new_base_cluster_buffer, dtype = torch.bool, device = self.device)
            new_base_maturity_status_tensor[ : self.max_base_cluster_idx] = self.base_maturity_status_tensor[ : self.max_base_cluster_idx]
            self.base_maturity_status_tensor = new_base_maturity_status_tensor

            self.base_cluster_buffer = new_base_cluster_buffer
        
        if self.max_supercluster_idx >= self.supercluster_buffer:
            new_supercluster_buffer = self.supercluster_buffer * 2

            new_packed_super_centroid_matrix = torch.zeros((new_supercluster_buffer, PACKED_DIM), dtype = torch.int64, device = self.device)
            new_packed_super_centroid_matrix[ : self.max_supercluster_idx] = self.packed_sup_centroid_matrix[ : self.max_supercluster_idx]
            self.packed_sup_centroid_matrix = new_packed_super_centroid_matrix

            self.supercluster_buffer = new_supercluster_buffer

    def spawn_base_cluster(self, packed_doc_bi_hv: torch.Tensor, doc_id: int, parent_id: int | None = None):
        """
        Spawn new base cluster and seed it with the incoming document
        """
        self.resize_buffer()
        base_cluster = BaseCluster()
        if len(self.free_base_idx) == 0:
            cluster_id = self.max_base_cluster_idx
            self.base_cluster_list.append(base_cluster)
            self.max_base_cluster_idx += 1

        else:
            cluster_id = self.free_base_idx.pop()
            self.base_cluster_list[cluster_id] = base_cluster
        base_cluster.base_cluster_id = cluster_id
        self.packed_base_centroid_matrix[base_cluster.base_cluster_id] = packed_doc_bi_hv
        self.base_accumulator_matrix[base_cluster.base_cluster_id] = single_unpacking_bits(packed_doc_bi_hv).to(torch.int32)
        self.base_doc_count_tensor[base_cluster.base_cluster_id] = 1
        base_cluster.doc_ids_list.append(doc_id)
        if parent_id is not None:
            self.top_down_map[parent_id].append(base_cluster.base_cluster_id)
            self.bottom_up_map[base_cluster.base_cluster_id] = parent_id
        else:
            self.super_less_base_cluster.add(base_cluster.base_cluster_id)
        inv_dim = 1.0 / D
        T_geo_strict = ((self.init_base_threshold * 2) - (D * 0.5)) * inv_dim
        T_geo_lenient = (T_geo_strict + 0.5) * 0.5
        self.base_cluster_assignment_threshold_tensor[cluster_id] = T_geo_lenient
        self.base_cluster_retrieval_threshold_tensor[cluster_id] = T_geo_lenient
        self.dirty_learning_queue.add(cluster_id)
        return base_cluster
    
    def register_new_split_children(self,
                                    accumulator: torch.Tensor,
                                    cluster_doc_matrix: torch.Tensor,
                                    mask:torch.Tensor,
                                    cluster_ss: float,
                                    cluster_H: float,
                                    doc_id_list: list[int],
                                    parent_id:int | None = None):
        self.resize_buffer()
        base_cluster = BaseCluster()
        if len(self.free_base_idx) == 0:
            cluster_id = self.max_base_cluster_idx
            self.base_cluster_list.append(base_cluster)
            self.max_base_cluster_idx += 1

        else:
            cluster_id = self.free_base_idx.pop()
            self.base_cluster_list[cluster_id] = base_cluster
        base_cluster.base_cluster_id = cluster_id
        self.base_accumulator_matrix[base_cluster.base_cluster_id] = accumulator
        self.packed_base_centroid_matrix[base_cluster.base_cluster_id] = packing_bits((accumulator.squeeze(0) > (cluster_doc_matrix.shape[0] * 0.5)).to(torch.bool))
        self.base_mask_matrix[base_cluster.base_cluster_id] = mask
        self.base_semantic_strength_tensor[base_cluster.base_cluster_id] = cluster_ss
        self.base_aggregated_health_tensor[base_cluster.base_cluster_id] = cluster_H
        self.base_doc_count_tensor[base_cluster.base_cluster_id] = cluster_doc_matrix.shape[0]
        base_cluster.doc_ids_list = doc_id_list
        if parent_id is not None:
            self.top_down_map[parent_id].append(base_cluster.base_cluster_id)
            self.bottom_up_map[base_cluster.base_cluster_id] = parent_id
        else:
            self.super_less_base_cluster.add(base_cluster.base_cluster_id)
        return base_cluster
    

    def bundling(self, base_cluster_id: int, packed_doc_bi_hv: torch.Tensor, doc_id: int):
        """
        Add doc vector to cluster accumulator
        """
        doc_bi_hv = single_unpacking_bits(packed_doc_bi_hv)
        target_base_cluster = self.base_cluster_list[base_cluster_id]
        doc_bi_hv = doc_bi_hv.to(torch.int32)

        accumulator = self.base_accumulator_matrix[base_cluster_id]
        accumulator.add_(doc_bi_hv)
        self.base_accumulator_matrix[base_cluster_id] = accumulator
        target_base_cluster.doc_ids_list.append(doc_id)
        self.base_doc_count_tensor[base_cluster_id] += 1
        
        if not self.Nstable:
            self.dirty_learning_queue.add(base_cluster_id)
            return target_base_cluster
        
        if not self.base_maturity_status_tensor[base_cluster_id] and self.base_doc_count_tensor[base_cluster_id] >= self.Nstable:
            self.base_maturity_status_tensor[base_cluster_id] = True
            self.dirty_learning_queue.discard(base_cluster_id)

        if self.base_maturity_status_tensor[base_cluster_id]:
            self.dirty_mature_queue.add(base_cluster_id)
        else:
            self.dirty_learning_queue.add(base_cluster_id)
        return target_base_cluster
    
    def doc_deletion(self, base_cluster_id:int, packed_doc_bi_hv: torch.Tensor, doc_id:int):
        doc_bi_hv = single_unpacking_bits(packed_doc_bi_hv).to(torch.int32)
        target_base_cluster = self.base_cluster_list[base_cluster_id]
        accumulator = self.base_accumulator_matrix[base_cluster_id]
        accumulator.sub_(doc_bi_hv)
        self.base_accumulator_matrix[base_cluster_id] = accumulator
        target_base_cluster.doc_ids_list.remove(doc_id)
        self.free_doc_idx.add(doc_id)
        
        
        if len(target_base_cluster.doc_ids_list) == 0:
            self.base_cluster_list[base_cluster_id] = None
            if base_cluster_id in self.bottom_up_map:
                parent_id = self.bottom_up_map[base_cluster_id]
                self.top_down_map[parent_id].remove(base_cluster_id)
                del self.bottom_up_map[base_cluster_id]
            
            else:
                self.super_less_base_cluster.discard(base_cluster_id)
            self.free_base_idx.add(base_cluster_id)
            self.dirty_learning_queue.discard(base_cluster_id)
            self.dirty_mature_queue.discard(base_cluster_id)
            return
        
        self.base_doc_count_tensor[base_cluster_id] -= 1

        if not self.Nstable:
            self.dirty_learning_queue.add(base_cluster_id)
            return target_base_cluster
        
        if self.base_maturity_status_tensor[base_cluster_id] and self.base_doc_count_tensor[base_cluster_id] < self.Nstable:
            self.base_maturity_status_tensor[base_cluster_id] = False
            self.dirty_mature_queue.discard(base_cluster_id)

        if not self.base_maturity_status_tensor[base_cluster_id]:
            self.dirty_learning_queue.add(base_cluster_id)

        else:
            self.dirty_mature_queue.add(base_cluster_id)
        
        return target_base_cluster


    
    def cal_base_centroid(self, target_base_cluster_id: int):
        target_base_cluster = self.base_cluster_list[target_base_cluster_id]
        new_centroid = (self.base_accumulator_matrix[target_base_cluster_id] > (self.base_doc_count_tensor[target_base_cluster_id] * 0.5)).to(torch.bool)
        new_packed_centroid = packing_bits(new_centroid)
        self.packed_base_centroid_matrix[target_base_cluster_id] = new_packed_centroid
        return target_base_cluster

