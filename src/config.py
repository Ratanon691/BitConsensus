import torch
import math

#---Global constant---
D = 5120
PACK_WIDTH = 64
Z = 3.0
theoretical_limit = D / (2 *  math.log(D))
Cmax_proportion = 1.0
Cmax = int(theoretical_limit * Cmax_proportion)
hub_size = 30
secondary_cap = 3
secondary_margin = 0.05
epoch_threshold = 5000
#---encoder---
model = 'all-MiniLM-L6-v2'
matrix_path = 'projection_matrix/bi_pro_matrix_5120.pt'
PACKED_DIM = D // PACK_WIDTH

#---device---
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

#---ingestion mode---
# 0 = exhaustive routing ingestion
# 1 = hierarchical routing ingestion
ingestion_mode = 0
num_super_entry = 2
