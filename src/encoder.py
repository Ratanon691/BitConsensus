import torch
from sentence_transformers import SentenceTransformer
import os
from src.config import model, matrix_path, D, device
from src.utils.bitops import packing_bits_batch

class HVEncoder:
    def __init__(self, model = model, matrix_path = matrix_path, original_dim = D):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SentenceTransformer(model, device = device)
        self.d_in = self.model.get_embedding_dimension()
        self.d_out = original_dim

        #load projection matrix
        if os.path.exists(matrix_path):
            print(f'loading projection matrix from {matrix_path}')
            self.projection_matrix = torch.load(matrix_path, weights_only = True).to(device)

        #create new projection matrix, if not existed
        else:
            torch.manual_seed(1)
            print(f'Creating & saving projection matrix as {matrix_path}')
            self.projection_matrix = (2 * torch.randint(0, 2, (self.d_in, self.d_out), device = device).float() -1)
            os.makedirs(os.path.dirname(matrix_path), exist_ok=True)
            torch.save(self.projection_matrix, matrix_path)

    @torch.no_grad()
    def encode(self,text, show_progress_bar):
        dense_vec = self.model.encode(text, convert_to_tensor= True, show_progress_bar= show_progress_bar)
        hv = torch.matmul(dense_vec, self.projection_matrix)
        bool_hv = (hv > 0).to(torch.bool).to(device)
        packed_doc_bi_hv_batch = packing_bits_batch(bool_hv)
        return packed_doc_bi_hv_batch 
    
        