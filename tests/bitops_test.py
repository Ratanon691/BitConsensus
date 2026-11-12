import torch
from src.utils.bitops import *

def test_single_packing_bits():
    bool_tensor = torch.tensor([1,0,1,1], dtype = torch.bool)
    packed_tensor = packing_bits(bool_tensor)
    assert packed_tensor == torch.tensor([13], dtype = torch.int64)

def test_packing_bits_batch_input():
    bool_tensor = torch.tensor([[1,0,1,1], [1,0,1,1]], dtype = torch.bool)
    packed_tensor = packing_bits_batch(bool_tensor)
    assert torch.all(packed_tensor == torch.tensor([[13], [13]], dtype = torch.int64))

def test_padding():
    bool_tensor = torch.zeros(65, dtype = torch.bool)
    packed_tensor = packing_bits(bool_tensor)
    assert packed_tensor.shape[0] == 2
    assert torch.all(packed_tensor == torch.tensor([0,0], dtype = torch.int64))

def test_hamming():
    hv = torch.zeros(5120,dtype = torch.bool)
    hv[ :10] = True
    packed_hv = packing_bits(hv)
    ham = hamming_weight(packed_hv)
    assert ham == 10

if __name__ == "__main__":
    test_single_packing_bits()
    test_packing_bits_batch_input()
    test_padding()
    test_hamming()