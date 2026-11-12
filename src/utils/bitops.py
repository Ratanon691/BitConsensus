import torch
from src.config import D

# --- Shift Tensor Cache ---
# We use a dictionary to cache the shift tensor per hardware device (CPU, GPU).
# Creating a new tensor on a GPU is slow, so caching it prevents a massive performance bottleneck.
_shift_cache = {}

def _get_shift(device: torch.device) -> torch.Tensor:
    """
    Retrieves or creates a cached 1D tensor of values from 0 to 63.
    This is used to shift individual boolean values into their correct bit positions 
    inside a 64-bit integer.

    Args:
        device: The PyTorch device (e.g., 'cpu' or 'cuda:0') to store the tensor on.

    Returns:
        shift_tensor: A 1D int64 tensor containing [0, 1, 2, ..., 63].
    """
    if device not in _shift_cache:
        _shift_cache[device] = torch.arange(64, device=device, dtype=torch.int64)
    return _shift_cache[device]


# --- Bit Packing ---
def packing_bits(bool_tensor: torch.Tensor) -> torch.Tensor:
    """
    Compresses a 1D boolean tensor into a smaller int64 tensor.
    
    It works by taking chunks of 64 boolean values (True/False or 1/0) and placing 
    each one into a specific bit slot of a single 64-bit integer. This reduces memory 
    usage by 64x.

    Args:
        bool_tensor: 1D boolean tensor representing the semantic vector.

    Returns:
        packed_tensor: 1D int64 tensor containing the compressed bits.
    """
    assert len(bool_tensor.shape) == 1
    
    # Calculate how many zeros we need to add so the length is perfectly divisible by 64
    padding = (64 - bool_tensor.shape[0] % 64) % 64
    if padding > 0:
        bool_tensor = torch.cat([bool_tensor, torch.zeros(padding, dtype=torch.bool, device=bool_tensor.device)])
    
    # Reshape the flat tensor into rows of exactly 64 booleans
    bit_groups = bool_tensor.view(-1, 64)
    shift = _get_shift(bool_tensor.device)
    
    # (1 << shift) moves a 1 to the correct binary position (e.g., the 5th boolean shifts left by 5)
    # Multiplying our boolean by this places it in the correct slot, and sum() squashes them into one int64
    packed_tensor = torch.sum(bit_groups.to(torch.int64) * (1 << shift), dim=-1, dtype=torch.int64)
    return packed_tensor


def packing_bits_batch(bool_tensor_2d: torch.Tensor) -> torch.Tensor:
    """
    Vectorized version of packing_bits. Compresses a batch of boolean tensors.

    Args:
        bool_tensor_2d: 2D boolean tensor (Shape: [Batch, Dims]).

    Returns:
        packed_tensor: 2D int64 tensor (Shape: [Batch, PackedDims]).
    """
    # 1. Handle Padding for the dimension (axis 1) so it divides evenly by 64
    padding = (64 - bool_tensor_2d.shape[1] % 64) % 64
    if padding > 0:
        bool_tensor_2d = torch.cat([
            bool_tensor_2d, 
            torch.zeros((bool_tensor_2d.shape[0], padding), dtype=torch.bool, device=bool_tensor_2d.device)
        ], dim=1)

    # 2. Reshape to separate chunks of 64 bits (Batch, Packed_Dim, 64)
    bit_groups = bool_tensor_2d.view(bool_tensor_2d.shape[0], -1, 64)

    # 3. Apply bit-shifts and sum across the last dimension to compress chunks into integers
    shift = _get_shift(bool_tensor_2d.device)
    packed_tensor = torch.sum(bit_groups.to(torch.int64) * (1 << shift), dim=-1, dtype=torch.int64)
    return packed_tensor


# --- Unpack Bits ---
def single_unpacking_bits(packed_vector: torch.Tensor, original_dim: int = D) -> torch.Tensor:
    """
    Decompresses a 1D packed int64 tensor back into its original 1D boolean form.

    Args:
        packed_vector: 1D int64 tensor.
        original_dim: The length of the boolean vector before it was padded and packed.

    Returns:
        unpacked_tensor: 1D boolean tensor of length `original_dim`.
    """
    assert len(packed_vector.shape) == 1, "Input must be a 1D tensor"
    
    # 1. Expand dimensions and shift bits right. 
    # This pushes every individual bit back down to the 1st position (the 0th index).
    shift = _get_shift(packed_vector.device)
    
    # Bitwise AND (& 1) acts as a mask, erasing everything except the bit at the 1st position
    unpacked = (packed_vector.unsqueeze(-1) >> shift) & 1
    
    # 2. Flatten the entire tensor down to a single dimension
    unpacked_flat = unpacked.view(-1)
    
    # 3. Trim the padding off the end to restore the original size, and cast to bool
    return unpacked_flat[:original_dim].to(torch.bool)


def batch_unpacking_bits(packed_matrix: torch.Tensor, original_dim: int = D) -> torch.Tensor:
    """
    Vectorized version of single_unpacking_bits. Decompresses a 2D batch of int64 tensors.

    Args:
        packed_matrix: 2D int64 tensor (Shape: [Batch, PackedDims]).
        original_dim: The length of the boolean vectors before packing.

    Returns:
        unpacked_matrix: 2D boolean tensor (Shape: [Batch, original_dim]).
    """
    assert len(packed_matrix.shape) == 2
    shift = _get_shift(packed_matrix.device)
    
    # Shift right and mask with 1 to extract the boolean values
    unpacked = (packed_matrix.unsqueeze(-1) >> shift) & 1
    
    N = packed_matrix.shape[0]
    
    # Flatten the unpacked chunks back into continuous rows per document
    unpacked_flat = unpacked.flatten(start_dim = 1)
    
    # Trim the padding off every document's column simultaneously
    return unpacked_flat[:, :original_dim].to(torch.bool)


# --- Hamming Weight ---
def hamming_weight(packed_tensor: torch.Tensor) -> torch.Tensor:
    """
    Counts the total number of set bits (1s) inside a packed int64 tensor.
    
    SWAR (SIMD Within A Register) 
    Instead of looping through all 64 bits one by one, 
    it adds neighboring bits together in parallel blocks using hexadecimal masks.

    Args:
        packed_tensor: A 1D or 2D int64 tensor containing packed bits.

    Returns:
        count_tensor: A tensor containing the total count of 1s.
    """
    count = packed_tensor.to(torch.int64)
    
    # Add adjacent bits (Blocks of 2)
    # 0x5555555555555555 is binary 01010101... used to mask out every other bit
    count = count - ((count >> 1) & 0x5555555555555555)
    
    # Add adjacent blocks of 2 (Blocks of 4)
    # 0x3333333333333333 is binary 00110011... 
    count = (count & 0x3333333333333333) + ((count >> 2) & 0x3333333333333333)
    
    # Add adjacent blocks of 4 (Blocks of 8)
    # 0x0F0F0F0F0F0F0F0F is binary 00001111...
    count = (count + (count >> 4)) & 0x0F0F0F0F0F0F0F0F
    
    # Since the maximum possible sum of 64 bits is 64 (which fits in 8 bits),
    # we no longer need strict masking for the rest of the additions.
    count = (count + (count >> 8))
    count = (count + (count >> 16))
    count = (count + (count >> 32))
    
    # Final mask to clean up the garbage data in the higher bits, leaving just the sum!
    count = count & 0x0000007F
    
    # Sum across the packed dimension to get the total bit count for the entire vector
    return torch.sum(count, dim=-1)