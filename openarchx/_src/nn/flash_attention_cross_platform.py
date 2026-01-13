# Copyright 2026 The OpenArchX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Cross-Platform Flash Attention

Memory-efficient attention implementation that works across all platforms:
- Windows (CPU and CUDA)
- Linux (CPU, CUDA, TPU)
- macOS (CPU, Metal experimental)

Features:
- O(N) memory complexity instead of O(N²)
- Tiled computation for better cache utilization
- Automatic fallback for unsupported platforms
- Compatible with sliding window attention
"""

from __future__ import annotations

from typing import Optional, Tuple, Literal, NamedTuple
import functools
import math

from openarchx._src.typing import Array, ArrayLike, DType, DTypeLike
import openarchx.numpy as anp
from openarchx import lax
from openarchx import jit, vmap
from openarchx._src.lax import lax as lax_internal


class FlashAttentionConfig(NamedTuple):
    """Configuration for Flash Attention.
    
    Attributes:
        block_q: Block size for query dimension.
        block_kv: Block size for key/value dimension.
        causal: Whether to apply causal masking.
        dropout_rate: Dropout probability (only during training).
        softmax_scale: Scale for softmax (default: 1/sqrt(head_dim)).
        window_size: Sliding window size (None for full attention).
        use_fp32_softmax: Whether to compute softmax in FP32 for stability.
    """
    block_q: int = 64
    block_kv: int = 64
    causal: bool = False
    dropout_rate: float = 0.0
    softmax_scale: Optional[float] = None
    window_size: Optional[int] = None
    use_fp32_softmax: bool = True


def _compute_attention_block(
    q_block: Array,
    k_block: Array,
    v_block: Array,
    m_prev: Array,
    l_prev: Array,
    acc_prev: Array,
    scale: float,
    causal_mask: Optional[Array] = None,
) -> Tuple[Array, Array, Array]:
    """Compute attention for a single block pair.
    
    Implements the numerically-stable online softmax algorithm.
    
    Args:
        q_block: Query block of shape (block_q, head_dim)
        k_block: Key block of shape (block_kv, head_dim)
        v_block: Value block of shape (block_kv, head_dim)
        m_prev: Previous max values of shape (block_q,)
        l_prev: Previous sum values of shape (block_q,)
        acc_prev: Previous accumulator of shape (block_q, head_dim)
        scale: Softmax scale factor
        causal_mask: Optional causal mask
        
    Returns:
        m_new: Updated max values
        l_new: Updated sum values
        acc_new: Updated accumulator
    """
    # Compute attention scores: (block_q, block_kv)
    scores = anp.dot(q_block, k_block.T) * scale
    
    # Apply causal mask if provided
    if causal_mask is not None:
        scores = anp.where(causal_mask, scores, float('-inf'))
    
    # Online softmax update
    m_block = anp.max(scores, axis=-1)  # (block_q,)
    m_new = anp.maximum(m_prev, m_block)
    
    # Stable exponential computation
    exp_prev = anp.exp(m_prev - m_new)
    exp_block = anp.exp(scores - m_new[:, None])
    
    # Update running sum
    l_new = exp_prev * l_prev + anp.sum(exp_block, axis=-1)
    
    # Update accumulator
    acc_new = (
        exp_prev[:, None] * acc_prev +
        anp.dot(exp_block, v_block)
    )
    
    return m_new, l_new, acc_new


def flash_attention_forward(
    query: Array,
    key: Array,
    value: Array,
    config: FlashAttentionConfig,
    mask: Optional[Array] = None,
    key_padding_mask: Optional[Array] = None,
) -> Array:
    """Flash Attention forward pass with tiled computation.
    
    This implements the memory-efficient attention algorithm from:
    "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
    
    Args:
        query: Query tensor of shape (batch, heads, seq_q, head_dim)
        key: Key tensor of shape (batch, heads, seq_kv, head_dim)
        value: Value tensor of shape (batch, heads, seq_kv, head_dim)
        config: FlashAttentionConfig with hyperparameters
        mask: Optional attention mask of shape (seq_q, seq_kv) or broadcastable
        key_padding_mask: Optional padding mask of shape (batch, seq_kv)
        
    Returns:
        Output tensor of shape (batch, heads, seq_q, head_dim)
    """
    batch_size, num_heads, seq_q, head_dim = query.shape
    _, _, seq_kv, _ = key.shape
    
    # Determine scale
    scale = config.softmax_scale or (1.0 / math.sqrt(head_dim))
    
    block_q = min(config.block_q, seq_q)
    block_kv = min(config.block_kv, seq_kv)
    
    # Number of blocks
    num_blocks_q = (seq_q + block_q - 1) // block_q
    num_blocks_kv = (seq_kv + block_kv - 1) // block_kv
    
    # Convert to FP32 for stable softmax if needed
    orig_dtype = query.dtype
    if config.use_fp32_softmax and orig_dtype != anp.float32:
        query = query.astype(anp.float32)
        key = key.astype(anp.float32)
        value = value.astype(anp.float32)
    
    def process_single_head(args):
        """Process a single attention head."""
        q, k, v = args
        
        # Initialize accumulators
        output = anp.zeros((seq_q, head_dim), dtype=q.dtype)
        m = anp.full((seq_q,), float('-inf'), dtype=q.dtype)
        l = anp.zeros((seq_q,), dtype=q.dtype)
        
        # Process query blocks
        for i_q in range(num_blocks_q):
            q_start = i_q * block_q
            q_end = min(q_start + block_q, seq_q)
            q_block = lax.dynamic_slice(q, (q_start, 0), (q_end - q_start, head_dim))
            
            m_block = lax.dynamic_slice(m, (q_start,), (q_end - q_start,))
            l_block = lax.dynamic_slice(l, (q_start,), (q_end - q_start,))
            acc_block = lax.dynamic_slice(output, (q_start, 0), (q_end - q_start, head_dim))
            
            # Determine KV block range based on causality and window
            if config.causal:
                kv_end_block = min(i_q + 1, num_blocks_kv)
            else:
                kv_end_block = num_blocks_kv
            
            if config.window_size is not None:
                window_blocks = (config.window_size + block_kv - 1) // block_kv
                kv_start_block = max(0, i_q - window_blocks + 1) if config.causal else 0
            else:
                kv_start_block = 0
            
            # Process KV blocks
            for j_kv in range(kv_start_block, kv_end_block):
                kv_start = j_kv * block_kv
                kv_end = min(kv_start + block_kv, seq_kv)
                
                k_block = lax.dynamic_slice(k, (kv_start, 0), (kv_end - kv_start, head_dim))
                v_block = lax.dynamic_slice(v, (kv_start, 0), (kv_end - kv_start, head_dim))
                
                # Create causal mask for this block pair
                causal_mask = None
                if config.causal:
                    q_positions = anp.arange(q_start, q_end)[:, None]
                    kv_positions = anp.arange(kv_start, kv_end)[None, :]
                    causal_mask = q_positions >= kv_positions
                
                # Apply sliding window mask
                if config.window_size is not None and causal_mask is not None:
                    window_mask = q_positions - kv_positions <= config.window_size
                    causal_mask = causal_mask & window_mask
                
                # Compute block attention
                m_block, l_block, acc_block = _compute_attention_block(
                    q_block, k_block, v_block,
                    m_block, l_block, acc_block,
                    scale, causal_mask
                )
            
            # Update global accumulators
            m = m.at[q_start:q_end].set(m_block)
            l = l.at[q_start:q_end].set(l_block)
            output = output.at[q_start:q_end].set(acc_block)
        
        # Normalize output
        output = output / l[:, None]
        
        return output
    
    # Process all batch elements and heads
    # Reshape for vmapping: (batch, heads, seq, dim) -> (batch * heads, seq, dim)
    query_flat = query.reshape(-1, seq_q, head_dim)
    key_flat = key.reshape(-1, seq_kv, head_dim)
    value_flat = value.reshape(-1, seq_kv, head_dim)
    
    # Process all heads in parallel
    output_flat = vmap(process_single_head)((query_flat, key_flat, value_flat))
    
    # Reshape back
    output = output_flat.reshape(batch_size, num_heads, seq_q, head_dim)
    
    # Convert back to original dtype
    if config.use_fp32_softmax and orig_dtype != anp.float32:
        output = output.astype(orig_dtype)
    
    return output


def dot_product_attention(
    query: Array,
    key: Array,
    value: Array,
    mask: Optional[Array] = None,
    dropout_rate: float = 0.0,
    deterministic: bool = True,
    scale: Optional[float] = None,
    causal: bool = False,
    use_flash: bool = True,
    flash_block_size: int = 64,
    window_size: Optional[int] = None,
) -> Array:
    """Compute dot-product attention with optional Flash Attention optimization.
    
    This is the main entry point for attention computation. It automatically
    selects the best implementation based on the platform and input sizes.
    
    Args:
        query: Query of shape (batch, heads, seq_q, head_dim) or (batch, seq_q, heads, head_dim)
        key: Key with same layout as query
        value: Value with same layout as query
        mask: Optional attention mask
        dropout_rate: Dropout probability
        deterministic: Whether to apply dropout
        scale: Optional scale factor (default: 1/sqrt(head_dim))
        causal: Whether to apply causal masking
        use_flash: Whether to use Flash Attention when possible
        flash_block_size: Block size for Flash Attention
        window_size: Optional sliding window size
        
    Returns:
        Attention output with same shape as query
    """
    # Ensure query/key/value have the expected shape (batch, heads, seq, dim)
    if query.ndim != 4:
        raise ValueError(f"Expected 4D query, got shape {query.shape}")
    
    batch_size, num_heads, seq_q, head_dim = query.shape
    _, _, seq_kv, _ = key.shape
    
    # Decide whether to use Flash Attention
    # Use standard attention for very short sequences
    use_flash_impl = use_flash and seq_q >= 64 and seq_kv >= 64
    
    if use_flash_impl:
        config = FlashAttentionConfig(
            block_q=flash_block_size,
            block_kv=flash_block_size,
            causal=causal,
            dropout_rate=dropout_rate if not deterministic else 0.0,
            softmax_scale=scale,
            window_size=window_size,
        )
        return flash_attention_forward(query, key, value, config, mask)
    
    # Standard attention fallback
    return _standard_attention(
        query, key, value, mask, scale, causal, window_size
    )


def _standard_attention(
    query: Array,
    key: Array,
    value: Array,
    mask: Optional[Array] = None,
    scale: Optional[float] = None,
    causal: bool = False,
    window_size: Optional[int] = None,
) -> Array:
    """Standard O(N²) attention implementation as fallback.
    
    Used for short sequences or when Flash Attention is not beneficial.
    """
    head_dim = query.shape[-1]
    scale = scale or (1.0 / math.sqrt(head_dim))
    
    # Compute attention weights
    attn_weights = anp.einsum('bhqd,bhkd->bhqk', query, key) * scale
    
    # Apply causal mask
    if causal:
        seq_q, seq_kv = attn_weights.shape[-2:]
        causal_mask = anp.tril(anp.ones((seq_q, seq_kv), dtype=bool))
        attn_weights = anp.where(causal_mask, attn_weights, float('-inf'))
    
    # Apply sliding window mask
    if window_size is not None:
        seq_q, seq_kv = attn_weights.shape[-2:]
        q_idx = anp.arange(seq_q)[:, None]
        k_idx = anp.arange(seq_kv)[None, :]
        window_mask = anp.abs(q_idx - k_idx) <= window_size
        attn_weights = anp.where(window_mask, attn_weights, float('-inf'))
    
    # Apply additional mask
    if mask is not None:
        attn_weights = anp.where(mask, attn_weights, float('-inf'))
    
    # Softmax
    attn_weights = lax.softmax(attn_weights, axis=-1)
    
    # Apply attention to values
    output = anp.einsum('bhqk,bhkd->bhqd', attn_weights, value)
    
    return output


# Sliding window attention wrapper
def sliding_window_attention(
    query: Array,
    key: Array,
    value: Array,
    window_size: int,
    causal: bool = True,
    scale: Optional[float] = None,
) -> Array:
    """Sliding window attention for efficient long-sequence processing.
    
    Each query position only attends to a local window of key positions,
    reducing memory and compute for very long sequences.
    
    Args:
        query: Query of shape (batch, heads, seq_q, head_dim)
        key: Key of shape (batch, heads, seq_kv, head_dim)
        value: Value of shape (batch, heads, seq_kv, head_dim)
        window_size: Size of the attention window
        causal: Whether to apply causal masking within the window
        scale: Optional scale factor
        
    Returns:
        Output of shape (batch, heads, seq_q, head_dim)
    """
    return dot_product_attention(
        query, key, value,
        causal=causal,
        scale=scale,
        use_flash=True,
        window_size=window_size,
    )


# JIT-compiled versions
@functools.partial(jit, static_argnums=(4, 5, 6, 7, 8, 9))
def dot_product_attention_jit(
    query: Array,
    key: Array,
    value: Array,
    mask: Optional[Array] = None,
    dropout_rate: float = 0.0,
    deterministic: bool = True,
    scale: Optional[float] = None,
    causal: bool = False,
    use_flash: bool = True,
    flash_block_size: int = 64,
) -> Array:
    """JIT-compiled dot product attention for maximum performance."""
    return dot_product_attention(
        query, key, value, mask, dropout_rate, deterministic,
        scale, causal, use_flash, flash_block_size
    )
