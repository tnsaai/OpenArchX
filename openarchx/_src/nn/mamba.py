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
Mamba: Linear-Time Sequence Modeling with Selective State Spaces

This module implements the Mamba architecture from:
"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
(Gu and Dao, 2023)

Mamba provides:
- O(N) time complexity for sequence modeling (vs O(N²) for attention)
- Selective state space mechanism
- Hardware-efficient implementation
- Linear-time causal convolution
"""

from __future__ import annotations

from typing import Optional, Tuple, NamedTuple
import functools

from openarchx._src import core
from openarchx._src.nn import initializers
from openarchx._src.typing import Array, ArrayLike, DType, DTypeLike
import openarchx.numpy as anp
from openarchx import lax
from openarchx import random
from openarchx import jit, vmap


class MambaConfig(NamedTuple):
    """Configuration for Mamba blocks.
    
    Attributes:
        d_model: Model dimension.
        d_state: SSM state dimension (N in the paper).
        d_conv: Convolution kernel size.
        expand: Expansion factor for inner dimension.
        dt_rank: Rank for delta projection (auto = d_model // 16).
        dt_min: Minimum delta value.
        dt_max: Maximum delta value.
        dt_init: Initialization method for delta ('random' or 'constant').
        dt_scale: Scale for delta initialization.
        dt_init_floor: Floor for delta initialization.
        conv_bias: Whether to use bias in convolution.
        bias: Whether to use bias in linear projections.
        dtype: Data type for computations.
    """
    d_model: int = 256
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: str | int = "auto"
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random"
    dt_scale: float = 1.0
    dt_init_floor: float = 1e-4
    conv_bias: bool = True
    bias: bool = False
    dtype: DTypeLike = anp.float32


def selective_scan(
    u: Array,
    delta: Array,
    A: Array,
    B: Array,
    C: Array,
    D: Optional[Array] = None,
    z: Optional[Array] = None,
    delta_bias: Optional[Array] = None,
    delta_softplus: bool = True,
    return_last_state: bool = False,
) -> Tuple[Array, Optional[Array]]:
    """Selective scan operation - the core of Mamba.
    
    This implements the selective state space mechanism with time-varying
    parameters. Unlike standard SSMs, the B and C matrices are input-dependent.
    
    Args:
        u: Input tensor of shape (batch, seq_len, d_inner)
        delta: Delta (discretization step) of shape (batch, seq_len, d_inner)
        A: State matrix of shape (d_inner, d_state)
        B: Input-dependent B matrix of shape (batch, seq_len, d_state)
        C: Input-dependent C matrix of shape (batch, seq_len, d_state)
        D: Skip connection of shape (d_inner,) or None
        z: Gate tensor for output gating of shape (batch, seq_len, d_inner)
        delta_bias: Bias for delta of shape (d_inner,)
        delta_softplus: Whether to apply softplus to delta
        return_last_state: Whether to return the final hidden state
        
    Returns:
        y: Output tensor of shape (batch, seq_len, d_inner)
        last_state: Final state if return_last_state, else None
    """
    batch_size, seq_len, d_inner = u.shape
    d_state = A.shape[1]
    
    # Apply delta bias and softplus
    if delta_bias is not None:
        delta = delta + delta_bias[None, None, :]
    
    if delta_softplus:
        delta = anp.log1p(anp.exp(delta))  # softplus
    
    # Discretize A and B matrices using delta
    # deltaA shape: (batch, seq_len, d_inner, d_state)
    deltaA = anp.exp(anp.einsum('bld,dn->bldn', delta, A))
    
    # deltaB_u shape: (batch, seq_len, d_inner, d_state)
    deltaB_u = anp.einsum('bld,bln,bld->bldn', delta, B, u)
    
    # Sequential scan using lax.scan for efficiency
    def scan_step(state, inputs):
        """Single step of the selective scan."""
        prev_state = state  # (d_inner, d_state)
        dA, dBu, c = inputs  # dA: (d_inner, d_state), dBu: (d_inner, d_state), c: (d_state,)
        
        # State update: h_t = A_t * h_{t-1} + B_t * u_t
        new_state = dA * prev_state + dBu
        
        # Output: y_t = C_t * h_t
        y = anp.sum(c[None, :] * new_state, axis=-1)  # (d_inner,)
        
        return new_state, y
    
    def scan_sequence(carry, inputs):
        """Process entire sequence for one batch element."""
        init_state = carry  # (d_inner, d_state)
        deltaA_seq, deltaB_u_seq, C_seq = inputs
        
        final_state, outputs = lax.scan(
            scan_step,
            init_state,
            (deltaA_seq, deltaB_u_seq, C_seq)
        )
        return final_state, outputs
    
    # Initialize hidden state
    init_state = anp.zeros((batch_size, d_inner, d_state), dtype=u.dtype)
    
    # Run scan across batch using vmap
    # Transpose for scanning: (batch, seq, d_inner, d_state) -> (batch, seq, d_inner, d_state)
    batched_scan = vmap(scan_sequence, in_axes=(0, (0, 0, 0)))
    final_states, y = batched_scan(
        init_state,
        (deltaA, deltaB_u, C)
    )
    
    # y shape: (batch, seq_len, d_inner)
    
    # Apply skip connection
    if D is not None:
        y = y + D[None, None, :] * u
    
    # Apply output gating
    if z is not None:
        y = y * lax.silu(z)
    
    last_state = final_states if return_last_state else None
    
    return y, last_state


def causal_conv1d(
    x: Array,
    weight: Array,
    bias: Optional[Array] = None,
    activation: str = "silu"
) -> Array:
    """1D causal convolution with optional activation.
    
    Args:
        x: Input of shape (batch, seq_len, channels)
        weight: Convolution weights of shape (channels, kernel_size)
        bias: Optional bias of shape (channels,)
        activation: Activation function ('silu', 'swish', 'relu', 'none')
        
    Returns:
        Output of shape (batch, seq_len, channels)
    """
    batch_size, seq_len, channels = x.shape
    kernel_size = weight.shape[1]
    
    # Transpose for conv: (batch, seq, channels) -> (batch, channels, seq)
    x = anp.transpose(x, (0, 2, 1))
    
    # Pad for causal convolution (only left padding)
    pad_width = kernel_size - 1
    x_padded = anp.pad(x, ((0, 0), (0, 0), (pad_width, 0)), mode='constant')
    
    # Depthwise convolution (each channel independently)
    # weight shape: (channels, kernel_size) -> (channels, 1, kernel_size)
    weight_reshaped = weight[:, None, :]
    
    # Use lax.conv_general_dilated for the convolution
    y = lax.conv_general_dilated(
        x_padded,
        weight_reshaped,
        window_strides=(1,),
        padding='VALID',
        feature_group_count=channels,
        dimension_numbers=('NCH', 'OIH', 'NCH')
    )
    
    # Transpose back: (batch, channels, seq) -> (batch, seq, channels)
    y = anp.transpose(y, (0, 2, 1))
    
    # Apply bias
    if bias is not None:
        y = y + bias[None, None, :]
    
    # Apply activation
    if activation in ("silu", "swish"):
        y = lax.silu(y)
    elif activation == "relu":
        y = lax.relu(y)
    
    return y


class MambaParams(NamedTuple):
    """Parameters for a Mamba block."""
    in_proj: Array  # (d_model, 2 * d_inner)
    conv1d_weight: Array  # (d_inner, d_conv)
    conv1d_bias: Optional[Array]  # (d_inner,)
    x_proj: Array  # (d_inner, dt_rank + 2 * d_state)
    dt_proj: Array  # (dt_rank, d_inner)
    dt_bias: Array  # (d_inner,)
    A_log: Array  # (d_inner, d_state)
    D: Array  # (d_inner,)
    out_proj: Array  # (d_inner, d_model)


def init_mamba_params(
    key: Array,
    config: MambaConfig
) -> MambaParams:
    """Initialize Mamba block parameters.
    
    Args:
        key: PRNG key for random initialization
        config: MambaConfig with model hyperparameters
        
    Returns:
        MambaParams with initialized weights
    """
    keys = random.split(key, 8)
    
    d_model = config.d_model
    d_inner = d_model * config.expand
    d_state = config.d_state
    d_conv = config.d_conv
    dt_rank = config.dt_rank if isinstance(config.dt_rank, int) else d_model // 16
    
    # Input projection (projects to z and x)
    in_proj = initializers.lecun_normal()(keys[0], (d_model, 2 * d_inner), config.dtype)
    
    # Convolution weights
    conv1d_weight = initializers.lecun_normal()(keys[1], (d_inner, d_conv), config.dtype)
    conv1d_bias = anp.zeros((d_inner,), dtype=config.dtype) if config.conv_bias else None
    
    # x_proj projects to (delta, B, C)
    x_proj = initializers.lecun_normal()(keys[2], (d_inner, dt_rank + 2 * d_state), config.dtype)
    
    # Delta projection
    dt_proj = initializers.lecun_normal()(keys[3], (dt_rank, d_inner), config.dtype)
    dt_bias = anp.zeros((d_inner,), dtype=config.dtype)
    
    # A matrix (stored as log for stability)
    # Initialize as -log(arange(1, d_state+1))
    A_log = anp.log(anp.arange(1, d_state + 1, dtype=config.dtype))
    A_log = anp.broadcast_to(-A_log, (d_inner, d_state))
    A_log = anp.array(A_log)  # Make it a proper array
    
    # D (skip connection)
    D = anp.ones((d_inner,), dtype=config.dtype)
    
    # Output projection
    out_proj = initializers.lecun_normal()(keys[7], (d_inner, d_model), config.dtype)
    
    return MambaParams(
        in_proj=in_proj,
        conv1d_weight=conv1d_weight,
        conv1d_bias=conv1d_bias,
        x_proj=x_proj,
        dt_proj=dt_proj,
        dt_bias=dt_bias,
        A_log=A_log,
        D=D,
        out_proj=out_proj
    )


def mamba_block(
    x: Array,
    params: MambaParams,
    config: MambaConfig,
) -> Array:
    """Apply a Mamba block.
    
    Args:
        x: Input tensor of shape (batch, seq_len, d_model)
        params: MambaParams with block weights
        config: MambaConfig with hyperparameters
        
    Returns:
        Output tensor of shape (batch, seq_len, d_model)
    """
    batch_size, seq_len, d_model = x.shape
    d_inner = d_model * config.expand
    d_state = config.d_state
    dt_rank = config.dt_rank if isinstance(config.dt_rank, int) else d_model // 16
    
    # Input projection: x -> (z, xz)
    xz = x @ params.in_proj  # (batch, seq, 2*d_inner)
    x_proj, z = anp.split(xz, [d_inner], axis=-1)
    
    # Apply causal convolution with SiLU
    x_conv = causal_conv1d(x_proj, params.conv1d_weight, params.conv1d_bias, activation="silu")
    
    # Project to delta, B, C
    x_dbc = x_conv @ params.x_proj  # (batch, seq, dt_rank + 2*d_state)
    delta_proj, B, C = anp.split(x_dbc, [dt_rank, dt_rank + d_state], axis=-1)
    
    # Project delta: (batch, seq, dt_rank) -> (batch, seq, d_inner)
    delta = delta_proj @ params.dt_proj
    
    # Get A from log representation
    A = -anp.exp(params.A_log)
    
    # Apply selective scan
    y, _ = selective_scan(
        u=x_conv,
        delta=delta,
        A=A,
        B=B,
        C=C,
        D=params.D,
        z=z,
        delta_bias=params.dt_bias,
        delta_softplus=True,
        return_last_state=False,
    )
    
    # Output projection
    output = y @ params.out_proj
    
    return output


# Convenient wrapper class
class Mamba:
    """Mamba sequence model wrapper.
    
    Example usage:
        >>> config = MambaConfig(d_model=256, d_state=16, d_conv=4)
        >>> key = random.PRNGKey(0)
        >>> params = init_mamba_params(key, config)
        >>> model = Mamba(config)
        >>> output = model.apply(params, x)
    """
    
    def __init__(self, config: MambaConfig):
        self.config = config
    
    def init(self, key: Array) -> MambaParams:
        """Initialize parameters."""
        return init_mamba_params(key, self.config)
    
    def apply(self, params: MambaParams, x: Array) -> Array:
        """Apply the Mamba block."""
        return mamba_block(x, params, self.config)


# JIT-compiled versions for performance
@functools.partial(jit, static_argnums=(2,))
def mamba_block_jit(
    x: Array,
    params: MambaParams,
    config: MambaConfig,
) -> Array:
    """JIT-compiled Mamba block for maximum performance."""
    return mamba_block(x, params, config)
