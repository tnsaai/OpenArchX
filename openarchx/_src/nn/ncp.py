# Copyright 2025 The OpenArchX Authors.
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

"""Neural Circuit Policy (NCP) Architecture."""

from typing import Any, List, NamedTuple, Tuple

import openarchx.numpy as jnp
from openarchx import lax

class NCPConfig(NamedTuple):
  """Configuration for NCP module."""
  sensory_units: int
  inter_units: int
  command_units: int
  motor_units: int
  sparsity: float = 0.5

def sparse_connect(rng_key, in_dim, out_dim, sparsity):
  """Helper to create sparse mask for NCP connectivity."""
  # In a real OPENARCHX implementation, we would use random uniform and threshold
  mask = jnp.ones((in_dim, out_dim)) # Simplified for placeholder
  return mask

class NCP:
  """Neural Circuit Policy (NCP) implementation.
  
  NCP is a sparse recurrent neural network architecture inspired by 
  the nervous system of C. elegans.
  """
  def __init__(self, config: NCPConfig):
    self.config = config

  def init_params(self, rng_key):
    c = self.config
    # 4 layers of neurons: Sensory -> Inter -> Command -> Motor
    # with specific recurrent and feed-forward connections
    return {
        'w_s2i': jnp.zeros((c.sensory_units, c.inter_units)),
        'w_i2c': jnp.zeros((c.inter_units, c.command_units)),
        'w_c2m': jnp.zeros((c.command_units, c. motor_units)),
        'w_rec_i': jnp.zeros((c.inter_units, c.inter_units)),
        'w_rec_c': jnp.zeros((c.command_units, c.command_units)),
        # Masks for sparsity
        'mask_s2i': jnp.ones((c.sensory_units, c.inter_units)),
        'mask_i2c': jnp.ones((c.inter_units, c.command_units)),
        'mask_c2m': jnp.ones((c.command_units, c.motor_units)),
    }

  def __call__(self, params: dict, sensory_input: jnp.ndarray, states: Tuple[jnp.ndarray, jnp.ndarray]):
    # states = (inter_state, command_state)
    inter_s, command_s = states
    
    # 1. Sensory to Inter
    inter_in = (sensory_input @ (params['w_s2i'] * params['mask_s2i']) + 
                inter_s @ params['w_rec_i'])
    new_inter_s = jnp.tanh(inter_in)
    
    # 2. Inter to Command
    command_in = (new_inter_s @ (params['w_i2c'] * params['mask_i2c']) +
                  command_s @ params['w_rec_c'])
    new_command_s = jnp.tanh(command_in)
    
    # 3. Command to Motor (Output)
    motor_out = new_command_s @ (params['w_c2m'] * params['mask_c2m'])
    
    return motor_out, (new_inter_s, new_command_s)
