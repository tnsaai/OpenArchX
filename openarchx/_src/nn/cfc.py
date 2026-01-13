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

"""Closed-form Continuous (CfC) Models."""

from typing import Any, NamedTuple, Optional

import openarchx.numpy as jnp
from openarchx import lax

class CfCConfig(NamedTuple):
  """Configuration for CfC module."""
  units: int
  h_size: int = 32
  epsilon: float = 1e-8

def cfc_cell(config: CfCConfig, state: jnp.ndarray, inputs: jnp.ndarray,
             params: dict[str, jnp.ndarray], dt: float = 1.0) -> jnp.ndarray:
  """Closed-form Continuous (CfC) cell update.
  
  Approximate closed-form solution to liquid ODEs:
  y(t) = (1 - sig(t)) * x + sig(t) * f(x, u)
  """
  # Parameters for input processing
  w_in = params['w_in']
  b_in = params['b_in']
  
  # Parameters for time-dependent gating
  w_t = params['w_t']
  b_t = params['b_t']
  
  # Parameters for state transition
  w_state = params['w_state']
  b_state = params['b_state']

  # Input projection
  x_p = jnp.tanh(inputs @ w_in + b_in)
  
  # Time-warping factor (Liquid part)
  # Represents the elapsed time impact
  tau = jnp.sigmoid(dt * w_t + b_t)
  
  # State transition
  h_next = jnp.tanh(state @ w_state + b_state + x_p)
  
  # Closed-form interpolation
  # y(t) = state * (1 - tau) + h_next * tau
  new_state = state * (1.0 - tau) + h_next * tau
  
  return new_state

class CfC:
  """CfC Layer wrapper."""
  def __init__(self, config: CfCConfig):
    self.config = config

  def init_params(self, rng_key, input_dim):
    u = self.config.units
    return {
        'w_in': jnp.zeros((input_dim, u)),
        'b_in': jnp.zeros((u,)),
        'w_t': jnp.zeros((u,)),
        'b_t': jnp.zeros((u,)),
        'w_state': jnp.zeros((u, u)),
        'b_state': jnp.zeros((u,)),
    }

  def __call__(self, params: dict, inputs: jnp.ndarray, dt: jnp.ndarray, 
               initial_state: Optional[jnp.ndarray] = None):
    if initial_state is None:
      initial_state = jnp.zeros((self.config.units,))
    
    # Process sequence with variable time-steps
    def step(state, x_dt):
      x, t = x_dt
      new_state = cfc_cell(self.config, state, x, params, dt=t)
      return new_state, new_state

    _, outputs = lax.scan(step, initial_state, (inputs, dt))
    return outputs
