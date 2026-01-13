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

"""Liquid Time-Constant (LTC) Neural Networks."""

from typing import Any, Callable, NamedTuple, Optional, Tuple, Union

import openarchx.numpy as jnp
from openarchx import lax
from openarchx import jit
from openarchx import vmap

class LTCConfig(NamedTuple):
  """Configuration for LTC module."""
  units: int
  time_steps: int = 1
  dt: float = 1.0
  ode_unfolds: int = 6
  epsilon: float = 1e-8

def sigmoid_fn(x):
  return 1.0 / (1.0 + jnp.exp(-x))

def ltc_cell(config: LTCConfig, state: jnp.ndarray, inputs: jnp.ndarray, 
             params: dict[str, jnp.ndarray]) -> jnp.ndarray:
  """A single LTC cell update using numerical ODE integration.
  
  Synaptic dynamics: dx/dt = -(A + sum(w_i * sigma(u_i))) * x + sum(w_i * sigma(u_i) * E_i)
  """
  # Parameters
  gleak = params['gleak']      # Leakage conductance
  vleak = params['vleak']      # Leakage potential
  cm = params['cm']            # Membrane capacitance
  w_in = params['w_in']        # Input weights
  b_in = params['b_in']        # Input bias
  w_rec = params['w_rec']      # Recurrent weights
  b_rec = params['b_rec']      # Recurrent bias
  sensory_v = params['sensory_v'] # Sensory potentials
  rec_v = params['rec_v']      # Recurrent potentials
  
  step_size = config.dt / config.ode_unfolds
  
  def ode_step(carry_state, _):
    # Synaptic inputs from external sources
    sensory_sigma = sigmoid_fn(inputs @ w_in + b_in)
    sensory_term = jnp.sum(sensory_sigma * (sensory_v - carry_state), axis=-1, keepdims=True)
    
    # Synaptic inputs from recurrent connections
    rec_sigma = sigmoid_fn(carry_state @ w_rec + b_rec)
    rec_term = jnp.sum(rec_sigma * (rec_v - carry_state), axis=-1, keepdims=True)
    
    # Membrane dynamics
    # dV/dt = [gleak * (vleak - V) + sensory_term + rec_term] / cm
    dv = (gleak * (vleak - carry_state) + sensory_term + rec_term) / cm
    new_state = carry_state + step_size * dv
    return new_state, None

  # Unroll ODE steps
  final_state, _ = lax.scan(ode_step, state, None, length=config.ode_unfolds)
  return final_state

class LTC:
  """LTC Layer wrapper."""
  def __init__(self, config: LTCConfig):
    self.config = config

  def init_params(self, rng_key, input_dim):
    # Simplified initialization
    u = self.config.units
    return {
        'gleak': jnp.ones((u,)),
        'vleak': jnp.zeros((u,)),
        'cm': jnp.ones((u,)),
        'w_in': jnp.zeros((input_dim, u)),
        'b_in': jnp.zeros((u,)),
        'w_rec': jnp.zeros((u, u)),
        'b_rec': jnp.zeros((u,)),
        'sensory_v': jnp.zeros((u,)),
        'rec_v': jnp.zeros((u,)),
    }

  def __call__(self, params: dict, inputs: jnp.ndarray, initial_state: Optional[jnp.ndarray] = None):
    if initial_state is None:
      initial_state = jnp.zeros((self.config.units,))
    
    # Process sequence
    def step(state, x):
      new_state = ltc_cell(self.config, state, x, params)
      return new_state, new_state

    _, outputs = lax.scan(step, initial_state, inputs)
    return outputs
