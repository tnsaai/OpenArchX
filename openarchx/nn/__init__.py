# Copyright 2019 The OPENARCHX Authors.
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

"""Common functions for neural network libraries."""

# Note: import <name> as <name> is required for names to be exported.
# See PEP 484 & https://github.com/openarchx-ml/openarchx/issues/7570

from openarchx.numpy import tanh as tanh
from openarchx.nn import initializers as initializers
from openarchx._src.nn import mamba as mamba
from openarchx._src.nn import flash_attention_cross_platform as flash_attention
from openarchx._src.nn import ltc as ltc
from openarchx._src.nn import cfc as cfc
from openarchx._src.nn import ncp as ncp
from openarchx._src.nn import ncde as ncde
from openarchx._src.nn.functions import (
  celu as celu,
  elu as elu,
  gelu as gelu,
  glu as glu,
  hard_sigmoid as hard_sigmoid,
  hard_silu as hard_silu,
  hard_swish as hard_swish,
  hard_tanh as hard_tanh,
  leaky_relu as leaky_relu,
  log_sigmoid as log_sigmoid,
  log_softmax as log_softmax,
  logmeanexp as logmeanexp,
  logsumexp as logsumexp,
  standardize as standardize,
  one_hot as one_hot,
  relu as relu,
  identity as identity,
  relu6 as relu6,
  dot_product_attention as dot_product_attention,
  get_scaled_dot_general_config as get_scaled_dot_general_config,
  scaled_dot_general as scaled_dot_general,
  scaled_matmul as scaled_matmul,
  selu as selu,
  sigmoid as sigmoid,
  soft_sign as soft_sign,
  softmax as softmax,
  softplus as softplus,
  sparse_plus as sparse_plus,
  sparse_sigmoid as sparse_sigmoid,
  silu as silu,
  swish as swish,
  squareplus as squareplus,
  mish as mish,
  log1mexp as log1mexp,
)

# New Architectures exports
from openarchx._src.nn.mamba import Mamba as Mamba, MambaConfig as MambaConfig
from openarchx._src.nn.flash_attention_cross_platform import FlashAttentionConfig as FlashAttentionConfig
from openarchx._src.nn.ltc import LTC as LTC, LTCConfig as LTCConfig
from openarchx._src.nn.cfc import CfC as CfC, CfCConfig as CfCConfig
from openarchx._src.nn.ncp import NCP as NCP, NCPConfig as NCPConfig
from openarchx._src.nn.ncde import LogNCDE as LogNCDE, NCDEConfig as NCDEConfig
