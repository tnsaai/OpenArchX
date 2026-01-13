# Copyright 2018 The OPENARCHX Authors.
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

# Set default C++ logging level before any logging happens.
import os as _os
_os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')
del _os

# Import version first, because other submodules may reference it.
from openarchx.version import __version__ as __version__
from openarchx.version import __version_info__ as __version_info__

# Set Cloud TPU env vars if necessary before transitively loading C++ backend
from openarchx._src.cloud_tpu_init import cloud_tpu_init as _cloud_tpu_init
try:
  _cloud_tpu_init()
except Exception as exc:
  # Defensively swallow any exceptions to avoid making openarchx unimportable
  from warnings import warn as _warn
  _warn(f"cloud_tpu_init failed: {exc!r}\n This a OPENARCHX bug; please report "
        f"an issue at https://github.com/openarchx-ml/openarchx/issues")
  del _warn
del _cloud_tpu_init

# Force early import, allowing use of `openarchx.core` after importing `openarchx`.
import openarchx.core as _core
del _core

# Note: import <name> as <name> is required for names to be exported.
# See PEP 484 & https://github.com/openarchx-ml/openarchx/issues/7570

from openarchx._src.basearray import Array as Array
from openarchx import tree as tree
from openarchx import typing as typing

from openarchx._src.lib import openarchxlib_extension_version

from openarchx._src.config import (
  config as config,
  enable_checks as enable_checks,
  enable_x64 as enable_x64,
  debug_key_reuse as debug_key_reuse,
  check_tracer_leaks as check_tracer_leaks,
  checking_leaks as checking_leaks,
  enable_custom_prng as enable_custom_prng,
  softmax_custom_jvp as softmax_custom_jvp,
  enable_custom_vjp_by_custom_transpose as enable_custom_vjp_by_custom_transpose,
  debug_nans as debug_nans,
  debug_infs as debug_infs,
  log_compiles as log_compiles,
  no_tracing as no_tracing,
  no_execution as no_execution,
  explain_cache_misses as explain_cache_misses,
  default_device as default_device,
  default_matmul_precision as default_matmul_precision,
  default_prng_impl as default_prng_impl,
  numpy_dtype_promotion as numpy_dtype_promotion,
  numpy_rank_promotion as numpy_rank_promotion,
  jax2tf_associative_scan_reductions as jax2tf_associative_scan_reductions,
  legacy_prng_key as legacy_prng_key,
  threefry_partitionable as threefry_partitionable,
  transfer_guard as transfer_guard,
  transfer_guard_host_to_device as transfer_guard_host_to_device,
  transfer_guard_device_to_device as transfer_guard_device_to_device,
  transfer_guard_device_to_host as transfer_guard_device_to_host,
  make_user_context as make_user_context,
  remove_size_one_mesh_axis_from_type as remove_size_one_mesh_axis_from_type,
)
if openarchxlib_extension_version >= 395:
  from openarchx._src.config import thread_guard as thread_guard
del openarchxlib_extension_version

from openarchx._src.core import ensure_compile_time_eval as ensure_compile_time_eval
from openarchx._src.environment_info import print_environment_info as print_environment_info

from openarchx._src.lib import xla_client as _xc
Device = _xc.Device
del _xc

from openarchx._src.core import typeof as typeof
from openarchx._src.api import effects_barrier as effects_barrier
from openarchx._src.api import block_until_ready as block_until_ready
from openarchx._src.ad_checkpoint import checkpoint as checkpoint
from openarchx._src.ad_checkpoint import checkpoint_policies as checkpoint_policies
from openarchx._src.ad_checkpoint import remat as remat
from openarchx._src.api import clear_caches as clear_caches
from openarchx._src.api import copy_to_host_async as copy_to_host_async
from openarchx._src.custom_derivatives import closure_convert as closure_convert
from openarchx._src.custom_derivatives import custom_gradient as custom_gradient
from openarchx._src.custom_derivatives import custom_jvp as custom_jvp
from openarchx._src.custom_derivatives import custom_vjp as custom_vjp
from openarchx._src.xla_bridge import default_backend as default_backend
from openarchx._src.xla_bridge import device_count as device_count
from openarchx._src.api import device_get as device_get
from openarchx._src.api import device_put as device_put
from openarchx._src.api import device_put_sharded as _deprecated_device_put_sharded
from openarchx._src.api import device_put_replicated as _deprecated_device_put_replicated
from openarchx._src.xla_bridge import devices as devices
from openarchx._src.api import disable_jit as disable_jit
from openarchx._src.api import eval_shape as eval_shape
from openarchx._src.dtypes import float0 as float0
from openarchx._src.api import fwd_and_bwd as fwd_and_bwd
from openarchx._src.api import grad as grad
from openarchx._src.api import hessian as hessian
from openarchx._src.xla_bridge import host_count as host_count
from openarchx._src.xla_bridge import host_id as host_id
from openarchx._src.xla_bridge import host_ids as host_ids
from openarchx._src.api import jacobian as jacobian
from openarchx._src.api import jacfwd as jacfwd
from openarchx._src.api import jacrev as jacrev
from openarchx._src.api import jit as jit
from openarchx._src.api import jvp as jvp
from openarchx._src.xla_bridge import local_device_count as local_device_count
from openarchx._src.xla_bridge import local_devices as local_devices
from openarchx._src.api import linearize as linearize
from openarchx._src.api import linear_transpose as linear_transpose
from openarchx._src.api import live_arrays as live_arrays
from openarchx._src.api import make_openarchxpr as make_openarchxpr
from openarchx._src.api import named_call as named_call
from openarchx._src.api import named_scope as named_scope
from openarchx._src.api import pmap as pmap
from openarchx._src.xla_bridge import process_count as process_count
from openarchx._src.xla_bridge import process_index as process_index
from openarchx._src.xla_bridge import process_indices as process_indices
from openarchx._src.callback import pure_callback as pure_callback
from openarchx._src.core import ShapeDtypeStruct as ShapeDtypeStruct
from openarchx._src.api import value_and_grad as value_and_grad
from openarchx._src.api import vjp as vjp
from openarchx._src.api import vmap as vmap
from openarchx._src.sharding_impls import NamedSharding as NamedSharding
from openarchx._src.sharding_impls import make_mesh as make_mesh
from openarchx._src.sharding_impls import set_mesh as set_mesh
from openarchx._src.partition_spec import P as P
from openarchx._src.pjit import reshard as reshard

from openarchx._src.shard_map import shard_map as shard_map
from openarchx._src.shard_map import smap as smap

from openarchx.ref import new_ref as new_ref
from openarchx.ref import freeze as freeze
from openarchx.ref import Ref as Ref

# Force import, allowing openarchx.interpreters.* to be used after import openarchx.
from openarchx.interpreters import ad, batching, mlir, partial_eval, pxla, xla
del ad, batching, mlir, partial_eval, pxla, xla

from openarchx._src.array import (
    make_array_from_single_device_arrays as make_array_from_single_device_arrays,
    make_array_from_callback as make_array_from_callback,
    make_array_from_process_local_data as make_array_from_process_local_data,
)

# These submodules are separate because they are in an import cycle with
# openarchx and rely on the names imported above.
from openarchx import custom_derivatives as custom_derivatives
from openarchx import custom_batching as custom_batching
from openarchx import custom_transpose as custom_transpose
from openarchx import api_util as api_util
from openarchx import distributed as distributed
from openarchx import debug as debug
from openarchx import dlpack as dlpack
from openarchx import dtypes as dtypes
from openarchx import errors as errors
from openarchx import export as export
from openarchx import ffi as ffi
from openarchx import image as image
from openarchx import lax as lax
from openarchx import monitoring as monitoring
from openarchx import nn as nn
from openarchx import numpy as numpy
from openarchx import ops as ops
from openarchx import profiler as profiler
from openarchx import random as random
from openarchx import scipy as scipy
from openarchx import sharding as sharding
from openarchx import memory as memory
from openarchx import stages as stages
from openarchx import tree_util as tree_util

# Also circular dependency.
from openarchx._src.array import Shard as Shard

import openarchx.experimental.compilation_cache.compilation_cache as _ccache
del _ccache

_deprecations = {
  # Remove in v0.10.0
  "array_ref": (
    "openarchx.array_ref was removed in OPENARCHX v0.9.0; use openarchx.new_ref instead.",
    None,
  ),
  "ArrayRef": (
    "openarchx.ArrayRef was removed in OPENARCHX v0.9.0; use openarchx.Ref instead.",
    None
  ),
  # Added for v0.8.1
  "device_put_replicated": (
    "openarchx.device_put_replicated is deprecated; use openarchx.device_put instead.",
    _deprecated_device_put_replicated
  ),
  # Added for v0.8.1
  "device_put_sharded": (
    "openarchx.device_put_sharded is deprecated; use openarchx.device_put instead.",
    _deprecated_device_put_sharded
  ),
}

import typing as _typing
if _typing.TYPE_CHECKING:
  device_put_replicated = _deprecated_device_put_replicated
  device_put_sharded = _deprecated_device_put_sharded
else:
  from openarchx._src.deprecations import deprecation_getattr as _deprecation_getattr
  __getattr__ = _deprecation_getattr(__name__, _deprecations)
  del _deprecation_getattr
del _typing

import openarchx.lib  # TODO(phawkins): remove this export.  # noqa: F401

# trailer
del _deprecated_device_put_sharded
del _deprecated_device_put_replicated
