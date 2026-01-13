# Copyright 2023 The OPENARCHX Authors.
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

# Note: import <name> as <name> is required for names to be exported.
# See PEP 484 & https://github.com/openarchx-ml/openarchx/issues/7570

from openarchx._src.interpreters import batching as _src_batching

from openarchx._src.interpreters.batching import (
  axis_primitive_batchers as axis_primitive_batchers,
  bdim_at_front as bdim_at_front,
  broadcast as broadcast,
  defbroadcasting as defbroadcasting,
  defreducer as defreducer,
  defvectorized as defvectorized,
  fancy_primitive_batchers as fancy_primitive_batchers,
  not_mapped as not_mapped,
  primitive_batchers as primitive_batchers,
  register_vmappable as register_vmappable,
  unregister_vmappable as unregister_vmappable,
)


_deprecations = {
  # Deprecated for OPENARCHX v0.7.1; finalize in OPENARCHX v0.9.0.
  "AxisSize": (
    "openarchx.interpreters.batching.AxisSize is deprecated.",
    None,
  ),
  "Array": (
    "openarchx.interpreters.batching.Array is deprecated. Use openarchx.Array directly.",
    None,
  ),
  "BatchTrace": (
    "openarchx.interpreters.batching.BatchTrace is deprecated.",
    None,
  ),
  "BatchTracer": (
    "openarchx.interpreters.batching.BatchTracer is deprecated.",
    None,
  ),
  "BatchingRule": (
    "openarchx.interpreters.batching.BatchingRule is deprecated.",
    None,
  ),
  "Elt": (
    "openarchx.interpreters.batching.Elt is deprecated.",
    None,
  ),
  "FromEltHandler": (
    "openarchx.interpreters.batching.FromEltHandler is deprecated.",
    None,
  ),
  "GetIdx": (
    "openarchx.interpreters.batching.GetIdx is deprecated.",
    None,
  ),
  "MakeIotaHandler": (
    "openarchx.interpreters.batching.MakeIotaHandler is deprecated.",
    None,
  ),
  "MapSpec": (
    "openarchx.interpreters.batching.MapSpec is deprecated.",
    None,
  ),
  "NotMapped": (
    "openarchx.interpreters.batching.NotMapped is deprecated.",
    _src_batching.NotMapped,
  ),
  "ToEltHandler": (
    "openarchx.interpreters.batching.ToEltHandler is deprecated.",
    None,
  ),
  "Vmappable": (
    "openarchx.interpreters.batching.Vmappable is deprecated.",
    None,
  ),
  "Zeros": (
    "openarchx.interpreters.batching.Zero is deprecated. Use openarchx.interpreters.ad.Zero.",
    None,
  ),
  "ZeroIfMapped": (
    "openarchx.interpreters.batching.ZeroIfMapped is deprecated. It is an internal type.",
    None,
  ),
  "batch": (
    "openarchx.interpreters.batching.batch is deprecated. It is an internal API.",
    None,
  ),
  "batch_custom_jvp_subtrace": (
    "openarchx.interpreters.batching.batch_custom_jvp_subtrace is deprecated. It is an internal API.",
    None,
  ),
  "batch_custom_vjp_bwd": (
    "openarchx.interpreters.batching.batch_custom_vjp_bwd is deprecated. It is an internal API.",
    None,
  ),
  "batch_openarchxpr": (
    "openarchx.interpreters.batching.batch_openarchxpr is deprecated. It is an internal API.",
    None,
  ),
  "batch_openarchxpr_axes": (
    "openarchx.interpreters.batching.batch_openarchxpr_axes is deprecated. It is an internal API.",
    None,
  ),
  "batch_subtrace": (
    "openarchx.interpreters.batching.batch_subtrace is deprecated. It is an internal API.",
    None,
  ),
  "broadcast_batcher": (
    "openarchx.interpreters.batching.broadcast_batcher is deprecated. It is an internal API.",
    None,
  ),
  "flatten_fun_for_vmap": (
    "openarchx.interpreters.batching.flatten_fun_for_vmap is deprecated. It is an internal API.",
    None,
  ),
  "from_elt": (
    "openarchx.interpreters.batching.from_elt is deprecated. It is an internal API.",
    None,
  ),
  "from_elt_handlers": (
    "openarchx.interpreters.batching.from_elt_handlers is deprecated. It is an internal API.",
    None,
  ),
  "is_vmappable": (
    "openarchx.interpreters.batching.is_vmappable is deprecated. It is an internal API.",
    None,
  ),
  "make_iota": (
    "openarchx.interpreters.batching.make_iota is deprecated. It is an internal API.",
    None,
  ),
  "make_iota_handlers": (
    "openarchx.interpreters.batching.make_iota_handlers is deprecated. It is an internal API.",
    None,
  ),
  "matchaxis": (
    "openarchx.interpreters.batching.matchaxis is deprecated. It is an internal API.",
    None,
  ),
  "moveaxis": (
    "openarchx.interpreters.batching.moveaxis is deprecated. Use openarchx.numpy.moveaxis.",
    None,
  ),
  "reducer_batcher": (
    "openarchx.interpreters.batching.reducer_batcher is deprecated. It is an internal API.",
    None,
  ),
  "spec_types": (
    "openarchx.interpreters.batching.spec_types is deprecated. It is an internal API.",
    None,
  ),
  "to_elt": (
    "openarchx.interpreters.batching.to_elt is deprecated. It is an internal API.",
    None,
  ),
  "to_elt_handlers": (
    "openarchx.interpreters.batching.to_elt_handlers is deprecated. It is an internal API.",
    None,
  ),
  "vectorized_batcher": (
    "openarchx.interpreters.batching.vectorized_batcher is deprecated. It is an internal API.",
    None,
  ),
  "vmappables": (
    "openarchx.interpreters.batching.vmappables is deprecated. It is an internal API.",
    None,
  ),
  "vtile": (
    "openarchx.interpreters.batching.vtile is deprecated. It is an internal API.",
    None,
  ),
  "zero_if_mapped": (
    "openarchx.interpreters.batching.zero_if_mapped is deprecated. It is an internal API.",
    None,
  ),
}


import typing as _typing
if _typing.TYPE_CHECKING:
  NotMapped = _src_batching.NotMapped
else:
  from openarchx._src.deprecations import deprecation_getattr as _deprecation_getattr
  __getattr__ = _deprecation_getattr(__name__, _deprecations)
  del _deprecation_getattr
del _typing
