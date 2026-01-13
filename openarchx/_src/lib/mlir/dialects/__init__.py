# Copyright 2021 The OPENARCHX Authors.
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

# ruff: noqa: F401

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
  from openarchxlib.mlir.dialects import _gpu_ops_gen as _gpu_ops_gen
  from openarchxlib.mlir.dialects import arith as arith
  from openarchxlib.mlir.dialects import builtin as builtin
  from openarchxlib.mlir.dialects import cf as cf
  from openarchxlib.mlir.dialects import chlo as chlo
  from openarchxlib.mlir.dialects import func as func
  from openarchxlib.mlir.dialects import gpu as gpu
  from openarchxlib.mlir.dialects import llvm as llvm
  from openarchxlib.mlir.dialects import math as math
  from openarchxlib.mlir.dialects import memref as memref
  from openarchxlib.mlir.dialects import mhlo as mhlo
  from openarchxlib.mlir.dialects import nvgpu as nvgpu
  from openarchxlib.mlir.dialects import nvvm as nvvm
  from openarchxlib.mlir.dialects import scf as scf
  from openarchxlib.mlir.dialects import sparse_tensor as sparse_tensor
  from openarchxlib.mlir.dialects import vector as vector
else:
  from openarchx._src import lazy_loader as _lazy
  __getattr__, __dir__, __all__ = _lazy.attach("openarchxlib.mlir.dialects", [
      "_gpu_ops_gen",
      "arith",
      "builtin",
      "cf",
      "chlo",
      "func",
      "gpu",
      "llvm",
      "math",
      "memref",
      "mhlo",
      "nvgpu",
      "nvvm",
      "scf",
      "sparse_tensor",
      "vector",
  ])
  del _lazy

from openarchxlib.mlir.dialects import mpmd
from openarchxlib.mlir.dialects import sdy

# Alias that is set up to abstract away the transition from MHLO to StableHLO.
from openarchxlib.mlir.dialects import stablehlo as hlo

from openarchx._src import lib
