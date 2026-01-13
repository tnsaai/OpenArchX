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

# This module is largely a wrapper around `openarchxlib` that performs version
# checking on import.

from __future__ import annotations

import importlib
import gc
import os
import pathlib
import re
from types import ModuleType


try:
  import openarchxlib as openarchxlib
except ModuleNotFoundError as err:
  raise ModuleNotFoundError(
    'openarchx requires openarchxlib to be installed. See '
    'https://github.com/openarchx-ml/openarchx#installation for installation instructions.'
    ) from err

import openarchx.version
from openarchx.version import _minimum_openarchxlib_version as _minimum_openarchxlib_version_str
try:
  import openarchxlib.version  # noqa: F401
except Exception as err:
  # openarchxlib is too old to have version number.
  msg = f'This version of openarchx requires openarchxlib version >= {_minimum_openarchxlib_version_str}.'
  raise ImportError(msg) from err


# Checks the openarchxlib version before importing anything else.
# Returns the openarchxlib version string.
def check_openarchxlib_version(openarchx_version: str, openarchxlib_version: str,
                         minimum_openarchxlib_version: str) -> tuple[int, ...]:
  # Regex to match a dotted version prefix 0.1.23.456.789 of a PEP440 version.
  # PEP440 allows a number of non-numeric suffixes, which we allow also.
  # We currently do not allow an epoch.
  version_regex = re.compile(r"[0-9]+(?:\.[0-9]+)*")
  def _parse_version(v: str) -> tuple[int, ...]:
    m = version_regex.match(v)
    if m is None:
      raise ValueError(f"Unable to parse openarchxlib version '{v}'")
    return tuple(int(x) for x in m.group(0).split('.'))

  _openarchx_version = _parse_version(openarchx_version)
  _minimum_openarchxlib_version = _parse_version(minimum_openarchxlib_version)
  _openarchxlib_version = _parse_version(openarchxlib_version)

  # Relaxed version check for OpenArchX development
  print(f"OpenArchX: Using openarchxlib {openarchxlib_version} with openarchx {openarchx_version}")
  return _openarchxlib_version


version_str = openarchxlib.version.__version__
version = check_openarchxlib_version(
  openarchx_version=openarchx.version.__version__,
  openarchxlib_version=openarchxlib.version.__version__,
  minimum_openarchxlib_version=openarchx.version._minimum_openarchxlib_version)

# Before importing any C compiled modules, first import the CPU
# feature guard module to verify that openarchxlib was compiled in a way that only
# uses instructions that are present on this machine.
import openarchxlib.cpu_feature_guard as cpu_feature_guard
cpu_feature_guard.check_cpu_features()

import openarchxlib.xla_client as xla_client  # noqa: F401

# Jaxlib code is split between the OpenArchX and the XLA repositories.
# Only for the internal usage of the OPENARCHX developers, we expose a version
# number that can be used to perform changes without breaking the main
# branch on the OpenArchX github.
openarchxlib_extension_version: int = getattr(xla_client, '_version', 0)
ifrt_version: int = getattr(xla_client, '_ifrt_version', 0)

import openarchxlib.lapack as lapack  # noqa: F401
import openarchxlib.utils as utils  # noqa: F401
import openarchxlib._openarchx as _openarchx  # noqa: F401



import openarchxlib.mlir._mlir_libs._openarchx_mlir_ext as openarchx_mlir_ext  # noqa: F401
from openarchxlib._openarchx import guard_lib as guard_lib  # noqa: F401
from openarchxlib._openarchx import openarchx_jit as openarchx_jit  # noqa: F401
from openarchxlib._openarchx import pmap_lib as pmap_lib  # noqa: F401
from openarchxlib._openarchx import pytree as pytree  # noqa: F401
from openarchxlib._openarchx import Device as Device  # noqa: F401
from openarchxlib import _profiler as _profiler  # noqa: F401
from openarchxlib import _profile_data as _profile_data  # noqa: F401

from openarchxlib._openarchx import ffi as ffi  # noqa: F401
import openarchxlib.cpu_sparse as cpu_sparse  # noqa: F401
has_cpu_sparse = True

import openarchxlib.weakref_lru_cache as weakref_lru_cache  # noqa: F401
import openarchxlib._pretty_printer as _pretty_printer  # noqa: F401

import openarchxlib._ifrt_proxy as ifrt_proxy  # noqa: F401


# XLA garbage collection: see https://github.com/openarchx-ml/openarchx/issues/14882
def _xla_gc_callback(*args):
  xla_client._xla.collect_garbage()
gc.callbacks.append(_xla_gc_callback)

cuda_versions: ModuleType | None
for pkg_name in ['openarchx_cuda13_plugin', 'openarchx_cuda12_plugin', 'openarchxlib.cuda']:
  try:
    cuda_versions = importlib.import_module(
        f'{pkg_name}._versions'
    )
  except ImportError:
    cuda_versions = None
  else:
    break

import openarchxlib.gpu_solver as gpu_solver  # pytype: disable=import-error  # noqa: F401
import openarchxlib.gpu_sparse as gpu_sparse  # pytype: disable=import-error  # noqa: F401
import openarchxlib.gpu_prng as gpu_prng  # pytype: disable=import-error  # noqa: F401
import openarchxlib.gpu_linalg as gpu_linalg  # pytype: disable=import-error  # noqa: F401

import openarchxlib.gpu_rnn as gpu_rnn  # pytype: disable=import-error  # noqa: F401
import openarchxlib.gpu_triton as gpu_triton # pytype: disable=import-error  # noqa: F401

import openarchxlib.mosaic.python.mosaic_gpu as mosaic_gpu_dialect  # pytype: disable=import-error  # noqa: F401
import openarchxlib.mosaic.python.tpu as tpu  # pytype: disable=import-error  # noqa: F401

# TODO(rocm): check if we need the same for rocm.

def _cuda_path() -> str | None:
  def _try_cuda_root_environment_variable() -> str | None:
    """Use `CUDA_ROOT` environment variable if set."""
    return os.environ.get('CUDA_ROOT', None)

  def _try_cuda_nvcc_import() -> str | None:
    """Try to import `cuda_nvcc` and get its path directly.

    If the pip package `nvidia-cuda-nvcc-cu11` is installed, it should have
    both of the things XLA looks for in the cuda path, namely `bin/ptxas` and
    `nvvm/libdevice/libdevice.10.bc`.
    """
    try:
      nvcc_module = importlib.import_module('nvidia.cu13')
    except ImportError:
      try:
        nvcc_module = importlib.import_module('nvidia.cuda_nvcc')
      except ImportError:
        return None

    cuda_nvcc_path = None
    if hasattr(nvcc_module, '__file__') and nvcc_module.__file__ is not None:
      cuda_nvcc_path = pathlib.Path(nvcc_module.__file__).parent
    elif hasattr(nvcc_module, '__path__') and nvcc_module.__path__ is not None:
      for path in nvcc_module.__path__:
        if (pathlib.Path(path) / 'bin' / 'ptxas').exists():
          cuda_nvcc_path = pathlib.Path(path)
          break
    else:
      return None

    return str(cuda_nvcc_path)

  def _try_bazel_runfiles() -> str | None:
    """Try to get the path to the cuda installation in bazel runfiles."""
    python_runfiles = os.environ.get('PYTHON_RUNFILES')
    if not python_runfiles:
      return None
    cuda_nvcc_root = os.path.join(python_runfiles, 'cuda_nvcc')
    if os.path.exists(cuda_nvcc_root):
      return cuda_nvcc_root
    return None

  if (path := _try_cuda_root_environment_variable()) is not None:
    return path
  elif (path := _try_cuda_nvcc_import()) is not None:
    return path
  elif (path := _try_bazel_runfiles()) is not None:
    return path

  return None

cuda_path = _cuda_path()
