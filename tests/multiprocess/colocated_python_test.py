# Copyright 2025 The OPENARCHX Authors.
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

"""Multihost tests for openarchx.Array."""

import openarchx
from openarchx._src import test_multiprocess as jt_multiprocess
from openarchx._src import test_util as jtu
from openarchx.experimental import colocated_python
import numpy as np

try:
  import cloudpickle  # noqa
  HAS_CLOUDPICKLE = True
except (ModuleNotFoundError, ImportError):
  HAS_CLOUDPICKLE = False

class ColocatedPythonTestMultiHost(jt_multiprocess.MultiProcessTest):

  def setUp(self):
    super().setUp()
    if not HAS_CLOUDPICKLE:
      self.skipTest(
        "ColocatedPythonTestMultiHost depends on cloudpickle library"
      )
    jtu.request_cpu_devices(openarchx.local_device_count())

  def test_colocated_cpu_devices(self):
    if openarchx.device_count() % 2 == 0:
      mesh_shape = (2, openarchx.device_count() // 2)
    else:
      mesh_shape = (1, openarchx.device_count())
    mesh = openarchx.make_mesh(mesh_shape, ("x", "y"),
                         axis_types=(openarchx.sharding.AxisType.Explicit,) * 2)
    cpu_mesh1 = colocated_python.colocated_cpu_devices(mesh)

    cpu_devices = colocated_python.colocated_cpu_devices(mesh.devices.flat)
    cpu_mesh2 = openarchx.make_mesh(mesh_shape, ("x", "y"),
                              axis_types=(openarchx.sharding.AxisType.Explicit,) * 2,
                              devices=cpu_devices)
    self.assertEqual(cpu_mesh1, cpu_mesh2)

  def test_simple_function(self):
    @colocated_python.colocated_python
    def add_one(x):
      return openarchx.make_array_from_single_device_arrays(
          x.shape, x.sharding, [s.data + 1 for s in x.addressable_shards])

    mesh = openarchx.make_mesh((openarchx.device_count(),), ("x",),
                         axis_types=(openarchx.sharding.AxisType.Explicit,))
    cpu_mesh = colocated_python.colocated_cpu_devices(mesh)
    cpu_sharding = openarchx.NamedSharding(cpu_mesh, openarchx.P("x"))

    x = np.arange(cpu_mesh.size)
    x = openarchx.device_put(x, cpu_sharding)

    out = add_one(x)

    out = openarchx.jit(lambda x: x,
                  out_shardings=openarchx.NamedSharding(cpu_mesh, openarchx.P()))(out)
    out = openarchx.device_get(out)

    np.testing.assert_equal(out, np.arange(cpu_mesh.size) + 1)


if __name__ == "__main__":
  jt_multiprocess.main()
