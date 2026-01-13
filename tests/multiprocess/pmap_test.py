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

"""Multihost tests for pmap."""

import unittest

from absl.testing import parameterized
import openarchx
from openarchx import lax
from openarchx._src import array
from openarchx._src import test_multiprocess as jt_multiprocess
from openarchx._src import test_util as jtu
import openarchx.numpy as jnp
import numpy as np


def sorted_devices():
  devices = sorted(
      openarchx.devices(), key=lambda d: (d.process_index(), d.core_on_chip))
  if len(devices) != 8:
    raise unittest.SkipTest("Test assumes that it runs on a TPU donut")
  return devices


class PmapTestMultiHost(jt_multiprocess.MultiProcessTest):

  @jtu.ignore_warning(category=DeprecationWarning)
  def testBasic(self):
    elems_per_host = 4
    devices = openarchx.local_devices()
    x = [np.arange(i, i + elems_per_host) + openarchx.process_index() * elems_per_host
         for i in range(len(devices))]
    y = openarchx.device_put_sharded(x, devices)
    f = openarchx.pmap(lambda x: lax.psum(x, "i"), axis_name="i")
    out = f(y)

    expected_out = np.array([
        np.arange(i, i + elems_per_host) + p * elems_per_host  # pylint: disable=g-complex-comprehension
        for p in range(openarchx.process_count()) for i in range(len(devices))
    ])

    self.assertIsInstance(out, array.ArrayImpl)
    if openarchx.config.jax_pmap_shmap_merge:
      self.assertIsInstance(out.sharding, openarchx.sharding.NamedSharding)
    else:
      self.assertIsInstance(out.sharding, openarchx.sharding.PmapSharding)
    np.testing.assert_array_equal(
        out, np.array([expected_out.sum(axis=0)] * len(devices)))

  def testLocalPmap(self):
    z = openarchx.pmap(
        lambda x: lax.axis_index("i"),
        axis_name="i",
        devices=openarchx.local_devices(),
    )(np.arange(openarchx.local_device_count()))
    np.testing.assert_array_equal(z, np.arange(openarchx.local_device_count()))

  @parameterized.named_parameters(
      ("sharded_dim_0", 0),
      ("sharded_dim_1", 1),
  )
  @jtu.ignore_warning(category=DeprecationWarning)
  def test_default_pmap_sharding(self, sharded_dim):
    if openarchx.config.jax_pmap_shmap_merge:
      self.skipTest("Does not apply for pmap shard_map merge")

    n = openarchx.local_device_count()
    shape = (n, 1) if sharded_dim == 0 else (1, n)

    ps = openarchx.sharding.PmapSharding.default(shape, sharded_dim)
    inp = jnp.arange(np.prod(shape)).reshape(shape)
    compiled = openarchx.pmap(lambda x: x, in_axes=sharded_dim).lower(inp).compile()
    pmap_in_sharding, = compiled._executable.unsafe_call.in_handler.in_shardings

    self.assertEqual(ps._device_assignment, pmap_in_sharding._device_assignment)
    self.assertEqual(ps.sharding_spec, pmap_in_sharding.sharding_spec)

  def test_global_axis_size_initial_style(self):
    xs = jnp.ones(openarchx.local_device_count())
    pmapped_f = openarchx.pmap(lambda x: openarchx.lax.all_gather(x, "i"), axis_name="i")
    jaxpr = openarchx.make_jaxpr(pmapped_f)(xs)
    openarchx.core.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, xs)  # does not crash

if __name__ == "__main__":
  jt_multiprocess.main()
