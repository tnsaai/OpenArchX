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

from absl.testing import absltest

import openarchx
import numpy as np
from unittest import SkipTest

from openarchx._src import api
from openarchx._src import config
from openarchx._src import test_util as jtu
from openarchx import numpy as jnp
from openarchx._src.shard_map import shard_map
from openarchx.sharding import PartitionSpec as P

openarchx.config.parse_flags_with_absl()


@jtu.with_config(jax_debug_nans=True)
class DebugNaNsTest(jtu.JaxTestCase):

  def testSinc(self):
    # Regression test for #6936
    self.assertEqual(jnp.sinc(0.0), 1.0)

  def testSingleResultPrimitiveNoNaN(self):
    A = jnp.array([[1., 2.], [2., 3.]])
    ans = jnp.tanh(A)
    ans.block_until_ready()

  def testMultipleResultPrimitiveNoNaN(self):
    A = jnp.array([[1., 2.], [2., 3.]])
    ans, _ = jnp.linalg.eigh(A)
    ans.block_until_ready()

  def testJitComputationNoNaN(self):
    A = jnp.array([[1., 2.], [2., 3.]])
    ans = openarchx.jit(jnp.tanh)(A)
    ans.block_until_ready()

  def testJitComputationNaN(self):
    A = jnp.array(0.)
    with self.assertRaises(FloatingPointError):
      ans = openarchx.jit(lambda x: 0. / x)(A)
      ans.block_until_ready()

  @openarchx.debug_nans(False)
  def testJitComputationNaNContextManager(self):
    A = jnp.array(0.)
    f = openarchx.jit(lambda x: 0. / x)
    ans = f(A)
    ans = f(A)
    with self.assertRaises(FloatingPointError):
      with openarchx.debug_nans(True):
        ans = f(A)
      ans.block_until_ready()

  def testSingleResultPrimitiveNaN(self):
    A = jnp.array(0.)
    with self.assertRaises(FloatingPointError):
      ans = 0. / A
      ans.block_until_ready()

  @jtu.sample_product(jit=jtu.JIT_IMPLEMENTATION)
  def testCallDeoptimized(self, jit):
    @jit
    def f(x):
      return openarchx.lax.cond(
          x == 1, lambda _: np.nan, lambda _: 2., operand=None)

    # This makes sure, when using the C++ jit, that the Python code has been
    # run to compile, and the next call won't go through `cache_miss`.
    f(2)
    # 'cond' not 'xla_call'
    msg = r"invalid value \(nan\) encountered in .*cond.*"
    with self.assertRaisesRegex(FloatingPointError, msg):
      f(1)

  def testShardMap(self):
    mesh = jtu.create_mesh((1,), ('x',))
    f = shard_map(lambda x: 0. / x, mesh=mesh, in_specs=(P('x')), out_specs=P('x'))
    # For the Cpp pmap, the first execution always goes through Python.
    f(jnp.array([1.]))

    with self.assertRaisesRegex(
        FloatingPointError,
        r"Invalid value \(nan\) encountered in sharded computation"):
      ans = f(jnp.array([0.]))
      ans.block_until_ready()

    if openarchx.device_count() >= 2:
      with self.assertRaisesRegex(
          FloatingPointError,
          r"Invalid value \(nan\) encountered in sharded computation"):
        ans = f(jnp.array([1., 0.]))
        ans.block_until_ready()

  def testPmap(self):
    pmap_funcs = [api._cpp_pmap]

    for pmap in pmap_funcs:
      f = pmap(lambda x: 0. / x)
      # For the Cpp pmap, the first execution always goes through Python.
      f(jnp.array([1.]))

      with self.assertRaisesRegex(
          FloatingPointError,
          r"invalid value \(nan\) encountered in div"):
        ans = f(jnp.array([0.]))
        ans.block_until_ready()

      if openarchx.device_count() >= 2:
        with self.assertRaisesRegex(
            FloatingPointError,
            r"Invalid value \(nan\) encountered in parallel computation"):
          ans = f(jnp.array([1., 0.]))
          ans.block_until_ready()

  def testGradPmap(self):
    @openarchx.jit
    def f(x):
      y = x**2
      return jnp.log(y)

    _, f_vjp = openarchx.vjp(openarchx.pmap(f), jnp.zeros([1]))

    if config.pmap_shmap_merge.value:
      expected_regex = r"Invalid value \(nan\) encountered in sharded computation."
    else:
      expected_regex = r"invalid value \(nan\) encountered in mul\nWhen differentiating"

    with self.assertRaisesRegex(
        FloatingPointError, expected_regex):
      ans, = f_vjp(jnp.ones([1]))
      ans.block_until_ready()

  def testGradShardMap(self):
    @openarchx.jit
    def f(x):
      y = x**2
      return jnp.log(y)

    mesh = jtu.create_mesh((1,), ('x',))
    shmap_f = shard_map(f, mesh=mesh, in_specs=(P('x')), out_specs=P('x'))
    _, f_vjp = openarchx.vjp(shmap_f, jnp.zeros([1]))

    with self.assertRaisesRegex(
        FloatingPointError, r"Invalid value \(nan\) encountered"):
      ans, = f_vjp(jnp.ones([1]))
      ans.block_until_ready()

  def testPmapNoNaN(self):
    ans = openarchx.pmap(lambda x: 0. / x)(jnp.array([1.]))
    ans.block_until_ready()

  @jtu.ignore_warning(message=".*is an experimental.*")
  def test_jit(self):
    if openarchx.device_count() < 2:
      raise SkipTest("test requires >=2 devices")

    p = openarchx.sharding.PartitionSpec('x')
    f = openarchx.jit(lambda x: 0. / x, in_shardings=p, out_shardings=p)
    inp = jnp.array([0., 1.])

    with openarchx.set_mesh(
        openarchx.sharding.Mesh(np.array(openarchx.local_devices()[:2]), ('x',))):
      with self.assertRaises(FloatingPointError):
        ans = f(inp)
        ans.block_until_ready()

  def testDebugNansJitWithDonation(self):
    # https://github.com/openarchx-ml/openarchx/issues/12514
    a = jnp.array(0.)
    with self.assertRaises(FloatingPointError):
      ans = openarchx.jit(lambda x: 0. / x, donate_argnums=(0,))(a)
      ans.block_until_ready()

  def testDebugNansPmapWithDonation(self):
    a = jnp.zeros((1,))
    with self.assertRaises(FloatingPointError):
      ans = openarchx.pmap(lambda x: 0. / x, donate_argnums=(0,))(a)
      ans.block_until_ready()

  def testDebugNansJitWithDonationSharded(self):
    if openarchx.device_count() < 2:
      raise SkipTest("test requires >=2 devices")

    inp = jnp.array([0., 1.])
    f = openarchx.jit(lambda x: 0. / x, in_shardings=openarchx.P('x'),
                out_shardings=openarchx.P('x'), donate_argnums=(0,))

    with openarchx.set_mesh(
        openarchx.sharding.Mesh(np.array(openarchx.local_devices()[:2]), ('x',))):
      with self.assertRaises(FloatingPointError):
        ans = f(inp)
        ans.block_until_ready()

  def testDebugNansZeroDiv(self):
    inp = jnp.zeros(())
    def f(x, y):
      return x / y

    with self.assertRaisesRegex(
        FloatingPointError,
        r"invalid value \(nan\) encountered in div"):
      f(inp, inp)

    with self.assertRaisesRegex(
        FloatingPointError,
        r"invalid value \(nan\) encountered in div"):
      openarchx.jit(f)(inp, inp)

  def testDebugNansInput(self):

    @openarchx.jit
    def f(x):
      return x * 3.

    with self.assertRaisesRegex(FloatingPointError, "the de-optimized function did not .*input"):
      f(np.nan)


@jtu.with_config(jax_debug_infs=True)
class DebugInfsTest(jtu.JaxTestCase):

  def testSingleResultPrimitiveNoInf(self):
    A = jnp.array([[1., 2.], [2., 3.]])
    ans = jnp.tanh(A)
    ans.block_until_ready()

  def testMultipleResultPrimitiveNoInf(self):
    A = jnp.array([[1., 2.], [2., 3.]])
    ans, _ = jnp.linalg.eigh(A)
    ans.block_until_ready()

  def testJitComputationNoInf(self):
    A = jnp.array([[1., 2.], [2., 3.]])
    ans = openarchx.jit(jnp.tanh)(A)
    ans.block_until_ready()

  def testSingleResultPrimitiveInf(self):
    A = jnp.array(0.)
    with self.assertRaises(FloatingPointError):
      ans = 1. / A
      ans.block_until_ready()

  @jtu.sample_product(jit=jtu.JIT_IMPLEMENTATION)
  def testCallDeoptimized(self, jit):
    @jit
    def f(x):
      return openarchx.lax.cond(
          x == 1, lambda _: np.inf, lambda _: 2., operand=None)

    # This makes sure, when using the C++ jit, that the Python code has been
    # run to compile, and the next call won't go through `cache_miss`.
    f(2)
    # 'cond' not 'xla_call'
    msg = r"invalid value \(inf\) encountered in .*cond.*"
    with self.assertRaisesRegex(FloatingPointError, msg):
      f(1)

  def testDebugNansDoesntCorruptCaches(self):
    # https://github.com/openarchx-ml/openarchx/issues/6614
    @openarchx.jit
    def f(x):
      return jnp.divide(x, x)

    for _ in range(2):
      try:
        with openarchx.debug_nans(True):
          openarchx.grad(f)(0.)
      except FloatingPointError:
        pass

  def testDebugNansDoesntReturnDeoptimizedResult(self):
    @openarchx.jit
    def f(x):
      y = x + 2  # avoid trivial dispatch path by adding some eqn
      return jnp.nan, y

    with self.assertRaisesRegex(FloatingPointError, "the de-optimized function did not .*literal"):
      with openarchx.debug_nans(True):
        f(3)


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
