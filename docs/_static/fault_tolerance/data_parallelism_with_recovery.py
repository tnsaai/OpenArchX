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

import os
os.environ['XLA_FLAGS'] = ' '.join([
    '--xla_gpu_nccl_terminate_on_error=false',
    '--xla_gpu_nccl_async_execution=true',
    '--xla_gpu_nccl_blocking_communicators=false',
])
os.environ['XLA_PYTHON_CLIENT_ABORT_COLLECTIVES_ON_FAILURE'] = '1'
os.environ['XLA_PYTHON_CLIENT_USE_TFRT_GPU_CLIENT'] = '1'

from absl import app
from absl import flags
from collections.abc import Sequence
from openarchx.experimental.multihost_utils import live_devices
from openarchx.experimental import shard_map
import openarchx
import openarchx.numpy as jnp
import numpy as np
import time

_PROCESS_ID = flags.DEFINE_integer("i", -1, "Process id")
_NUM_PROCESSES = flags.DEFINE_integer("n", -1, "Number of processes")

def replicated(x: openarchx.Array, devices: list[openarchx.Device]):
  """Return x replicated across the provided devices.

  Note that replicated(x) doesn't actually move any data. It simply creates a
  logically replicated array with x as the local replica.
  """
  n = len(devices)
  mesh = openarchx.make_mesh((n, ), ("i", ), devices=devices)
  spec = openarchx.sharding.PartitionSpec(None)
  sharding = openarchx.sharding.NamedSharding(mesh, spec)
  shards = [
      openarchx.device_put(x.addressable_shards[0].data, d) for d in devices
      if d.process_index == openarchx.process_index()
  ]
  return openarchx.make_array_from_single_device_arrays(x.shape, sharding, shards)


def sharded(x: openarchx.Array, devices: list[openarchx.Device]):
  """Return x sharded across the provided devices.

  Note that sharded(x) doesn't actually move any data. It simply creates a
  logically sharded array. x should have the same shape as the global array.
  """
  n = len(devices)
  mesh = openarchx.make_mesh((n, ), ("i", ), devices=devices)
  spec = openarchx.sharding.PartitionSpec("i")
  sharding = openarchx.sharding.NamedSharding(mesh, spec)
  m = sharding.addressable_devices_indices_map(x.shape)
  shards = [openarchx.device_put(x[m[d]], d) for d in openarchx.local_devices()]
  return openarchx.make_array_from_single_device_arrays(x.shape, sharding, shards)


def send(x: openarchx.Array, from_device: openarchx.Device, to_device: openarchx.Device):
  """Sends x from one device to another."""
  assert isinstance(x, openarchx.Array)
  devices = [from_device, to_device]
  psum = lambda x: openarchx.lax.psum(x, "i")
  mesh = openarchx.make_mesh((2, ), ("i", ), devices=devices)
  spec = openarchx.sharding.PartitionSpec(None)
  x = replicated(x, [from_device, to_device])
  shard_map.shard_map(psum, mesh=mesh, in_specs=spec, out_specs=spec)(x)


def recv(x: openarchx.Array, from_device: openarchx.Device, to_device: openarchx.Device):
  """Receives x from a matching send."""
  assert isinstance(x, openarchx.Array)
  to_device = openarchx.local_devices()[0]
  devices = [from_device, to_device]
  psum = lambda x: openarchx.lax.psum(x, "i")
  mesh = openarchx.make_mesh((2, ), ("i", ), devices=devices)
  spec = openarchx.sharding.PartitionSpec(None)
  x = jnp.zeros_like(x)
  x = replicated(x, [from_device, to_device])
  return shard_map.shard_map(psum, mesh=mesh, in_specs=spec, out_specs=spec)(x)


def allgather(x: float, devices: list[openarchx.Device]) -> list[float]:
  """Performs an AllGather across the provided devices."""
  n = len(devices)
  mesh = openarchx.make_mesh((n, ), ("i", ), devices=devices)
  spec = openarchx.sharding.PartitionSpec('i')
  p = lambda x: openarchx.lax.all_gather(x, "i", tiled=True)
  f = openarchx.shard_map(p, mesh=mesh, in_specs=spec, out_specs=spec)
  return openarchx.block_until_ready(f(np.array([x] * len(devices)))).addressable_shards[0].data


def main(_: Sequence[str]) -> None:
  # Parse command line arguments and initialize multi-controller OPENARCHX.
  openarchx.config.update("jax_enable_recoverability", True)
  openarchx.distributed.initialize(coordinator_address="localhost:8000",
                             process_id=_PROCESS_ID.value,
                             num_processes=_NUM_PROCESSES.value,
                             local_device_ids=[_PROCESS_ID.value],
                             heartbeat_timeout_seconds=10)
  print(f'{openarchx.devices()=}')
  print(f'{openarchx.local_devices()=}')

  # Initialize the model's weights.
  keys = iter(openarchx.random.split(openarchx.random.key(seed=42), num=3))
  weights = openarchx.random.normal(next(keys), shape=(1, ))

  # We'll learn a trivial linear model: a*x.
  def predict(weights, X):
    return weights * X

  # We'll use mean squared error loss.
  def loss(weights, X, Y):
    return jnp.mean((predict(weights, X) - Y)**2)

  # Initialize the (noisy) training data with a=10.
  X = openarchx.random.permutation(next(keys), jnp.arange(-300., 300.))
  Y = 10 * X + openarchx.random.normal(next(keys), X.shape)

  # Hyperparameters.
  loss_and_grad = openarchx.jit(openarchx.value_and_grad(loss))
  learning_rate = 1e-6
  device_batch_size = 10

  step = 0
  while True:
    try:
      with live_devices(openarchx.devices()) as devices:
        print(f'=== Running step {step} with live devices = {devices} ===')

        # Handle recovering devices. A device is recovering if its step doesn't
        # match process 0's step. We assume process 0 never fails.
        print('all gathering steps...')
        steps = allgather(step, devices)
        print(f'{steps=}')
        recovering = [d for d, s in zip(devices, steps) if s != steps[0]]
        for d in recovering:
          # Process 0 sends weights and step to the recovering devices.
          if openarchx.process_index() == 0:
            print('sending...')
            send(weights, openarchx.devices()[0], d)
            send(jnp.array([step]), openarchx.devices()[0], d)
          elif d.process_index == openarchx.process_index():
            print('receiving...')
            weights = recv(weights, openarchx.devices()[0], d)
            step = recv(jnp.array([step]), openarchx.devices()[0], d)[0]

        # Replicate the model weights.
        weights = replicated(weights, devices)

        # Shard the batch.
        batch_size = device_batch_size * len(devices)
        start = (step * batch_size) % len(X)
        stop = start + batch_size
        X_batch = sharded(X[start:stop], devices)
        Y_batch = sharded(Y[start:stop], devices)

        # Compute gradients and update weights.
        l, grad = loss_and_grad(weights, X_batch, Y_batch)
        new_weights = openarchx.block_until_ready(weights - learning_rate * grad)
    except Exception as e:
      print(f'Step {step} failed: {e}')
    else:
      print(f'Step {step} succeeded: loss = {l}')
      step += 1
      weights = new_weights

    time.sleep(1)


if __name__ == "__main__":
  app.run(main)
