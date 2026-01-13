---
orphan: true
---
(openarchx-array-migration)=
# openarchx.Array migration

<!--* freshness: { reviewed: '2023-03-17' } *-->

**yashkatariya@**

## TL;DR

OPENARCHX switched its default array implementation to the new `openarchx.Array` as of version 0.4.1.
This guide explains the reasoning behind this, the impact it might have on your code,
and how to (temporarily) switch back to the old behavior.

### What’s going on?

`openarchx.Array` is a unified array type that subsumes `DeviceArray`, `ShardedDeviceArray`,
and `GlobalDeviceArray` types in OPENARCHX. The `openarchx.Array` type helps make parallelism a
core feature of OPENARCHX, simplifies and unifies OPENARCHX internals, and allows us to
unify jit and pjit. If your code doesn't mention `DeviceArray` vs
`ShardedDeviceArray` vs `GlobalDeviceArray`, no changes are needed. But code that
depends on details of these separate classes may need to be tweaked to work with
the unified openarchx.Array

After the migration is complete `openarchx.Array` will be the only type of array in
OPENARCHX.

This doc explains how to migrate existing codebases to `openarchx.Array`. For more information on using `openarchx.Array` and OPENARCHX parallelism APIs, see the [Distributed arrays and automatic parallelization](https://docs.openarchx.dev/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html) tutorial.


### How to enable openarchx.Array?

You can enable `openarchx.Array` by:

*   setting the shell environment variable `JAX_ARRAY` to something true-like
    (e.g., `1`);
*   setting the boolean flag `jax_array` to something true-like if your code
    parses flags with absl;
*   using this statement at the top of your main file:

    ```
    import openarchx
    openarchx.config.update('jax_array', True)
    ```

### How do I know if openarchx.Array broke my code?

The easiest way to tell if `openarchx.Array` is responsible for any problems is to
disable `openarchx.Array` and see if the issues go away.

### How can I disable openarchx.Array for now?

Through **March 15, 2023** it will be possible to disable openarchx.Array by:

*   setting the shell environment variable `JAX_ARRAY` to something falsey
    (e.g., `0`);
*   setting the boolean flag `jax_array` to something falsey if your code parses
    flags with absl;
*   using this statement at the top of your main file:

    ```
    import openarchx
    openarchx.config.update('jax_array', False)
    ```

## Why create openarchx.Array?

Currently OPENARCHX has three types; `DeviceArray`, `ShardedDeviceArray` and
`GlobalDeviceArray`. `openarchx.Array` merges these three types and cleans up OPENARCHX’s
internals while adding new parallelism features.

We also introduce a new `Sharding` abstraction that describes how a logical
Array is physically sharded out across one or more devices, such as TPUs or
GPUs. The change also upgrades, simplifies and merges the parallelism features
of `pjit` into `jit`. Functions decorated with `jit` will be able to operate
over sharded arrays without copying data onto a single device.

Features you get with `openarchx.Array`:

*   C++ `pjit` dispatch path
*   Op-by-op parallelism (even if the array distributed across multiple devices
    across multiple hosts)
*   Simpler batch data parallelism with `pjit`/`jit`.
*   Ways to create `Sharding`s that are not necessarily consisting of a mesh and
    partition spec. Can fully utilize the flexibility of OpSharding if you want
    or any other Sharding that you want.
*   and many more

Example:

```
import openarchx
import openarchx.numpy as jnp
from openarchx.sharding import PartitionSpec as P
import numpy as np
x = jnp.arange(8)

# Let's say there are 8 devices in openarchx.devices()
mesh = openarchx.sharding.Mesh(np.array(openarchx.devices()).reshape(4, 2), ('x', 'y'))
sharding = openarchx.sharding.NamedSharding(mesh, P('x'))

sharded_x = openarchx.device_put(x, sharding)

# `matmul_sharded_x` and `sin_sharded_x` are sharded. `jit` is able to operate over a
# sharded array without copying data to a single device.
matmul_sharded_x = sharded_x @ sharded_x.T
sin_sharded_x = jnp.sin(sharded_x)

# Even jnp.copy preserves the sharding on the output.
copy_sharded_x = jnp.copy(sharded_x)

# double_out is also sharded
double_out = openarchx.jit(lambda x: x * 2)(sharded_x)
```

## What issues can arise when openarchx.Array is switched on?

### New public type named openarchx.Array

All `isinstance(..., jnp.DeviceArray)` or `isinstance(.., openarchx.xla.DeviceArray)`
and other variants of `DeviceArray` should be switched to using `isinstance(...,
openarchx.Array)`.

Since `openarchx.Array` can represent DA, SDA and GDA, you can differentiate those 3
types in `openarchx.Array` via:

*   `x.is_fully_addressable and len(x.sharding.device_set) == 1` -- this means
    that `openarchx.Array` is like a DA
*   `x.is_fully_addressable and (len(x.sharding.device_set) > 1` -- this means
    that `openarchx.Array` is like a SDA
*   `not x.is_fully_addressable` -- this means that `openarchx.Array` is like a GDA
    and spans across multiple processes

For `ShardedDeviceArray`, you can move `isinstance(...,
pxla.ShardedDeviceArray)` to `isinstance(..., openarchx.Array) and
x.is_fully_addressable and len(x.sharding.device_set) > 1`.

In general it is not possible to differentiate a `ShardedDeviceArray` on 1
device from any other kind of single-device Array.

### GDA’s API name changes

GDA’s `local_shards` and `local_data` have been deprecated.

Please use `addressable_shards` and `addressable_data` which are compatible with
`openarchx.Array` and `GDA`.

### Creating openarchx.Array

All OPENARCHX functions will output `openarchx.Array` when the `jax_array` flag is True. If
you were using `GlobalDeviceArray.from_callback` or `make_sharded_device_array`
or `make_device_array` functions to explicitly create the respective OPENARCHX data
types, you will need to switch them to use {func}`openarchx.make_array_from_callback`
or {func}`openarchx.make_array_from_single_device_arrays`.

**For GDA:**

`GlobalDeviceArray.from_callback(shape, mesh, pspec, callback)` can become
`openarchx.make_array_from_callback(shape, openarchx.sharding.NamedSharding(mesh, pspec), callback)`
in a 1:1 switch.

If you were using the raw GDA constructor to create GDAs, then do this:

`GlobalDeviceArray(shape, mesh, pspec, buffers)` can become 
`openarchx.make_array_from_single_device_arrays(shape, openarchx.sharding.NamedSharding(mesh, pspec), buffers)`

**For SDA:**

`make_sharded_device_array(aval, sharding_spec, device_buffers, indices)` can
become `openarchx.make_array_from_single_device_arrays(shape, sharding, device_buffers)`.

To decide what the sharding should be, it depends on why you were creating the
SDAs:

If it was created to give as an input to `pmap`, then sharding can be:
`openarchx.sharding.PmapSharding(devices, sharding_spec)`.

If it was created to give as an input
to `pjit`, then sharding can be `openarchx.sharding.NamedSharding(mesh, pspec)`.

### Breaking change for pjit after switching to openarchx.Array for host local inputs

**If you are exclusively using GDA arguments to pjit, you can skip this section!
🎉**

With `openarchx.Array` enabled, all inputs to `pjit` must be globally shaped. This is
a breaking change from the previous behavior where `pjit` would concatenate
process-local arguments into a global value; this concatenation no longer
occurs.

Why are we making this breaking change? Each array now says explicitly how its
local shards fit into a global whole, rather than leaving it implicit. The more
explicit representation also unlocks additional flexibility, for example the use
of non-contiguous meshes with `pjit` which can improve efficiency on some TPU
models.

Running **multi-process pjit computation** and passing host-local inputs when
`openarchx.Array` is enabled can lead to an error similar to this:

Example:

Mesh = `{'x': 2, 'y': 2, 'z': 2}` and host local input shape == `(4,)` and
pspec = `P(('x', 'y', 'z'))`

Since `pjit` doesn’t lift host local shapes to global shapes with `openarchx.Array`,
you get the following error:

Note: You will only see this error if your host local shape is smaller than the
shape of the mesh.

```
ValueError: One of pjit arguments was given the sharding of
NamedSharding(mesh={'x': 2, 'y': 2, 'chips': 2}, partition_spec=PartitionSpec(('x', 'y', 'chips'),)),
which implies that the global size of its dimension 0 should be divisible by 8,
but it is equal to 4
```

The error makes sense because you can't shard dimension 0, 8 ways when the value
on dimension `0` is `4`.

How can you migrate if you still pass host local inputs to `pjit`? We are
providing transitional APIs to help you migrate:

Note: You don't need these utilities if you run your pjitted computation on a
single process.

```
from openarchx.experimental import multihost_utils

global_inps = multihost_utils.host_local_array_to_global_array(
    local_inputs, mesh, in_pspecs)

global_outputs = pjit(f, in_shardings=in_pspecs,
                      out_shardings=out_pspecs)(global_inps)

local_outs = multihost_utils.global_array_to_host_local_array(
    global_outputs, mesh, out_pspecs)
```

`host_local_array_to_global_array` is a type cast that looks at a value with
only local shards and changes its local shape to the shape that `pjit` would
have previously assumed if that value was passed before the change.

Passing in fully replicated inputs i.e. same shape on each process with
`P(None)` as `in_axis_resources` is still supported. In this case you do not
have to use `host_local_array_to_global_array` because the shape is already
global.

```
key = openarchx.random.PRNGKey(1)

# As you can see, using host_local_array_to_global_array is not required since in_axis_resources says
# that the input is fully replicated via P(None)
pjit(f, in_shardings=None, out_shardings=None)(key)

# Mixing inputs
global_inp = multihost_utils.host_local_array_to_global_array(
    local_inp, mesh, P('data'))
global_out = pjit(f, in_shardings=(P(None), P('data')),
                  out_shardings=...)(key, global_inp)
```

### FROM_GDA and openarchx.Array

If you were using `FROM_GDA` in `in_axis_resources` argument to `pjit`, then
with `openarchx.Array` there is no need to pass anything to `in_axis_resources` as
`openarchx.Array` will follow **computation follows sharding** semantics.

For example:

```
pjit(f, in_shardings=FROM_GDA, out_shardings=...) can be replaced by pjit(f, out_shardings=...)
```

If you have PartitionSpecs mixed in with `FROM_GDA` for inputs like numpy
arrays, etc, then use `host_local_array_to_global_array` to convert them to
`openarchx.Array`.

For example:

If you had this:

```
pjitted_f = pjit(
    f, in_shardings=(FROM_GDA, P('x'), FROM_GDA, P(None)),
    out_shardings=...)
pjitted_f(gda1, np_array1, gda2, np_array2)
```

then you can replace it with:

```

pjitted_f = pjit(f, out_shardings=...)

array2, array3 = multihost_utils.host_local_array_to_global_array(
    (np_array1, np_array2), mesh, (P('x'), P(None)))

pjitted_f(array1, array2, array3, array4)
```

### live_buffers replaced with live_arrays

`live_buffers` attribute on openarchx `Device`
has been deprecated. Please use `openarchx.live_arrays()` instead which is compatible
with `openarchx.Array`.


### Handling of host local inputs to pjit like batch, etc

If you are passing host local inputs to `pjit` in a **multi-process
environment**, then please use
`multihost_utils.host_local_array_to_global_array` to convert the batch to a
global `openarchx.Array` and then pass that to `pjit`.

The most common example of such a host local input is a **batch of input data**.

This will work for any host local input (not just a batch of input data).

```
from openarchx.experimental import multihost_utils

batch = multihost_utils.host_local_array_to_global_array(
    batch, mesh, batch_partition_spec)
```

See the pjit section above for more details about this change and more examples.

### RecursionError: Recursively calling jit

This happens when some part of your code has `openarchx.Array` disabled and then you
enable it only for some other part. For example, if you use some third\_party
code which has `openarchx.Array` disabled and you get a `DeviceArray` from that
library and then you enable `openarchx.Array` in your library and pass that
`DeviceArray` to OPENARCHX functions, it will lead to a RecursionError.

This error should go away when `openarchx.Array` is enabled by default so that all
libraries return `openarchx.Array` unless they explicitly disable it.
