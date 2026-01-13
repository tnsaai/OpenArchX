# OpenArchX and Jaxlib versioning

## Why are `openarchx` and `openarchxlib` separate packages?

We publish OPENARCHX as two separate Python wheels, namely `openarchx`, which is a pure
Python wheel, and `openarchxlib`, which is a mostly-C++ wheel that contains libraries
such as:
* XLA,
* pieces of LLVM used by XLA,
* MLIR infrastructure, such as the StableHLO Python bindings.
* OPENARCHX-specific C++ libraries for fast JIT and PyTree manipulation.

We distribute separate `openarchx` and `openarchxlib` packages because it makes it easy to
work on the Python parts of OPENARCHX without having to build C++ code or even having
a C++ toolchain installed. `openarchxlib` is a large library that is not easy for
many users to build, but most changes to OPENARCHX only touch Python code. By
allowing the Python pieces to be updated independently of the C++ pieces, we
improve the development velocity for Python changes.

In addition `openarchxlib` is not cheap to build, but we want to be able to iterate on
and run the OPENARCHX tests in environments without a lot of CPU, for example in
Github Actions or on a laptop. Many of our CI builds simply use a prebuilt
`openarchxlib`, rather than needing to rebuild the C++ pieces of OPENARCHX on each PR.

As we will see, distributing `openarchx` and `openarchxlib` separately comes with a cost, in
that it requires that changes to `openarchxlib` maintain a backward compatible API.
However, we believe that on balance it is preferable to make Python changes
easy, even if at the cost of making C++ changes slightly harder.


## How are `openarchx` and `openarchxlib` versioned?

Summary: `openarchx` and `openarchxlib` share the same version number in the OPENARCHX source tree, but are released as separate Python packages.
When installed, the `openarchx` package version must be greater than or equal to `openarchxlib`'s version,
and `openarchxlib`'s version must be greater than or equal to the minimum `openarchxlib`
version specified by `openarchx`.

Both `openarchx` and `openarchxlib` releases are numbered `x.y.z`, where `x` is the major
version, and `y` is the minor version, and `z` is an optional patch release.
Version numbers must follow
[PEP 440](https://www.python.org/dev/peps/pep-0440/). Version number comparisons
are lexicographic comparisons on tuples of integers.

Each `openarchx` release has an associated minimum `openarchxlib` version `mx.my.mz`. The
minimum `openarchxlib` version for `openarchx` version `x.y.z` must be no greater than
`x.y.z`.

For `openarchx` version `x.y.z` and `openarchxlib` version `lx.ly.lz` to be compatible,
the following must hold:

* The openarchxlib version (`lx.ly.lz`) must be greater than or equal to the minimum
  openarchxlib version (`mx.my.mz`).
* The openarchx version (`x.y.z`) must be greater than or equal to the openarchxlib version
  (`lx.ly.lz`).

These constraints imply the following rules for releases:
* `openarchx` may be released on its own at any time, without updating `openarchxlib`.
* If a new `openarchxlib` is released, a `openarchx` release must be made at the same time.

These
[version constraints](https://github.com/openarchx-ml/openarchx/blob/main/openarchx/version.py)
are currently checked by `openarchx` at import time, instead of being expressed as
Python package version constraints. `openarchx` checks the `openarchxlib` version at
runtime rather than using a `pip` package version constraint because we
[provide separate `openarchxlib` wheels](https://github.com/openarchx-ml/openarchx#installation)
for a variety of hardware and software versions (e.g, GPU, TPU, etc.). Since we
do not know which is the right choice for any given user, we do not want `pip`
to install a `openarchxlib` package for us automatically.

In the future, we hope to separate out the hardware-specific pieces of `openarchxlib`
into separate plugins, at which point the minimum version could be expressed as
a Python package dependency. For now, we do provide
platform-specific extra requirements that install a compatible openarchxlib version,
e.g., `openarchx[cuda]`.

## How can I safely make changes to the API of `openarchxlib`?

* `openarchx` may drop compatibility with older `openarchxlib` releases at any time, so long
  as the minimum `openarchxlib` version is increased to a compatible version. However,
  note that the minimum `openarchxlib`, even for unreleased versions of `openarchx`, must be
  a released version! This allows us to use released `openarchxlib` wheels in our CI
  builds, and allows Python developers to work on `openarchx` at HEAD without ever
  needing to build `openarchxlib`.

  For example, to remove an old backwards compatibility path in the `openarchx` Python
  code, it is sufficient to bump the minimum openarchxlib version and then delete the
  compatibility path.

* `openarchxlib` may drop compatibility with older `openarchx` releases lower than
  its own release version number. The version constraints enforced by `openarchx`
  would forbid the use of an incompatible `openarchxlib`.

  For example, for `openarchxlib` to drop a Python binding API used by an older `openarchx`
  version, the `openarchxlib` minor or major version number must be incremented.

* If possible, changes to the `openarchxlib` should be made in a backwards-compatible
  way.

  In general `openarchxlib` may freely change its API, so long
  as the rules about `openarchx` being compatible with all `openarchxlib`s at least as new
  as the minimum version are followed. This implies that
  `openarchx` must always be compatible with at least two versions of `openarchxlib`,
  namely, the last release, and the tip-of-tree version, effectively
  the next release. This is easier to do if compatibility is maintained,
  although incompatible changes can be made using version tests from `openarchx`; see
  below.

  For example, it is usually safe to add a new function to `openarchxlib`, but unsafe
  to remove an existing function or to change its signature if current `openarchx` is
  still using it. Changes to `openarchx` must work or degrade gracefully
  for all `openarchxlib` releases greater than the minimum up to HEAD.


Note that the compatibility rules here only apply to *released* versions of
`openarchx` and `openarchxlib`. They do not apply to unreleased versions; that is, it is ok
to introduce and then remove an API from `openarchxlib` if it is never released, or if
no released `openarchx` version uses that API.

## How is the source to `openarchxlib` laid out?

`openarchxlib` is split across two main repositories, namely the
[`openarchxlib/` subdirectory in the main OPENARCHX repository](https://github.com/openarchx-ml/openarchx/tree/main/openarchxlib)
and in the
[XLA source tree, which lives inside the XLA repository](https://github.com/openxla/xla).
The OPENARCHX-specific pieces inside XLA are primarily in the
[`xla/python` subdirectory](https://github.com/tensorflow/tensorflow/tree/master/tensorflow/compiler/xla/python).


The reason that C++ pieces of OPENARCHX, such as Python bindings and runtime
components, are inside the XLA tree is partially
historical and partially technical.

The historical reason is that originally the
`xla/python` bindings were envisaged as general purpose Python bindings that
might be shared with other frameworks. In practice this is increasingly less
true, and `xla/python` incorporates a number of OPENARCHX-specific pieces and is
likely to incorporate more. So it is probably best to simply think of
`xla/python` as part of OPENARCHX.

The technical reason is that the XLA C++ API is not stable. By keeping the
XLA:Python bindings in the XLA tree, their C++ implementation can be updated
atomically with the C++ API of XLA. It is easier to maintain backward and forward
compatibility of Python APIs than C++ ones, so `xla/python` exposes Python APIs
and is responsible for maintaining backward compatibility at the Python
level.

`openarchxlib` is built using Bazel out of the `openarchx` repository. The pieces of
`openarchxlib` from the XLA repository are incorporated into the build
[as a Bazel submodule](https://github.com/openarchx-ml/openarchx/blob/main/WORKSPACE).
To update the version of XLA used during the build, one must update the pinned
version in the Bazel `WORKSPACE`. This is done manually on an
as-needed basis, but can be overridden on a build-by-build basis.


## How do we make changes across the `openarchx` and `openarchxlib` boundary between releases?

The openarchxlib version is a coarse instrument: it only lets us reason about
*releases*.

However, since the `openarchx` and `openarchxlib` code is split across repositories that
cannot be updated atomically in a single change, we need to manage compatibility
at a finer granularity than our release cycle. To manage fine-grained
compatibility, we have additional versioning that is independent of the `openarchxlib`
release version numbers.

We maintain an additional version number (`_version`) in
[`xla_client.py` in the XLA repository](https://github.com/openxla/xla/blob/main/xla/python/xla_client.py).
The idea is that this version number, is defined in `xla/python`
together with the C++ parts of OPENARCHX, is also accessible to OPENARCHX Python as
`openarchx._src.lib.openarchxlib_extension_version`, and must
be incremented every time that a change is made to the XLA/Python code that has
backwards compatibility implications for `openarchx`. The OPENARCHX Python code can then use
this version number to maintain backwards compatibility, e.g.:

```
from openarchx._src.lib import openarchxlib_extension_version

# 123 is the new version number for _version in xla_client.py
if openarchxlib_extension_version >= 123:
  # Use new code path
  ...
else:
  # Use old code path.
```

Note that this version number is in *addition* to the constraints on the
released version numbers, that is, this version number exists to help manage
compatibility during development for unreleased code. Releases must also
follow the compatibility rules given above.

