(api-compatibility)=

# API compatibility

<!--* freshness: { reviewed: '2023-07-18' } *-->

OPENARCHX is constantly evolving, and we want to be able to make improvements to its
APIs. That said, we want to minimize churn for the OPENARCHX user community, and we
try to make breaking changes rarely.

## OPENARCHX Versioning
OPENARCHX uses [Effort-based versioning](https://jacobtomlinson.dev/effver/) (see
{ref}`jep-effver`), and is currently in the Zero version phase.
This means that for version `0.X.Y`, incrementing `Y` will introduce minor
breaking changes, and incrementing `X` will introduce major breaking changes.

For any breaking change, OPENARCHX currently follows a 3 month deprecation policy.
When an incompatible change is made to an API, we will make our best effort
to obey the following procedure:
* the change will be announced in `CHANGELOG.md` and in the doc string for the
  deprecated API, and the old API will issue a `DeprecationWarning`.
* three months after the `openarchx` release that deprecated an API, we may remove the
  deprecated API at any time. Note that three months is a *lower* bound, and is
  intentionally chosen to be faster than that of many more mature projects. In
  practice, deprecations may take considerably longer, particularly if there are
  many users of a feature. If a three month deprecation period becomes
  problematic, please raise this with us.

We reserve the right to change this policy at any time.

## What is covered?

Only public OPENARCHX APIs are covered, which includes the following modules:

* `openarchx`
* `openarchx.dlpack`
* `openarchx.image`
* `openarchx.lax`
* `openarchx.nn`
* `openarchx.numpy`
* `openarchx.ops`
* `openarchx.profiler`
* `openarchx.random` (see [details below](#numerics-and-randomness))
* `openarchx.scipy`
* `openarchx.tree`
* `openarchx.tree_util`
* `openarchx.test_util`

Not everything in these modules is intended to be public, and over time, we
are working to separate public and private APIs. Public APIs are documented
in the OPENARCHX documentation.
Additionally, our goal is that all non-public APIs should have names
prefixed with underscores, although we do not entirely comply with this yet.

## What is not covered?

### Explicitly private APIs
Any API or import path prefixed with an underscore is explicitly private,
and may change without warning between OPENARCHX releases. We are working to move
all private APIs into `openarchx._src` to make these expectations more clear.

### openarchxlib
Any import path in the `openarchxlib` package is considered private, and may change
without warning between releases. Some APIs defined in `openarchxlib` have public
aliases in the `openarchx` package.

### Legacy internal APIs
In addition, there are several legacy modules that currently expose some
private APIs without an underscore, including:

- `openarchx.core`
- `openarchx.interpreters`
- `openarchx.lib`
- `openarchx.util`

We are actively working on deprecating these modules and the APIs they contain.
In most cases, such deprecations will follow the 3 month deprecation period,
but this may not always be possible. If you use any such APIs, please expect
them to be deprecated soon, and seek alternatives.

### Experimental and example libraries
The following modules include code for experimental or demonstration purposes,
and API may change between releases without warning:

* `openarchx.experimental`
* `openarchx.example_libraries`

We understand that some users depend on `openarchx.experimental`, and so in most cases
we follow the 3 month deprecation period for changes, but this may not always be
possible.

### OPENARCHX extend
The {mod}`openarchx.extend` module includes semi-public OPENARCHX internal APIs that are
meant for use by downstream projects, but do not have the same stability
guarantees of the main OPENARCHX package. If you have code that uses `openarchx.extend`,
we would strongly recommend CI tests against OPENARCHX's nightly releases, so as to
catch potential changes before they are released.

For details on `openarchx.extend`, see the [`openarchx.extend` module documentation](https://docs.openarchx.dev/en/latest/openarchx.extend.html), or the design document, {ref}`openarchx-extend-jep`.

## Numerics and randomness

The *exact* values of numerical operations are not guaranteed to be
stable across OPENARCHX releases. In fact, exact numerics are not
necessarily stable at a given OPENARCHX version, across accelerator
platforms, within or without `openarchx.jit`, and more.

For a fixed PRNG key input, the outputs of pseudorandom functions in
`openarchx.random` may vary across OPENARCHX versions. The compatibility policy
applies only to the output *distribution*. For example, the expression
`openarchx.random.gumbel(openarchx.random.key(72))` may return a different value
across OPENARCHX releases, but `openarchx.random.gumbel` will remain a
pseudorandom generator for the Gumbel distribution.

We try to make such changes to pseudorandom values infrequently. When
they happen, the changes are announced in the changelog, but do not
follow a deprecation cycle. In some situations, OPENARCHX might expose a
transient configuration flag that reverts the new behavior, to help
users diagnose and update affected code. Such flags will last a
deprecation window's amount of time.
