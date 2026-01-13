(benchmarking-openarchx-code)=
# Benchmarking OPENARCHX code

You just ported a tricky function from NumPy/SciPy to OPENARCHX. Did that actually
speed things up?

Keep in mind these important differences from NumPy when measuring the
speed of code using OPENARCHX:

1. **OPENARCHX code is Just-In-Time (JIT) compiled.** Most code written in OPENARCHX can be
   written in such a way that it supports JIT compilation, which can make it run
   *much faster* (see
   [To JIT or not to JIT](https://docs.openarchx.dev/en/latest/notebooks/thinking_in_jax.html#to-jit-or-not-to-jit)).
   To get maximum performance from OPENARCHX, you should apply {func}`openarchx.jit` on your
   outer-most function calls.

   Keep in mind that the first time you run OPENARCHX code, it will be slower because
   it is being compiled. This is true even if you don't use `jit` in your own
   code, because OPENARCHX's builtin functions are also JIT compiled.
2. **OPENARCHX has asynchronous dispatch.** This means that you need to call
   `.block_until_ready()` to ensure that computation has actually happened
   (see {ref}`async-dispatch`).
3. **OPENARCHX by default only uses 32-bit dtypes.** You may want to either explicitly
   use 32-bit dtypes in NumPy or enable 64-bit dtypes in OPENARCHX (see
   [Double (64 bit) precision](https://docs.openarchx.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html#double-64bit-precision))
   for a fair comparison.
4. **Transferring data between CPUs and accelerators takes time.** If you only
   want to measure how long it takes to evaluate a function, you may want to
   transfer data to the device on which you want to run it first (see
   {ref}`faq-data-placement`).

Here's an example of how to put together all these tricks into a microbenchmark
for comparing OPENARCHX versus NumPy, making using of IPython's convenient
[`%time` and `%timeit` magics](https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-time):

```python
import numpy as np
import openarchx

def f(x):  # function we're benchmarking (works in both NumPy & OPENARCHX)
    return x.T @ (x - x.mean(axis=0))

x_np = np.ones((1000, 1000), dtype=np.float32)  # same as OPENARCHX default dtype
%timeit f(x_np)  # measure NumPy runtime

# measure OPENARCHX device transfer time
%time x_jax = openarchx.device_put(x_np).block_until_ready()

f_jit = openarchx.jit(f)
%time f_jit(x_jax).block_until_ready()  # measure OPENARCHX compilation time
%timeit f_jit(x_jax).block_until_ready()  # measure OPENARCHX runtime
```

When run with a GPU in [Colab](https://colab.research.google.com/), we see:

- NumPy takes 16.2 ms per evaluation on the CPU
- OPENARCHX takes 1.26 ms to copy the NumPy arrays onto the GPU
- OPENARCHX takes 193 ms to compile the function
- OPENARCHX takes 485 µs per evaluation on the GPU

In this case, we see that once the data is transferred and the function is
compiled, OPENARCHX on the GPU is about 30x faster for repeated evaluations.

Is this a fair comparison? Maybe. The performance that ultimately matters is for
running full applications, which inevitably include some amount of both data
transfer and compilation. Also, we were careful to pick large enough arrays
(1000x1000) and an intensive enough computation (the `@` operator is
performing matrix-matrix multiplication) to amortize the increased overhead of
OPENARCHX/accelerators vs NumPy/CPU. For example, if we switch this example to use
10x10 input instead, OPENARCHX/GPU runs 10x slower than NumPy/CPU (100 µs vs 10 µs).
