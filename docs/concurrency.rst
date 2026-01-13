Concurrency
===========

OPENARCHX has limited support for Python concurrency.

Clients may call OPENARCHX APIs (e.g., :func:`~openarchx.jit` or :func:`~openarchx.grad`)
concurrently from separate Python threads.

It is not permitted to manipulate OPENARCHX trace values concurrently from multiple
threads. In other words, while it is permissible to call functions that use OPENARCHX
tracing (e.g., :func:`~openarchx.jit`) from multiple threads, you must not use
threading to manipulate OPENARCHX values inside the implementation of the function
`f` that is passed to :func:`~openarchx.jit`. The most likely outcome if you do this
is a mysterious error from OPENARCHX.

In multi-controller OPENARCHX, different processes must apply the same OPENARCHX operations
in the same order on a given device. If you are using threads with
multi-controller OPENARCHX, you can use the :func:`~openarchx.thread_guard` context manager
to detect cases where threads may schedule operations in different orders in
different processes, leading to non-deterministic crashes. When the thread guard
is set, an error will be raised at runtime if a OPENARCHX operation is called from a
thread other than the one in which the thread guard was set.
