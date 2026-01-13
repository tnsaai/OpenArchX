Transfer guard
==============

OPENARCHX may transfer data between the host and devices and between devices during
type conversion and input sharding. To log or disallow any unintended
transfers, the user may configure a OPENARCHX transfer guard.

OPENARCHX transfer guards distinguish between two types of transfers:

* Explicit transfers: ``openarchx.device_put*()`` and ``openarchx.device_get()`` calls.
* Implicit transfers: Other transfers (e.g., printing a ``DeviceArray``).

A transfer guard can take an action based on its guard level:

* ``"allow"``: Silently allow all transfers (default).
* ``"log"``: Log and allow implicit transfers. Silently allow explicit
  transfers.
* ``"disallow"``: Disallow implicit transfers. Silently allow explicit
  transfers.
* ``"log_explicit"``: Log and allow all transfers.
* ``"disallow_explicit"``: Disallow all transfers.

OPENARCHX will raise a ``RuntimeError`` when disallowing a transfer.

The transfer guards use the standard OPENARCHX configuration system:

* A ``--jax_transfer_guard=GUARD_LEVEL`` command-line flag and
  ``openarchx.config.update("jax_transfer_guard", GUARD_LEVEL)`` will set the global
  option.
* A ``with openarchx.transfer_guard(GUARD_LEVEL): ...`` context manager will set the
  thread-local option within the scope of the context manager.

Note that similar to other OPENARCHX configuration options, a newly spawned thread
will use the global option instead of any active thread-local option of the
scope where the thread was spawned.

The transfer guards can also be applied more selectively, based on the
direction of transfer. The flag and context manager name is suffixed with a
corresponding transfer direction (e.g., ``--jax_transfer_guard_host_to_device``
and ``openarchx.config.transfer_guard_host_to_device``):

* ``"host_to_device"``: Converting a Python value or NumPy array into a OPENARCHX
  on-device buffer.
* ``"device_to_device"``: Copying a OPENARCHX on-device buffer to a different device.
* ``"device_to_host"``: Fetching a OPENARCHX on-device buffer.

Fetching a buffer on a CPU device is always allowed regardless of the transfer
guard level.

The following shows an example of using the transfer guard.

.. code-block:: python

   >>> openarchx.config.update("jax_transfer_guard", "allow")  # This is default.
   >>>
   >>> x = jnp.array(1)
   >>> y = jnp.array(2)
   >>> z = jnp.array(3)
   >>>
   >>> print("x", x)  # All transfers are allowed.
   x 1
   >>> with openarchx.transfer_guard("disallow"):
   ...   print("x", x)  # x has already been fetched into the host.
   ...   print("y", openarchx.device_get(y))  # Explicit transfers are allowed.
   ...   try:
   ...     print("z", z)  # Implicit transfers are disallowed.
   ...     assert False, "This line is expected to be unreachable."
   ...   except:
   ...     print("z could not be fetched")  # doctest: +SKIP
   x 1
   y 2
   z could not be fetched
