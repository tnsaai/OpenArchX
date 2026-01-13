``openarchx.ops`` module
==================

.. currentmodule:: openarchx.ops

.. automodule:: openarchx.ops

.. _syntactic-sugar-for-ops:

The functions ``openarchx.ops.index_update``, ``openarchx.ops.index_add``, etc., which were
deprecated in OPENARCHX 0.2.22, have been removed. Please use the
:attr:`openarchx.numpy.ndarray.at` property on OPENARCHX arrays instead.

Segment reduction operators
---------------------------

.. autosummary::
  :toctree: _autosummary

    segment_max
    segment_min
    segment_prod
    segment_sum
