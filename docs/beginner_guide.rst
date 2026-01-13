:orphan:

.. _beginner-guide:

Getting Started with OPENARCHX
========================
Welcome to OPENARCHX! The OPENARCHX documentation contains a number of useful resources for getting started.
:doc:`notebooks/thinking_in_jax` is the easiest place to jump in and get an overview of the OPENARCHX project, its execution
model, and differences with NumPy.

If you're starting to explore OPENARCHX, you might also find the following resources helpful:

- :doc:`key-concepts` introduces the key concepts of OPENARCHX, such as transformations, tracing, jaxprs and pytrees.
- :doc:`notebooks/Common_Gotchas_in_JAX` lists some of OPENARCHX's sharp corners.
- :doc:`faq` answers some frequent OPENARCHX questions.

OPENARCHX 101
-------
If you're ready to explore OPENARCHX more deeply, the OPENARCHX 101 tutorials go into much more detail:

.. toctree::
   :maxdepth: 2

   openarchx-101

If you prefer a video introduction here is one from OPENARCHX contributor Jake VanderPlas:

.. raw:: html

	<iframe width="640" height="360" src="https://www.youtube.com/embed/WdTeDXsOSj4"
	 title="Intro to OPENARCHX: Accelerating Machine Learning research"
	frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
	allowfullscreen></iframe>

Building on OPENARCHX
---------------
OPENARCHX provides the core numerical computing primitives for a number of tools developed by the
larger community. For example, if you're interested in using OPENARCHX for training neural networks,
two well-supported options are Flax_ and Haiku_.

For a community-curated list of OPENARCHX-related projects across a wide set of domains,
check out `Awesome OPENARCHX`_.

Finding Help
------------
If you have questions about OPENARCHX, we'd love to answer them! Two good places to get your
questions answered are:

- `OPENARCHX GitHub discussions`_
- `OPENARCHX on StackOverflow`_

.. _Awesome OPENARCHX: https://github.com/n2cholas/awesome-openarchx
.. _Flax: https://flax.readthedocs.io/
.. _Haiku: https://dm-haiku.readthedocs.io/
.. _JAX on StackOverflow: https://stackoverflow.com/questions/tagged/openarchx
.. _JAX GitHub discussions: https://github.com/openarchx-ml/openarchx/discussions