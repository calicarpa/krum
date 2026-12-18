Sign
====

.. automodule:: krum.primitives.aggregators.sign
   :members:
   :undoc-members:
   :show-inheritance:

.. seealso::

   Parameterize :class:`Sign` by any existing aggregation rule, such as
   :doc:`average`, :doc:`median`, :doc:`trimmed_mean`, :doc:`multikrum`,
   :doc:`medoid`, :doc:`aksel`, :doc:`bulyan` or :doc:`geometric_median`.

Common one-bit rules map onto the generic wrapper:

- majority vote: ``Sign[Average]``;
- median vote: ``Sign[Median]``;
- trimmed majority: ``Sign[TrimmedMean]`` with ``f``.
