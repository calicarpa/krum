Tutorials
=========

Step-by-step guides to help you get the most out of Krum.

Start with :doc:`using_aggregators_attacks`,
:doc:`working_with_models` and :doc:`working_with_data_partitioners` to
learn the basics. Next,
:doc:`implement_aggregator` and :doc:`implement_attack` show you how to
extend Krum. Then run full simulations with
:doc:`centralised_simulation_walkthrough` or
:doc:`decentralised_simulation_walkthrough`.
Finally, :doc:`structured_experiments` covers data collection and
analysis at scale.

Available Tutorials
-------------------

.. toctree::
   :maxdepth: 1

   using_aggregators_attacks
   working_with_models
   working_with_data_partitioners
   implement_aggregator
   implement_attack
   centralised_simulation_walkthrough
   decentralised_simulation_walkthrough
   structured_experiments
   orchestration_cli

Detailed Tutorials
------------------

.. list-table::
   :widths: 25 75

   * - :doc:`using_aggregators_attacks`
     - All built-in aggregation rules and attack strategies with a
       resilience table and a combined example.

       See :doc:`/reference/primitives/aggregators/index` and
       :doc:`/reference/primitives/attacks/index`.
   * - :doc:`working_with_models`
     - The ``Model`` wrapper for zero-copy flat tensor views plus the
       standard models from the literature (Krum NIPS 2017, MONNA ICML 2023).

       See :doc:`/reference/primitives/models/index`.
   * - :doc:`working_with_data_partitioners`
     - The ``DataPartitioner`` family: IID shards, Dirichlet label skew,
       sort-by-label interpolation, and mixing any two partitioners, plus
       wiring them into a simulation.

       See :doc:`/reference/primitives/data_partitioners/index`.
   * - :doc:`implement_aggregator`
     - Subclass ``Aggregator`` and implement ``aggregate``, with tests.
       Build from gradients-only to fully parameterised.

       See :doc:`/reference/primitives/aggregators/index`.
   * - :doc:`implement_attack`
     - Subclass ``Attack`` and implement ``generate``, with tests.

       See :doc:`/reference/primitives/attacks/index`.
   * - :doc:`centralised_simulation_walkthrough`
     - Parameter-server simulation with ``KrumSimulation``: MultiKrum +
       SignFlip on MNIST, dataset setup, training loop, baseline comparison.

       See :doc:`/reference/simulations/centralised/index` and
       :doc:`/reference/simulations/decentralised/index`.
   * - :doc:`decentralised_simulation_walkthrough`
     - Peer-to-peer simulations with ``DecentralisedSimulation`` and
       ``MonnaSimulation``: per-worker models, model mixing, Byzantine
       reach modes, custom data streams.

       See :doc:`/reference/simulations/decentralised/index`.
   * - :doc:`structured_experiments`
     - Collect metrics with ``Metric`` and ``Orchestrator``, analyse
       with the dataframe library of your choice, run N×M benchmarks that
       skip the runs already recorded.

       See :doc:`/reference/orchestration/index`.

   * - :doc:`orchestration_cli`
     - The ``krum`` command line: campaigns, ``plan``/``watch``/``logs``/
       ``retry``/``report``, cache and profile tooling, remote Slurm
       submission and Jean Zay workflow.

       See :doc:`/reference/orchestration/index`.

