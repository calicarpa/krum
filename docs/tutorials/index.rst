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
analysis at scale. For the campaign layer and CLI, continue with
:doc:`orchestration_concepts` and :doc:`first_campaign`; then use the TUI,
profile/backend, Slurm, cache and recipe guides.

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
   orchestration_concepts
   first_campaign
   tui_guide
   profiles_and_backends
   slurm_jean_zay
   cache_and_reproducibility
   orchestration_cli
   recipes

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
   * - :doc:`orchestration_concepts`
     - Object model and vocabulary: job, sweep/drain, store, cache, event,
       campaign, phase, experiment, backend, profile; what is shared or not.
   * - :doc:`first_campaign`
     - Step-by-step first campaign: write ``campaign.py``, run the panel,
       inspect events/reports, observe cache, trigger copy/retry failure.
   * - :doc:`tui_guide`
     - Every panel shortcut, log search/copy, pause/resume, watch read-only
       behavior, metric readout and terminal/NO_COLOR troubleshooting.
   * - :doc:`profiles_and_backends`
     - Profile file discovery/precedence, all keys, JSON/YAML examples,
       environment variables, custom backend/entry-point contract.
   * - :doc:`slurm_jean_zay`
     - Jean Zay profile, dry-run sbatch inspection, submit/watch/status,
       heartbeats/sacct, retry and cluster checklist.
   * - :doc:`cache_and_reproducibility`
     - Job keys/fingerprints, plan reasons, cache layout, safe pruning,
       retry vs code fixes and debugging recipes.
   * - :doc:`recipes`
     - Task recipes and automation contracts (JSON flags, exit codes,
       stdout/stderr, CI watch/logs, Slurm phase submission).
   * - :doc:`orchestration_cli`
     - The ``krum`` command line: campaigns, ``plan``/``watch``/``logs``/
       ``retry``/``report``, cache and profile tooling, remote Slurm
       submission and Jean Zay workflow.

       See :doc:`/reference/orchestration/index`.

