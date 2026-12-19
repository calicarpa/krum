TUI guide
=========

The interactive display is enabled for ``krum run``, ``krum watch`` and
attached ``krum submit`` when the output is a wide interactive terminal. This
page describes the layout, every shortcut, the read-only differences in watch
mode and terminal troubleshooting.

Layout
------

On a wide terminal, the panel uses the alternate screen (full height):

- top/main area: recent logs in status view, or the active detail view;
- bottom: pinned status panel with the Krum mark, installed version, current
  state (``starting``, ``running``, ``pausing``, ``paused``, ``failed``,
  ``stopping`` or ``done``), campaign title, Rich progress bar,
  counters, elapsed/ETA/seconds-per-job, current job, latest metric, notice
  and shortcut footer.

Exceptions and terminal colors:

- a narrow terminal, non-TTY, CI, ``TERM=dumb``, ``KRUM_NO_TUI=1``,
  ``KRUM_TUI=plain`` or ``--no-tui`` falls back to the plain single line;
- ``NO_COLOR=1`` removes colors while keeping layout and controls;
- ``progress=False`` / ``--no-progress`` disables the live display while
  events and summaries are still persisted.

Shortcuts
---------

.. list-table::
   :widths: 18 82

   * - ``q``
     - Stop the campaign after the current job (detach in ``watch`` mode).
   * - ``p``
     - Toggle jobs list. ``j``/``k`` or Up/Down move the selection; ``Enter`` opens the
       selected job timeline.
   * - ``l``
     - Toggle captured log history. In the logs view ``/`` enters search,
       ``Enter`` applies, ``Esc`` cancels; ``y`` copies the last visible line.
   * - ``t``
     - Toggle timeline/detail view for the current or last job.
   * - ``e``
     - Toggle last failure details (folded traceback, key, folder, params).
   * - ``r``
     - While waiting on a failure, retry the failed job. Otherwise shows a
       reminder.
   * - ``s``
     - While waiting on a failure, skip the failed experiment and continue.
   * - ``space``
     - Pause/resume before the next job (cooperative; current job finishes).
       For local campaigns this uses the same control files as ``krum pause``.
       The current job finishes first; once paused, elapsed and seconds-per-job
       freeze, and paused time is excluded from ETA and the final summary.
   * - ``o``
     - Open the failing job folder, selected job folder, or campaign folder.
   * - ``c``
     - Cycle failure copy formats: Markdown → agent prompt → JSON. Copies via
       OSC 52 terminal clipboard.
   * - ``C``
     - Copy the failure directly as JSON.
   * - ``y``
     - Copy the last visible (possibly filtered) log line.
   * - ``?``
     - Toggle shortcut help.
   * - ``Esc``
     - Close the current detail view / cancel log search.

Search in logs
^^^^^^^^^^^^^^

Press ``l`` then ``/``. Type characters, use Backspace to edit, ``Enter`` to
apply and ``Esc`` to cancel. The filter is case-insensitive and shown in the
panel title; ``y`` copies the last matching line. Press ``l`` again or
``Esc`` to return to the status view.

Copying failures
^^^^^^^^^^^^^^^^

When a job fails, the panel waits for ``r``/``s``/``q``. Pressing ``c``
copies:

1. Markdown report (key, campaign/phase/experiment context when available,
   params, folder, traceback);
2. an agent prompt asking to diagnose/fix the failure, with retry command
   ``krum retry <campaign-id>``;
3. JSON payload for tooling.

The notice shows the current format and the next one. OSC 52 requires a
terminal that supports clipboard escape sequences (iTerm2, kitty, WezTerm,
modern Terminal.app, Rex, etc.); if the terminal ignores OSC 52, nothing is
placed on the system clipboard.

Watch mode
----------

``krum watch <campaign-id>`` drives the same display from persisted events.
It is strictly read-only:

- it never writes control files, state, submits or cancels jobs;
- ``q`` only detaches;
- replaying a completed campaign shows final counts/summary; in an interactive
  terminal it stays open so logs (``l``, ``/``, ``y``), jobs (``p``) and
  timeline (``t``) remain browsable until ``q``;
- once replay reaches ``campaign_finished``, elapsed and seconds-per-job are
  frozen at the campaign's recorded duration while you browse;
- ``job_progress`` events update the metric of their own job key, including
  when several Slurm experiments emit interleaved events.

Concurrent jobs
---------------

Experiments submitted in the same phase may run simultaneously. Events from
multiple workers are merged by timestamp, but the tracker records each job by
its key:

- while several jobs are running, the status panel shows ``N running`` and the
  focused job's own latest metric and elapsed time;
- ``p`` (jobs view) lists each job with its state, parameters and a ``where``
  column (host and visible GPUs when the worker recorded Slurm context);
- ``Enter``/``t`` opens the selected job timeline showing its ``scope``
  (phase/experiment), ``slurm`` host/job id/GPUs and its latest ``metric``;
- out-of-order completion events (for example A starts, B starts, B finishes,
  A finishes) update only the matching job while global counters remain
  correct.

Automatic metric readout
------------------------

Experiment code does not need a new progress API: every successful
``Metric.push(step, value)`` is forwarded automatically (inline jobs and
isolated subprocess/Slurm workers). The current job line appends
``loss=0.42 @ 30``. Events include a ``job_progress`` kind and attempt
numbers.

Failure semantics
-----------------

Default campaigns are fail-fast: a failed experiment stops the campaign after
the interactive wait. ``r`` retries the failed job; ``s`` skips the failed
experiment and continues; ``q`` stops. ``--keep-going`` makes ``run``/``retry``
skip failures automatically without waiting. A failed experiment's finalizer
is never called; later experiments keep their own caches. If failure is caused
by a code change, the job key changes and rerunning that job is expected; use
retry/skip for transient/environmental failures.

Terminal troubleshooting
------------------------

- **No panel / plain line**: ``TERM`` may be ``dumb`` or output redirected.
  Try ``env -u NO_COLOR TERM=xterm-256color uv run krum run campaign.py`` in a
  real terminal.
- **Colors missing**: ``NO_COLOR`` is set; unset it for a session.
- **Alternate screen looks unsupported in tmux/screen**: ensure the terminal
  supports cursor control/alternate screen; otherwise use ``--no-tui``.
- **Panel grows or clips**: Rich uses the current terminal height; maximize or
  use a taller terminal. Overlays crop cleanly instead of scrolling frames.
- **Status shows paused/stale**: local pause is cooperative; ``status`` shows
  ``stale`` when the controller pid disappeared. See :doc:`orchestration_cli`.
