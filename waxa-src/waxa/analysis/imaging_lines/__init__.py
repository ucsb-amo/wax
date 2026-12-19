"""waxa.analysis.imaging_lines -- imaging-line centres from loss or absorption scans.

Moved here 2026-12-01 from ``analysis.imaging_lines.base`` (the analysis repo), unchanged apart from
imports; the old names still import. The run readers stay in ``analysis.imaging_lines``.

Modules
-------
:mod:`.models`   line models, fits, acceptance rule, distortion labels (plain arrays; loads nothing).
:mod:`.frames`   frame layout, the fixed counting box, the charge test.
:mod:`.reduce`   ``reduce_run(ad)``: one run -> a per-shot table. It expects the record layout of the
                 insitu_line_loss runs (``data.cell_applied``, ``data.i_outer_transducer_v``).

Nothing is imported eagerly; import the module you need.
"""
