"""One-line run status for the liveOD window.

    [Running] 80545 · hf_tweezer_bec  [andor ▾]  [====> 37/120]  Δt 8.2s · ETA 14:32

The shot's xvar values are not here: they are a plate on the OD image (the
viewer's ``set_shot_xvars``). The state comes from ``LiveODServer.run_state_signal``;
the strip adds a stall watchdog (no shot for several times the usual shot period)
and the elapsed time.
No server, camera or config imports: it only displays what it is told. The camera
button is the window's (``add_camera_widget``); without one the run label names the
camera instead.

The strip's minimum width never changes. Every piece is either a fixed width or
elides its text, so a run starting (long experiment name, badge appearing) cannot
push the window wider. What is cut off is in the tooltip.

Narrow windows: the window lays ``second_line`` out under its status row
(``place_second_line``). Whenever the strip is narrower than its one-line width,
the camera button, the progress bar and the timing move to that second line, and
they come back when the strip is wide enough again:

    [Running] 80545 · hf_tweezer_bec          [Run again]  [HELD · Release] [Abort]
    [andor ▾]  [====> 37/120]  Δt 8.2s · ETA 14:32

Every piece is a fixed width, so which layout shows depends on the strip's width
alone (the window's width less its fixed neighbours), never on a run starting.
The strip's minimum width is its first line's, which is what lets the window be
made narrower than the one-line layout.
"""

import time

from PyQt6.QtCore import Qt, QSize, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QFontMetrics, QPainter
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QSizePolicy, QWidget

from waxx.util.dashboard.whats_this import HelpText, set_help
from waxx.util.live_od.gui import theme

# state -> (pill text, background colour). The pill is a fixed width: keep these short.
STATES = {
    "idle":               ("Idle", "#9e9e9e"),
    "waiting_camera":     ("Camera…", "#ba68c8"),
    "waiting_grab_drain": ("Old grab…", "#ba68c8"),
    "running":            ("Running", "#43a047"),
    "saving":             ("Saving", "#1e88e5"),
    "saved":              ("Saved", "#2e7d32"),
    "incomplete":         ("Incomplete", "#b26a00"),    # shown for a "saved" that says so
    "done":               ("Done", "#2e7d32"),
    "aborting":           ("Aborting", "#fb8c00"),
    "aborted":            ("Aborted", "#fb8c00"),
    "no_reply":           ("No reply", "#d84315"),
    "exited":             ("Exited", "#c62828"),
    "stalled":            ("Stalled", "#f9a825"),
    "error":              ("Error", "#c62828"),
}
STATE_TIPS = {
    "waiting_camera": "Waiting for the camera to report ready",
    "waiting_grab_drain": "Waiting for the previous run's grab loop to let go of the camera",
    "done": "Finished; nothing was saved",
    "incomplete": "Saved, but not a complete run: the log says what is missing",
    "aborting": ("Abort requested; waiting for the experiment to stop. It checks at the "
                 "end of each shot, so this can take up to a shot."),
    "no_reply": ("Abort requested, and the experiment has not answered. Its process may "
                 "be gone (console closed, killed) or hung."),
    "exited": "The experiment's process exited without ending the run (no END_RUN)",
}
# no_reply: the run has not been seen to end, so its clock keeps going
ACTIVE_STATES = ("waiting_camera", "waiting_grab_drain", "running", "saving", "aborting",
                 "no_reply")

STALL_FACTOR = 3.0      # no shot for this many average shot periods ...
STALL_MIN_S = 10.0      # ... and at least this long -> "Stalled"

PILL_WIDTH = 78
PROGRESS_WIDTH = 110
TIMING_WIDTH = 176


def _format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class ElidedLabel(QLabel):
    """A label that never asks for more room than it is given: text that does not
    fit ends in an ellipsis, and the whole of it is the tooltip."""

    def __init__(self, min_width=40):
        super().__init__()
        self._full_text = ""
        self.setMinimumWidth(min_width)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def setText(self, text):
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self.update()

    def text(self):
        return self._full_text

    def clear(self):
        self.setText("")

    def minimumSizeHint(self):
        return QSize(self.minimumWidth(), QFontMetrics(self.font()).height())

    def sizeHint(self):
        return self.minimumSizeHint()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))    # follows the style sheet
        metrics = QFontMetrics(self.font())
        shown = metrics.elidedText(self._full_text, Qt.TextElideMode.ElideRight, self.width())
        painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), shown)


#: the Abort button beside the strip, in both liveOD windows
ABORT_HELP = HelpText(
    "Stops the run at its next shot, without asking, and deletes its data file. AI agents' "
    "jobs and loops then wait until someone releases the hold. It does nothing while a run is "
    "being saved.",
    title="Abort",
    colors="Red while a run is on.")


class StatusStrip(QWidget):
    title_changed = pyqtSignal(str)     # short text for the window title

    def __init__(self):
        super().__init__()
        self._state = "idle"
        self._detail = ""
        self._run_id = 0
        self._expt_class = ""
        self._camera_key = ""
        self._eta = "--:--"
        self._delta_t = None
        self._next_run_id = None
        self._run_start = None
        self._run_end = None
        self._last_shot_time = None
        self._shot_periods = []
        self._shot = 0
        self._n_shots = 0
        self._stalled = False
        self._camera_widget = None
        self._notice = ""                       # transient text in the run label
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self.clear_notice)

        bold = QFont()
        bold.setBold(True)

        self.pill = QLabel()
        set_help(self.pill,
            "Says what the current or latest run is doing. Hover over it for more detail.",
            title="Run status",
            colors="Gray Idle. Purple Camera… or Old grab…: waiting for the camera. Green "
                   "Running. Blue Saving. Dark green Saved, or Done (nothing to save). Amber "
                   "Incomplete: saved, but part of the run is missing; the log says what. "
                   "Orange Aborting or Aborted. Dark orange No reply: the experiment has not "
                   "answered an Abort. Yellow Stalled: no new shot for a while. Red Exited or "
                   "Error: something went wrong.")
        self.pill.setFont(bold)
        self.pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pill.setFixedWidth(PILL_WIDTH)

        self.run_label = ElidedLabel(min_width=90)
        set_help(self.run_label,
            "The number and name of the current run, or the number the next run will get. "
            "\"NOT SAVING\" in red means this run's data will not be kept.",
            title="Run number and name")
        self.run_label.setFont(bold)

        self._save_data = True

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v/%m")
        self.progress.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress.setTextVisible(False)     # no "0/1" before there has been a run
        self.progress.setFixedWidth(PROGRESS_WIDTH)
        self.progress.setFixedHeight(18)

        # Δt and ETA are what gets looked at during a run: big bold numbers
        self.timing_label = QLabel()
        for part in (self.progress, self.timing_label):
            set_help(part,
                "The bar shows how many shots are done out of the total. \"Δt\" is how long "
                "the last shot took, and \"ETA\" is the time of day the run should finish.",
                title="Progress, Δt and ETA")
        self.timing_label.setTextFormat(Qt.TextFormat.RichText)
        self.timing_label.setFixedWidth(TIMING_WIDTH)

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.pill)
        layout.addWidget(self.run_label, 5)
        layout.addWidget(self.progress)
        layout.addWidget(self.timing_label)
        self.setLayout(layout)
        self._layout = layout

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)

        self._restyle()
        theme.notifier().changed.connect(self._restyle)
        self._render_pill()
        self._render_run_label()

    def _restyle(self, *_):
        # a quiet bar: it is there to glance at, not to be the brightest thing in the window
        self.progress.setStyleSheet(
            f"QProgressBar {{ border: 1px solid {theme.color('separator')}; border-radius: 3px; "
            f"background: transparent; color: {theme.color('muted')}; text-align: center; }} "
            f"QProgressBar::chunk {{ background-color: {theme.color('progress')}; border-radius: 2px; }}")
        self._render_timing()
        # an unsaved run has no run ID to show; its place says so, in red
        self.run_label.setStyleSheet("" if self._save_data or self._run_start is None
                                     else f"color: {theme.color('error')};")

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------

    def add_camera_widget(self, widget):
        """Put the camera button right after the run label, which then stops naming
        the camera. The widget must be a fixed width (see the module docstring)."""
        self._camera_widget = widget
        self._layout.insertWidget(self._layout.indexOf(self.run_label) + 1, widget)
        self._render_run_label()

    def set_state(self, state: str, detail: str = ""):
        """Slot for ``LiveODServer.run_state_signal``."""
        if state not in STATES:
            state = "idle"
        was_active = self._state in ACTIVE_STATES
        self._state = state
        self._detail = detail or ""
        self._stalled = False
        if was_active and state not in ACTIVE_STATES:
            self._run_end = time.time()
        self._render_pill()
        self._render_timing()
        self._emit_title()

    def state(self) -> str:
        return "stalled" if self._stalled else self._state

    def _shown_state(self) -> str:
        """The state the pill names. The server reports an incomplete save as
        "saved" with the detail "INCOMPLETE: <reason>"; it must not look like a
        complete one."""
        if self._state == "saved" and self._detail.startswith("INCOMPLETE"):
            return "incomplete"
        return self.state()

    def start_run(self, run_id: int, expt_class: str = "", camera_key: str = "",
                  save_data: bool = True, n_shots: int = 0):
        self._run_id = int(run_id)
        self._expt_class = expt_class
        self._camera_key = camera_key
        self._run_start = time.time()
        self._run_end = None
        self._last_shot_time = None
        self._shot_periods = []
        self._eta = "--:--"
        self._delta_t = None
        self._shot = 0
        self._n_shots = int(n_shots)
        self._save_data = bool(save_data)
        self._restyle()
        self.progress.setRange(0, max(1, self._n_shots))
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self._render_run_label()
        self._render_timing()
        self._emit_title()

    def show_notice(self, text: str, seconds: float = 8.0):
        """Show ``text`` in place of the run label for ``seconds`` (each call
        shows it again and restarts the time): something a button press did
        that must be seen, not only logged."""
        self._notice = str(text)
        self._notice_timer.start(int(max(0.0, float(seconds)) * 1000))
        self._render_run_label()

    def clear_notice(self):
        self._notice_timer.stop()
        self._notice = ""
        self._restyle()
        self._render_run_label()

    def notice(self) -> str:
        return self._notice

    def set_next_run_id(self, run_id):
        """The id the next saved run will get: shown until the first run starts,
        and in the run label's tooltip after that."""
        self._next_run_id = run_id
        self._render_run_label()

    def set_progress(self, shot: int, n_shots: int):
        self._shot, self._n_shots = int(shot), int(n_shots)
        self.progress.setRange(0, max(1, self._n_shots))
        self.progress.setValue(min(self._shot, self._n_shots))
        self._last_shot_time = time.time()
        if self._stalled:
            self._stalled = False
            self._render_pill()
        self._emit_title()

    def set_timing(self, delta_t: float, eta: str):
        self._delta_t, self._eta = float(delta_t), str(eta)
        if self._shot > 1:                      # the first period includes camera start-up
            self._shot_periods = (self._shot_periods + [self._delta_t])[-5:]
        self._render_timing()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _tick(self):
        if self._state == "running" and self._last_shot_time is not None and self._shot_periods:
            age = time.time() - self._last_shot_time
            limit = max(STALL_MIN_S, STALL_FACTOR * sum(self._shot_periods) / len(self._shot_periods))
            stalled = age > limit and self._shot < self._n_shots
            if stalled or stalled != self._stalled:
                self._stalled = stalled
                self._render_pill(f"No shot for {age:.0f} s" if stalled else "")
        if self._state in ACTIVE_STATES:
            self._render_timing()

    def _render_pill(self, stall_text: str = ""):
        state = self._shown_state()
        text, color = STATES[state]
        self.pill.setText(text)
        self.pill.setToolTip("\n".join(t for t in (stall_text, STATE_TIPS.get(state, ""), self._detail) if t))
        self.pill.setStyleSheet(f"background-color: {color}; color: white;"
                                "padding: 1px 4px; border-radius: 8px;")

    def _render_run_label(self):
        nxt = f"Next run: {self._next_run_id}" if self._next_run_id is not None else "Next run: (unavailable)"
        if self._notice:
            self.run_label.setText(self._notice)
            self.run_label.setToolTip(self._notice)
            self.run_label.setStyleSheet(f"color: {theme.color('error')};")
            return
        if self._run_start is None:
            self.run_label.setText(nxt)
            return
        if not self._save_data:
            parts = ["NOT SAVING"]
        else:
            parts = [str(self._run_id) if self._run_id else "unsaved"]
        parts += [p for p in (self._expt_class, self._camera_key) if p]
        shown = parts if self._camera_widget is None else [p for p in parts if p != self._camera_key]
        self.run_label.setText(" · ".join(shown))
        tip = f"Run {' · '.join(parts)}\n{nxt}"
        if not self._save_data:
            tip = "save_data=False: nothing from this run is written to disk\n" + tip
        self.run_label.setToolTip(tip)

    def _render_timing(self):
        def item(label, value):
            return (f'<span style="color:{theme.color("muted")}">{label}</span>&nbsp;'
                    f'<span style="font-size:12pt; font-weight:bold">{value}</span>')
        delta_t = f"{self._delta_t:.1f}s" if self._delta_t is not None else "–"
        eta = self._eta if self._run_start is not None else "--:--"
        self.timing_label.setText(item("Δt", delta_t) + "&nbsp;&nbsp;&nbsp;" + item("ETA", eta))
        if self._run_start is not None:
            end = self._run_end if self._run_end is not None else time.time()
            self.timing_label.setToolTip(f"Elapsed {_format_duration(end - self._run_start)}")

    def _emit_title(self):
        if self._run_start is None:
            self.title_changed.emit("")
            return
        run = f"Run {self._run_id}" if self._run_id else "unsaved run"
        self.title_changed.emit(f"{run} — {STATES[self._shown_state()][0]} — {self._shot}/{self._n_shots}")
