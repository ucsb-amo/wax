"""The strip above every tab of the Device Control GUI.

It answers "is anything dangerous on, can I trust what the tabs show, and can
I act right now?" without opening the Composite tab:

* banners -- the tabs may not match the hardware (with Run <reset experiment>
  and Trust state; not while a run has the machine, whose end state settles
  it), a run started that the queue is not watching (with Unlock), the
  interlock has tripped, the hardware is busy playing out a ramp, a watchdog
  is about to act;
* hazard chips -- one per device that says it is dangerous to leave on (a
  coil at current), with how long this GUI has seen it so; a click shows the
  card;
* Make safe -- opens :class:`MakeSafeDialog`, which lists each hazardous
  device's safe op with its values and sends the ticked ones.

Whether live control applies edits at all is not a banner: it is
:class:`MonitorNotice`, one short line beside the status pill in the status
row, which also names a run in progress.

It only displays what it is given (``set_*``) and emits requests; the host
GUI does the talking.
"""

from __future__ import annotations

import time

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QPushButton,
    QVBoxLayout, QWidget,
)

from waxx.util.device_state.ready_bit import STATES  # (comm_server's; no discovery import)
from waxx.util.dashboard import theme
from waxx.util.dashboard.whats_this import set_help
from waxx.util.guis.card_layout import FlowLayout

HAZARD = "#ff5252"
WARN_TEXT = "#f0c14b"
ERR_TEXT = "#ff6b6b"
INFO_TEXT = "#8cc4ff"

_BANNER_COLORS = {
    "error": ("#4a1c1c", ERR_TEXT),
    "warn": ("#46391a", WARN_TEXT),
    "info": ("#1d3247", INFO_TEXT),
}

#: What :class:`MonitorNotice` says -- short on purpose; the reason in full is
#: its tooltip.
NOTICE_UNREACHABLE = "Monitor server unreachable: edits do not reach the hardware"
NOTICE_INTERRUPTED = "A run took over: edits are not applied until live control is started"
NOTICE_NOT_RUNNING = "Edits are not applied until live control is started"
#: The button that lifts a run's block on the controls.
UNLOCK_TEXT = "Run is dead, unlock controls…"


def run_in_use(run_queue: dict | None = None, live_od: dict | None = None,
               pending: dict | None = None) -> str:
    """The run the queue, liveOD or an announcement shows using the machine, in
    words; "" for none.  The queue's job comes first: the queue watches its
    process, so that one is alive.  An announcement alone proves only that a
    run started and has not ended (it may have died; the server cannot see a
    run take the core while the monitor is already stopped)."""
    current = (run_queue or {}).get("current")
    if isinstance(current, dict):
        name = f" ({current['label']})" if current.get("label") else ""
        if current.get("run_id"):
            return f"Run {current['run_id']}{name} in progress"
        return f"Job {current.get('id')}{name} starting"
    live_od = live_od or {}
    if live_od.get("run_in_progress"):
        return (f"Run {live_od.get('run_id')} ({live_od.get('expt_name') or 'experiment'}) "
                "in progress")
    if isinstance(pending, dict):
        return (f"Run {pending.get('run_id')} ({pending.get('expt') or 'experiment'}) "
                "started and has not ended")
    return ""


def live_control_text(state_name: str, sub_state: str = "", run: str = "",
                      reachable: bool = True) -> tuple[str, str]:
    """``(sentence, level)`` for live control, the monitor experiment.  Level:
    "on" ready, "run" a run has the machine (normal, never an alarm),
    "partial" starting or off, "hazard" no answer.  ``run``: :func:`run_in_use`."""
    if not reachable:
        return "Monitor server not answering", "hazard"
    if state_name == "READY":
        return (f"Live control on hold: {run}", "run") if run else ("Live control ready", "on")
    if state_name == "LOADING":
        return "Live control starting…", "partial"
    if run:
        return f"Live control paused: {run}", "run"
    if sub_state == "interrupted_by_run":
        return "Live control off: a run took over", "partial"
    return "Live control off", "partial"


def _fmt_s(seconds) -> str:
    if seconds is None:
        return ""
    seconds = max(int(round(float(seconds))), 0)
    if seconds < 60:
        return f"{seconds} s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m} min" if m >= 5 else f"{m}:{s:02d}"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def reset_title(reset: dict | None) -> str:
    """What buttons call the monitor server's reset experiment: the title its
    docstring opens with (the text before the first ':', e.g. "MOT Observe"),
    else its file name."""
    reset = reset or {}
    head = str(reset.get("about") or "").split("\n", 1)[0]
    title, colon, _ = head.partition(":")
    if colon and 0 < len(title.strip()) <= 30:
        return title.strip()
    return str(reset.get("expt") or "reset experiment").replace("_", " ")


class _Banner(QFrame):
    def __init__(self, key: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("summary_banner")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 4, 6, 4)
        row.setSpacing(8)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.label, 1)
        # alt_button sits left of button (the trust banner: Run MOT Observe,
        # Trust state…).
        self.alt_button = QPushButton("")
        self.button = QPushButton("")
        for b in (self.alt_button, self.button):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.hide()
            row.addWidget(b)
        self._level = ""

    def show_text(self, level: str, text: str, button: str = "", alt_button: str = "") -> None:
        if level != self._level:
            self._level = level
            bg, fg = _BANNER_COLORS[level]
            self.setStyleSheet(f"QFrame#summary_banner {{ background: {bg};"
                               f" border: 1px solid {fg}; border-left: 4px solid {fg};"
                               f" border-radius: 5px; }}"
                               f"QLabel {{ color: {fg}; font-size: 12px; }}"
                               f"QPushButton {{ color: {fg}; background: transparent;"
                               f" border: 1px solid {fg}; border-radius: 10px; padding: 2px 10px; }}"
                               f"QPushButton:hover {{ background: {theme.BG_BUTTON_HOVER}; }}")
        self.label.setText(text)
        self.button.setText(button)
        self.button.setVisible(bool(button))
        self.alt_button.setText(alt_button)
        self.alt_button.setVisible(bool(alt_button))
        self.show()


class MonitorNotice(QFrame):
    """The monitor's state in one short line, for the status row beside the
    status pill: shown only while edits are not applied (the server
    unreachable, the monitor interrupted by a run or not running), with Start
    while the monitor can be started.  Hidden while it runs or starts, and
    while a run has the machine (the status row says so)."""

    start_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        set_help(self,
            "This notice appears when your changes are not reaching the hardware, and says "
            "why. \"Start\" turns live control on. If a run may be using the machine it asks "
            "first, because starting would cut that run off.",
            title="Start (in the notice beside the pill)",
            colors="Red: the Monitor server does not answer. Blue: a run took over. Amber: "
                   "live control is off.")
        self.setObjectName("monitor_notice")
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 1, 3, 1)
        row.setSpacing(6)
        self.label = QLabel("")
        row.addWidget(self.label)
        self.button = QPushButton("Start")
        self.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.button.setToolTip("Start live control (the monitor experiment).")
        self.button.clicked.connect(self.start_requested.emit)
        row.addWidget(self.button)
        self.level = ""
        self.hide()

    def set_monitor(self, state, reachable: bool, sub_state: str = "",
                    reason: str = "", run_active: bool = False) -> None:
        if not reachable:
            level, text, start = "error", NOTICE_UNREACHABLE, False
            reason = reason or "Click the status to retry now."
        elif state == STATES.NOT_READY and not run_active:
            start = True
            if sub_state == "interrupted_by_run":
                level, text = "info", NOTICE_INTERRUPTED
            else:
                level, text = "warn", NOTICE_NOT_RUNNING
        else:
            self.level = ""
            self.hide()
            return
        if level != self.level:
            self.level = level
            bg, fg = _BANNER_COLORS[level]
            self.setStyleSheet(f"QFrame#monitor_notice {{ background: {bg};"
                               f" border: 1px solid {fg}; border-radius: 5px; }}"
                               f"QLabel {{ color: {fg}; font-size: 12px; }}"
                               f"QPushButton {{ color: {fg}; background: transparent;"
                               f" border: 1px solid {fg}; border-radius: 9px; padding: 1px 10px; }}"
                               f"QPushButton:hover {{ background: {theme.BG_BUTTON_HOVER}; }}"
                               f"QPushButton:disabled {{ color: {theme.FG_DISABLED};"
                               f" border-color: {theme.FG_DISABLED}; }}")
        self.label.setText(text)
        self.label.setToolTip(reason)
        self.button.setVisible(start)
        self.show()

    def set_start_enabled(self, enabled: bool) -> None:
        self.button.setEnabled(enabled)


class SummaryStrip(QWidget):
    make_safe_requested = pyqtSignal()
    trust_requested = pyqtSignal()
    reset_requested = pyqtSignal()
    show_device_requested = pyqtSignal(str)
    clear_fence_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        self.banners: dict[str, _Banner] = {}
        for key in ("trust", "run", "interlock", "watchdog", "busy"):
            banner = _Banner(key)
            banner.hide()
            self.banners[key] = banner
            box.addWidget(banner)
        self.banners["trust"].button.clicked.connect(self.trust_requested.emit)
        set_help(self.banners["trust"],
            "The values on screen may be wrong, for example after a run stopped early. \"Run "
            "MOT Observe\" fixes this by setting the real hardware to atom-trapping settings, "
            "coil on. \"Trust state…\" changes no hardware: it only declares the values "
            "correct.",
            title="The tabs may not match the hardware.",
            colors="Red: the values may be wrong. Amber: \"Run MOT Observe\" is running.")
        self.banners["trust"].alt_button.clicked.connect(self.reset_requested.emit)
        self.banners["trust"].alt_button.setToolTip(
            "Run the monitor server's reset experiment: it sets the hardware itself, and "
            "its end state marks the state trusted.")
        self.banners["run"].button.clicked.connect(self.clear_fence_requested.emit)
        set_help(self.banners["run"],
            "A run started but never said it ended, so the controls stay locked. Click only if "
            "you are sure that run is dead. If it is still going, anything you send can "
            "disturb it.",
            title="Run is dead, unlock controls…")

        self.hazard_row = QFrame()
        set_help(self.hazard_row,
            "The red strip lists devices that should not be left as they are, such as a coil "
            "carrying current. \"Make safe…\" lets you tick which ones to put in a safe state. "
            "That changes the real hardware.",
            title="Make safe…",
            colors="Red strip: something is unsafe to leave like this.")
        self.hazard_row.setObjectName("hazard_row")
        self.hazard_row.setStyleSheet(f"QFrame#hazard_row {{ background: #3a1818;"
                                      f" border: 1px solid {HAZARD}; border-radius: 5px; }}")
        row = QHBoxLayout(self.hazard_row)
        row.setContentsMargins(8, 3, 6, 3)
        row.setSpacing(6)
        title = QLabel("⚠")
        title.setToolTip("Devices that say they are dangerous to leave like this.")
        title.setStyleSheet(f"color: {HAZARD}; font-weight: 700;")
        row.addWidget(title)
        self._chips_host = QWidget()
        self._chips = FlowLayout(self._chips_host, hspacing=6, vspacing=4)
        row.addWidget(self._chips_host, 1)
        self.make_safe_button = QPushButton("Make safe…")
        self.make_safe_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.make_safe_button.setStyleSheet(
            f"QPushButton {{ color: white; background: #b71c1c; border: 1px solid {HAZARD};"
            f" border-radius: 11px; padding: 3px 12px; font-weight: 700; }}"
            f"QPushButton:hover {{ background: #d32f2f; }}"
            f"QPushButton:disabled {{ background: #5a2a2a; color: #b08080; }}")
        self.make_safe_button.setToolTip("Choose which hazardous devices to switch to their "
                                         "safe state (each card's safe op).")
        self.make_safe_button.clicked.connect(self.make_safe_requested.emit)
        row.addWidget(self.make_safe_button)
        box.addWidget(self.hazard_row)
        self.hazard_row.hide()
        self._chip_buttons: list[QPushButton] = []
        self._hazard_key = None

    # -- inputs -------------------------------------------------------------------

    def set_trust(self, trust: dict | None, reset: dict | None = None,
                  run_active: bool = False) -> None:
        """*reset* is the monitor server's reset experiment (``None``: it has
        none, and there is no Reset button).  *run_active*: a run has the
        machine, and its end state settles this: nothing is shown."""
        b = self.banners["trust"]
        state = (reset or {}).get("state")
        if not (trust and trust.get("trusted") is False) or (run_active and state != "running"):
            b.hide()
            return
        # Why it is untrusted, and a failed reset's output, go in the tooltip.
        tip = ["Untrusted since: " + str(trust.get("reason", ""))]
        title = reset_title(reset)
        if state == "running":
            who = "@".join(p for p in (reset.get("operator"), reset.get("client")) if p)
            started = reset.get("started")
            elapsed = "" if started is None else _fmt_s(time.time() - started)
            detail = ", ".join(p for p in (who, elapsed) if p)
            b.show_text("warn", f"The tabs may not match the hardware: running {title}"
                        + (f" ({detail})" if detail else "") + "…")
            b.label.setToolTip(tip[0])
            return
        text = "The tabs may not match the hardware."
        if state == "failed":
            text += f" Last {title} failed."
            tip.append(str(reset.get("text") or ""))
            if reset.get("tail"):
                tip.append("Last lines of its output:\n" + "\n".join(reset["tail"]))
        b.show_text("error", text, "Trust state…", f"Run {title}" if reset else "")
        b.label.setToolTip("\n\n".join(tip))

    def set_run(self, pending: dict | None, run_queue: dict | None = None) -> None:
        """A run that started (announced itself) and has not ended blocks the
        controls.  Shown, with Unlock, only while the queue has no job in its
        slot: the queue watches its job's process, so that run is alive and
        unlocking would be wrong (the status row names it).  Any other such
        run may be dead: one that died early still looks "in progress" to
        liveOD, which is told nothing either."""
        b = self.banners["run"]
        if isinstance(pending, dict) and not (run_queue or {}).get("current"):
            b.show_text("info", run_in_use(pending=pending) + ": controls stay blocked until "
                                "it ends.", UNLOCK_TEXT if pending.get("token") else "")
        else:
            b.hide()

    def set_interlock(self, state: str | None, magnets_enabled) -> None:
        b = self.banners["interlock"]
        if state is None or state == "ok":
            if magnets_enabled is False:
                b.show_text("warn", "Interlock ok, but the magnets are DISABLED at the relay.")
            else:
                b.hide()
        elif state == "tripped":
            b.show_text("error", "INTERLOCK TRIPPED -- the magnets are disabled. Coil ops "
                                 "cannot drive current until it is reset (Interlock panel).")
        else:
            b.show_text("warn", f"Interlock state: {state}.")

    def set_busy(self, seconds: float) -> None:
        b = self.banners["busy"]
        if seconds and seconds > 0.5:
            b.show_text("info", f"Hardware busy for ~{seconds:.0f} s (a ramp is playing out); "
                                "ops sent now wait for it.")
        else:
            b.hide()

    def set_watchdog_warnings(self, warnings: list[str]) -> None:
        b = self.banners["watchdog"]
        if warnings:
            b.show_text("error", " · ".join(warnings) +
                        " (Composite tab: Keep on, or turn it off)")
        else:
            b.hide()

    def set_hazards(self, hazards: list[dict]) -> None:
        key = tuple((h["key"], h["text"], int((h.get("seen_s") or 0) // 60),
                     bool(h.get("max_on_s") and (h.get("seen_s") or 0) > h["max_on_s"]))
                    for h in hazards)
        if key == self._hazard_key:
            return
        self._hazard_key = key
        for b in self._chip_buttons:
            self._chips.removeWidget(b)
            b.deleteLater()
        self._chip_buttons = []
        for h in hazards:
            seen = h.get("seen_s")
            over = h.get("max_on_s") and seen is not None and seen > h["max_on_s"]
            text = f"{h['title']}: {h['text']}"
            if seen is not None and seen >= 60:
                text += f" · {_fmt_s(seen)}"
            chip = QPushButton(text)
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            chip.setToolTip("Seen hazardous by this GUI for " + (_fmt_s(seen) or "a moment") +
                            (f" -- longer than its {_fmt_s(h['max_on_s'])} limit" if over else "")
                            + ". Click to show its card.")
            color = WARN_TEXT if over else "white"
            chip.setStyleSheet(f"QPushButton {{ color: {color}; background: #5c1f1f;"
                               f" border: 1px solid {HAZARD}; border-radius: 10px;"
                               f" padding: 2px 10px; font-weight: 600; }}"
                               f"QPushButton:hover {{ background: #7a2626; }}")
            chip.clicked.connect(lambda _=False, k=h["key"]: self.show_device_requested.emit(k))
            self._chips.addWidget(chip)
            self._chip_buttons.append(chip)
        self.hazard_row.setVisible(bool(hazards))

    def set_make_safe_enabled(self, enabled: bool, why: str = "") -> None:
        self.make_safe_button.setEnabled(enabled)
        self.make_safe_button.setToolTip(why or "Choose which hazardous devices to switch to "
                                               "their safe state (each card's safe op).")


class MakeSafeDialog(QDialog):
    """Tick the devices to make safe; each line says exactly what will be
    sent."""

    def __init__(self, plans: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Make safe")
        box = QVBoxLayout(self)
        intro = QLabel("Each ticked device gets its safe op, in this order:")
        intro.setWordWrap(True)
        box.addWidget(intro)
        self.checks: dict[str, QCheckBox] = {}
        for plan in plans:
            check = QCheckBox(f"{plan['title']} ({plan['text']}): {plan['action']}")
            check.setChecked(plan.get("action_ok", True))
            check.setEnabled(plan.get("action_ok", True))
            if not plan.get("action_ok", True):
                check.setText(check.text() + " -- no safe op defined")
            box.addWidget(check)
            self.checks[plan["key"]] = check
        buttons = QDialogButtonBox()
        self.go = buttons.addButton("Make safe", QDialogButtonBox.ButtonRole.AcceptRole)
        self.go.setStyleSheet(f"color: {ERR_TEXT}; font-weight: 700;")
        buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

    def selected(self) -> list[str]:
        return [k for k, c in self.checks.items() if c.isChecked() and c.isEnabled()]
