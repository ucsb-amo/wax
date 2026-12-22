"""Subprocess supervisor for server panels.

Wraps :class:`QProcess` with:

* state machine reported via Qt signals (IDLE -> STARTING -> RUNNING -> STOPPING -> IDLE / CRASHED / FAILED / EXTERNAL)
* graceful stop: ask the server to shut itself down over its own TCP
  protocol (``client.request_shutdown()``), wait a bounded time, then kill
  the process tree
* bounded exponential restart on crash (5 attempts within 60 s, then FAILED)
* external-instance detection through the discovery beacon registry so a
  dashboard never double-starts a server somebody launched from a ``.bat``
  (panel enters EXTERNAL)
* leftovers of a dashboard that crashed or was killed are taken back: each
  server's pid and creation time are kept on disk (:mod:`server_records`), and
  a live one whose dashboard is gone is followed, stopped and restarted like
  one started here.  Only its stdout is lost (the pipe died with its dashboard)
* the shared-data-dir precheck runs on a worker thread so a slow or
  unmapped network share can never freeze the GUI
* always-drained stdout/stderr (a UI that pauses must never block the child)

The supervisor is the only piece of the framework that touches the OS process
table, so all of the "don't leak processes" logic lives here.  The dashboard
window's ``closeEvent`` is the one authoritative shutdown path; there is no
second atexit pass.
"""

from __future__ import annotations

import enum
import logging
import os
import socket
import sys
import threading
import time
from typing import Callable, Iterable, Optional

from PyQt6.QtCore import (
    QObject,
    QProcess,
    QProcessEnvironment,
    QRunnable,
    QThreadPool,
    QTimer,
    pyqtSignal,
)


_LOG = logging.getLogger("waxx.dashboard.supervisor")

_IS_WINDOWS = sys.platform.startswith("win")
# Windows CreateProcess flags.
# CREATE_NEW_PROCESS_GROUP — child gets its own process group so console
# signals aimed at it can never reach the dashboard.
# CREATE_NO_WINDOW — the headless Python child neither inherits nor allocates
# a console.  Without this, QProcess.terminate() posts WM_CLOSE to the shared
# console window, which terminates every process attached to that console —
# including the dashboard itself.
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


# The process-table helpers are shared with the Qt-free supervisor
# (waxx.util.supervise), which runs servers on PCs without a dashboard; these
# names stay importable from here.
from waxx.util.dashboard.exit_codes import EXIT_RESTART  # noqa: E402
from waxx.util.dashboard.exit_codes import (  # noqa: E402
    RESTART_REQUEST_MIN_UPTIME_S as _RESTART_REQUEST_MIN_UPTIME_S)
from waxx.util.supervise import (  # noqa: E402
    install_console_signal_guard,
    kill_pid_tree as _kill_pid_tree,
    kill_pid_trees as _kill_pid_trees,
)
from waxx.util.dashboard import server_records  # noqa: E402


class SupervisorState(enum.Enum):
    IDLE = "IDLE"             # not started, no pending action
    STARTING = "STARTING"     # precheck running or QProcess.start() invoked, not yet RUNNING
    RUNNING = "RUNNING"       # subprocess alive
    STOPPING = "STOPPING"     # shutdown requested, waiting for exit
    CRASHED = "CRASHED"       # exited non-zero; eligible for restart if enabled
    FAILED = "FAILED"         # too many restart attempts in window
    EXTERNAL = "EXTERNAL"     # another instance is already advertising / bound


def _is_port_in_use(host: str, port: int, timeout_s: float = 0.2) -> bool:
    """Return True if a TCP listener is already bound on (host, port)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(timeout_s)
            try:
                return s.connect_ex((host or "127.0.0.1", int(port))) == 0
            except OSError:
                return False
    except Exception:
        return False


#: A beacon older than this is a server that has stopped (they beacon every
#: 0.5 s).  The registry keeps an entry forever once heard, so without an age
#: limit a server this dashboard stopped itself read as EXTERNAL from then on.
_BEACON_FRESH_S = 1.5
#: Beacons heard this soon after our own child exited may still be its last
#: datagram in flight, so they do not count as another instance.
_OWN_EXIT_MARGIN_S = 0.25


def _beacon_seen(server_id: str, heard_after: Optional[float] = None) -> bool:
    """True if a beacon for *server_id* was heard within ``_BEACON_FRESH_S``
    (and after the ``time.monotonic()`` stamp *heard_after*, when given).

    Cache-only lookup: never blocks the GUI thread.  Callers that want a fresh
    answer give the registry time to collect beacons first (they arrive every
    0.5 s) - the dashboard delays autostart for that.
    """
    try:
        from beacon.discovery.client import discover_entries  # noqa: PLC0415
        entry = discover_entries(server_id, max_age=_BEACON_FRESH_S).get(server_id)
    except Exception:
        return False
    if entry is None:
        return False
    return heard_after is None or entry.last_seen > heard_after


class _PrecheckTask(QRunnable):
    """Run the data-dir precheck on a pool thread and report back via *done*."""

    def __init__(self, fn: Callable[[], tuple[bool, str]], done: Callable[[bool, str], None]):
        super().__init__()
        self.setAutoDelete(True)
        self._fn = fn
        self._done = done

    def run(self) -> None:  # noqa: D401 - QRunnable hook
        try:
            ok, msg = self._fn()
        except Exception as exc:  # noqa: BLE001
            ok, msg = False, f"precheck raised {exc!r}"
        self._done(ok, msg)


class ServerSupervisor(QObject):
    """Owns a single supervised subprocess.

    Signals
    -------
    state_changed(SupervisorState)
        Emitted on every state transition.
    log_line(str)
        Emitted once per line of stdout/stderr (including drained even when
        the dashboard's log tail widget is hidden).
    crashed(int)
        Emitted with the exit code when the subprocess crashes.
    """

    state_changed = pyqtSignal(object)  # SupervisorState
    log_line = pyqtSignal(str)
    crashed = pyqtSignal(int)
    # Internal: precheck worker -> main thread.
    _precheck_finished = pyqtSignal(bool, str)

    # Restart-storm guard: at most this many starts within RESTART_WINDOW_S.
    MAX_RESTARTS = 5
    RESTART_WINDOW_S = 60.0
    INITIAL_RESTART_DELAY_S = 0.5
    MAX_RESTART_DELAY_S = 30.0
    # A server's exit with EXIT_RESTART is honoured as its request to be
    # started again only after it ran this long: exit code 3 is also what a
    # C runtime abort(), Qt's qFatal or a platform-plugin failure gives on
    # Windows, which happen at start-up.  Sooner, it is a crash (today's policy).
    # (one value, in exit_codes: the monitor server refuses a restart request
    # until its own uptime is past it)
    RESTART_REQUEST_MIN_UPTIME_S = _RESTART_REQUEST_MIN_UPTIME_S
    # Requested restarts have their own storm guard: more than this many
    # within REQUESTED_RESTART_WINDOW_S -> FAILED.
    MAX_REQUESTED_RESTARTS = 3
    REQUESTED_RESTART_WINDOW_S = 300.0
    # Longest stdout/stderr text held while waiting for its newline; beyond
    # this it is passed on as a line of its own.
    MAX_LINE_CHARS = 64 * 1024
    # While EXTERNAL, look for the other instance this often; once it stops
    # beaconing the supervisor goes back to IDLE so the panel stays truthful.
    EXTERNAL_RECHECK_MS = 2000
    # How often a server taken back is checked for its exit (one started here
    # reports it through its QProcess).
    ADOPTED_POLL_MS = 500

    def __init__(
        self,
        server_id: str,
        cmd: list[str],
        *,
        cwd: Optional[str] = None,
        env_extra: Optional[dict[str, str]] = None,
        graceful_stop_timeout_s: float = 1.5,
        restart_on_crash: bool = False,
        snapshot_host: Optional[str] = None,
        snapshot_port: Optional[int] = None,
        requires_data_dir: bool = True,
        beacon_id: Optional[str] = None,
        label: Optional[str] = None,
        record_dir: Optional[str] = None,
        stop_event: bool = False,
        log_path: Optional[str] = None,
        home_pc: str = "",
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.server_id = server_id
        self.label = label or server_id
        self.cmd = list(cmd)
        self.cwd = cwd
        self.env_extra = dict(env_extra or {})
        self.graceful_stop_timeout_s = float(graceful_stop_timeout_s)
        self.restart_on_crash = bool(restart_on_crash)
        self.snapshot_host = snapshot_host
        self.snapshot_port = snapshot_port
        self.requires_data_dir = bool(requires_data_dir)
        # Discovery beacon id advertised by the server (for EXTERNAL detection).
        self.beacon_id = beacon_id
        # Zero-arg callable that asks the running server to shut itself down
        # over its own protocol; returns truthy on success.  Set by the
        # dashboard once the server's client exists.  ``None`` -> hard kill.
        self.shutdown_request: Optional[Callable[[], bool]] = None
        # Where the running server is recorded, for the next dashboard to take
        # it back if this one dies (None: not recorded, never taken back).
        self.record_dir = record_dir
        # The server attaches to beacon.supervised: it is given a stop event
        # (its shutdown request) and, with log_path, a log file of its own.
        self.stop_event = bool(stop_event)
        self.log_path = log_path
        # The PC this server belongs to, when that is not this one ("": it may
        # run here).  Then it is only watched: never started or restarted here.
        self.home_pc = str(home_pc or "")
        self._stop_event_name: Optional[str] = None
        if self.stop_event:
            self.shutdown_request = self._signal_stop_event
        self._record: Optional[server_records.ServerRecord] = None
        # A server of a dead dashboard that this one took back; its process
        # handle is held, so its pid cannot come to name another process.
        self._adopted = None
        self._adopted_timer = QTimer(self)
        self._adopted_timer.setInterval(self.ADOPTED_POLL_MS)
        self._adopted_timer.timeout.connect(self._poll_adopted)

        self._state = SupervisorState.IDLE
        self._proc: Optional[QProcess] = None
        self._restart_history: list[float] = []
        # restarts the server asked for (EXIT_RESTART), for their own guard
        self._requested_restart_history: list[float] = []
        # time.monotonic() when the current child started (None: not started)
        self._child_started_at: Optional[float] = None
        self._stop_requested = False
        self._restart_pending = False
        self._precheck_in_flight = False
        self._line_buffer: dict[str, str] = {"stdout": "", "stderr": ""}
        self._last_data_dir_fail: Optional[str] = None
        self._restart_suppressed = False
        self._graceful_sent_at: Optional[float] = None
        # time.monotonic() when our own child last exited: its beacons, still
        # in the discovery cache, must not read as another instance.
        self._child_exited_at: Optional[float] = None
        self._external_timer = QTimer(self)
        self._external_timer.setInterval(self.EXTERNAL_RECHECK_MS)
        self._external_timer.timeout.connect(self._recheck_external)
        self._precheck_finished.connect(self._on_precheck_finished)
        if self.home_pc:
            self._external_timer.start()      # see it come up on its own PC

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> SupervisorState:
        return self._state

    def is_alive(self) -> bool:
        if self._adopted is not None:
            return self._adopted.poll() is None
        return self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning

    def is_running(self) -> bool:
        """Alias for :meth:`is_alive` used by the dashboard close dialog."""
        return self.is_alive()

    def pid(self) -> int:
        if self._adopted is not None:
            return self._adopted.pid
        try:
            return int(self._proc.processId()) if self._proc is not None else 0
        except Exception:
            return 0

    def check_external(self) -> bool:
        """Probe for an instance we did not start.

        Checks the discovery beacon registry for a *fresh* ``beacon_id``
        beacon (cache only, non-blocking) and, as a legacy fallback, the
        snapshot port.  If another instance is found the supervisor enters
        EXTERNAL and returns True.
        """
        if self.is_alive():
            return False
        why = self._external_evidence()
        if why:
            _LOG.info("%s: %s, marking EXTERNAL", self.server_id, why)
            self._set_state(SupervisorState.EXTERNAL)
            return True
        return False

    def _external_evidence(self) -> str:
        """Why another instance looks alive ("" if it does not).  No state change."""
        if self.beacon_id:
            heard_after = None
            if self._child_exited_at is not None:
                heard_after = self._child_exited_at + _OWN_EXIT_MARGIN_S
            if _beacon_seen(self.beacon_id, heard_after=heard_after):
                return f"beacon '{self.beacon_id}' already on the subnet"
        if self.snapshot_port and _is_port_in_use(self.snapshot_host or "127.0.0.1", self.snapshot_port):
            return f"port {self.snapshot_host}:{self.snapshot_port} already bound"
        record = self._read_record()
        if record is not None and not record.owner_is_this_process():
            watch = record.watch()
            if watch is not None:
                watch.close()
                if record.owner_alive():
                    return f"pid {record.pid} runs under another dashboard (pid {record.owner_pid})"
        return ""

    def _recheck_external(self) -> None:
        if self.home_pc and self._state in (SupervisorState.IDLE, SupervisorState.CRASHED,
                                            SupervisorState.FAILED):
            self.check_external()
            return
        if self._state != SupervisorState.EXTERNAL:
            if not self.home_pc:
                self._external_timer.stop()
            return
        if not self._external_evidence():
            _LOG.info("%s: the external instance is gone (no beacon for %.1f s), back to IDLE",
                      self.server_id, _BEACON_FRESH_S)
            self._set_state(SupervisorState.IDLE)

    # Backwards-compatible name.
    check_port_external = check_external

    def clear_external(self) -> None:
        """Leave EXTERNAL (e.g. the foreign instance went away) back to IDLE."""
        if self._state == SupervisorState.EXTERNAL:
            self._set_state(SupervisorState.IDLE)

    # ------------------------------------------------------------------
    # Leftovers of a dashboard that is gone
    # ------------------------------------------------------------------

    def _read_record(self):
        if self.record_dir is None:
            return None
        return server_records.read(self.record_dir, self.server_id)

    def take_back(self) -> bool:
        """Take over a server left running by a dashboard that crashed or was
        killed.  True when one was: it is then RUNNING here, untouched.  A
        server whose dashboard is still alive is never taken."""
        if self.is_alive() or self._precheck_in_flight:
            return False
        record = self._read_record()
        if record is None:
            return False
        watch = record.watch()
        if watch is None:
            server_records.remove(self.record_dir, record)    # it ended meanwhile
            return False
        if not record.owner_is_this_process() and record.owner_alive():
            watch.close()
            return False
        _LOG.warning("%s: taking back pid %d, left running by a dashboard that is gone (pid %d)",
                     self.server_id, record.pid, record.owner_pid)
        record.owner_pid = os.getpid()
        record.owner_started = server_records.process_started()
        server_records.write(self.record_dir, record)
        self._release_old_proc()
        self._flush_partial_lines()
        self._record = record
        self._adopted = watch
        self._stop_event_name = record.stop_event
        self._stop_requested = False
        self._graceful_sent_at = None
        self._child_started_at = time.monotonic() - max(0.0, time.time() - record.started)
        self._adopted_timer.start()
        self.log_line.emit(f"[SUP] taken back (pid {record.pid}): left running by a dashboard "
                           f"that is gone; its output goes to "
                           f"{record.log_path or 'nowhere until it is restarted'}")
        self._set_state(SupervisorState.RUNNING)
        return True

    def _poll_adopted(self) -> None:
        """Notice the exit of a server taken back; then as for one of ours."""
        if self._adopted is None:
            self._adopted_timer.stop()
            return
        code = self._adopted.poll()
        if code is None:
            return
        self._adopted_timer.stop()
        self._adopted.close()
        self._adopted = None
        if code > 0x7FFFFFFF:            # an NTSTATUS, as QProcess gives it
            code -= 1 << 32
        self._on_finished(code, QProcess.ExitStatus.NormalExit)

    def _signal_stop_event(self) -> bool:
        from beacon.supervised import signal_stop  # noqa: PLC0415
        return signal_stop(self._stop_event_name)

    def start(self) -> None:
        """Start the supervised subprocess (no-op if already running).

        A server left running by a dashboard that is gone is taken back
        instead (:meth:`take_back`).

        The shared-data-dir precheck runs on a worker thread; the process is
        spawned from the main thread once it passes.  State is STARTING for
        the whole span so the header LED turns yellow immediately.
        """
        if self.is_alive() or self._precheck_in_flight:
            return
        if self._refused_elsewhere():
            return
        if self.take_back():
            return
        if self._state == SupervisorState.EXTERNAL:
            # Re-probe: the external instance may have gone away.
            if self.check_external():
                _LOG.info("%s: refusing to start - another instance is running", self.server_id)
                return
            self._set_state(SupervisorState.IDLE)
        if self._state == SupervisorState.FAILED:
            _LOG.warning(
                "%s: in FAILED state; manual reset required (call reset_and_start())",
                self.server_id,
            )
            return
        if self.check_external():
            return

        self._stop_requested = False
        self._set_state(SupervisorState.STARTING)
        if not self.requires_data_dir:
            self._spawn()
            return
        self._precheck_in_flight = True
        QThreadPool.globalInstance().start(
            _PrecheckTask(self._precheck_data_dir, self._precheck_finished.emit)
        )

    def _refused_elsewhere(self) -> bool:
        """True, with the reason logged, when this server belongs to another PC."""
        if not self.home_pc:
            return False
        _LOG.warning("%s: runs on %s; start or restart it there", self.server_id, self.home_pc)
        return True

    def _precheck_data_dir(self) -> tuple[bool, str]:
        """Worker-thread body: (ok, message).  Never raises."""
        try:
            from waxx.util.dashboard import data_dir_guard  # noqa: PLC0415
        except Exception:
            return True, ""
        if not data_dir_guard.is_configured():
            return True, ""
        status = data_dir_guard.ensure_data_dir(log=_LOG)
        if status.ok:
            return True, ""
        if status.reason == "bat_missing":
            msg = (f"DATA_DIR unreachable; map-network-drives bat not found "
                   f"at {status.bat_path!s} — cannot start")
        elif status.reason == "remap_failed":
            msg = f"DATA_DIR still missing after running {status.bat_path!s} — cannot start"
        elif status.reason == "data_dir_unset":
            msg = "DATA_DIR is not configured — cannot start"
        else:
            msg = f"DATA_DIR unreachable ({status.reason}) — cannot start"
        return False, msg

    def _on_precheck_finished(self, ok: bool, msg: str) -> None:
        self._precheck_in_flight = False
        if self._stop_requested:
            # Stop clicked while the precheck ran.
            self._set_state(SupervisorState.IDLE)
            return
        if ok:
            self._last_data_dir_fail = None
            self._spawn()
            return
        # Throttle identical failure messages so repeated Start clicks don't
        # spam the log; stay IDLE (not FAILED) so a later click retries.
        if self._last_data_dir_fail != msg:
            self._last_data_dir_fail = msg
            _LOG.error("%s: %s", self.server_id, msg)
            try:
                self.log_line.emit(f"[ERR] {msg}")
            except Exception:
                pass
        self._set_state(SupervisorState.IDLE)

    def reset_and_start(self) -> None:
        """Clear failure state and try again from scratch."""
        self._restart_history.clear()
        self._requested_restart_history.clear()
        if self._state in (SupervisorState.FAILED, SupervisorState.CRASHED):
            self._set_state(SupervisorState.IDLE)
        self.start()

    def stop(self, *, blocking: bool = False) -> None:
        """Stop the subprocess: graceful request first, kill after the timeout.

        If *blocking* is True the call waits up to ``graceful_stop_timeout_s``
        for the child to exit before killing it and returning.  Idempotent.
        Termination is scoped strictly to this server's own PID tree; console
        signals are never used because they fan out to every process on the
        dashboard's console.
        """
        self._stop_requested = True
        self._restart_pending = False
        if not self.is_alive():
            if not self._precheck_in_flight:
                self._set_state(SupervisorState.IDLE)
            return
        self._set_state(SupervisorState.STOPPING)
        if not callable(self.shutdown_request):
            # No protocol-level shutdown for this one: nothing to wait for.
            self.force_kill(wait_ms=1000 if blocking else 200)
            return
        self._send_graceful_shutdown()
        if blocking:
            grace_ms = int(self.graceful_stop_timeout_s * 1000)
            if not self.wait_for_finished(grace_ms):
                _LOG.info("%s: graceful shutdown not honored in %d ms, killing",
                          self.server_id, grace_ms)
                self.force_kill(wait_ms=1000)
        else:
            QTimer.singleShot(int(self.graceful_stop_timeout_s * 1000), self._force_kill_if_alive)

    # ------------------------------------------------------------------ #
    # Fast shutdown helpers used by the dashboard close path.
    # ------------------------------------------------------------------ #

    def request_terminate(self) -> None:
        """Ask the child to exit without waiting.  Idempotent.

        Sends the graceful shutdown request (if a client is wired) and marks
        STOPPING.  The caller collects survivors after a grace window and
        kills them in one :func:`_kill_pid_trees` call.
        """
        self._stop_requested = True
        self._restart_pending = False
        if not self.is_alive():
            if not self._precheck_in_flight:
                self._set_state(SupervisorState.IDLE)
            return
        self._set_state(SupervisorState.STOPPING)
        self._send_graceful_shutdown()

    def _send_graceful_shutdown(self) -> None:
        """Fire ``shutdown_request`` on a daemon thread (it does network I/O)."""
        fn = self.shutdown_request
        if not callable(fn) or self._graceful_sent_at is not None:
            return
        self._graceful_sent_at = time.monotonic()

        def _run():
            try:
                ok = bool(fn())
                _LOG.info("%s: graceful shutdown request %s", self.server_id,
                          "accepted" if ok else "not accepted")
            except Exception as exc:  # noqa: BLE001
                _LOG.info("%s: graceful shutdown request failed: %r", self.server_id, exc)

        threading.Thread(target=_run, name=f"shutdown-{self.server_id}", daemon=True).start()

    def force_kill(self, *, wait_ms: int = 500) -> None:
        """Hard-kill the child tree if it's still alive, then wait briefly."""
        if not self.is_alive():
            return
        if not _kill_pid_tree(self.pid()) and self._proc is not None:
            try:
                self._proc.kill()
            except Exception as exc:
                _LOG.error("%s: kill() raised: %r", self.server_id, exc)
        self.wait_for_finished(wait_ms)

    def wait_for_finished(self, timeout_ms: int) -> bool:
        """Wait for the subprocess to exit; ``True`` if it did."""
        if self._adopted is not None:
            deadline = time.monotonic() + max(0, int(timeout_ms)) / 1000
            while self._adopted.poll() is None:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.02)
            self._poll_adopted()
            return True
        if self._proc is None or not self.is_alive():
            return True
        try:
            return bool(self._proc.waitForFinished(int(timeout_ms)))
        except Exception:
            return not self.is_alive()

    def suppress_restart(self) -> None:
        """Disable crash-restart for the remainder of this supervisor's life."""
        self._restart_suppressed = True

    def restart(self) -> None:
        """Stop the subprocess, wait for it to fully exit, then start again.

        Deterministic and synchronous: the blocking stop waits for the
        targeted process tree to die before respawning, so a restart can
        never race a still-running instance or leave two copies contending
        for the same port / COM device.
        """
        if self._refused_elsewhere():
            return
        self._restart_pending = False
        if self.is_alive():
            self.stop(blocking=True)
            self.wait_for_finished(2000)
        self.start()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _spawn(self) -> None:
        self._release_old_proc()
        self._flush_partial_lines()
        proc = QProcess(self)
        if self.cwd:
            proc.setWorkingDirectory(self.cwd)
        env_extra = {**self.env_extra, **self._supervised_env()}
        if env_extra:
            env = QProcessEnvironment.systemEnvironment()
            for k, v in env_extra.items():
                env.insert(k, v)
            proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        if _IS_WINDOWS:
            try:
                def _add_flags(args):  # noqa: ANN001 - Qt callback type
                    args.flags |= _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW
                proc.setCreateProcessArgumentsModifier(_add_flags)
            except Exception as exc:  # pragma: no cover - PyQt API guard
                _LOG.debug("%s: setCreateProcessArgumentsModifier unavailable: %r",
                           self.server_id, exc)
        proc.readyReadStandardOutput.connect(self._drain_stdout)
        proc.readyReadStandardError.connect(self._drain_stderr)
        proc.errorOccurred.connect(self._on_error)
        proc.finished.connect(self._on_finished)
        proc.started.connect(self._on_started)

        self._proc = proc
        self._graceful_sent_at = None
        self._child_started_at = None
        now = time.monotonic()
        # Only starts inside the restart window matter (see _maybe_auto_restart);
        # trimming here keeps a days-long session of manual restarts bounded.
        self._restart_history = [t for t in self._restart_history
                                 if t >= now - self.RESTART_WINDOW_S]
        if getattr(self, "_requested_restart", False):
            # a start the server asked for (EXIT_RESTART) is not a crash restart
            self._requested_restart = False
        else:
            self._restart_history.append(now)

        program = self.cmd[0]
        args = self.cmd[1:]
        _LOG.info("%s: spawning program=%s args=%s cwd=%s",
                  self.server_id, program, args, self.cwd or "<inherited>")
        self._set_state(SupervisorState.STARTING)
        proc.start(program, args)

    def _supervised_env(self) -> dict[str, str]:
        """What beacon.supervised reads: a stop event name, new for each start
        (so a late request can never stop the next server), and a log file."""
        self._stop_event_name = None
        if not self.stop_event:
            return {}
        try:
            from beacon.supervised import LOG_ENV, STOP_EVENT_ENV  # noqa: PLC0415
        except ImportError:                  # an older beacon: it is killed, as before
            return {}
        self._stop_event_name = f"Local\\waxx-stop-{self.server_id}-{os.getpid()}-{time.time_ns()}"
        env = {STOP_EVENT_ENV: self._stop_event_name}
        if self.log_path:
            env[LOG_ENV] = str(self.log_path)
        return env

    def _release_old_proc(self) -> None:
        """Disconnect and schedule deletion of the previous, finished QProcess.

        Each start makes a new QProcess parented to the supervisor; without
        this every restart left the old one (and its pipe buffers) alive
        until the dashboard closed.
        """
        old = self._proc
        if old is None:
            return
        if old.state() != QProcess.ProcessState.NotRunning:
            # Not expected (start() refuses while alive).  Leave a live
            # child's QProcess alone; it stays parented to the supervisor.
            return
        for signal, slot in (
            (old.readyReadStandardOutput, self._drain_stdout),
            (old.readyReadStandardError, self._drain_stderr),
            (old.errorOccurred, self._on_error),
            (old.finished, self._on_finished),
            (old.started, self._on_started),
        ):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._proc = None
        old.deleteLater()

    def _force_kill_if_alive(self) -> None:
        if self.is_alive():
            _LOG.warning("%s: graceful stop timed out, killing", self.server_id)
            self.force_kill(wait_ms=200)

    def _on_started(self) -> None:
        _LOG.info("%s: subprocess started pid=%s", self.server_id, self.pid())
        self._child_started_at = time.monotonic()
        if self.record_dir is not None:
            self._record = server_records.new_record(
                self.server_id, self.pid(), stop_event=self._stop_event_name,
                log_path=str(self.log_path) if self.stop_event and self.log_path else None)
            if self._record is not None:
                server_records.write(self.record_dir, self._record)
        self._set_state(SupervisorState.RUNNING)

    def _on_error(self, err: QProcess.ProcessError) -> None:
        _LOG.error("%s: QProcess errorOccurred: %r", self.server_id, err)
        if err == QProcess.ProcessError.FailedToStart:
            self.log_line.emit(f"[ERR] failed to start: {self.cmd}")
            self._set_state(SupervisorState.CRASHED)

    def _on_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        _LOG.info("%s: subprocess exited code=%d status=%s",
                  self.server_id, exit_code, exit_status.name)
        self._drain_stdout()
        self._drain_stderr()
        self._flush_partial_lines()
        self._graceful_sent_at = None
        self._child_exited_at = time.monotonic()
        if self._record is not None:
            server_records.remove(self.record_dir, self._record)
            self._record = None

        started = self._child_started_at
        uptime = (self._child_exited_at - started) if started is not None else 0.0
        if (exit_status == QProcess.ExitStatus.NormalExit and exit_code == EXIT_RESTART
                and not self._stop_requested):
            if uptime < self.RESTART_REQUEST_MIN_UPTIME_S:
                # too soon to be the server's own request: exit code 3 is also
                # abort() / qFatal / a platform-plugin failure -- a crash
                _LOG.error("%s: exited with code %d after %.1fs (under %.0fs): taken as a "
                           "crash, not a restart request", self.server_id, exit_code, uptime,
                           self.RESTART_REQUEST_MIN_UPTIME_S)
                self.log_line.emit(f"[SUP] exit code {exit_code} after {uptime:.1f} s is too "
                                   f"soon to be a restart request: treated as a crash")
            else:
                self._requested_server_restart(exit_code, uptime)
                return

        # (one assignment: a merge had left an identical duplicate line here)
        crashed = exit_status != QProcess.ExitStatus.NormalExit or exit_code != 0
        if crashed and not self._stop_requested:
            self._set_state(SupervisorState.CRASHED)
            self.crashed.emit(exit_code)
            if self.restart_on_crash:
                self._maybe_auto_restart()
            return

        if self._restart_pending:
            self._restart_pending = False
            self._set_state(SupervisorState.IDLE)
            QTimer.singleShot(200, self.start)
            return

        self._set_state(SupervisorState.IDLE)

    def _requested_server_restart(self, exit_code: int, uptime: float) -> None:
        """The server exited with EXIT_RESTART after RESTART_REQUEST_MIN_UPTIME_S:
        it asked to be started again.  Not a crash -- no CRASHED state, not in
        the crash restart history, restart_on_crash does not apply -- but
        guarded on its own: more than MAX_REQUESTED_RESTARTS within
        REQUESTED_RESTART_WINDOW_S -> FAILED."""
        self._set_state(SupervisorState.IDLE)
        if self._restart_suppressed:
            _LOG.info("%s: exited asking for a restart (code %d); not restarted: shutdown "
                      "in progress", self.server_id, exit_code)
            return
        now = time.monotonic()
        self._requested_restart_history = [
            t for t in self._requested_restart_history
            if t >= now - self.REQUESTED_RESTART_WINDOW_S]
        if len(self._requested_restart_history) >= self.MAX_REQUESTED_RESTARTS:
            _LOG.error("%s: asked for a restart (code %d) more than %d times within %.0fs - "
                       "not started again, state -> FAILED", self.server_id, exit_code,
                       self.MAX_REQUESTED_RESTARTS, self.REQUESTED_RESTART_WINDOW_S)
            self.log_line.emit(f"[SUP] restart requested more than "
                               f"{self.MAX_REQUESTED_RESTARTS} times within "
                               f"{self.REQUESTED_RESTART_WINDOW_S / 60:.0f} min: not started "
                               f"again (FAILED); start it by hand once the cause is known")
            self._set_state(SupervisorState.FAILED)
            return
        self._requested_restart_history.append(now)
        _LOG.warning("%s: exited asking for a restart (code %d, after %.0fs); starting it "
                     "again in %.1fs", self.server_id, exit_code, uptime,
                     self.INITIAL_RESTART_DELAY_S)
        self.log_line.emit(f"[SUP] restart requested by the server (exit code {exit_code}); "
                           f"starting it again")
        self._requested_restart = True
        QTimer.singleShot(int(self.INITIAL_RESTART_DELAY_S * 1000), self.start)

    def _maybe_auto_restart(self) -> None:
        if self._restart_suppressed:
            _LOG.info("%s: auto-restart suppressed (shutdown in progress)", self.server_id)
            return
        cutoff = time.monotonic() - self.RESTART_WINDOW_S
        self._restart_history = [t for t in self._restart_history if t >= cutoff]
        if len(self._restart_history) >= self.MAX_RESTARTS:
            _LOG.error("%s: %d crashes within %.0fs - giving up, state -> FAILED",
                       self.server_id, len(self._restart_history), self.RESTART_WINDOW_S)
            self._set_state(SupervisorState.FAILED)
            return
        delay = min(
            self.INITIAL_RESTART_DELAY_S * (2 ** (len(self._restart_history) - 1)),
            self.MAX_RESTART_DELAY_S,
        )
        _LOG.warning("%s: auto-restart in %.1fs (history=%d)",
                     self.server_id, delay, len(self._restart_history))
        QTimer.singleShot(int(delay * 1000), self.start)

    def _drain_stdout(self) -> None:
        if self._proc is None:
            return
        self._emit_lines("stdout", bytes(self._proc.readAllStandardOutput()))

    def _drain_stderr(self) -> None:
        if self._proc is None:
            return
        self._emit_lines("stderr", bytes(self._proc.readAllStandardError()))

    def _emit_lines(self, stream: str, data: bytes) -> None:
        if not data:
            return
        text = self._line_buffer[stream] + data.decode("utf-8", errors="replace")
        *lines, tail = text.split("\n")
        tag = "ERR" if stream == "stderr" else "OUT"
        for line in lines:
            self.log_line.emit(f"[{tag}] {line.rstrip(chr(13))}")
        # A child that writes without newlines (a progress bar, a binary
        # dump) must not grow the buffer for the rest of the session: pass
        # the text on in MAX_LINE_CHARS pieces, marked as split.
        while len(tail) > self.MAX_LINE_CHARS:
            piece, tail = tail[:self.MAX_LINE_CHARS], tail[self.MAX_LINE_CHARS:]
            self.log_line.emit(f"[{tag}] {piece} [line split: no newline after "
                               f"{self.MAX_LINE_CHARS} characters]")
        self._line_buffer[stream] = tail

    def _flush_partial_lines(self) -> None:
        """Emit what is left of an unterminated last line (child exited / respawn)."""
        for stream, tail in self._line_buffer.items():
            if tail:
                tag = "ERR" if stream == "stderr" else "OUT"
                self.log_line.emit(f"[{tag}] {tail.rstrip(chr(13))}")
            self._line_buffer[stream] = ""

    def _set_state(self, new: SupervisorState) -> None:
        if new == self._state:
            return
        _LOG.debug("%s: state %s -> %s", self.server_id, self._state.name, new.name)
        self._state = new
        if new == SupervisorState.EXTERNAL or self.home_pc:
            self._external_timer.start()
        else:
            self._external_timer.stop()
        self.state_changed.emit(new)


def shutdown_all(supervisors: Iterable["ServerSupervisor"], *, grace_ms: int = 1500) -> list[str]:
    """Stop every supervisor: graceful requests fan out, one collective wait,
    then a single ``taskkill`` for the survivors.

    Returns the ids that had to be hard-killed.  Used by the dashboard close
    path; bounded to about ``grace_ms`` plus one taskkill regardless of how
    many servers there are.
    """
    sups = [s for s in supervisors if s is not None]
    for sup in sups:
        try:
            sup.suppress_restart()
            sup.request_terminate()
        except Exception:
            _LOG.exception("request_terminate() failed for id=%s", getattr(sup, "server_id", "?"))

    # Supervisors without a protocol-level shutdown cannot exit on request;
    # kill their trees right away instead of making everyone wait the grace
    # window for nothing.
    immediate = [s for s in sups if s.is_alive() and not callable(s.shutdown_request)]
    if immediate:
        if not _kill_pid_trees([s.pid() for s in immediate]):
            for s in immediate:
                s.force_kill(wait_ms=200)

    from PyQt6.QtCore import QDeadlineTimer  # noqa: PLC0415
    deadline = QDeadlineTimer(int(grace_ms))
    for sup in sups:
        if sup in immediate:
            continue
        remaining = deadline.remainingTime()
        if remaining <= 0:
            break
        try:
            sup.wait_for_finished(remaining)
        except Exception:
            pass

    survivors = [s for s in sups if s.is_alive()]
    killed: list[str] = []
    if survivors:
        pids = [s.pid() for s in survivors]
        _LOG.warning("hard-killing %d server(s) that did not exit in %d ms: %s",
                     len(survivors), grace_ms, [s.server_id for s in survivors])
        if not _kill_pid_trees(pids):
            for s in survivors:
                s.force_kill(wait_ms=200)
        for s in survivors:
            try:
                s.wait_for_finished(300)
            except Exception:
                pass
            killed.append(s.server_id)
    return killed


__all__ = ["ServerSupervisor", "SupervisorState", "shutdown_all",
           "install_console_signal_guard"]
