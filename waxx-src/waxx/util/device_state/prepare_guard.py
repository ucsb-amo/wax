"""Keeps a warm-launched process off the lab until the run queue's GO.

A warm process runs ``prepare()`` while ANOTHER run holds the machine.  The
framework's own steps wait for GO (``Expt.claim``, the gated core), but an
experiment file may talk to an instrument directly: on 2026-12-23 a
``prepare()`` switched a generator's modulation on during someone else's run.
Such code cannot be recognised by name (``job_source.cold_reason``), so it is
stopped when it acts.

:func:`arm` (called by ``queue_gate`` at its import in a warm process, before
the experiment's ``prepare``) refuses, until :func:`disarm` (GO):

* a network connection or datagram, and data sent on an open connection
  (``socket``, ``zmq``);
* opening a serial port (pyserial) or loading a VISA / DAQ / USB library;
* starting another program or a Python child process (multiprocessing), except
  the ``git`` calls the ``spcm`` package makes while it is being imported;
* writing, renaming or deleting a file under the queue's folders or on a
  network drive, and listing a folder on a network drive (a ``prepare`` that
  looks for the latest run would miss the one still running);

unless a :func:`trusted` function is on the call stack: the framework's own
start-up, reviewed to change nothing in the lab.

A refusal happens BEFORE the act, raises ``SystemExit(EXIT_WARM_UNSAFE)`` and
is remembered: a ``prepare`` that swallows it still never gets GO
(:func:`check`, called by ``queue_gate.ensure_go``).  The queue makes a job
whose warm process exits that way cold, and runs it in full once the machine
is free.  Nothing is claimed, so nothing has to be undone.

Not seen: a driver DLL that talks to its hardware by itself, a module that ran
before waxx was imported, HDF5 files opened by h5py.  An experiment using
those sets ``warm_launch = False`` or is submitted ``--cold``.

Machine-agnostic; does nothing in a process that was not warm-launched.
"""

from __future__ import annotations

import os
import sys
import threading

#: The exit code of a warm process stopped here (not 78, "stood down": that one
#: would be warmed again; any other code makes the job cold).
EXIT_WARM_UNSAFE = 79
#: Importing one of these outside trusted code means an instrument is meant
#: (libraries that reach it through a driver DLL; vxi11 uses plain sockets,
#: which are caught when it connects).
DENY_MODULES = ("pyvisa", "nidaqmx", "usb", "ftd2xx", "pylablib")

#: The ways a process is started (multiprocessing: ``_winapi.CreateProcess``, see _audit).
_START_EVENTS = ("subprocess.Popen", "os.system", "os.startfile", "os.startfile/2",
                 "os.spawn", "os.exec")
#: The git commands spcm names its own version with; all of them only read.
_SPCM_GIT = ("rev-parse", "describe", "rev-list", "show", "branch")

_state = {"armed": False, "hook": False, "why": "", "in_queue_folders": None, "is_network": None,
          "popen": None}
_trusted: set = set()
_undo: list = []
_busy = threading.local()


def trusted(fn):
    """Mark ``fn`` as start-up code that may use the network before GO
    (decorator; returns ``fn`` itself)."""
    _trusted.add(fn.__code__)
    return fn


def _on_trusted_path() -> bool:
    f = sys._getframe(1)
    while f is not None:
        code = f.f_code
        if code in _trusted:
            return True
        if code.co_name == "_write_to_self" and "asyncio" in code.co_filename:
            return True                               # an event loop waking itself
        if (code.co_name == "_query_server"
                and code.co_filename.replace("\\", "/").endswith("beacon/camera/directory.py")):
            return True                               # lists the cameras (HELLO, LIST_CAMERAS: reads only)
        f = f.f_back
    return False


def _spcm_names_its_version(command) -> bool:
    """``command`` is one of spcm's own read-only git calls, made by its
    ``_version.run_command`` while ``spcm/__init__.py`` is being executed."""
    words = command.split() if isinstance(command, str) else [str(w) for w in command or ()]
    if len(words) < 2 or words[0] not in ("git", "git.cmd", "git.exe") or words[1] not in _SPCM_GIT:
        return False
    package, version = sys.modules.get("spcm"), sys.modules.get("spcm._version")
    runner = getattr(getattr(version, "run_command", None), "__code__", None)
    if package is None or runner is None:
        return False
    ran, importing, f = False, False, sys._getframe(1)
    while f is not None:
        ran = ran or f.f_code is runner
        importing = importing or (f.f_code.co_name == "<module>"
                                  and f.f_globals is vars(package))
        f = f.f_back
    return ran and importing


def _refuse(what: str) -> None:
    if not _state["armed"] or _on_trusted_path():
        return
    if not _state["why"]:
        _state["why"] = what
    print(f"[queue] stopped before GO: this experiment {what} while another run may hold the "
          "machine. It will run cold instead.", flush=True)
    raise SystemExit(EXIT_WARM_UNSAFE)


def check() -> None:
    """Stop the process if something was refused, even if it was swallowed."""
    if _state["armed"] and _state["why"]:
        print(f"[queue] no GO for this process: it {_state['why']} before GO.", flush=True)
        raise SystemExit(EXIT_WARM_UNSAFE)


def why() -> str:
    return _state["why"]


def _path_event(event: str, args) -> None:
    path = args[0]
    if path is None or isinstance(path, int):
        return
    if event == "open":
        mode, flags = args[1], args[2]
        if isinstance(mode, str):
            if not any(c in mode for c in "wax+"):
                return
        elif not (isinstance(flags, int)
                  and flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT)):
            return
    p = os.path.normcase(os.path.abspath(os.fsdecode(path)))
    if event in ("os.listdir", "os.scandir"):
        if _state["is_network"](p):
            _refuse(f"listed {p}")
        return
    if "__pycache__" in p or p.endswith(".pyc"):
        return
    if _state["is_network"](p) or _state["in_queue_folders"](p):
        _refuse(f"changed the file {p}")


_PATH_EVENTS = ("open", "os.remove", "os.rename", "os.listdir", "os.scandir", "os.mkdir",
                "os.rmdir", "os.truncate")
#: Events whose SECOND argument is a file made or replaced (os.replace raises os.rename).
_TARGET_EVENTS = ("os.rename", "os.link", "os.symlink", "shutil.copyfile", "shutil.move",
                  "_winapi.CopyFile2")


def _audit(event, args) -> None:
    if not _state["armed"] or getattr(_busy, "on", False):
        return
    _busy.on = True
    try:
        if event in _PATH_EVENTS:
            _path_event(event, args)
            if event in _TARGET_EVENTS:
                _path_event(event, args[1:])
        elif event in _TARGET_EVENTS:
            _path_event(event, args[1:])
        elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            _refuse(f"used the network ({event[7:]} {args[1] if len(args) > 1 else ''})")
        elif event in _START_EVENTS:
            command = args[1] if event in ("subprocess.Popen", "os.spawn") else args[0]
            if not _spcm_names_its_version(command):
                _refuse(f"started a program ({str(command)[:80]})")
        elif event == "_winapi.CreateProcess":
            # Python 3.13 garbles this event's text. From subprocess it follows the
            # subprocess.Popen event judged above; anyone else (multiprocessing) is refused.
            if sys._getframe(1).f_code is not _state["popen"]:
                _refuse("started a program (a Python child process)")
        elif event == "import":
            if str(args[0]).split(".")[0] in DENY_MODULES:
                _refuse(f"loaded the instrument library {args[0]}")
        elif event == "ctypes.dlopen":
            if "visa" in os.path.basename(str(args[0])).lower():
                _refuse(f"loaded the instrument library {args[0]}")
    finally:
        _busy.on = False


def _wrap(cls, name: str, what: str) -> None:
    """``cls.name`` refuses before GO; :func:`disarm` puts the original back."""
    original = getattr(cls, name)
    own = name in vars(cls)

    def guarded(self, *args, **kwargs):
        _refuse(what)
        return original(self, *args, **kwargs)

    guarded.__name__ = name
    setattr(cls, name, guarded)
    _undo.append((cls, name, original if own else None))


def arm(in_queue_folders, is_network) -> None:
    """Start refusing.  ``in_queue_folders(path)`` / ``is_network(path)``: the
    path tests of ``queue_gate``."""
    if _state["armed"]:
        return
    import ctypes  # noqa: F401,PLC0415  (is_network uses it: loaded outside the hook)
    import socket  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    _state.update(in_queue_folders=in_queue_folders, is_network=is_network, why="",
                  popen=subprocess.Popen._execute_child.__code__)
    pair = getattr(socket.socketpair, "__code__", None)
    if pair is not None:
        _trusted.add(pair)                            # Windows: a pipe made of two local sockets
    for name in ("send", "sendall"):                  # these two raise no audit event
        _wrap(socket.socket, name, "sent data on a network connection")
    try:
        import zmq  # noqa: PLC0415
        for name in ("connect", "send"):              # libzmq's own sockets: no audit event
            _wrap(zmq.Socket, name, f"used the network (zmq {name})")
    except ImportError:
        pass
    try:
        import serial  # noqa: PLC0415
        _wrap(serial.Serial, "open", "opened a serial port")
    except ImportError:
        pass
    if not _state["hook"]:
        sys.addaudithook(_audit)                      # it cannot be removed, only told to pass
        _state["hook"] = True
    _state["armed"] = True


def disarm() -> None:
    """GO: everything is allowed again."""
    _state["armed"] = False
    while _undo:
        cls, name, original = _undo.pop()
        if original is None:
            delattr(cls, name)
        else:
            setattr(cls, name, original)
