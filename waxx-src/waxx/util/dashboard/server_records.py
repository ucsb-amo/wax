"""Which servers a dashboard on this PC has running, kept on disk.

A dashboard that crashes or is killed leaves its servers running, and the next
one knows nothing of them.  Each :class:`~waxx.util.dashboard.server_supervisor.
ServerSupervisor` with a ``record_dir`` writes ``<record_dir>/<server_id>.json``
when its server starts and removes it when the server ends; a new dashboard
reads it to take such a server back.

A process is named by its pid *and* its creation time, never by the pid alone:
Windows gives a pid to a new process once the old one is gone.  The same holds
for the dashboard that owns the server.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from waxx.util.device_state.detached import ProcessWatch, process_started

_LOG = logging.getLogger("waxx.dashboard.supervisor")


@dataclass
class ServerRecord:
    server_id: str
    pid: int
    started: float                      # the server's creation time (epoch s)
    owner_pid: int                      # the dashboard it belongs to
    owner_started: Optional[float]
    stop_event: Optional[str] = None    # beacon.supervised stop event, if any
    log_path: Optional[str] = None

    def owner_is_this_process(self) -> bool:
        return self.owner_pid == os.getpid()

    def owner_alive(self) -> bool:
        watch = ProcessWatch.adopt(self.owner_pid, self.owner_started)
        if watch is None:
            return False
        watch.close()
        return True

    def watch(self) -> Optional[ProcessWatch]:
        """The server's process, held open; None unless it is alive and is
        provably the one recorded (a pid that cannot be checked is not taken)."""
        watch = ProcessWatch.adopt(self.pid, self.started)
        if watch is not None and watch.started is None:
            watch.close()
            return None
        return watch


def _path(record_dir, server_id: str) -> Path:
    return Path(record_dir) / (re.sub(r"[^\w.-]", "_", server_id) + ".json")


def new_record(server_id: str, pid: int, *, stop_event=None, log_path=None
               ) -> Optional[ServerRecord]:
    """A record of the live process *pid*, owned by this process; None when
    its creation time cannot be read."""
    started = process_started(pid)
    if started is None:
        return None
    return ServerRecord(server_id=server_id, pid=int(pid), started=started,
                        owner_pid=os.getpid(), owner_started=process_started(),
                        stop_event=stop_event, log_path=log_path)


def write(record_dir, record: ServerRecord) -> bool:
    path = _path(record_dir, record.server_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(asdict(record), indent=1), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError as exc:
        _LOG.warning("%s: could not write %s: %s", record.server_id, path, exc)
        return False


def read(record_dir, server_id: str) -> Optional[ServerRecord]:
    """The record of *server_id*; None when there is none or it is unreadable."""
    try:
        data = json.loads(_path(record_dir, server_id).read_text(encoding="utf-8"))
        known = {k: data[k] for k in ServerRecord.__dataclass_fields__ if k in data}
        record = ServerRecord(**known)
        record.pid, record.started = int(record.pid), float(record.started)
        record.owner_pid = int(record.owner_pid)
        return record
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 - a damaged file is no record
        _LOG.warning("%s: ignoring its unreadable server record: %r", server_id, exc)
        return None


def remove(record_dir, record: ServerRecord) -> None:
    """Remove *record*, unless the file now names another process."""
    current = read(record_dir, record.server_id)
    if current is None or (current.pid, current.started) != (record.pid, record.started):
        return
    try:
        _path(record_dir, record.server_id).unlink()
    except OSError:
        pass


__all__ = ["ServerRecord", "new_record", "write", "read", "remove"]
