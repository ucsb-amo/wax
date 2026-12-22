"""The status bar's lab-network reading: "Lab network: 12 of 118 MB/s (10%)".

It is this PC's own link to the lab network: everything it sends and receives
(cameras, files, runs), read from the network card's counters every
``SAMPLE_S`` seconds -- no network traffic and ~4 ms of CPU each time.  The colour
follows the mean over ``WINDOW_S``: amber from 50 %, red from 80 %, so a short burst
(one large file) does not set it off.

A click lists who streams cameras from whom (``stream_lines``): each camera server
on the network is asked once, off the GUI thread, for the bytes it sends per
viewer (beacon's GET_TRAFFIC).  Nothing is asked until then.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Callable, Optional

from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import QMenu, QToolButton

from waxx.util.dashboard import theme
from waxx.util.dashboard.whats_this import set_help

_LOG = logging.getLogger("waxx.dashboard.network")

SAMPLE_S = 2.0
WINDOW_S = 10.0
AMBER_FROM, RED_FROM = 0.5, 0.8
#: The part of a link's nominal speed data gets (Ethernet and TCP headers).
USABLE = 0.94
#: Look again at which card has the lab address, and its speed, this often.
RECHECK_S = 30.0


class LinkLoad:
    """Rates of the network card that has ``ip``.  ``sample()`` every few seconds."""

    def __init__(self, ip: Optional[str], net=None, clock: Callable = time.monotonic) -> None:
        if net is None:
            import psutil as net  # noqa: PLC0415
        self.ip, self._net, self._clock = ip, net, clock
        self.nic: Optional[str] = None
        self.capacity: Optional[float] = None       # MB/s each way; None: not reported
        self._checked: Optional[float] = None
        self._points: deque = deque()               # (time, bytes sent, bytes received)

    def _find(self, now: float) -> None:
        if self._checked is not None and now - self._checked < RECHECK_S:
            return
        self._checked = now
        nic = next((name for name, addrs in self._net.net_if_addrs().items()
                    if any(a.address == self.ip for a in addrs)), None)
        if nic != self.nic:
            self.nic = nic
            self._points.clear()
        st = self._net.net_if_stats().get(nic) if nic else None
        self.capacity = st.speed / 8.0 * USABLE if st is not None and st.speed > 0 else None

    def sample(self) -> Optional[dict]:
        """``{"sent", "received"}`` (MB/s over the last two samples), ``"busy"`` (the
        fuller direction's mean share of the link over ``WINDOW_S``; None until that
        much time has passed, or with the link's speed unknown) and ``"capacity"``; None
        when there is nothing to show yet, or no card has the address."""
        now = self._clock()
        self._find(now)
        c = self._net.net_io_counters(pernic=True).get(self.nic) if self.nic else None
        if c is None:
            return None
        pts = self._points
        if pts and (c.bytes_sent < pts[-1][1] or c.bytes_recv < pts[-1][2]):
            pts.clear()                             # the counters were reset
        pts.append((now, c.bytes_sent, c.bytes_recv))
        while len(pts) > 2 and now - pts[1][0] >= WINDOW_S:
            pts.popleft()
        if len(pts) < 2 or now <= pts[-2][0]:
            return None

        def rate(a, b):
            dt = (b[0] - a[0]) * 1e6
            return (b[1] - a[1]) / dt, (b[2] - a[2]) / dt
        sent, received = rate(pts[-2], pts[-1])
        busy = None
        if self.capacity and now - pts[0][0] >= WINDOW_S - SAMPLE_S / 2:
            busy = max(rate(pts[0], pts[-1])) / self.capacity
        return {"sent": sent, "received": received, "busy": busy, "capacity": self.capacity}


def level(busy: Optional[float]) -> str:
    return ("ok" if busy is None or busy < AMBER_FROM else "warn" if busy < RED_FROM else "high")


def text(s: dict) -> str:
    top = max(s["sent"], s["received"])
    shown = f"{top:.1f}" if top < 9.95 else f"{top:.0f}"
    if not s["capacity"]:
        return f"Lab network: {shown} MB/s"
    return (f"Lab network: {shown} of {s['capacity']:.0f} MB/s "
            f"({100 * top / s['capacity']:.0f}%)")


# ---------------------------------------------------------------------------
# Who streams what
# ---------------------------------------------------------------------------

def stream_lines(entries, ask: Callable) -> list:
    """Lines for the click menu.  ``entries``: the camera directory's;
    ``ask(host, port)``: a server's GET_TRAFFIC reply.  Viewers on a server's own PC
    are left out: their video is not on the network."""
    servers = {(e.host, e.port): e.server_id for e in entries if e.protocol == "v2"}
    pcs = {h: sid.split(":")[1] for (h, _p), sid in servers.items() if ":" in sid}
    names = {e.camera_id: e.display_name for e in entries}
    streams: dict = {}
    total, old = 0.0, []
    for (host, port), sid in sorted(servers.items()):
        reply = ask(host, port)
        if not reply.get("ok"):
            old.append(pcs.get(host, host) if reply.get("code") == "unknown_command"
                       else f"{pcs.get(host, host)} (no answer)")
            continue
        for c in reply.get("clients", ()):
            if c["addr"] == host or c["addr"].startswith("127.") or c["bytes_per_s"] < 1e4:
                continue
            key = (pcs.get(host, host), pcs.get(c["addr"], c["addr"]),
                   names.get(c["camera_id"], c["camera_id"]) or "-")
            streams[key] = streams.get(key, 0.0) + c["bytes_per_s"] / 1e6
            total += c["bytes_per_s"] / 1e6
    lines = [f"{v:.1f} MB/s   {cam}:  {src} → {dst}"
             for (src, dst, cam), v in sorted(streams.items(), key=lambda kv: -kv[1])]
    if lines:
        lines.append(f"{total:.1f} MB/s   all camera streams")
    else:
        lines = ["No camera is streaming over the network"]
    if old:
        lines.append("Not reporting: " + ", ".join(sorted(set(old))))
    return lines


class _StreamQuery(QThread):
    result = pyqtSignal(list)

    def run(self) -> None:
        try:
            from beacon.camera.directory import CameraDirectory  # noqa: PLC0415
            from beacon.camera.viewer.sources import v2_call  # noqa: PLC0415
            d = CameraDirectory()
            try:
                lines = stream_lines(d.list(), lambda host, port: v2_call(
                    host, port, {"cmd": "GET_TRAFFIC"}, timeout_s=2.0, label="network load"))
            finally:
                d.close()
        except Exception as exc:
            _LOG.debug("camera streams not listed", exc_info=True)
            lines = [f"Camera streams not listed: {exc}"]
        self.result.emit(lines)


# ---------------------------------------------------------------------------
# The button
# ---------------------------------------------------------------------------

class NetworkLoadButton(QToolButton):
    """The reading; hidden while no network card of this PC has the lab address."""

    def __init__(self, ip: Optional[str], parent=None, link: Optional[LinkLoad] = None) -> None:
        super().__init__(parent)
        set_help(self,
            "How much data this computer is sending and receiving, compared with the most its "
            "connection can carry. Click to see who is watching which camera.",
            title="Lab network",
            colors="Gray text: light use. Amber: over half of the link. Red: over 80 percent.")
        self.setAutoRaise(True)
        self._link = link if link is not None else LinkLoad(ip)
        self._query: Optional[_StreamQuery] = None
        self._menu = QMenu(self)
        self._css = ""
        self.clicked.connect(self.show_streams)
        self.setVisible(False)
        self._timer = QTimer(self)
        self._timer.setInterval(int(SAMPLE_S * 1000))
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def refresh(self) -> None:
        try:
            s = self._link.sample()
        except Exception:
            _LOG.debug("network reading failed", exc_info=True)
            s = None
        if s is None:
            if self._link.nic is None:
                self.setVisible(False)
            return
        self.setText(text(s))
        self.setToolTip(f"This PC's link to the lab network ({self._link.nic}): sending "
                        f"{s['sent']:.1f}, receiving {s['received']:.1f} MB/s.\n"
                        f"Amber from {AMBER_FROM:.0%}, red from {RED_FROM:.0%} of the link over "
                        f"{WINDOW_S:g} s.  Click: who is streaming cameras.")
        color = {"ok": theme.FG_MUTED, "warn": theme.WARN, "high": theme.ERR}[level(s["busy"])]
        css = f"QToolButton {{ color: {color}; padding: 0 8px; border: 0; }}"
        if css != self._css:
            self._css = css
            self.setStyleSheet(css)
        self.setVisible(True)

    def show_streams(self) -> None:
        if self._query is None:
            self._query = _StreamQuery(self)
            self._query.result.connect(self._on_streams)
            self._query.finished.connect(self._query_over)
            self._query.start()
        self._fill(["Asking the camera servers…"])
        self._menu.popup(self.mapToGlobal(self.rect().topLeft()))

    def _query_over(self) -> None:
        q, self._query = self._query, None
        if q is not None:
            q.deleteLater()

    def _on_streams(self, lines: list) -> None:
        if not self._menu.isVisible():
            return                                  # closed meanwhile
        self._fill(lines)
        self._menu.popup(self.mapToGlobal(self.rect().topLeft()))

    def _fill(self, lines: list) -> None:
        self._menu.clear()
        for line in lines:
            self._menu.addAction(line).setEnabled(False)

    def stop(self) -> None:
        """The window closes: no more readings, and no query outlives it."""
        self._timer.stop()
        if self._query is not None:
            self._query.wait(5000)


__all__ = ["LinkLoad", "NetworkLoadButton", "stream_lines", "level", "text"]
