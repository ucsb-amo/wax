"""The dashboard's lab-network reading.  Fake network counters and camera servers;
offscreen Qt, nothing on the network."""
import os
import time
from types import SimpleNamespace as NS

import pytest
from PyQt6.QtWidgets import QApplication

from waxx.util.dashboard import network_load as nl
from waxx.util.dashboard import theme

IP = "192.168.1.76"


class FakeNet:
    """psutil's three calls; ``add`` moves bytes over the lab card."""

    def __init__(self, speed=1000, ip=IP):
        self.speed, self.ip, self.sent, self.recv = speed, ip, 0, 0

    def net_if_addrs(self):
        return {"Campus": [NS(address="128.111.8.39")], "Lab": [NS(address=self.ip)]}

    def net_if_stats(self):
        return {"Campus": NS(speed=1000), "Lab": NS(speed=self.speed)}

    def net_io_counters(self, pernic=False):
        return {"Campus": NS(bytes_sent=10 ** 12, bytes_recv=10 ** 12),
                "Lab": NS(bytes_sent=self.sent, bytes_recv=self.recv)}


class Bench:
    def __init__(self, **kw):
        self.net, self.t = FakeNet(**kw), 0.0
        self.link = nl.LinkLoad(IP, net=self.net, clock=lambda: self.t)

    def run(self, seconds, sent=0.0, recv=0.0):
        """Samples every 2 s at ``sent`` / ``recv`` MB/s; the last one."""
        s = None
        for _ in range(int(seconds / 2)):
            self.t += 2.0
            self.net.sent += int(sent * 2e6)
            self.net.recv += int(recv * 2e6)
            s = self.link.sample()
        return s


def test_reads_the_lab_card_only():
    b = Bench()
    assert b.link.sample() is None                  # one point is no rate
    s = b.run(2, sent=12, recv=3)
    assert b.link.nic == "Lab" and s["sent"] == pytest.approx(12) and s["received"] == pytest.approx(3)
    assert s["capacity"] == pytest.approx(117.5)
    assert nl.text(s) == "Lab network: 12 of 118 MB/s (10%)"
    assert nl.text({**s, "sent": 0.14, "received": 0.0}) == "Lab network: 0.1 of 118 MB/s (0%)"


def test_colour_follows_ten_seconds_not_a_burst():
    b = Bench()
    b.link.sample()
    assert nl.level(b.run(20, sent=5)["busy"]) == "ok"
    s = b.run(2, sent=115)                          # one 2 s burst
    assert s["sent"] == pytest.approx(115) and nl.level(s["busy"]) == "ok"
    assert nl.level(b.run(12, sent=70)["busy"]) == "warn"
    assert nl.level(b.run(12, sent=110)["busy"]) == "high"
    assert nl.level(b.run(12, sent=1)["busy"]) == "ok"
    assert nl.level(b.run(12, recv=110)["busy"]) == "high"       # receiving counts too


def test_no_warning_before_ten_seconds_have_passed():
    b = Bench()
    b.link.sample()
    assert b.run(4, sent=115)["busy"] is None


def test_unknown_speed_no_card_and_reset_counters():
    b = Bench(speed=0)
    b.link.sample()
    s = b.run(20, sent=50)
    assert s["busy"] is None and nl.text(s) == "Lab network: 50 MB/s"
    b = Bench(ip="192.168.1.5")
    assert b.run(4, sent=5) is None and b.link.nic is None
    b = Bench()
    b.run(6, sent=50)
    b.net.sent = 0
    b.t += 2
    assert b.link.sample() is None                  # never a negative rate
    assert b.run(2, sent=10)["sent"] == pytest.approx(10)


def _entry(host, sid, cid, name, port=1, protocol="v2"):
    return NS(host=host, port=port, server_id=sid, camera_id=cid, display_name=name,
              protocol=protocol)


def test_streams_by_name_without_the_servers_own_viewers():
    entries = [_entry(IP, "camera_server:kong", "b:1", "x_basler"),
               _entry(IP, "camera_server:kong", "b:2", "mot_basler"),
               _entry("192.168.1.114", "camera_server:Sheck:pco", "p:1", "pco", port=2),
               _entry("192.168.1.104", "camera_server:chunky", "b:3", "cavity", port=3)]
    MB = 1e6

    def ask(host, port):
        if port == 3:
            return {"ok": False, "code": "unknown_command", "error": "?"}
        if port == 2:
            return {"ok": True, "clients": []}
        return {"ok": True, "clients": [
            {"addr": "192.168.1.114", "camera_id": "b:1", "bytes_per_s": 0.8 * MB},
            {"addr": "192.168.1.114", "camera_id": "b:1", "bytes_per_s": 0.4 * MB},
            {"addr": "192.168.1.127", "camera_id": "b:2", "bytes_per_s": 69 * MB},
            {"addr": IP, "camera_id": "b:2", "bytes_per_s": 69 * MB},
            {"addr": "127.0.0.1", "camera_id": "b:2", "bytes_per_s": 69 * MB},
            {"addr": "192.168.1.79", "camera_id": "", "bytes_per_s": 12.0}]}
    assert nl.stream_lines(entries, ask) == [
        "69.0 MB/s   mot_basler:  kong → 192.168.1.127", "1.2 MB/s   x_basler:  kong → Sheck",
        "70.2 MB/s   all camera streams", "Not reporting: chunky"]
    assert nl.stream_lines([], ask) == ["No camera is streaming over the network"]


# ---------------------------------------------------------------------------
# The button
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _pump(qapp, cond, seconds=5.0):
    end = time.monotonic() + seconds
    while not cond():
        qapp.processEvents()
        assert time.monotonic() < end
        time.sleep(0.005)


def test_button_shows_colours_and_hides(qapp):
    b = Bench()
    btn = nl.NetworkLoadButton(IP, link=b.link)
    btn._timer.stop()
    assert btn.isHidden()
    for mb, color in ((5, theme.FG_MUTED), (70, theme.WARN), (110, theme.ERR)):
        b.run(12, sent=mb)
        b.t += 2
        b.net.sent += int(mb * 2e6)
        btn.refresh()
        assert not btn.isHidden() and f"{mb:.0f}" in btn.text() and color in btn.styleSheet()
    b.net.ip = "10.0.0.1"                           # the cable is out
    b.t += nl.RECHECK_S
    btn.refresh()
    assert btn.isHidden()
    btn.stop()


def test_click_asks_once_and_lists(qapp, monkeypatch):
    asked = []

    def run(self):
        asked.append(1)
        time.sleep(0.1)
        self.result.emit(["1.2 MB/s   x_basler:  kong → Sheck"])
    monkeypatch.setattr(nl._StreamQuery, "run", run)
    btn = nl.NetworkLoadButton(IP, link=Bench().link)
    try:
        assert asked == []                          # nothing asked until a click
        btn.show_streams()
        btn.show_streams()
        assert btn._menu.actions()[0].text().startswith("Asking")
        _pump(qapp, lambda: "x_basler" in btn._menu.actions()[0].text())
        _pump(qapp, lambda: btn._query is None)
        assert asked == [1]
    finally:
        btn._menu.close()
        btn.stop()


def test_a_failing_reading_never_raises(qapp):
    class Broken:
        nic = None

        def sample(self):
            raise OSError("no counters")
    btn = nl.NetworkLoadButton(IP, link=Broken())
    btn.refresh()
    assert btn.isHidden()
    btn.stop()
