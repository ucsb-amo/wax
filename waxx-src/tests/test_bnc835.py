"""BNC835 against a fake instrument below the VXI-11 RPC layer: nothing
touches the network.

The fake copies what the real 835-4 did (only a message ending in exactly one
LF is answered; a link not destroyed stays used up). Its replies to the
setting queries are assumed from the manual, not recorded from hardware.
"""

import pytest
from vxi11.vxi11 import RX_END

from waxx.control.misc import bnc835
from waxx.control.misc.bnc835 import BNC835, BNC835Error

IP = "fake.invalid"


class Fake835:
    slots = 2

    def __init__(self):
        self.links = set()
        self.n_links = 0
        self.writes = []
        self.reply = b""
        self.fail_read = False
        self.ignore = ()
        self.s = {"FREQ": "100000000", "POW": "-20.00", "OUTP": "0", "FM:STAT": "0",
                  "FM:SOUR": "INT", "FM:SENS": "1000", "FM:COUP": "AC", "PM:STAT": "0"}

    def message(self, data):
        text = data.decode()
        self.reply = b"\n"
        if not text.endswith("\n") or text.endswith("\r\n"):
            return
        text = text[:-1]
        if text == "*IDN?":
            self.reply = b"Berkeley Nucleonics Corporation,MODEL 835-4,0,0\n"
        elif text.endswith("?"):
            self.reply = self.s[text[:-1]].encode() + b"\n"
        else:
            self.writes.append(text)
            key, value = text.split(" ", 1)
            if key not in self.ignore:
                value = {"ON": "1", "OFF": "0"}.get(value, value)
                self.s[key] = value.removesuffix("DBM")


@pytest.fixture
def fake(monkeypatch):
    dev = Fake835()

    class Pmap:
        def __init__(self, host, timeout): pass
        def get_port(self, mapping): return 1024
        def close(self): pass

    class Sock:
        def settimeout(self, t): pass

    class Client:
        def __init__(self, host, port, timeout):
            assert host == IP
            self.sock = Sock()

        def create_link(self, *a):
            if len(dev.links) >= dev.slots:
                return 9, 0, 0, 0
            dev.n_links += 1
            dev.links.add(dev.n_links)
            return 0, dev.n_links, 0, 4096

        def destroy_link(self, link): dev.links.discard(link)
        def close(self): pass

        def device_write(self, link, t, lt, flags, data):
            dev.message(data)
            return 0, len(data)

        def device_read(self, *a):
            if dev.fail_read:
                raise TimeoutError("no reply")
            return 0, RX_END, dev.reply

    monkeypatch.setattr(bnc835, "_PortMapperClient", Pmap)
    monkeypatch.setattr(bnc835, "_CoreClient", Client)
    monkeypatch.setattr(bnc835, "T_READBACK", 0.)
    return dev


@pytest.fixture
def gen(fake):
    return BNC835(IP, max_power_dbm=10.)


def test_construction_sends_nothing_and_reading_writes_nothing(fake, gen):
    assert fake.n_links == 0
    assert "835-4" in gen.identify()
    assert gen.read_state() == dict(
        frequency=100e6, power_dbm=-20., output=False, fm_state=False,
        fm_source='INT', fm_sensitivity=1000., fm_coupling='AC')
    assert fake.writes == []


def test_setters_send_and_read_back(fake, gen):
    assert gen.set_frequency(1.2345e9) == 1.2345e9
    assert gen.set_power(-12.5) == -12.5
    assert gen.set_output(True) is True
    assert gen.set_output(False) is False
    assert gen.set_fm_sensitivity(2.e6) == 2.e6
    assert fake.writes == ["FREQ 1234500000.000", "POW -12.50DBM", "OUTP ON",
                           "OUTP OFF", "FM:SENS 2e+06"]


def test_fm_external_is_switched_on_last(fake, gen):
    gen.set_fm_external(1.e6, coupling='dc')
    assert fake.writes == ["FM:SOUR EXT", "FM:COUP DC", "FM:SENS 1e+06", "FM:STAT ON"]
    gen.fm_off()
    assert gen.read_state()['fm_state'] is False


def test_fm_stays_off_when_the_sensitivity_is_not_taken(fake, gen):
    fake.ignore = ("FM:SENS",)
    with pytest.raises(BNC835Error, match="reads 1000.0"):
        gen.set_fm_external(1.e6)
    assert fake.s["FM:STAT"] == "0"


def test_fm_refused_while_pm_is_on(fake, gen):
    fake.s["PM:STAT"] = "1"
    with pytest.raises(BNC835Error, match="phase modulation"):
        gen.set_fm_external(1.e6)
    assert fake.writes == []


@pytest.mark.parametrize("call", [
    lambda g: g.set_power(10.1), lambda g: g.set_power(float('nan')),
    lambda g: g.set_frequency(5.e9), lambda g: g.set_frequency(0.),
    lambda g: g.set_fm_sensitivity(-1.), lambda g: g.set_fm_external(1e6, coupling='GND'),
])
def test_out_of_limits_sends_nothing(fake, gen, call):
    with pytest.raises(ValueError):
        call(gen)
    assert fake.n_links == 0


def test_setting_not_held_raises(fake, gen):
    fake.ignore = ("POW",)
    with pytest.raises(BNC835Error, match="reads -20.0"):
        gen.set_power(0.)


def test_links_are_always_released(fake, gen):
    for _ in range(5):
        gen.get_power()
    fake.fail_read = True
    for _ in range(5):
        with pytest.raises(TimeoutError):
            gen.get_power()
    assert fake.links == set()


def test_no_free_link_says_so(fake, gen):
    fake.slots = 0
    with pytest.raises(BNC835Error, match="no free VXI-11 link"):
        gen.get_power()


def test_empty_or_odd_reply_raises(fake, gen):
    fake.s["POW"] = ""
    with pytest.raises(BNC835Error, match="empty reply"):
        gen.get_power()
    fake.s["POW"] = "garbage"
    with pytest.raises(BNC835Error, match="expected a number"):
        gen.get_power()
