"""Berkeley Nucleonics Model 835 RF signal generator over VXI-11 (LAN).

    from waxx.control.misc.bnc835 import BNC835
    gen = BNC835("192.168.1.x", max_power_dbm=10.)
    gen.read_state()                        # read-only snapshot
    gen.set_frequency(1.2e9)                # Hz
    gen.set_power(-10.)                     # dBm
    gen.set_fm_external(1.e6)               # external FM on, 1 MHz per volt
    gen.set_output(True)

Nothing is sent at construction. Every setter checks its value against the
limits before sending anything (``ValueError``), then reads the setting back
and raises :class:`BNC835Error` if the instrument does not hold it. Host-side
calls only, a few hundred ms each: not for time-critical parts of a sequence.

Commands are from the BNC Programmer's Manual V1.4. Seen on an 835-4
(firmware 0.4.200), not in the manual:

- A message must end in exactly one line feed. Without it, or with CR LF, the
  reply is an empty string and no error is raised.
- The raw SCPI socket (port 18) was unreachable while BNC's own GUI held a
  connection to it, so this driver uses VXI-11, which answered alongside it.
- VXI-11 links are few, and a link whose socket is closed without
  ``destroy_link`` is not freed (still refused 6 minutes later, VXI-11 error
  9). So each call here opens a link and always destroys it.
"""

import re
import time
from contextlib import contextmanager

import vxi11
from vxi11 import rpc
from vxi11 import vxi11 as _vxi11

from waxx.control.misc.sdg6000x import _CoreClient, _PortMapperClient

T_TIMEOUT = 2.          # s, TCP connect and each VXI-11 reply
T_READBACK = 1.         # s, how long a setting may take to read back as asked
T_READBACK_POLL = 0.05

VXI11_OUT_OF_RESOURCES = 9


class BNC835Error(RuntimeError):
    """The instrument did not answer as expected, or does not hold a setting."""


class _Link(vxi11.Instrument):
    """``vxi11.Instrument`` with bounded connects and a close that always runs."""

    def __init__(self, ip, timeout):
        super().__init__(ip)
        self.timeout = timeout

    def open(self):
        if self.link is not None:
            return
        pmap = _PortMapperClient(self.host, self.timeout)
        try:
            port = pmap.get_port((_vxi11.DEVICE_CORE_PROG, _vxi11.DEVICE_CORE_VERS,
                                  rpc.IPPROTO_TCP, 0))
        finally:
            pmap.close()
        if port == 0:
            raise rpc.RPCError('program not registered')
        self.client = _CoreClient(self.host, port, self.timeout)
        super().open()

    def close(self):
        client, link = self.client, self.link
        self.client = self.link = None
        if client is None:
            return
        try:
            if link is not None:
                client.destroy_link(link)
        finally:
            client.close()


def _number(reply):
    """'1.0E9' or '1000000000 Hz' -> float."""
    m = re.fullmatch(r'([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?:hz|dbm|hz/v)?',
                     reply, re.IGNORECASE)
    if m is None:
        raise BNC835Error(f"expected a number, instrument replied {reply!r}")
    return float(m.group(1))


def _bool(reply):
    v = {'1': True, 'ON': True, '0': False, 'OFF': False}.get(reply.upper())
    if v is None:
        raise BNC835Error(f"expected ON/OFF, instrument replied {reply!r}")
    return v


def _source(reply):
    """'EXT' or 'EXTernal' -> 'EXT'; 'INT...' -> 'INT'."""
    v = reply.upper()[:3]
    if v not in ('EXT', 'INT'):
        raise BNC835Error(f"expected INT/EXT, instrument replied {reply!r}")
    return v


def _coupling(reply):
    v = reply.upper()
    if v not in ('AC', 'DC'):
        raise BNC835Error(f"expected AC/DC, instrument replied {reply!r}")
    return v


class BNC835:
    """One Model 835. The default limits are the 835-4's datasheet range;
    set ``max_power_dbm`` to what the load can take."""

    _QUERIES = {
        'frequency': ("FREQ?", _number),            # Hz
        'power_dbm': ("POW?", _number),
        'output': ("OUTP?", _bool),
        'fm_state': ("FM:STAT?", _bool),
        'fm_source': ("FM:SOUR?", _source),
        'fm_sensitivity': ("FM:SENS?", _number),    # Hz/V, used when the source is EXT
        'fm_coupling': ("FM:COUP?", _coupling),
    }
    # How far a read-back may be from the request.
    _TOLERANCE = {'frequency': 0.01, 'power_dbm': 0.011}

    def __init__(self, ip, max_power_dbm=18., min_power_dbm=-120.,
                 min_frequency=9.e3, max_frequency=4.e9, timeout=T_TIMEOUT):
        self.ip = ip
        self.min_power_dbm = min_power_dbm
        self.max_power_dbm = max_power_dbm
        self.min_frequency = min_frequency
        self.max_frequency = max_frequency
        self.timeout = timeout

    # ---- link --------------------------------------------------------------

    @contextmanager
    def _session(self):
        link = _Link(self.ip, self.timeout)
        try:
            try:
                link.open()
            except _vxi11.Vxi11Exception as e:
                if e.err == VXI11_OUT_OF_RESOURCES:
                    raise BNC835Error(
                        f"BNC 835 {self.ip}: no free VXI-11 link. Close other programs "
                        f"that use it; links left by a killed program may need a power "
                        f"cycle of the generator.") from e
                raise
            yield link
        finally:
            try:
                link.close()
            except Exception as e:      # must not hide an error from the body
                print(f"BNC 835 {self.ip}: closing the link failed ({e!r})")

    @staticmethod
    def _ask(link, query):
        reply = link.ask(query + "\n").strip()
        if not reply:
            raise BNC835Error(f"empty reply to {query!r}")
        return reply

    def _get(self, link, key):
        query, parse = self._QUERIES[key]
        return parse(self._ask(link, query))

    def _set(self, link, key, command, value):
        """Write, then read back until the value is ``value`` or time is up."""
        link.write(command + "\n")
        deadline = time.monotonic() + T_READBACK
        while True:
            applied = self._get(link, key)
            if self._matches(key, applied, value):
                return applied
            if time.monotonic() >= deadline:
                raise BNC835Error(f"BNC 835 {self.ip}: {key}: sent {command!r}, "
                                  f"instrument reads {applied!r}")
            time.sleep(T_READBACK_POLL)

    def _matches(self, key, applied, value):
        if isinstance(value, (bool, str)):
            return applied == value
        return abs(applied - value) <= self._TOLERANCE.get(key, 1e-3 * abs(value))

    def _check(self, name, value, lo, hi, unit):
        value = float(value)
        if not lo <= value <= hi:       # also refuses NaN
            raise ValueError(f"BNC 835 {self.ip}: {name} {value} {unit} is outside "
                             f"{lo} .. {hi} {unit}; nothing sent.")
        return value

    def _read(self, key):
        with self._session() as link:
            return self._get(link, key)

    # ---- read-only ---------------------------------------------------------

    def identify(self):
        with self._session() as link:
            return self._ask(link, "*IDN?")

    def get_frequency(self):
        """Center frequency, Hz."""
        return self._read('frequency')

    def get_power(self):
        """Output level, dBm."""
        return self._read('power_dbm')

    def get_output(self):
        return self._read('output')

    def get_fm_sensitivity(self):
        """Deviation per volt at the external FM input, Hz/V."""
        return self._read('fm_sensitivity')

    def read_state(self):
        """Every setting this driver controls, as a dict."""
        with self._session() as link:
            return {key: self._get(link, key) for key in self._QUERIES}

    # ---- setters (each returns the value read back) ------------------------

    def set_frequency(self, frequency):
        """Center frequency, Hz."""
        f = self._check('frequency', frequency, self.min_frequency, self.max_frequency, 'Hz')
        with self._session() as link:
            return self._set(link, 'frequency', f"FREQ {f:.3f}", f)

    def set_power(self, power_dbm):
        """Output level, dBm. Does not switch the output."""
        p = self._check('power', power_dbm, self.min_power_dbm, self.max_power_dbm, 'dBm')
        with self._session() as link:
            return self._set(link, 'power_dbm', f"POW {p:.2f}DBM", p)

    def set_output(self, on):
        """RF output on (True) or off (False)."""
        on = bool(on)
        with self._session() as link:
            return self._set(link, 'output', f"OUTP {'ON' if on else 'OFF'}", on)

    def set_fm_sensitivity(self, sensitivity):
        """Deviation per volt at the external FM input, Hz/V. The datasheet
        allows only discrete values with DC coupling; one the instrument does
        not take raises, with the value it holds instead."""
        s = self._check_sensitivity(sensitivity)
        with self._session() as link:
            return self._set(link, 'fm_sensitivity', f"FM:SENS {s:.6g}", s)

    def set_fm_external(self, sensitivity, coupling=None):
        """Frequency modulation from the external input, switched on last.

        ``sensitivity`` in Hz/V; ``coupling`` 'AC' or 'DC', None leaves it.
        Refuses while phase modulation is on (the two cannot be combined).
        """
        s = self._check_sensitivity(sensitivity)
        if coupling is not None:
            coupling = coupling.upper()
            if coupling not in ('AC', 'DC'):
                raise ValueError(f"coupling must be 'AC' or 'DC', got {coupling!r}")
        with self._session() as link:
            if _bool(self._ask(link, "PM:STAT?")):
                raise BNC835Error(f"BNC 835 {self.ip}: phase modulation is on; switch "
                                  f"it off first. Nothing changed.")
            self._set(link, 'fm_source', "FM:SOUR EXT", 'EXT')
            if coupling is not None:
                self._set(link, 'fm_coupling', f"FM:COUP {coupling}", coupling)
            self._set(link, 'fm_sensitivity', f"FM:SENS {s:.6g}", s)
            self._set(link, 'fm_state', "FM:STAT ON", True)

    def fm_off(self):
        with self._session() as link:
            return self._set(link, 'fm_state', "FM:STAT OFF", False)

    def _check_sensitivity(self, sensitivity):
        s = float(sensitivity)
        if not 0. < s < float('inf'):
            raise ValueError(f"FM sensitivity must be a positive number of Hz/V, got {s}; "
                             f"nothing sent.")
        return s
