"""The device_db's ``zotino0``: ARTIQ's Zotino, plus record and play for ramps that overlap in time.

All channels of a Zotino share one SPI bus and one load line, so two ramps cannot be sent one after the other for the
same stretch of time: stepping back between them costs the CPU all its slack. Recorded, they can:

    with self.dac.record():
        with parallel:
            self.lightsheet.ramp(...)
            with sequential:
                delay(10.e-3)
                self.tweezer.ramp(...)
    self.dac.play()

* Inside the block every DAC write and load is stored with its time and nothing goes to the DAC. The cursor moves as
  usual, so any ramp works as it is. Leaving the block, also by an error, ends the recording.
* play() sends everything in order of time. Writes up to and including their load stay together, so what one ramp
  puts on one load pulse stays on one load pulse. What would fall on a transfer in progress comes right after it, a
  few us late.
* Only the DAC is recorded. TTL and DDS events in the block are sent at once, at their own time. For one that has to
  come after a recorded write: play_until(t), then the event, then play().
  The events of a block may step back in time at most 7 times: ARTIQ has 8 event lanes, and drops what fits in none.
* The block and play() cost no time on the timeline, but CPU time: the recording has to fit in the slack before it.
"""
import numpy as np

from artiq.language.core import kernel, now_mu, at_mu, delay_mu
from artiq.coredevice.ad53xx import ad53xx_cmd_write_ch, AD53XX_CMD_DATA
from artiq.coredevice.zotino import Zotino as ArtiqZotino

N_EVENTS = 8000     # writes and loads of one recording (the tweezer load takes about 1400)
N_RAMPS = 16        # steps back in time in one recording
LOAD = 1            # stands for a load pulse (the words sent to the DAC are multiples of 256)


class _Recording():
    """What `with zotino.record():` enters and leaves."""
    def __init__(self, zotino):
        self.zotino = zotino

    @kernel
    def __enter__(self):
        self.zotino._start_recording()

    @kernel
    def __exit__(self, type, value, traceback):
        self.zotino._end_recording()


class Zotino(ArtiqZotino):

    def __init__(self, dmgr, spi_device, ldac_device=None, clr_device=None,
                 div_write=4, div_read=16, vref=5., core="core"):
        ArtiqZotino.__init__(self, dmgr, spi_device, ldac_device=ldac_device, clr_device=clr_device,
                             div_write=div_write, div_read=div_read, vref=vref, core=core)
        self._recording = False
        self._block = _Recording(self)
        self._t = np.zeros(N_EVENTS, dtype=np.int64)
        self._word = np.zeros(N_EVENTS, dtype=np.int32)
        self._n = 0
        self._start = np.zeros(N_RAMPS + 1, dtype=np.int32)     # of each ramp in _t and _word
        self._next = np.zeros(N_RAMPS, dtype=np.int32)          # its first event not played yet
        self._n_ramps = 0
        self.not_played = False           # from record() to the end of play()
        self._t_last = np.int64(0)
        self._t_end = np.int64(0)       # cursor at the end of the block
        self._t_free = np.int64(0)      # end of the last played transfer

    # ------------------------------------------------------------ every DAC write of the library ends in these two

    @kernel
    def write_dac_mu(self, channel, value):
        word = ad53xx_cmd_write_ch(channel, value, AD53XX_CMD_DATA) << 8
        if self._recording:
            self._store(word)
            delay_mu(self.bus.xfer_duration_mu)
        else:
            self.bus.write(word)

    @kernel
    def load(self):
        if self._recording:
            self._store(LOAD)
            delay_mu(2*self.bus.ref_period_mu)
        else:
            self._pulse_load()

    @kernel
    def _pulse_load(self):
        self.ldac.off()
        delay_mu(2*self.bus.ref_period_mu)
        self.ldac.on()

    # ------------------------------------------------------------ record

    @kernel
    def record(self):
        return self._block

    @kernel
    def _start_recording(self):
        if self.not_played:
            raise ValueError("Zotino: record() again before play() has sent the last recording")
        self._n = 0
        self._n_ramps = 0
        self._t_free = np.int64(0)
        self.not_played = True
        self._recording = True

    @kernel
    def _end_recording(self):
        self._recording = False
        self._start[self._n_ramps] = self._n
        for r in range(self._n_ramps):
            self._next[r] = self._start[r]
        self._t_end = now_mu()

    @kernel
    def _store(self, word):
        t = now_mu()
        n = self._n
        if n >= N_EVENTS:
            raise ValueError("Zotino recording is full: use fewer ramp steps or raise N_EVENTS in waxx.control.artiq.zotino")
        if n == 0 or t < self._t_last:      # a step back: the next ramp
            if self._n_ramps >= N_RAMPS:
                raise ValueError("Zotino recording: too many ramps that step back in time, see N_RAMPS in waxx.control.artiq.zotino")
            self._start[self._n_ramps] = n
            self._n_ramps += 1
        self._t[n] = t
        self._word[n] = word
        self._n = n + 1
        self._t_last = t

    # ------------------------------------------------------------ play

    @kernel
    def play(self):
        self._play(np.int64(0x7fffffffffffffff))
        self.not_played = False
        if self._t_free > self._t_end:
            self._t_end = self._t_free
        at_mu(self._t_end)

    @kernel
    def play_until(self, t_mu):
        self._play(t_mu)
        if self._t_free > t_mu:
            t_mu = self._t_free
        at_mu(t_mu)

    @kernel
    def _play(self, t_stop):
        if self._recording or not self.not_played:
            raise ValueError("Zotino: play() needs a finished recording that was not played yet")
        while True:
            # the ramp whose next event is the earliest
            ramp = -1
            t = t_stop
            for r in range(self._n_ramps):
                k = self._next[r]
                if k < self._start[r + 1] and self._t[k] < t:
                    ramp = r
                    t = self._t[k]
            if ramp < 0:
                return
            # its writes up to their load, or up to the first one that does not follow at once
            k = self._next[ramp]
            end = self._start[ramp + 1]
            while True:
                t = self._t[k]
                word = self._word[k]
                k += 1
                self._next[ramp] = k
                if t > self._t_free:
                    at_mu(t)
                else:
                    at_mu(self._t_free)
                if word == LOAD:
                    self._pulse_load()
                    self._t_free = now_mu() + self.bus.ref_period_mu    # not at the load's own time: that would take another event lane
                    break
                self.bus.write(word)
                self._t_free = now_mu()
                if k >= end or self._t[k] > t + self.bus.xfer_duration_mu:
                    break
