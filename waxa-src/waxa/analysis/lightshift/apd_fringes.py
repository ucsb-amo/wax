"""Light shift from Ramsey fringes read on a photodiode, one result per read.

Moved from ``kexp.analysis.calibrations.lightshift_apd.ramsey_apd`` (2026-12-01) as functions. The
voltages need no calibration: each read's fringe is fitted on its own and reads are never pooled.
"""
from __future__ import annotations

import numpy as np

from waxa.analysis.ramsey.phase_scan import DEFAULT_SIGN, DEFAULT_WINDOW_MIN, wrap_phase_shift

from .ramsey_phase import ramsey_light_shift


def fringe_levels(fit):
    """(high, error, low, error) of a fitted fringe: offset +/- amplitude, with the fit covariance."""
    a, o, c = fit.amplitude, fit.offset, fit.cov
    return (o + a, float(np.sqrt(c[2, 2] + c[0, 0] + 2 * c[0, 2])),
            o - a, float(np.sqrt(c[2, 2] + c[0, 0] - 2 * c[0, 2])))


def reference_phases(ad, signal):
    """(phase, error, ok) of the no-light fringe per read. ``ad`` must scan light off/on;
    ``signal`` has the reads on its last axis."""
    out = []
    for k in range(signal.shape[-1]):
        ref = np.ravel(ramsey_light_shift(ad, signal=signal[..., k]).reference_fits)[0]
        out.append((float(ref.phase), float(ref.phase_err), bool(ref.ok)))
    return out


def light_shift_per_read(ad, signal, *, t_pulse, reference=None):
    """One dict per read (last axis of ``signal``).

    ``reference=None``: the run has its own no-light arm. Otherwise ``reference`` is
    ``reference_phases`` of another run, whose phase error is added in quadrature. That assumes the
    resonance and the pulse settings did not change between the runs; the caller checks that.
    """
    out = []
    for k in range(signal.shape[-1]):
        if reference is None:
            ls = ramsey_light_shift(ad, signal=signal[..., k], t_pulse=t_pulse)
            lit = np.ravel(ls.fits)[0]
            rfit = np.ravel(ls.reference_fits)[0]
            dphi = float(np.ravel(ls.phase_shift)[0]); edphi = float(np.ravel(ls.phase_shift_err)[0])
            ref_phase, ref_err = rfit.phase, rfit.phase_err
        else:
            ref_phase, ref_err, _ok = reference[k]
            ls = ramsey_light_shift(ad, signal=signal[..., k], t_pulse=t_pulse, reference_phase=ref_phase)
            lit = np.ravel(ls.fits)[0]
            rfit = None
            dphi = float(wrap_phase_shift(DEFAULT_SIGN * (lit.phase - ref_phase), DEFAULT_WINDOW_MIN))
            edphi = float(np.hypot(lit.phase_err, ref_err))
        hi, ehi, lo, elo = fringe_levels(lit)
        out.append(dict(read=k + 1, f_Hz=dphi / (2 * np.pi * t_pulse), f_err_Hz=edphi / (2 * np.pi * t_pulse),
                        dphi=dphi, dphi_err=edphi, ref_phase=ref_phase, ref_phase_err=ref_err,
                        V_high=hi, V_high_err=ehi, V_low=lo, V_low_err=elo, ok=bool(lit.ok),
                        fit=lit, reference_fit=rfit))
    return out
