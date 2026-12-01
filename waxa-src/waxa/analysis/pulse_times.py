"""Raman pulse times drawn from a seed, shared by the experiments and the analyses.

Moved from ``kexp.base.feedback`` (2026-12-01), which imports it from here. Only numpy is needed,
so an experiment that imports it does not load the analysis packages.
"""

import numpy as np


def draw_t_raman_pulse_list(seed, N_pulses, t_raman_pi_pulse,
                            t_raman_pulse_min_frac_pi,
                            t_raman_pulse_max_frac_pi):
    """Raman pulse times for one shot, as a pure function of `seed`.

    Each pulse is drawn independently, uniform in
    [min_frac_pi, max_frac_pi] * t_raman_pi_pulse, then rounded to whole ns so
    that kernel delays and the mu conversion in compute_t_between_pulses_mu
    agree exactly with the values saved to data.t_raman_pulse. Equal seeds give
    identical lists, so repeating (or scanning) a seed replays the same pulse
    sequence.
    """
    t_pi = float(t_raman_pi_pulse)
    rng = np.random.default_rng(int(seed))
    t_list = rng.uniform(float(t_raman_pulse_min_frac_pi) * t_pi,
                         float(t_raman_pulse_max_frac_pi) * t_pi,
                         int(N_pulses))
    return np.round(t_list * 1.e9) * 1.e-9
