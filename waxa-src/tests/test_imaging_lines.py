"""waxa.analysis.imaging_lines: the TOF line fit recovers a known centre, and a flat scan is not accepted."""
import numpy as np

from waxa.analysis.imaging_lines import models as M


def _scan(d0, amp, seed=1):
    rng = np.random.default_rng(seed)
    det = np.repeat(np.arange(-604.0, -531.9, 4.0), 4)
    y = amp / (1 + 4 * ((det - d0) / 12.0) ** 2) + 0.1 + 0.03 * rng.standard_normal(det.size)
    return det, y


def test_the_tof_fit_recovers_the_centre():
    f = M.fit_line(*_scan(-568.0, 1.0), "tof")
    assert f["ok"] and f["accepted"], f.get("reasons")
    assert abs(f["d0"] - -568.0) < 4 * f["d0_se"] and f["d0_se"] < 1.0


def test_a_scan_with_no_line_is_not_accepted():
    f = M.fit_line(*_scan(-568.0, 0.0), "tof")
    assert not f.get("accepted")


def test_reduce_uses_this_packages_frames():
    from waxa.analysis.imaging_lines import frames, reduce
    assert reduce.F is frames
