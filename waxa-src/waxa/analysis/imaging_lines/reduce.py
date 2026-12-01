"""One run of insitu_line_loss_L0 / L1 -> a per-shot table (2026-11-25). Shared by the reader and the registered
calibration analysis (kexp.analysis.calibrations.imaging_line_tof), so both count identically.

Per shot: cell record (data.cell_applied: cell, kind, state, light detuning MHz, set point V, pulses, read detuning MHz,
measured slot us, tau_occ us), N = clipped-OD sum in ONE fixed box (from the mean |1,-1> dark-twin OD image; all kind-1
shots if that state has none), raw absorbed counts in the box, and the
transducer current (nominal 40 A/V, offset-subtracted: hold mean and at the operation phase).

Pre-set exclusion screens only (counted, with reasons): a NaN or all-zero atoms frame; a saturated frame (any pixel at
the ADC maximum in the box); a record whose cell index disagrees with the scan's cell_idx.
"""
from __future__ import annotations

import numpy as np

from waxa.analysis.imaging_lines import frames as F

A_PER_V = 40.0
KINDS = {0: "loss", 1: "dark twin", 2: "TOF arm", 3: "no-atom light-on control"}
STATE_NAMES = {0: "1m1", 1: "10", 2: "2m2"}
SAT_COUNTS = 65535


def reduce_run(ad):
    atoms, light, dark = F.split_frames(ad)
    ca = np.asarray(ad.data.cell_applied, float).reshape(-1, 9)
    n = ca.shape[0]
    kind = ca[:, 1].astype(int); state = ca[:, 2].astype(int)
    excl = np.zeros(n, bool); reasons = []
    try:
        xv = np.asarray(ad.xvars[0], float).reshape(-1)
        if xv.size == n:
            bad = np.rint(xv).astype(int) != ca[:, 0].astype(int)
            if bad.any():
                excl |= bad; reasons.append(f"{int(bad.sum())} cell record != cell_idx")
    except Exception:
        reasons.append("cell_idx cross-check not possible (xvars layout)")
    nanz = ~np.isfinite(atoms).all(axis=(1, 2)) | (atoms.reshape(n, -1).max(1) == 0)
    if nanz.any():
        excl |= nanz; reasons.append(f"{int(nanz.sum())} NaN / all-zero atoms frame")
    od = F.clipped_od(atoms, light, dark)
    ref = (kind == 1) & (state == 0) & ~excl
    if ref.sum() == 0:
        ref = (kind == 1) & ~excl
    try:
        box, box_info = F.fixed_box(np.nanmean(od[ref], axis=0), return_info=True)
    except ValueError as e:                       # amendment 3 part 3: no localized cloud -> BOX UNDEFINED
        nan = np.full(n, np.nan)
        return {"n": n, "cell": ca[:, 0].astype(int), "kind": kind, "state": state, "det": ca[:, 3], "amp": ca[:, 4],
                "npul": ca[:, 5].astype(int), "rdet": ca[:, 6], "slot_us": ca[:, 7], "tau_us": ca[:, 8],
                "N": nan, "absorbed": nan, "ratio_annulus": nan, "ratio_corner": nan, "i_hold": nan, "i_op": nan,
                "i_hold_trend": nan, "excluded": excl, "exclusion_reasons": reasons, "box": None,
                "box_error": f"BOX UNDEFINED: {e}", "atoms": atoms, "light": light, "dark": dark}
    y0, y1, x0, x1 = box
    sat = (atoms[:, y0:y1, x0:x1].reshape(n, -1).max(1) >= SAT_COUNTS)
    if sat.any():
        excl |= sat; reasons.append(f"{int(sat.sum())} saturated in the box")
    N = F.box_sum(od, box)
    absorbed = F.box_sum(light - atoms, box)
    tr = np.asarray(ad.data.i_outer_transducer_v, float).reshape(n, -1)
    # label only (amendment 3): per-shot atoms/light-only power ratio, in the corners and in a 10 px annulus round the box
    ya, yb, xa, xb = max(0, y0 - 10), min(atoms.shape[1], y1 + 10), max(0, x0 - 10), min(atoms.shape[2], x1 + 10)
    ann_a = F.box_sum(atoms - dark, (ya, yb, xa, xb)) - F.box_sum(atoms - dark, box)
    ann_l = F.box_sum(light - dark, (ya, yb, xa, xb)) - F.box_sum(light - dark, box)
    ratio_annulus = ann_a / np.where(ann_l != 0, ann_l, np.nan)
    ratio_corner = F.corner_mean(atoms - dark) / F.corner_mean(light - dark)
    i_hold = A_PER_V * (tr[:, 1:-1].mean(1) - tr[:, 0])
    i_op = A_PER_V * (tr[:, -1] - tr[:, 0])
    i_hold_trend = A_PER_V * (tr[:, -2] - tr[:, 1])
    return {"n": n, "cell": ca[:, 0].astype(int), "kind": kind, "state": state, "det": ca[:, 3], "amp": ca[:, 4],
            "npul": ca[:, 5].astype(int), "rdet": ca[:, 6], "slot_us": ca[:, 7], "tau_us": ca[:, 8],
            "N": N, "absorbed": absorbed, "ratio_annulus": ratio_annulus, "ratio_corner": ratio_corner, "i_hold": i_hold, "i_op": i_op,
            "i_hold_trend": i_hold_trend, "excluded": excl, "exclusion_reasons": reasons, "box": box, "box_info": box_info,
            "atoms": atoms, "light": light, "dark": dark}


def survival(t, state, mask):
    """S = N / mean(N of the same state's dark twin), over the shots in mask (and not excluded)."""
    dt = (t["kind"] == 1) & (t["state"] == state) & ~t["excluded"]
    if dt.sum() == 0:
        raise ValueError(f"no dark twin for state {STATE_NAMES[state]}")
    ref = t["N"][dt].mean()
    m = mask & ~t["excluded"]
    return t["N"][m] / ref, m, float(ref), float(t["N"][dt].std(ddof=1) / np.sqrt(dt.sum()) / ref)


def c1(t):
    """The gate's C1 test on the kind-3 shots against the |1,-1> dark twin's absorbed counts."""
    k3 = (t["kind"] == 3) & ~t["excluded"]
    dt = (t["kind"] == 1) & (t["state"] == 0) & ~t["excluded"]
    if t.get("box") is None:
        return {"ok": True, "pass": False, "verdict": f"C1 UNDEFINED ({t.get('box_error')})", "bound_text": "no box"}
    if k3.sum() == 0 or dt.sum() == 0:
        return {"ok": False, "reason": "no kind-3 or no |1,-1> dark-twin shots"}
    # R from the power-normalised dark twin (same rule as the box excess, amendment 3); the raw value is a label
    R_raw = float(np.mean(t["absorbed"][dt]))
    Rs = F.box_sum(t["light"][dt] - F.power_normalised(t["atoms"][dt], t["light"][dt], t["dark"][dt], t["box"]), t["box"])
    R = float(np.mean(Rs)); R_se = float(np.std(Rs, ddof=1) / np.sqrt(Rs.size)) if Rs.size > 1 else np.inf
    out = F.c1_test(t["atoms"][k3], t["light"][k3], t["box"], R, dark=t["dark"][k3], ref_se=R_se)
    out["R_raw"] = R_raw
    out["ok"] = True
    return out


C1_INCONCLUSIVE = "INCONCLUSIVE (noise): add kind-3 shots"


def c1_combined(t, t_top):
    """Gate B1 (2026-11-25), the ONE pre-set top-up. Used only when the parent run's C1 verdict is INCONCLUSIVE.
    The parent's kind-3 shots and the top-up run's kind-3 shots are pooled. The test uses the parent's box and the
    parent's R (its |1,-1> dark twin). The combined verdict is PASS or FAIL, never inconclusive: no further sampling.
    The top-up's own dark twin gives R_topup, a label; |R_topup/R - 1| > 0.2 is labelled "R changed between runs"."""
    first = c1(t)
    if not first.get("ok"):
        return first
    if first.get("verdict") != C1_INCONCLUSIVE:
        first["combined"] = False
        first["note"] = "parent verdict is not INCONCLUSIVE: the top-up is not used"
        return first
    k3a = (t["kind"] == 3) & ~t["excluded"]
    k3b = (t_top["kind"] == 3) & ~t_top["excluded"]
    dt = (t["kind"] == 1) & (t["state"] == 0) & ~t["excluded"]
    dtb = (t_top["kind"] == 1) & (t_top["state"] == 0) & ~t_top["excluded"]
    Rs = F.box_sum(t["light"][dt] - F.power_normalised(t["atoms"][dt], t["light"][dt], t["dark"][dt], t["box"]), t["box"])
    R0 = float(np.mean(Rs)); R0_se = float(np.std(Rs, ddof=1) / np.sqrt(Rs.size)) if Rs.size > 1 else np.inf
    atoms = np.concatenate([t["atoms"][k3a], t_top["atoms"][k3b]])
    light = np.concatenate([t["light"][k3a], t_top["light"][k3b]])
    dark = np.concatenate([t["dark"][k3a], t_top["dark"][k3b]])
    out = F.c1_test(atoms, light, t["box"], R0, dark=dark, ref_se=R0_se)
    out["ok"] = True
    out["combined"] = True
    out["n_parent"], out["n_topup"] = int(k3a.sum()), int(k3b.sum())
    if not str(out.get("verdict", "")).startswith("INVALID"):
        out["verdict"] = "PASS" if out["pass"] else "FAIL"
    if dtb.sum():
        Rb = float(np.mean(F.box_sum(t_top["light"][dtb] - t_top["atoms"][dtb], t["box"])))
        out["R_topup"] = Rb
        out["R_changed_label"] = bool(abs(Rb / R0 - 1) > 0.2)
    return out
