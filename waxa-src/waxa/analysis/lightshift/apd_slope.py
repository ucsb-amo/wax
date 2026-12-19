"""Light shift per integrated photodiode rate: f = S * (v/t).

Moved from ``kexp.analysis.calibrations.lightshift_apd`` (2026-12-01) as functions. They load nothing,
print nothing and hold no run-specific numbers: the reference exposure time, the light-pulse settings
and the cross-check are arguments. Every shot enters; NaNs are counted.

- ``apd_rate_table``   v/t against imaging amplitude, one weighted line per exposure time
- ``rate_at``, ``bracket_rates``   v/t at an amplitude, from one run or from a before/after pair
- ``slope_fit``        S with errors in both variables, with or without an intercept
- ``unwrap_by_on_time``, ``edge_fits``   phases of several pulse patterns -> the light shift and the
                       extra on-time per pulse edge
- ``apd_edge_fits``    the same extra time from the photodiode voltages
"""
from __future__ import annotations

import numpy as np


def wlinfit(x, y, s):
    """Weighted y = a x + b. Returns (a, b), cov, chi2, dof, residuals / s."""
    w = 1.0 / s**2
    A = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    r = (y - A @ p) / s
    return p, cov, float(np.sum(r**2)), len(x) - 2, r


def apd_rate_table(ad, *, amp_xvar="amp_imaging", t_xvar="t_img_pulse"):
    """Mean and SE of ``data.v_per_t`` per (amplitude, time), and per time a weighted line in amplitude.

    ``ad`` scans ``amp_xvar`` (repeats on that axis) then ``t_xvar``.
    """
    names = list(ad.xvarnames)
    i_amp, i_t = names.index(amp_xvar), names.index(t_xvar)
    amp_all = np.asarray(ad.xvars[i_amp], float)
    t_vals = np.asarray(ad.xvars[i_t], float)
    vpt = np.asarray(ad.data.v_per_t, float).reshape(len(amp_all), len(t_vals))
    vd = np.asarray(ad.data.v_dark, float).ravel()
    amps = np.unique(amp_all)
    mean = np.array([[np.nanmean(vpt[amp_all == a, j]) for j in range(len(t_vals))] for a in amps])
    sem = np.array([[np.nanstd(vpt[amp_all == a, j], ddof=1) / np.sqrt(np.sum(np.isfinite(vpt[amp_all == a, j])))
                     for j in range(len(t_vals))] for a in amps])
    fits = {}
    for j, t in enumerate(t_vals):
        p, cov, chi2, dof, r = wlinfit(amps, mean[:, j], sem[:, j])
        fits[float(t)] = dict(p=p, cov=cov, chi2=chi2, dof=dof, maxres=float(np.max(np.abs(r))))
    return dict(amps=amps, t=t_vals, mean=mean, sem=sem, fits=fits, vdark=vd, n_shots=int(vpt.size),
                n_nan=int(np.sum(~np.isfinite(vpt))))


def rate_at(table, amp, t):
    """(v/t, error) at ``amp`` from the line fitted at exposure time ``t`` (fit covariance)."""
    f = table["fits"][t]
    J = np.array([amp, 1.0])
    return float(J @ f["p"]), float(np.sqrt(J @ f["cov"] @ J))


def bracket_rates(before, after, amps, t):
    """v/t at each amplitude, the mean of two runs around the measurement. Half the difference between
    them is added in quadrature as a drift term. One dict per amplitude."""
    out = []
    for a in amps:
        vb, eb = rate_at(before, a, t)
        va, ea = rate_at(after, a, t)
        drift = 0.5 * (va - vb)
        out.append(dict(amp=a, before=vb, before_err=eb, after=va, after_err=ea, mean=0.5 * (vb + va),
                        err=np.sqrt(0.25 * (eb**2 + ea**2) + drift**2)))
    return out


def slope_fit(x, sx, y, sy, intercept=False):
    """y = S x (+ b), weighted with errors in both (effective variance, iterated).
    Returns S, b, cov, chi2, dof."""
    S = np.sum(x * y) / np.sum(x * x)
    b = 0.0
    for _ in range(20):
        s = np.sqrt(sy**2 + (S * sx)**2)
        if intercept:
            p, cov, chi2, dof, _ = wlinfit(x, y, s)
            S, b = p
        else:
            w = 1 / s**2
            S = np.sum(w * x * y) / np.sum(w * x * x)
            cov = np.array([[1 / np.sum(w * x * x)]])
            chi2 = float(np.sum(((y - S * x) / s)**2)); dof = len(x) - 1
    return S, b, cov, chi2, dof


def unwrap_by_on_time(ph, eph, cfgs, *, t_on, base, check=None, max_pred_err=np.pi / 3, n_sigma=3):
    """Put each pattern's wrapped phase on the 2 pi branch nearest its on-time ratio times the base phase.

    ``ph``, ``eph`` : (amplitude, pattern) phases and errors (rad); ``cfgs`` names the patterns, ``t_on``
    maps a pattern to its total light-on time, ``base`` is the pattern taken as already unwrapped.
    A cell is flagged ambiguous when the scaled base error exceeds ``max_pred_err`` or the chosen branch
    is more than ``n_sigma`` from the prediction. ``check=(a, b)``, two patterns with the same on-time:
    the branch of b found from a must agree with the one found from the base, or b is flagged.

    Returns (unwrapped, flag, mismatches); mismatches lists the (row, pattern) cells that failed ``check``.
    """
    cfgs = list(cfgs)
    j0 = cfgs.index(base)
    out = np.full_like(ph, np.nan)
    flag = np.zeros(ph.shape, bool)
    mismatches = []
    for i in range(ph.shape[0]):
        out[i, j0] = ph[i, j0]
        for j, c in enumerate(cfgs):
            if c == base:
                continue
            ratio = t_on[c] / t_on[base]
            pred, spred = ratio * ph[i, j0], ratio * eph[i, j0]
            n = np.round((pred - ph[i, j]) / (2 * np.pi))
            out[i, j] = ph[i, j] + 2 * np.pi * n
            sc = np.hypot(spred, eph[i, j])
            if spred > max_pred_err or abs(out[i, j] - pred) > n_sigma * sc:
                flag[i, j] = True
        if check is not None:
            ja, jb = cfgs.index(check[0]), cfgs.index(check[1])
            n2 = np.round((out[i, ja] - ph[i, jb]) / (2 * np.pi))
            if not np.isclose(ph[i, jb] + 2 * np.pi * n2, out[i, jb]):
                flag[i, jb] = True
                mismatches.append((i, check[1]))
    return out, flag, mismatches


def edge_fits(amps, cfgs, ph, eph, flag, *, t_on, n_pulses):
    """phi / 2 pi = f (T_on + K delta): the light shift f and the extra on-time per pulse, delta.

    Flagged and non-finite cells are left out. Returns (per_amp, global_fit): ``per_amp`` fits each
    amplitude alone; ``global_fit`` has one f per amplitude and one common delta (absolute errors;
    ``scale`` is sqrt(chi2/dof) when that is above 1, not applied).
    """
    from scipy.optimize import curve_fit

    T = np.array([t_on[c] for c in cfgs]); Kc = np.array([n_pulses[c] for c in cfgs], float)
    per = []
    for i, a in enumerate(amps):
        m = ~flag[i] & np.isfinite(ph[i])
        y, s = ph[i, m] / (2 * np.pi), eph[i, m] / (2 * np.pi)
        A = np.vstack([T[m], Kc[m]]).T
        w = 1 / s**2
        cov = np.linalg.inv(A.T @ (A * w[:, None])); p = cov @ (A.T @ (w * y))
        chi2 = float(np.sum(((y - A @ p) / s)**2)); dof = int(m.sum()) - 2
        f, c = p; d = c / f
        ed = abs(d) * np.sqrt(cov[0, 0] / f**2 + cov[1, 1] / c**2 - 2 * cov[0, 1] / (f * c)) if c != 0 else np.nan
        per.append(dict(amp=float(a), f=float(f), f_err=float(np.sqrt(cov[0, 0])), delta=float(d),
                        delta_err=float(ed), chi2=chi2, dof=dof, n=int(m.sum())))
    ii, jj = np.where(~flag & np.isfinite(ph))
    y = ph[ii, jj] / (2 * np.pi); s = eph[ii, jj] / (2 * np.pi)

    def model(X, *q):
        idx, t, k = X
        return np.asarray(q[:-1])[idx.astype(int)] * (t + k * q[-1])
    X = (ii.astype(float), T[jj], Kc[jj])
    p0 = [max(r["f"], 1.) for r in per] + [0.]
    popt, pcov = curve_fit(model, X, y, p0=p0, sigma=s, absolute_sigma=True)
    chi2 = float(np.sum(((y - model(X, *popt)) / s)**2)); dof = len(y) - len(popt)
    perr = np.sqrt(np.diag(pcov)); scale = np.sqrt(chi2 / dof) if dof > 0 and chi2 > dof else 1.
    return per, dict(f=popt[:-1], f_err=perr[:-1], delta=float(popt[-1]), delta_err=float(perr[-1]),
                     chi2=chi2, dof=dof, scale=float(scale))


def apd_edge_fits(table):
    """Per amplitude, v = r (t + delta) over the exposure times of an ``apd_rate_table``."""
    out = []
    for i, a in enumerate(table["amps"]):
        t = np.asarray(table["t"], float)
        v, sv = table["mean"][i] * t, table["sem"][i] * t
        p, cov, chi2, dof, _ = wlinfit(t, v, sv)
        d = p[1] / p[0]
        ed = abs(d) * np.sqrt(cov[1, 1] / p[1]**2 + cov[0, 0] / p[0]**2 - 2 * cov[0, 1] / (p[0] * p[1]))
        out.append(dict(amp=float(a), rate=float(p[0]), delta=float(d), delta_err=float(ed), chi2=chi2, dof=dof))
    return out
