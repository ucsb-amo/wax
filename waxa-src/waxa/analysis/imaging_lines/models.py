"""Line models, fits and the pre-registered rules for the imaging-line runs (2026-11-25).

Design: C:\\lab\\skynet_log\\outputs\\2026-11-23_22-02_apd_total_n\\insitu_loss_spectroscopy_design.md (section 6).
Plan (rules fixed before data): ...\\insitu_loss_plan.md.

Everything here works on plain numpy arrays, so the synthetic check (``analysis.imaging_lines.synthetic_check``) and the
reader use the same code. Nothing here loads data.

Models (detuning in MHz):
  in situ (survival S = N1 / dark-twin mean):  S(d) = S_inf * exp(-D / (1 + 4 ((d - d0) / w)^2))
      Poisson loss at a Lorentzian per-atom rate; depth = 1 - exp(-D).
  TOF arm (absorbed signal, counts or OD sum):  N(d) = A / (1 + 4 ((d - d0) / w)^2) + c
  label only: split-width versions (w_red for d < d0, w_blue for d > d0).

Fit: every shot enters (no cell averaging); one noise level per fit, the pooled within-cell SD (cells with >= 2 shots).
chi2r = sum(res^2) / sigma_pool^2 / (n - p). Parameter SEs from the covariance at sigma_pool, scaled by sqrt(chi2r) when
1 < chi2r < 3. chi2r >= 3 -> not accepted.

Acceptance (both models): depth > 5 SE, chi2r < 3, 4 <= w <= 40 MHz, d0 inside the scanned window by >= w/2.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

W_MIN, W_MAX = 4.0, 40.0          # MHz, acceptance window for the fitted FWHM
DEPTH_MIN_SE = 5.0
CHI2R_MAX = 3.0


def _lor(d, d0, w):
    return 1.0 / (1.0 + 4.0 * ((d - d0) / w) ** 2)


def _lor_split(d, d0, w_red, w_blue):
    w = np.where(d < d0, w_red, w_blue)
    return 1.0 / (1.0 + 4.0 * ((d - d0) / w) ** 2)


def loss_model(d, s_inf, D, d0, w):
    return s_inf * np.exp(-D * _lor(d, d0, w))


def loss_model_split(d, s_inf, D, d0, w_red, w_blue):
    return s_inf * np.exp(-D * _lor_split(d, d0, w_red, w_blue))


def tof_model(d, A, d0, w, c):
    return A * _lor(d, d0, w) + c


def tof_model_split(d, A, d0, w_red, w_blue, c):
    return A * _lor_split(d, d0, w_red, w_blue) + c


def pooled_sd(x, y):
    """Pooled within-cell SD over cells (equal x) with >= 2 shots; returns (sd, dof)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ss, dof = 0.0, 0
    for v in np.unique(x):
        yy = y[x == v]
        if yy.size >= 2:
            ss += np.sum((yy - yy.mean()) ** 2)
            dof += yy.size - 1
    return (np.sqrt(ss / dof) if dof > 0 else np.nan), dof


def _fit(model, x, y, p0s, bounds, sigma):
    best = None
    for p0 in p0s:
        try:
            p, cov = curve_fit(model, x, y, p0=p0, bounds=bounds, sigma=np.full_like(y, sigma),
                               absolute_sigma=True, maxfev=20000)
        except Exception:
            continue
        r = y - model(x, *p)
        c2 = float(np.sum((r / sigma) ** 2))
        if best is None or c2 < best[2]:
            best = (p, cov, c2)
    return best


def fit_line(x, y, kind="insitu", sigma=None):
    """Fit one line. kind 'insitu' (survival, loss_model) or 'tof' (absorbed signal, tof_model).

    Returns a dict: ok, accepted, reasons, d0, d0_se, w, w_se, depth, depth_se, chi2r, n, sigma, params, cov.
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    out = {"ok": False, "accepted": False, "reasons": [], "n": int(x.size), "kind": kind}
    if x.size < 6:
        out["reasons"].append("fewer than 6 shots")
        return out
    if sigma is None:
        sigma, dof = pooled_sd(x, y)
        out["sigma_dof"] = dof
    if not np.isfinite(sigma) or sigma <= 0:
        out["reasons"].append("no pooled noise estimate")
        return out
    out["sigma"] = float(sigma)
    lo, hi = float(x.min()), float(x.max())
    grid = np.unique(x)
    cm = np.array([y[x == v].mean() for v in grid])
    # multistart centres: the 4 most extreme cell means (lowest survival / highest signal) and the window centre
    ext = np.argsort(cm)[:4] if kind == "insitu" else np.argsort(cm)[-4:]
    starts = list(grid[ext]) + [0.5 * (lo + hi)]
    if kind == "insitu":
        model = loss_model
        s_inf0 = float(np.median(y[np.argsort(y)[-max(2, y.size // 4):]]))
        p0s = [(s_inf0, D0, g, w0) for g in starts for w0 in (6., 12., 24.) for D0 in (0.7, 2.0)]
        bounds = ([0.2, 0.0, lo - 20., 1.0], [2.0, 20.0, hi + 20., 80.0])
    elif kind == "tof":
        model = tof_model
        c0 = float(np.min(y))
        A0 = float(np.max(y) - c0)
        p0s = [(A0, g, w0, c0) for g in starts for w0 in (4., 8., 16.)]
        bounds = ([0.0, lo - 20., 1.0, -np.inf], [np.inf, hi + 20., 80.0, np.inf])
    else:
        raise ValueError(kind)
    best = _fit(model, x, y, p0s, bounds, sigma)
    if best is None:
        out["reasons"].append("fit failed")
        return out
    p, cov, c2 = best
    npar = len(p)
    chi2r = c2 / max(1, x.size - npar)
    scale = np.sqrt(chi2r) if 1.0 < chi2r < CHI2R_MAX else 1.0
    se = np.sqrt(np.abs(np.diag(cov))) * scale
    if kind == "insitu":
        D, d0, w = p[1], p[2], p[3]
        depth = 1.0 - np.exp(-D)
        depth_se = np.exp(-D) * se[1]
        d0_se, w_se = se[2], se[3]
    else:
        depth, d0, w = p[0], p[1], p[2]
        depth_se, d0_se, w_se = se[0], se[1], se[2]
    out.update(ok=True, d0=float(d0), d0_se=float(d0_se), w=float(abs(w)), w_se=float(w_se),
               depth=float(depth), depth_se=float(depth_se), chi2r=float(chi2r), params=p, cov=cov * scale ** 2,
               window=(lo, hi))
    reasons = []
    if not (depth_se > 0 and depth > DEPTH_MIN_SE * depth_se):
        reasons.append(f"depth {depth:.3g} not > {DEPTH_MIN_SE:g} SE ({depth_se:.2g})")
    if not chi2r < CHI2R_MAX:
        reasons.append(f"chi2r {chi2r:.2f} >= {CHI2R_MAX:g}")
    if not (W_MIN <= abs(w) <= W_MAX):
        reasons.append(f"w {abs(w):.2f} MHz outside {W_MIN:g}-{W_MAX:g}")
    if not (lo + abs(w) / 2 <= d0 <= hi - abs(w) / 2):
        reasons.append(f"d0 {d0:.2f} not inside the window [{lo:.1f}, {hi:.1f}] by w/2")
    out["reasons"] = reasons
    out["accepted"] = not reasons
    return out


# ---------------------------------------------------------------- labels (never replace d0)

def asymmetry_index(x, y, fit, kind="insitu"):
    """alpha = (L_red - L_blue) / (L_red + L_blue): summed loss (insitu: 1 - y/S_inf; tof: y - c) over the points with
    w/2 <= |d - d0| <= 2w on each side. SE by bootstrap over shots. Label when |alpha| > 3 SE."""
    if not fit.get("ok"):
        return {"ok": False}
    x = np.asarray(x, float); y = np.asarray(y, float)
    d0, w = fit["d0"], fit["w"]
    loss = (1.0 - y / fit["params"][0]) if kind == "insitu" else (y - fit["params"][3])
    r = (x <= d0 - w / 2) & (x >= d0 - 2 * w)
    b = (x >= d0 + w / 2) & (x <= d0 + 2 * w)
    if r.sum() < 2 or b.sum() < 2:
        return {"ok": False, "reason": "fewer than 2 points on a wing"}

    def a(lr, lb):
        s = lr.mean() + lb.mean()
        return (lr.mean() - lb.mean()) / s if s != 0 else np.nan
    val = a(loss[r], loss[b])
    rng = np.random.default_rng(0)
    bs = [a(rng.choice(loss[r], r.sum()), rng.choice(loss[b], b.sum())) for _ in range(400)]
    se = float(np.nanstd(bs))
    return {"ok": True, "alpha": float(val), "se": se, "label": bool(abs(val) > 3 * se)}


def fit_split(x, y, fit, kind="insitu"):
    """Split-width Lorentzian, label only: d0, w_red, w_blue, delta-AIC vs the symmetric fit."""
    if not fit.get("ok"):
        return {"ok": False}
    x = np.asarray(x, float); y = np.asarray(y, float)
    s = fit["sigma"]
    p = fit["params"]
    try:
        if kind == "insitu":
            p0 = (p[0], p[1], p[2], p[3], p[3])
            b = ([0.2, 0, x.min() - 20, 1, 1], [2, 20, x.max() + 20, 80, 80])
            q, cov = curve_fit(loss_model_split, x, y, p0=p0, bounds=b, sigma=np.full_like(y, s), maxfev=20000)
            r1 = y - loss_model_split(x, *q); r0 = y - loss_model(x, *p)
        else:
            p0 = (p[0], p[1], p[2], p[2], p[3])
            b = ([0, x.min() - 20, 1, 1, -np.inf], [np.inf, x.max() + 20, 80, 80, np.inf])
            q, cov = curve_fit(tof_model_split, x, y, p0=p0, bounds=b, sigma=np.full_like(y, s), maxfev=20000)
            r1 = y - tof_model_split(x, *q); r0 = y - tof_model(x, *p)
    except Exception as e:
        return {"ok": False, "reason": str(e)}
    daic = (np.sum((r1 / s) ** 2) + 2) - np.sum((r0 / s) ** 2)
    i0 = 2 if kind == "insitu" else 1
    return {"ok": True, "d0": float(q[i0]), "w_red": float(q[i0 + 1]), "w_blue": float(q[i0 + 2]),
            "delta_aic": float(daic)}


def alternative_centres(x, y, kind="insitu"):
    """Dip minimum (quadratic over +/- 4 MHz around the extreme cell mean) and the blue half-rise (linear
    interpolation where the cell-mean loss falls to half its peak on the blue side). Comparison only."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    g = np.unique(x)
    m = np.array([y[x == v].mean() for v in g])
    loss = (np.max(m) - m) if kind == "insitu" else (m - np.min(m))
    i = int(np.argmax(loss))
    sel = np.abs(g - g[i]) <= 4.0
    dip = np.nan
    if sel.sum() >= 3:
        c = np.polyfit(g[sel], loss[sel], 2)
        if c[0] < 0:
            dip = float(-c[1] / (2 * c[0]))
    half = loss[i] / 2
    rise = np.nan
    for j in range(i, len(g) - 1):
        if loss[j] >= half > loss[j + 1]:
            rise = float(g[j] + (half - loss[j]) * (g[j + 1] - g[j]) / (loss[j + 1] - loss[j]))
            break
    return {"dip_minimum": dip, "blue_half_rise": rise}


def dose_comparison(fit_main, fit_hi):
    """Centre shift and width ratio between the two doses. 'dose-dependent centre' when |shift| > 3 combined SE."""
    if not (fit_main.get("ok") and fit_hi.get("ok")):
        return {"ok": False}
    sh = fit_hi["d0"] - fit_main["d0"]
    se = float(np.hypot(fit_hi["d0_se"], fit_main["d0_se"]))
    return {"ok": True, "shift": float(sh), "se": se, "dose_dependent": bool(abs(sh) > 3 * se),
            "width_ratio": float(fit_hi["w"] / fit_main["w"])}


# ---------------------------------------------------------------- L0 dose rule

def l0_dose_choice(setpoints, loss_deep, loss_deep_se=None, lo=0.3, hi=0.6):
    """Pre-registered L0 rule, per state: D_main = the set point whose deeper cell (the larger loss of the two
    detunings) gives 1 - S in [lo, hi]; with two or more candidates take the lowest set point; with none take the set
    point whose loss is nearest the band and flag it."""
    sp = np.asarray(setpoints, float); L = np.asarray(loss_deep, float)
    cand = [i for i in range(sp.size) if lo <= L[i] <= hi]
    if cand:
        i = min(cand, key=lambda k: sp[k])
        return {"setpoint": float(sp[i]), "loss": float(L[i]), "flag": None}
    dist = np.where(L < lo, lo - L, L - hi)
    i = int(np.argmin(dist))
    return {"setpoint": float(sp[i]), "loss": float(L[i]),
            "flag": f"no set point inside {lo}-{hi}; nearest taken"}
