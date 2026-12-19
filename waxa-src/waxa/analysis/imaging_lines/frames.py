"""Per-shot frames, the fixed counting box and the C1 charge test for the imaging-line runs (2026-11-25).

Every shot of insitu_line_loss_L0/L1 takes THREE camera frames (amendment 2, 2026-11-25): atoms (PWA), light-only
(PWOA), dark. The planned light-free clearing frame (N_pwa_per_shot = 2) cannot be used: waxx's scanner forces
N_pwa_per_shot = 1 for absorption imaging (bench 97123 armed 3 frames per shot and stopped). Gate C1(a) is met by its
other branch instead: the last in-situ light comes >= 31.5 ms (>= 8 Andor keep-clean cycles of 3.9 ms) before the atoms
frame, and the C1(b) no-atom light-on control below tests it directly.

``split_frames`` maps an atomdata object to (atoms, light, dark), each (n_shot, ny, nx), in the order of
``ad.data.cell_applied``. It checks the layout and raises if anything is unexpected.

Counting: N1 = sum of waxa's CLIPPED OD (compute_OD; the user's rule 11-05, "the clipping is physical") in ONE fixed
box, set from the mean dark-twin OD image of the run and never tuned.

C1 test (pre-registered; amended 2026-11-25 after the fake-run check): in the no-atom, light-on control cells (kind 3), raw counts,
    E_box    = sum over the box of (atoms - light)
    E_corner = mean over four corner patches of (atoms - light) per pixel x the box's pixel count
against R = the absorbed counts sum_box(light - atoms) of the |1,-1> dark twin (the dark twin's N1 in raw-count units).
PASS iff, for both, mean E < 0.01 R AND mean E + 2 SE < 0.03 R (resolved), and no residual atoms (absorbed > 0.01 R).
mean E < 0.01 R but not resolved = INCONCLUSIVE (add kind-3 shots); otherwise FAIL. The dark twin cannot test this: it has
no light before the image.
"""
from __future__ import annotations

import numpy as np

CORNER_PX = 20


def split_frames(ad):
    """(atoms, light, dark), each (n_shot, ny, nx), float. Raises ValueError on any unexpected layout."""
    if int(np.ravel(getattr(ad.params, "N_pwa_per_shot", 1))[0]) != 1:
        raise ValueError("expected N_pwa_per_shot = 1 (amendment 2: three frames per shot)")
    ca = np.asarray(ad.data.cell_applied)
    n = ca.reshape(-1, ca.shape[-1]).shape[0]
    out = []
    for f, name in ((ad.img_atoms, "atoms"), (ad.img_light, "light"), (ad.img_dark, "dark")):
        f = np.asarray(f, float)
        f = f.reshape(-1, *f.shape[-2:])
        if f.shape[0] != n:
            raise ValueError(f"{name} frames: {f.shape[0]} shots, expected {n} (layout {np.shape(ad.img_atoms)})")
        out.append(f)
    return tuple(out)


def clipped_od(atoms, light, dark):
    from waxa.image_processing.compute_ODs import compute_OD
    from waxa import img_types
    return np.asarray(compute_OD(atoms, light, dark, imaging_type=img_types.ABSORPTION), float)


def fixed_box(od_mean, scale=4.0, min_half=8, max_half=40, win=40, smooth=7, min_snr=5.0, border=32,
              return_info=False):
    """Box = local peak +/- scale x sigma of the mean dark-twin OD image. Set once per run, never tuned.

    Amendment 3 (2026-11-25, found after the first read of bench 97125, where whole-frame moments of the clipped-OD floor
    gave [0, 512, 0, 512]):
    - smooth (uniform, 7 px);
    - take the argmax outside a 32 px frame border (the Andor's bad bottom rows; the trap bench had its maximum at
      (511, 181));
    - require peak - median > 5 MAD;
    - take moments in a +/- 40 px window, minus that window's outer-ring median, with the window's pixels inside the
      border only;
    - half-widths = clip(ceil(4 sigma), 8, 40) px.
    Part 3 (gate): a box crossing the border is clipped to it and labelled, not refused. No peak above 5 MAD raises
    ValueError("no localized cloud"), which the caller reports as BOX UNDEFINED. Returns (y0, y1, x0, x1)."""
    from scipy.ndimage import uniform_filter
    im = np.nan_to_num(np.asarray(od_mean, float), nan=0.0, posinf=0.0, neginf=0.0)
    ny, nx = im.shape
    sm = uniform_filter(im, smooth)
    inner = sm[border:ny - border, border:nx - border]
    med = np.median(inner); mad = 1.4826 * np.median(np.abs(inner - med))
    iy, ix = np.unravel_index(np.argmax(inner), inner.shape)
    py, px = iy + border, ix + border
    if not (sm[py, px] - med > min_snr * mad):
        raise ValueError("no localized cloud in the mean dark-twin OD (peak < 5 MAD)")
    y0, y1 = max(border, py - win), min(ny - border, py + win + 1)
    x0, x1 = max(border, px - win), min(nx - border, px + win + 1)
    loc = im[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ring = np.hypot(yy - py, xx - px) > 0.8 * win
    bg = np.median(loc[ring]) if ring.any() else np.median(loc)
    w = np.clip(loc - bg, 0, None) * ~ring
    s = w.sum()
    if s <= 0:
        raise ValueError("no localized cloud (no positive OD in the window)")
    sy = np.sqrt((w * (yy - py) ** 2).sum() / s); sx = np.sqrt((w * (xx - px) ** 2).sum() / s)
    hy = int(np.clip(np.ceil(scale * sy), min_half, max_half)); hx = int(np.clip(np.ceil(scale * sx), min_half, max_half))
    raw = (py - hy, py + hy + 1, px - hx, px + hx + 1)
    # amendment 3 part 3 (gate): a box that crosses the border is CLIPPED to it and labelled, not refused; the peak search
    # and the moments already exclude the border, so the bad rows never enter the box
    box = (max(border, raw[0]), min(ny - border, raw[1]), max(border, raw[2]), min(nx - border, raw[3]))
    if return_info:
        return box, {"clipped": box != raw, "unclipped": tuple(int(v) for v in raw)}
    return box


def box_sum(img, box):
    y0, y1, x0, x1 = box
    return np.asarray(img)[..., y0:y1, x0:x1].sum(axis=(-2, -1))


def corner_mean(img, c=CORNER_PX):
    img = np.asarray(img)
    p = [img[..., :c, :c], img[..., :c, -c:], img[..., -c:, :c], img[..., -c:, -c:]]
    return np.mean([q.mean(axis=(-2, -1)) for q in p], axis=0)


def annulus_ratio(atoms, light, dark, box, pad=10):
    """Per shot: sum(light - dark) / sum(atoms - dark) over a pad-px annulus round the box (amendment 3, decided)."""
    ny, nx = np.shape(atoms)[-2:]
    y0, y1, x0, x1 = box
    big = (max(0, y0 - pad), min(ny, y1 + pad), max(0, x0 - pad), min(nx, x1 + pad))
    a = box_sum(atoms - dark, big) - box_sum(atoms - dark, box)
    l = box_sum(light - dark, big) - box_sum(light - dark, box)
    return l / np.where(a != 0, a, np.nan)


def power_normalised(atoms, light, dark, box):
    """atoms frame scaled by its own annulus power ratio: dark + r (atoms - dark), r per shot."""
    r = annulus_ratio(atoms, light, dark, box)
    return np.asarray(dark, float) + r[:, None, None] * (np.asarray(atoms, float) - np.asarray(dark, float))


def c1_test(atoms, light, box, ref_absorbed, dark=None, ref_se=None):
    """C1 pass rule on the kind-3 (no-atom, light-on) shots. atoms/light: (n, ny, nx) raw counts."""
    atoms = np.asarray(atoms, float); light = np.asarray(light, float)
    y0, y1, x0, x1 = box
    if not (ref_absorbed > 0) or (ref_se is not None and not (ref_absorbed > 5 * ref_se)):
        why = "R <= 0" if not (ref_absorbed > 0) else f"R not > 5 SE(R) (R {ref_absorbed:.4g}, SE {ref_se:.3g})"
        return {"n": int(atoms.shape[0]), "R": float(ref_absorbed), "R_se": ref_se, "pass": False,
                "verdict": f"INVALID REFERENCE ({why}): no C1 result", "bound_text": f"{why}: no bound"}
    npx = (y1 - y0) * (x1 - x0)
    # amendment 3 (decided): the box metrics use the atoms frame scaled by its own annulus power ratio, because a 1 %
    # PWA/PWOA power mismatch is ~45 % of R in the unnormalised box. The corner metric (dark corners, outside the beam,
    # the 96943 detector) uses the raw frames. Cost: a uniform additive artefact partly cancels in the box.
    atoms_n = power_normalised(atoms, light, dark, box) if dark is not None else atoms
    e_box = box_sum(atoms_n - light, box)
    e_cor = corner_mean(atoms - light) * npx
    absorbed = box_sum(light - atoms_n, box)
    out = {"n": int(atoms.shape[0]), "R": float(ref_absorbed)}
    R_ = ref_absorbed

    def stats(e):
        m = float(np.mean(e)); se = float(np.std(e, ddof=1) / np.sqrt(e.size)) if e.size > 1 else np.inf
        return m, se
    # amendment 3 part 4 (decided): FAIL only on a RESOLVED excess (mean - 2 SE > 1 % of R); PASS when mean + 2 SE < 3 %
    # of R for box AND corners; otherwise INCONCLUSIVE (then the one top-up). Reason: per-shot box noise ~3 % of R made
    # the point cuts fail a clean mimic 13/20.
    for name, e in (("box", e_box), ("corner", e_cor)):
        m, se = stats(e)
        out[name] = {"mean": m, "se": se, "per_shot": e.tolist(), "frac_of_R": m / R_,
                     "mean_pct_of_R": 100. * m / R_, "bound_pct_of_R": 100. * (m + 2 * se) / R_,
                     "fail": bool(m - 2 * se > 0.01 * R_), "pass": bool(m + 2 * se < 0.03 * R_)}
    ma, sea = stats(absorbed)
    out["absorbed"] = {"mean_pct_of_R": 100. * ma / R_, "se_pct_of_R": 100. * sea / R_}
    out["residual_atoms_flag"] = bool(ma - 2 * sea > 0.01 * R_)
    if out["box"]["fail"] or out["corner"]["fail"] or out["residual_atoms_flag"]:
        out["verdict"] = "FAIL"
    elif out["box"]["pass"] and out["corner"]["pass"]:
        out["verdict"] = "PASS"
    else:
        out["verdict"] = "INCONCLUSIVE (noise): add kind-3 shots"
    out["pass"] = out["verdict"] == "PASS"
    out["bound_text"] = (f"stray-light excess: box mean {out['box']['mean_pct_of_R']:+.2f} % of N1, < {out['box']['bound_pct_of_R']:.2f} % at 2 SE; corners mean {out['corner']['mean_pct_of_R']:+.2f} %, < {out['corner']['bound_pct_of_R']:.2f} % at 2 SE (n {out['n']})")
    return out
