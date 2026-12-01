"""Load and pool runs for a readout calibration (moved from ``kexp.analysis.apd_state_mapping``, 2026-12-01).

The machine's names (the scanned xvar, the params that must agree, the scope channel, the photon
conversion) are arguments; a machine's wrapper supplies them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scope_pulses import ScopePulses


def _scalar(v):
    a = np.asarray(v)
    return float(a.ravel()[0]) if a.size else np.nan


def _run_label(ids):
    ids = list(ids)
    if len(ids) > 1 and ids == list(range(ids[0], ids[0] + len(ids))):
        return f"{ids[0]}-{ids[-1]}"
    return ",".join(map(str, ids))


def load_run(run_id, *, xvar, consistency_params=(), scope_label="PD", with_scope=True, scope_windows=None,
             loader=None):
    """One run, read-only: (dict of per-shot arrays, params, ScopePulses or None).
    ``loader``: called as ``atomdata`` is (e.g. a caching wrapper); None is
    ``waxa.atomdata``."""
    from waxa import atomdata
    from .scope_pulses import integrate_scope_pulses

    ad = (loader or atomdata)(int(run_id), roi_id="auto", lite=False, ignore_images=False)
    rid = int(np.ravel(ad.run_info.run_id)[0])
    names = [str(n) for n in ad.xvarnames]
    if names != [xvar]:
        raise ValueError(f"run {run_id}: expected the single xvar {xvar!r}, got {names}")
    t = np.asarray(ad.xvars[0], float).ravel()
    apd = np.asarray(ad.data.apd, float)
    if apd.ndim == 1:
        apd = apd[:, None]
    if apd.shape[0] != t.size:
        raise ValueError(f"run {run_id}: data.apd has {apd.shape[0]} shots, the xvar {t.size}")
    ts = np.asarray(getattr(ad, "timestamp_shot_end", np.array([])), float).ravel()
    info = dict(run_id=rid, datetime=_decode(getattr(ad.run_info, "run_datetime_str", "")),
                experiment=_expt_class(ad), timestamps=ts if ts.size == t.size else None,
                params={k: _scalar(getattr(ad.p, k)) for k in consistency_params if hasattr(ad.p, k)},
                data_complete=getattr(ad, "data_complete", None))
    scope = None
    if with_scope:
        sd = getattr(ad, "scope_data", None)
        if sd is None or scope_label not in sd:
            info["scope_missing"] = True
        else:
            tr = sd[scope_label][0]
            scope = integrate_scope_pulses(tr.t, tr.v, t_duration=float(ad.p.t_pci_pulse), n_pulses=apd.shape[1],
                                           t_between_pulses=float(ad.p.t_between_pulses_mu) * 1e-9,
                                           **(scope_windows or {}))
    return dict(t=t, apd=apd, info=info), ad.params, scope


def _decode(s):
    return s.decode() if isinstance(s, (bytes, bytearray)) else str(s)


def _expt_class(ad):
    code = getattr(getattr(ad, "experiment_code", None), "experiment", "") or ""
    for line in str(code).splitlines():
        if line.startswith("class "):
            return line.split("(")[0].replace("class ", "").strip()
    return ""


@dataclass
class PooledRuns:
    """Every shot of the pooled runs, ready for ``calibrate_readout``."""
    t: np.ndarray
    apd: np.ndarray
    run: np.ndarray
    timestamps: object          # per-shot times, or None when any run lacks them
    infos: list                 # per-run info dicts (see load_run)
    params: object              # the first run's params
    pulses_used: list           # 0-based
    scope: object               # ScopePulses of all shots, or None
    warnings: list


def pool_runs(run_ids, load, *, consistency_params=(), skip_first_pulse=False, pulses=None, with_scope=True):
    """Pool runs. ``load(run_id)`` returns what ``load_run`` does. Params in ``consistency_params`` that
    differ between runs are reported in ``warnings``; no run is left out."""
    run_ids = [int(r) for r in run_ids]
    T, A, R, TS, infos, scopes, params0 = [], [], [], [], [], [], None
    for rid in run_ids:
        d, prm, sc = load(rid)
        params0 = params0 if params0 is not None else prm
        T.append(d["t"]); A.append(d["apd"]); R.append(np.full(d["t"].size, d["info"]["run_id"]))
        TS.append(d["info"]["timestamps"]); infos.append(d["info"]); scopes.append(sc)
    P = {a.shape[1] for a in A}
    if len(P) != 1:
        raise ValueError(f"runs disagree on the number of APD pulses: {sorted(P)}")
    P = P.pop()
    pw = []
    for k in consistency_params:
        vals = [r["params"].get(k) for r in infos]
        vals_f = [v for v in vals if v is not None]
        if vals_f and not np.allclose(vals_f, vals_f[0], rtol=1e-9, atol=0, equal_nan=True):
            pw.append(f"{k} differs between runs: " + ", ".join(f"{r['run_id']}: {v}" for r, v in zip(infos, vals)))
    t = np.concatenate(T)
    apd = np.concatenate(A)
    run = np.concatenate(R)
    ts = np.concatenate(TS) if all(x is not None for x in TS) else None
    if pulses is not None:
        used = [int(p) - 1 for p in pulses]
    else:
        used = list(range(1 if (skip_first_pulse and P > 1) else 0, P))
    scope = None
    if with_scope and all(s is not None for s in scopes):
        scope = ScopePulses(integral=np.concatenate([s.integral for s in scopes]),
                            level=np.concatenate([s.level for s in scopes]),
                            baseline=np.concatenate([s.baseline for s in scopes]),
                            valid=np.concatenate([s.valid for s in scopes]),
                            pulse0_edge=scopes[0].pulse0_edge, pulse0_start=scopes[0].pulse0_start,
                            pulse0_start_auto=scopes[0].pulse0_start_auto, t_duration=scopes[0].t_duration,
                            t_between_pulses=scopes[0].t_between_pulses, windows=scopes[0].windows,
                            warnings=tuple(f"run {i['run_id']}: {w}" for i, s in zip(infos, scopes)
                                           for w in s.warnings),
                            problems=tuple(f"run {i['run_id']}: {p}" for i, s in zip(infos, scopes)
                                           for p in s.problems))
        starts = [s.pulse0_start for s in scopes]
        if np.ptp(starts) > 50e-9:
            pw.append("the detected optical start of pulse 0 differs between runs by "
                      f"{np.ptp(starts)*1e9:.0f} ns: " + ", ".join(f"{s*1e6:.3f} us" for s in starts))
    elif with_scope:
        pw.append("scope trace missing in at least one run: no photon number")
    return PooledRuns(t=t, apd=apd, run=run, timestamps=ts, infos=infos, params=params0, pulses_used=used,
                      scope=scope, warnings=pw)
