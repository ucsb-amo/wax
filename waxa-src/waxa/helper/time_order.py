"""Put any per-shot atomdata array in the order the shots were taken."""
import numpy as np


def time_ordered(ad, array, elapsed=False):
    """The values of a per-shot array in the order the shots were taken.

        t, vals = time_ordered(ad, 'atom_number')
        t, vals = time_ordered(ad, 'apd')                  # ad.data.apd
        t, vals = time_ordered(ad, 't_tof', elapsed=True)  # scanned value vs time
        t, vals = time_ordered(ad, ad.data.apd[..., 0] - ad.data.apd[..., 1])

    Args:
        ad: an atomdata, a slice of one, or an AtomdataVault. Not ``ad.avg``,
            ``ad.std`` or ``ad.sem``: their points are not single shots.
        array: the array itself, or its name. A name is looked up as a scanned
            variable, then on ``ad``, then in ``ad.data``; ``'data.apd'`` looks
            only in ``ad.data``. The leading axes must be the scan axes
            (``ad.xvardims``), as they are for everything atomdata makes.
        elapsed (bool): give ``t`` in seconds since the first returned shot
            instead of as unix timestamps. Defaults to False.

    Returns:
        tuple: ``(t, vals)``. ``t`` has shape ``(n_shots,)``, in seconds.
        ``vals`` has shape ``(n_shots, ...)``: the scan axes become one, and
        any others (pulses, pixels, trace samples) are kept.

    Times are ``ad.timestamp_shot_end``, or the atom image's timestamp on runs
    that did not record it. Shots with no time are left out, with a printed
    note. Raises ValueError if the run has no usable times.
    """
    dims = tuple(int(n) for n in np.atleast_1d(ad.xvardims))
    if isinstance(array, str):
        name, array = array, _array_by_name(ad, array, dims)
    else:
        name, array = 'array', np.asarray(array)

    # With several atom images per shot, atomdata adds them as a last scan axis.
    scan_dims = dims[:-1] if 'idx_pwa' in list(ad.xvarnames) else dims
    times = _shot_times(ad, scan_dims)
    if array.shape[:len(scan_dims)] != scan_dims:
        raise ValueError(f"time_ordered: {name} has shape {array.shape}, but its leading "
                         f"axes must be the scan axes {scan_dims}.")

    t = times.ravel()
    vals = array.reshape(t.size, *array.shape[len(scan_dims):])
    order = np.argsort(t, kind='stable')
    order = order[np.isfinite(t[order])]
    if order.size < t.size:
        print(f"[time_ordered] left out {t.size - order.size} of {t.size} shots, "
              f"which have no timestamp.")
    t, vals = t[order], vals[order]
    return (t - t[0] if elapsed else t), vals


def _array_by_name(ad, name, dims):
    names = [str(n) for n in ad.xvarnames]
    if name in names:
        axis = names.index(name)
        shape = [1] * len(dims)
        shape[axis] = -1
        return np.broadcast_to(np.reshape(ad.xvars[axis], shape), dims)
    in_data = name.startswith('data.')
    key = name[len('data.'):] if in_data else name
    for source in ([ad.data] if in_data else [ad, ad.data]):
        value = getattr(source, key, None)
        if value is not None:
            return np.asarray(value)
    raise ValueError(f"time_ordered: no array named {name!r} on this atomdata. "
                     f"ad.data has {list(ad.data.keys)}.")


def _shot_times(ad, scan_dims):
    """Unix time of each shot, shaped like the scan; NaN where there is none."""
    if getattr(ad.data, '_source', None) is not None:   # only the repeat siblings have one
        raise ValueError("time_ordered needs single shots, not ad.avg, ad.std or ad.sem. "
                         "Pass the atomdata itself.")
    # transpose_data moves neither the image timestamps nor, with several atom
    # images per shot, the shot end times.
    transposed = ad._analysis_tags.transposed if hasattr(ad, '_analysis_tags') else False
    several_images = 'idx_pwa' in list(ad.xvarnames)
    if not (transposed and several_images):
        t = _usable(getattr(ad, 'timestamp_shot_end', None))
        if t is not None and t.shape == scan_dims:
            return t
    if not transposed:
        t = _usable(getattr(ad, 'img_timestamp_atoms', None))
        if t is not None and several_images and t.ndim == len(scan_dims) + 1:
            t = t[..., 0]
        if t is not None and t.shape == scan_dims:
            return t
    raise ValueError("time_ordered: this run has no timestamp for each shot"
                     + (" that follows transpose_data. Use it before transposing."
                        if transposed else "."))


def _usable(times):
    if times is None:
        return None
    times = np.asarray(times, dtype=float)
    ok = np.isfinite(times) & (times > 0)   # 0 is an image slot never filled
    return np.where(ok, times, np.nan) if ok.any() else None
