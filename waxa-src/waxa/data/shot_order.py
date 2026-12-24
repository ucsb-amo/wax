"""The repeat-block random scan order (``finish_prepare(shuffle='block')``).

``shot_order[k]`` is the grid cell (flat, C order) of the k-th shot taken. The xvars
keep their declared, sorted values and the scan counters jump from cell to cell, so
everything stored by its counters is in final order as it comes. Only what liveOD
receives by arrival (camera frames, shot-end times) needs this list to find its slot,
and it goes there directly: the END_RUN save has nothing to read back or reorder.

In the run file: ``run_info/shot_order`` and ``run_info/scan_order_scheme`` = "random",
written at the start of the run.
"""
import numpy as np

SCHEME = "random"


def repeat_block_order(xvardims, repeats, rng=None):
    """The whole grid in ``prod(repeats)`` blocks. Each block visits every distinct point
    of the scan once, in a random order of its own over all axes together.

    ``xvardims``: points per axis, repeats included. ``repeats``: repeats per axis, a
    point's repeats lying next to each other on it (np.repeat, then sorted)."""
    dims, reps = [int(n) for n in xvardims], [int(r) for r in repeats]
    if len(dims) != len(reps) or any(r < 1 or n % r for n, r in zip(dims, reps)):
        raise ValueError(f"repeats {reps} do not fit a scan of {dims} points")
    rng = np.random.default_rng() if rng is None else rng
    cell = np.arange(int(np.prod(dims)))
    index = np.unravel_index(cell, dims)
    block = np.ravel_multi_index([i % r for i, r in zip(index, reps)], reps)
    return np.concatenate([rng.permutation(cell[block == b]) for b in range(int(np.prod(reps)))])


def payload_order(payload):
    """The shot order an INIT_RUN / END_RUN payload names, or None. Raises ValueError for
    a list that does not visit every shot of the run exactly once."""
    order = payload.get("shot_order")
    if order is None or len(order) == 0:
        return None
    order = np.asarray(order, dtype=int)
    n = int(payload["N_shots_with_repeats"])
    if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError(f"shot_order does not visit each of the run's {n} shots once")
    if payload.get("sort_idx"):
        raise ValueError("a run has either a shot_order or a sort_idx, not both")
    return order


def frame_slots(payload):
    """``slots[j]`` = final index in ``data/images`` of the j-th frame to arrive; None for
    a run without a shot order (its frames are stored as they arrive)."""
    order = payload_order(payload)
    if order is None:
        return None
    per_shot = int(payload["N_pwa_per_shot"]) + 2
    return (order[:, None] * per_shot + np.arange(per_shot)).ravel()


def by_slot(arr, order, fill):
    """``arr`` (first axis: shots as taken, possibly fewer than planned) at its final slots;
    a shot that was never taken holds ``fill``."""
    arr = np.asarray(arr)
    n = min(len(arr), len(order))
    out = np.full((len(order),) + arr.shape[1:], fill, dtype=arr.dtype)
    out[order[:n]] = arr[:n]
    return out
