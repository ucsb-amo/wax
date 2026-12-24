"""time_ordered: any per-shot array, sorted by when its shot was taken. The run
files are made and finished the way liveOD does it, in pytest's temp folder."""
from types import SimpleNamespace

import numpy as np
import pytest

from end_run_helpers import make_run_file, finish_run
from test_vault_shot_end_times import _flat_chunk, _flat_vault, _stamp
from waxa.atomdata import atomdata
from waxa.data.shot_order import repeat_block_order
from waxa.helper import time_ordered

DATE = "2026-10-09"
T0 = 1.8e9
RNG = np.random.default_rng(3)


def _load_run(folder, xvars, shuffle=True, stamps=True, order=None, n_taken=None):
    """Load a scan taken in a shuffled order: each axis shuffled (sort_idx),
    or cell by cell in ``order`` (shot_order), stopping after ``n_taken`` shots.
    ``data.shot`` is the number of each shot in the order taken, and
    ``data.apd`` is (shot, 10*shot)."""
    dims = [len(v) for v in xvars.values()]
    n = int(np.prod(dims))
    folder.mkdir(parents=True, exist_ok=True)
    path = str(folder / f"0090010_{DATE}_12-00-00_FakeExpt.hdf5")
    sort_N = sorted(set(dims)) if shuffle else []
    perms = {N: RNG.permutation(N) for N in sort_N}
    width = max(dims)
    sort_idx = [np.pad(perms[N], (0, width - N), constant_values=-1).tolist() for N in sort_N]
    # the experiment holds each xvar in the order it steps through it
    taken = {k: [float(v[i]) for i in perms.get(len(v), range(len(v)))] for k, v in xvars.items()}
    shot = np.arange(n, dtype=float).reshape(dims)
    if order is not None:       # the k-th shot taken is at cell order[k]
        shot = np.argsort(order).astype(float).reshape(dims)
    c = {"shot": shot, "apd": np.stack([shot, 10 * shot], axis=-1)}
    params = dict(taken, N_repeats=1, N_pwa_per_shot=1, N_shots=n, N_shots_with_repeats=n, N_img=0)
    shapes = {k: {"shape": tuple(v.shape), "dtype": "float64", "external": False, "fill": np.nan}
              for k, v in c.items()}
    named = {} if order is None else {"shot_order": [int(i) for i in order]}
    ds = make_run_file(path, {
        **named, "N_shots_with_repeats": n, "N_pwa_per_shot": 1,
        "capture_images": False, "xvarnames": list(xvars), "sort_idx": sort_idx, "sort_N": sort_N,
        "datavault_shapes": shapes, "params": params, "camera_params": {}, "run_date_str": DATE,
        "run_datetime_str": f"{DATE}_12-00-00", "expt_class": "FakeExpt"}, run_id=90010)
    finish_run(ds, path, {
        **named,
        "params": params,
        "datavault": {k: {"data": v, "data_gotten": True, "external": False} for k, v in c.items()},
        "sort_idx": sort_idx, "sort_N": sort_N, "xvardims": dims, "N_shots_with_repeats": n,
        "N_pwa_per_shot": 1, "capture_images": False, "scope_data_taken": False, "scope_data": [],
        "expt_filepath": "", "expt_file_text": "", "params_file_text": "", "base_class_texts": {},
        "extra_file_texts": {}}, shot_timestamps=[T0 + 5. * i for i in range(n_taken or n)] if stamps else None)
    return atomdata(path=path, roi_id="auto", lite=False, ignore_images=True), taken


SCANS = {"one": {"a": np.arange(7.)}, "repeats": {"a": np.repeat(np.arange(4.), 3)},
         "two": {"a": np.arange(3.), "b": np.arange(5.)}, "square": {"a": np.arange(4.), "b": np.arange(4.)}}


@pytest.mark.parametrize("scan", SCANS)
def test_shuffled_scan_comes_back_in_the_order_taken(tmp_path, scan):
    ad, taken = _load_run(tmp_path / DATE, SCANS[scan])
    n = ad.data.shot.size
    assert not np.array_equal(ad.data.shot.ravel(), np.arange(n))     # it was shuffled
    t, vals = time_ordered(ad, "shot")
    assert np.array_equal(t, T0 + 5. * np.arange(n))
    assert np.array_equal(vals, np.arange(n))
    # any other axes stay with their shot
    _, apd = time_ordered(ad, "data.apd")
    assert np.array_equal(apd, np.stack([np.arange(n), 10. * np.arange(n)], axis=-1))
    # an array worked out from the data
    t, diff = time_ordered(ad, ad.data.apd[..., 1] - ad.data.apd[..., 0], elapsed=True)
    assert np.array_equal(t, 5. * np.arange(n)) and np.array_equal(diff, 9. * np.arange(n))
    # the scanned values, as the experiment stepped through them
    grid = np.meshgrid(*taken.values(), indexing="ij")
    for name, expect in zip(taken, grid):
        assert np.array_equal(time_ordered(ad, name)[1], expect.ravel())


@pytest.mark.parametrize("xvars, repeats", [
    ({"a": np.repeat(np.arange(4.), 3)}, [3]),
    ({"a": np.repeat(np.arange(3.), 2), "b": np.arange(5.)}, [2, 1]),
    ({"a": np.repeat(np.arange(2.), 2), "b": np.arange(4.)}, [2, 1])])
def test_scan_shuffled_over_the_whole_grid(tmp_path, capsys, xvars, repeats):
    dims = [len(v) for v in xvars.values()]
    n = int(np.prod(dims))
    order = repeat_block_order(dims, repeats, rng=np.random.default_rng(5))
    ad, _ = _load_run(tmp_path / DATE, xvars, shuffle=False, order=order)
    assert np.array_equal(ad.run_info.shot_order, order) and not np.array_equal(order, np.arange(n))
    t, vals = time_ordered(ad, "shot")
    assert np.array_equal(t, T0 + 5. * np.arange(n)) and np.array_equal(vals, np.arange(n))
    assert np.array_equal(time_ordered(ad, "apd")[1][:, 1], 10. * np.arange(n))
    for name, grid in zip(xvars, np.meshgrid(*xvars.values(), indexing="ij")):
        assert np.array_equal(time_ordered(ad, name)[1], grid.ravel()[order])
    # each repeat block visits every point once
    points = np.stack([time_ordered(ad, name)[1] for name in xvars], axis=-1)
    first = points[:n // int(np.prod(repeats))]
    assert len(np.unique(first, axis=0)) == len(first)
    # stopped early: only the shots taken come back
    ad, _ = _load_run(tmp_path / "short" / DATE, xvars, shuffle=False, order=order, n_taken=5)
    capsys.readouterr()
    assert np.array_equal(time_ordered(ad, "shot")[1], np.arange(5))
    assert f"left out {n - 5} of {n} shots" in capsys.readouterr().out


def test_order_survives_transpose_reshuffle_and_slicing(tmp_path):
    ad, _ = _load_run(tmp_path / DATE, SCANS["square"])
    part = ad.slice_atomdata(which_shot_idx=[1, 3])
    t, vals = time_ordered(part, "shot")
    assert vals.size == 8 and np.array_equal(t, T0 + 5. * vals) and np.all(np.diff(t) > 0)
    ad.transpose_data()
    assert np.array_equal(time_ordered(ad, "shot")[1], np.arange(16))
    ad, _ = _load_run(tmp_path / "one" / DATE, SCANS["one"])
    ad.reshuffle()
    assert np.array_equal(time_ordered(ad, "shot")[1], np.arange(7))


def test_repeat_averages_are_refused(tmp_path):
    ad, _ = _load_run(tmp_path / DATE, SCANS["repeats"])
    for sibling in (ad.avg, ad.std, ad.sem):
        with pytest.raises(ValueError, match="single shots"):
            time_ordered(sibling, "shot")


def test_errors_are_plain(tmp_path):
    ad, _ = _load_run(tmp_path / DATE, SCANS["two"])
    with pytest.raises(ValueError, match="no array named 'nope'"):
        time_ordered(ad, "nope")
    with pytest.raises(ValueError, match="must be the scan axes"):
        time_ordered(ad, np.zeros((5, 3)))
    ad, _ = _load_run(tmp_path / "untimed" / DATE, SCANS["two"], stamps=False)
    with pytest.raises(ValueError, match="no timestamp for each shot"):
        time_ordered(ad, "shot")


def _with_images(t_img, transposed=False, names=("a", "b"), t_end=()):
    t_img = np.asarray(t_img, dtype=float)
    return SimpleNamespace(
        xvarnames=list(names), xvardims=np.array(t_img.shape), data=SimpleNamespace(keys=[]),
        xvars=[np.arange(n) for n in t_img.shape], img_timestamp_atoms=t_img,
        timestamp_shot_end=np.asarray(t_end, dtype=float),
        _analysis_tags=SimpleNamespace(transposed=transposed), atom_number=t_img - T0)


def test_older_runs_use_the_atom_image_times(capsys):
    t_img = T0 + np.array([[3., 1.], [2., 4.]])
    t, vals = time_ordered(_with_images(t_img), "atom_number")
    assert np.array_equal(vals, [1, 2, 3, 4]) and np.array_equal(t, T0 + vals)
    # transpose_data leaves the image times behind, so they no longer match
    with pytest.raises(ValueError, match="before transposing"):
        time_ordered(_with_images(t_img, transposed=True), "atom_number")
    t_img[0, 0] = 0.        # an image that never arrived
    _, vals = time_ordered(_with_images(t_img), "atom_number")
    assert np.array_equal(vals, [1, 2, 4])
    assert "left out 1 of 4 shots" in capsys.readouterr().out


def test_several_atom_images_per_shot_stay_with_their_shot():
    t_img = T0 + np.array([[30., 31.], [10., 11.], [20., 21.]])
    for t_end in ((), T0 + np.array([35., 15., 25.])):
        ad = _with_images(t_img, names=("a", "idx_pwa"), t_end=t_end)
        t, vals = time_ordered(ad, "atom_number")
        assert np.array_equal(vals, [[10, 11], [20, 21], [30, 31]])
        assert np.array_equal(t, np.sort(t_end) if len(t_end) else T0 + vals[:, 0])


def test_vault_goes_across_its_runs(monkeypatch, capsys):
    xa, xb, xc = [3., 1., 2.], [2.5, .5], [4.]
    v, _ = _flat_vault(monkeypatch, [_flat_chunk(7, xa, _stamp(7, xa)), _flat_chunk(5, xb, _stamp(5, xb)),
                                     _flat_chunk(9, xc)])
    t, vals = time_ordered(v, "an")
    assert np.array_equal(vals, [5000.5, 5002.5, 7001., 7002., 7003.]) and np.all(np.diff(t) > 0)
    assert "left out 1 of 6 shots" in capsys.readouterr().out     # run 9 has no times
