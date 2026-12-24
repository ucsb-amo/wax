"""shuffle='block': the order itself, the stepping, and a run file written frame by frame through the real saver."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from waxa.data.shot_order import by_slot, frame_slots, payload_order, repeat_block_order
from waxx.base.scanner_parts.shot_grid import ShotGrid


def grid(*lists):
    g = ShotGrid()
    g.Nvars = len(lists)
    g.scan_xvars = [SimpleNamespace(values=np.array(v), counter=0, position=i) for i, v in enumerate(lists)]
    return g


def taken(g):
    """The scan loop's own stepping: the counters of every shot in the order taken."""
    out = []
    while True:
        out.append(tuple(x.counter for x in g.scan_xvars))
        if not g.step_scan():
            return out


@pytest.mark.parametrize("dims,reps", [((48,), (8,)), ((6, 5), (2, 1)), ((6, 6), (2, 3)), ((4,), (1,)), ((1,), (1,))])
def test_every_block_visits_every_point_once(dims, reps):
    order = repeat_block_order(dims, reps)
    n = int(np.prod(dims))
    assert sorted(order) == list(range(n))
    points = np.stack([i // r for i, r in zip(np.unravel_index(order, dims), reps)], 1)
    per = n // int(np.prod(reps))
    for b in range(int(np.prod(reps))):
        assert len({tuple(p) for p in points[b * per:(b + 1) * per].tolist()}) == per


def test_blocks_have_orders_of_their_own_and_axes_are_not_nested():
    order = repeat_block_order((40, 7), (2, 1), np.random.default_rng(1))
    a, b = order[:140], order[140:] - 7        # the second block visits repeat 1 of each point
    assert not np.array_equal(a, b)
    assert np.count_nonzero(np.diff(a // 7)) > 100      # the outer axis changes nearly every shot


def test_repeats_that_do_not_fit_are_refused():
    with pytest.raises(ValueError):
        repeat_block_order((7,), (2,))


def test_the_scan_visits_shot_order_and_values_stay_sorted():
    g = grid(np.repeat([3., 1., 2.], 2), [5, 4])
    g.set_block_order([2, 1])
    assert g.scan_xvars[0].values.tolist() == [1, 1, 2, 2, 3, 3] and g.scan_xvars[1].values.tolist() == [4, 5]
    seen = taken(g)
    assert [i * 2 + j for i, j in seen] == g.shot_order.tolist() and len(set(seen)) == 12
    assert all(type(x.counter) is int for x in g.scan_xvars)


def test_without_a_shot_order_the_stepping_is_the_nested_loop():
    assert taken(grid([1, 2], [1, 2, 3])) == [(i, j) for i in range(2) for j in range(3)]


def payload(order, n, pwa=1, **kw):
    return dict(shot_order=list(order), N_shots_with_repeats=n, N_pwa_per_shot=pwa, sort_idx=[], sort_N=[], **kw)


def test_bad_orders_are_refused():
    for bad in ([0, 0, 1], [0, 1], [1, 2, 3]):
        with pytest.raises(ValueError):
            payload_order(payload(bad, 3))
    with pytest.raises(ValueError):
        payload_order(dict(payload([0, 1, 2], 3), sort_idx=[[0, 1, 2]]))
    assert payload_order({"N_shots_with_repeats": 3}) is None and frame_slots(payload([], 3)) is None


@pytest.mark.parametrize("pwa", [1, 3])
def test_each_frame_lands_with_its_shot(pwa):
    order = repeat_block_order((6, 4), (3, 1))
    slots = frame_slots(payload(order, 24, pwa))
    per = pwa + 2
    file = np.full(24 * per, -1)
    file[slots] = np.arange(24 * per)
    for k, cell in enumerate(order):
        assert file[cell * per:(cell + 1) * per].tolist() == [k * per + j for j in range(per)]


def test_a_short_run_leaves_untaken_shots_empty():
    out = by_slot([10., 11.], np.array([2, 0, 1]), np.nan)
    assert out[2] == 10 and out[0] == 11 and np.isnan(out[1])


def test_shot_end_times_and_scope_traces_through_the_saver():
    from waxa.data.data_saver import DataSaver
    order = repeat_block_order((4, 3), (2, 1))
    p = payload(order, 12, xvardims=[4, 3], params={"t_tof": np.arange(4.)}, datavault={}, scope_data_taken=True,
                scope_data=[{"label": "s", "data": np.arange(12.).reshape(4, 3, 1, 1, 1) * np.ones((1, 1, 2, 2, 5))}])
    s = DataSaver.__new__(DataSaver)
    out = s._compute_end_run_outputs(p, dict(images=None, image_timestamps=None, external={}, torn=False), list(range(100, 112)))
    assert out["timestamp_shot_end"].shape == (4, 3)
    assert out["timestamp_shot_end"].ravel()[order].tolist() == list(range(100, 112))
    assert out["params"]["t_tof"].tolist() == [0, 1, 2, 3]
    v = out["scope"][0][2]
    assert v.reshape(12, -1)[order][:, 0].tolist() == list(range(12))
    short = s._compute_end_run_outputs(p, dict(images=None, image_timestamps=None, external={}, torn=False), [100, 101])
    assert np.isnan(short["timestamp_shot_end"]).sum() == 10


def test_the_writer_puts_frames_in_their_slots_and_the_file_records_the_order(tmp_path):
    from waxx.util.live_od.data.image_writer import SaveWorker
    order = repeat_block_order((5,), (1,))
    w = SaveWorker(None, None, 15, slots=frame_slots(payload(order, 5)))
    path = tmp_path / "f.hdf5"
    with h5py.File(path, "w") as f:
        f.create_group("data")
        w._f = f
        for j in range(15):
            w._write((np.full((4, 4), j, np.uint16), j, 1000. + j))
        im, t = f["data/images"][:, 0, 0], f["data/image_timestamps"][:]
    for k, cell in enumerate(order):
        assert im[3 * cell:3 * cell + 3].tolist() == [3 * k, 3 * k + 1, 3 * k + 2]
        assert t[3 * cell] == 1000. + 3 * k


def test_an_old_server_refuses_the_mode_before_a_run_id():
    from waxx.base.expt import Expt
    me = SimpleNamespace(shot_order=np.array([0]), run_info=SimpleNamespace(save_data=1),
                         live_od_client=SimpleNamespace(poll=lambda: {"features": {"put_data": True}}))
    with pytest.raises(RuntimeError, match="cannot store"):
        Expt._check_liveod_takes_shot_order(me)
    me.live_od_client.poll = lambda: {"features": {"shot_order": True}}
    Expt._check_liveod_takes_shot_order(me)
    me.shot_order, me.live_od_client = None, None
    Expt._check_liveod_takes_shot_order(me)


@pytest.mark.parametrize("warm", [False, True])
def test_a_liveod_swapped_for_an_old_one_after_prepare_is_refused(monkeypatch, warm):
    from waxx.base.expt import Expt
    from waxx.util.device_state import queue_gate
    monkeypatch.setattr(queue_gate, "is_warm", lambda: warm)
    sent = []
    me = SimpleNamespace(
        shot_order=np.array([0]), _reservation=None, run_info=SimpleNamespace(save_data=1),
        live_od_client=SimpleNamespace(poll=lambda: {"features": {}}, init_run=lambda p: sent.append(p)),
        _liveod_has_reserve=lambda c: False, _restamp_run_time_now=lambda: None,
        _serialize_init_payload=lambda: {})
    me._check_liveod_takes_shot_order = lambda: Expt._check_liveod_takes_shot_order(me)
    with pytest.raises(RuntimeError, match="cannot store"):
        Expt._start_liveod_run(me)
    assert not sent


def test_acquisition_order_of_a_partial_block_run():
    from waxa.atomdata_base import atomdata_base
    me = SimpleNamespace(timestamp_shot_end=np.array([12., 10., np.nan, 11.]), xvardims=[4],
                         run_info=SimpleNamespace(run_id=1, shot_order=np.array([1, 3, 0, 2])))
    assert atomdata_base.acquisition_order(me).tolist() == [1, 3, 0, 2]
    del me.run_info.shot_order
    assert atomdata_base.acquisition_order(me).tolist() == [0, 1, 2, 3]     # as before


@pytest.mark.parametrize("shuffle,kind", [(True, "block"), ("block", "block"), ("axis", "axis"), (False, None)])
def test_what_each_shuffle_argument_means(shuffle, kind):
    from waxx.base.scanner import Scanner
    done = []
    me = SimpleNamespace(run_info=SimpleNamespace(imaging_type=None), params=SimpleNamespace(N_pwa_per_shot=1, compute_derived=lambda: None),
                         xvarnames=["a"], scan_xvars=[SimpleNamespace(values=[1, 2])], plug_in_xvars=lambda: None,
                         repeat_xvars=lambda N_repeats: None, set_block_order=lambda r: done.append("block"),
                         shuffle_xvars=lambda: done.append("axis"), get_N_img=lambda: 1, prepare_image_array=lambda: None)
    try:
        Scanner.init_xvars(me, shuffle)
    except AttributeError:
        pass                                    # what follows the shuffle needs a whole experiment
    assert done == ([kind] if kind else [])


def test_a_run_without_liveod_is_not_refused():
    from waxx.base.expt import Expt
    for client in ({}, {"live_od_client": None}):
        Expt._check_liveod_takes_shot_order(SimpleNamespace(shot_order=np.array([0]), run_info=SimpleNamespace(save_data=1), **client))


def test_an_unknown_shuffle_word_is_refused():
    from waxx.base.scanner import Scanner
    me = SimpleNamespace(run_info=SimpleNamespace(imaging_type=None), params=SimpleNamespace(N_pwa_per_shot=1), xvarnames=["a"],
                         scan_xvars=[SimpleNamespace(values=[1, 2])], plug_in_xvars=lambda: None, repeat_xvars=lambda N_repeats: None)
    with pytest.raises(ValueError, match="shuffle="):
        Scanner.init_xvars(me, "nested")
