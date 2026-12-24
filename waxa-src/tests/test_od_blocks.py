"""atomdata's OD from raw counts summed in 4x4 blocks (default), and no_binning."""
import h5py
import numpy as np
import pytest

from synthetic_run_file import make_loadable_run
from waxa import atomdata
from waxa.atomdata_base import OD_BINNING_WARNING
from waxa.config.img_types import img_types
from waxa.data.server_talk import server_talk
from waxa.image_processing.compute_ODs import compute_OD, spread_blocks, sum_blocks

PY, PX = 42, 50                         # not multiples of 4
BOX = ([6, 41], [9, 38])                # x, y: not on block edges


def _frames(n=4, light=60., od_peak=1.5, seed=1):
    """(atoms, light, dark) x n: a Gaussian cloud, Poisson counts, read noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:PY, :PX]
    od = od_peak * np.exp(-((x - 24) ** 2 + (y - 22) ** 2) / (2 * 5. ** 2))

    def dark():
        return 100 + rng.normal(0, 4, (PY, PX))

    out = []
    for _ in range(n):
        out += [rng.poisson(light * np.exp(-od)) + dark(),
                rng.poisson(light, (PY, PX)) + dark(), dark()]
    return np.array(out).round().astype(np.uint16), od


def _run(tmp_path, frames, imaging_type=img_types.ABSORPTION, sensor_roi=None):
    path = make_loadable_run(tmp_path / "2026-10-05", {"apd": np.arange(4.)})
    with h5py.File(path, "a") as f:
        for name, value in {"data/images": frames,
                            "data/image_timestamps": np.arange(len(frames), dtype=float),
                            "run_info/imaging_type": imaging_type,
                            "params/N_pwa_per_shot": 1,
                            "params/N_shots_with_repeats": len(frames) // 3,
                            "camera_params/pixel_size_m": 16e-6,
                            "camera_params/magnification": 18.6,
                            "camera_params/sensor_roi": sensor_roi}.items():
            if name in f:
                del f[name]
            if value is not None:
                f[name] = value
        f.attrs["has_images"] = True
    return path


def _load(tmp_path, path, **kw):
    return atomdata(0, roi_id=BOX, path=path, server_talk=server_talk(data_dir=str(tmp_path)), **kw)


def test_blocks_sum_the_counts_and_spread_back():
    im = np.arange(PY * PX, dtype=np.uint16).reshape(PY, PX)
    s = sum_blocks(im, 4)
    assert s.shape == (11, 13) and s.sum() == im.sum()
    assert s[1, 2] == im[4:8, 8:12].sum() and s[-1, -1] == im[40:, 48:].sum()
    full = spread_blocks(s, 4, im.shape)
    assert full.shape == im.shape and (full[4:8, 8:12] == s[1, 2]).all()


def test_uniform_blocks_give_the_same_od():
    a, l, d = (np.full((8, 8), v, np.uint16) for v in (50, 90, 10))
    assert np.allclose(compute_OD(a, l, d, block=4), compute_OD(a, l, d))


def test_default_is_blocks_with_the_warning_and_no_binning_is_the_old_od(tmp_path, capsys):
    frames, true_od = _frames()
    path = _run(tmp_path, frames)
    ad = _load(tmp_path, path)
    assert capsys.readouterr().out.count(OD_BINNING_WARNING) == 1
    px = _load(tmp_path, path, no_binning=True)
    assert OD_BINNING_WARNING not in capsys.readouterr().out

    a, l, d = frames[0::3], frames[1::3], frames[2::3]
    (x0, x1), (y0, y1) = BOX
    assert np.array_equal(px.od, compute_OD(a, l, d)[:, y0:y1, x0:x1])
    assert np.array_equal(ad.od, compute_OD(a, l, d, block=4, clip=False)[:, y0:y1, x0:x1])
    assert ad.od.min() < 0 and px.od.min() == 0
    # same grid, same axes, same frames; the crop is that of the full frame
    assert ad.od.shape == px.od.shape and np.array_equal(ad.axis_x, px.axis_x)
    assert np.array_equal(ad.images, frames)
    for one in (ad, px):
        assert np.array_equal(one.od, one.roi.crop(one.od_raw))
    # the count is closer to the truth
    truth = true_od[y0:y1, x0:x1].sum()

    def err(one):
        return abs(one.integrated_od.mean() / truth - 1)
    assert err(ad) < 0.5 * err(px)


def test_clip_only_sets_negative_od_to_zero():
    a, l, d = _frames()[0][:3]
    for block in (1, 4):
        kept = compute_OD(a, l, d, block=block, clip=False)
        assert kept.min() < 0
        assert np.array_equal(np.maximum(kept, 0), compute_OD(a, l, d, block=block))


def test_a_slice_keeps_the_choice(tmp_path):
    path = _run(tmp_path, _frames()[0])
    for flag, block in ((False, 4), (True, 1)):
        ad = _load(tmp_path, path, no_binning=flag)
        assert ad._od_block() == ad._copy_self_for_slice()._od_block() == block


@pytest.mark.parametrize("kw", [dict(sensor_roi=[0, 512, 0, 512, 4, 4]),
                                dict(imaging_type=img_types.DISPERSIVE)])
def test_not_binned_again_on_camera_binned_or_dispersive_images(tmp_path, capsys, kw):
    path = _run(tmp_path, _frames()[0], **kw)
    ad = _load(tmp_path, path)
    assert OD_BINNING_WARNING not in capsys.readouterr().out
    od = ad.od if "imaging_type" in kw else np.maximum(ad.od, 0)   # no_binning also clips
    assert np.array_equal(od, _load(tmp_path, path, no_binning=True).od)
