"""ROIs of full-resolution pixels applied to a run binned on the camera."""
import h5py
import numpy as np
import pandas as pd
import pytest

from waxa.roi import ROI, UNBINNED, file_binning, rescale_box


def _run_file(path, binning, roi=None, side=512):
    with h5py.File(path, "w") as f:
        f["data/images"] = np.zeros((3, side // binning, side // binning), np.uint16)
        f["camera_params/sensor_roi"] = np.array([0, 512, 0, 512, binning, binning])
        if roi is not None:
            f.attrs["roix"], f.attrs["roiy"] = roi
    return str(path)


class Talk:
    def __init__(self, files, xlsx=None):
        self.files, self.roi_csv_path = files, xlsx

    def get_data_file(self, rid, lite=False, path=""):
        return self.files[rid], rid


def test_rescale_rounds_outward_and_keeps_the_blank_box():
    b4 = (4, 4)
    assert rescale_box([9, 21], [8, 16], UNBINNED, b4) == ([2, 6], [2, 4])
    assert rescale_box([2, 6], [2, 4], b4, UNBINNED) == ([8, 24], [8, 16])
    assert rescale_box([-1, -1], [-1, -1], UNBINNED, b4) == ([-1, -1], [-1, -1])
    assert rescale_box([9, 21], [8, 16], b4, b4) == ([9, 21], [8, 16])


def test_a_file_without_the_field_is_unbinned(tmp_path):
    with h5py.File(tmp_path / "a.hdf5", "w"):
        pass
    assert file_binning(str(tmp_path / "a.hdf5")) == (1, 1)
    assert file_binning(_run_file(tmp_path / "b.hdf5", 4)) == (4, 4)


@pytest.mark.parametrize("binning, want", [(1, ([200, 280], [100, 180])),
                                           (4, ([50, 70], [25, 45]))])
def test_spreadsheet_and_other_run_boxes_follow_the_binning(tmp_path, binning, want):
    xlsx = tmp_path / "roi.xlsx"
    pd.DataFrame([["k", 200, 280, 100, 180]],
                 columns=["key", "roix0", "roix1", "roiy0", "roiy1"]).to_excel(xlsx, index=False)
    files = {1: _run_file(tmp_path / "1.hdf5", binning),
             2: _run_file(tmp_path / "2.hdf5", 1, ([200, 280], [100, 180]))}
    talk = Talk(files, str(xlsx))
    for roi_id in ("k", 2):
        roi = ROI(run_id=1, roi_id=roi_id, server_talk=talk, printouts=False)
        assert (list(roi.roix), list(roi.roiy)) == want


def test_a_runs_own_box_is_in_its_own_pixels(tmp_path):
    talk = Talk({1: _run_file(tmp_path / "1.hdf5", 4, ([50, 70], [25, 45]))})
    roi = ROI(run_id=1, server_talk=talk, printouts=False)
    assert (list(roi.roix), list(roi.roiy)) == ([50, 70], [25, 45])
