"""atomdata's run-file opens take no HDF5 lock, so the file's own attributes
decide whether a run is still being written. No file is touched here except
fresh HDF5 files in tmp_path."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import h5py
import pytest

import waxa.atomdata_base as ab

HOUR = 3600.0


class _Attrs:
    def __init__(self, **attrs):
        self.attrs = attrs


@pytest.mark.parametrize("attrs", [{}, {"run_complete": True},
                                   {"run_complete": False, "run_finalized": True}])
def test_finished_files(attrs):
    assert ab.run_file_state(_Attrs(**attrs), "x", now=10 * HOUR, mtime=10 * HOUR) == "finished"


def test_unfinalized_file_is_in_progress_while_it_changes_then_unfinalized():
    f = _Attrs(run_complete=False)
    assert ab.run_file_state(f, "x", now=10 * HOUR, mtime=10 * HOUR - 60) == "in_progress"
    assert ab.run_file_state(f, "x", now=10 * HOUR, mtime=8 * HOUR) == "unfinalized"


def _write(path, **attrs):
    with h5py.File(path, "w") as f:
        f.create_group("data")
        for k, v in attrs.items():
            f.attrs[k] = v


def test_open_refuses_a_run_still_being_written(tmp_path):
    path = str(tmp_path / "run.hdf5")
    _write(path, run_complete=False)                       # just written: mtime is now
    with pytest.raises(ab.RunFileInProgressError):
        ab.open_run_file(path, "direct")


def test_open_reads_a_finished_run(tmp_path):
    path = str(tmp_path / "run.hdf5")
    _write(path, run_complete=True)
    before = open(path, "rb").read()
    f, used = ab.open_run_file(path, "direct")
    with f:
        assert used == "direct"
    assert open(path, "rb").read() == before


def test_open_warns_on_an_old_unfinalized_run(tmp_path):
    path = str(tmp_path / "run.hdf5")
    _write(path, run_complete=False)
    old = os.path.getmtime(path) - 2 * HOUR
    os.utime(path, (old, old))
    with pytest.warns(UserWarning, match="never finalized"):
        f, _ = ab.open_run_file(path, "direct")
    f.close()
