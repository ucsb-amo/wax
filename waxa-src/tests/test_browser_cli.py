"""The read-only browser CLI finds runs through the browser index and never writes it.

All files are fakes in a temp dir; nothing touches the data drive.
"""

import json
import os
import time
from datetime import date

import h5py
import numpy as np
import pytest

from waxa.browser import cli
from waxa.browser.run_summary import RunSummary

DAY = date(2026, 8, 25)


def _write_run(root, run_id, expt, xvar, values, extra_params=None):
    folder = os.path.join(root, DAY.isoformat())
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{run_id:07d}_2026-08-25_12-00-00_{expt}.hdf5")
    with h5py.File(path, "w") as f:
        f.attrs["xvarnames"] = [xvar]
        f.attrs["run_id"] = run_id
        f.attrs["run_date_str"] = DAY.isoformat()
        f.attrs["run_datetime_str"] = "2026-08-25_12-00-00"
        f.attrs["expt_class"] = expt
        f.create_dataset(f"params/{xvar}", data=np.asarray(values))
        for k, v in (extra_params or {}).items():
            f.create_dataset(f"params/{k}", data=v)
        f.create_dataset("data/apd", data=np.zeros(len(values)))
    old = time.time() - 7200
    os.utime(path, (old, old))
    return path


def _write_index_fixture(d):
    """A browser-index JSON fixture for runs 100-102, as the GUI would have written it."""
    entries = {}
    for rid, expt, xvar in ((100, "rabi_scan", "t_raman_pulse"), (101, "gm_tof", "t_tof"), (102, "ramsey", "t_ramsey")):
        path = os.path.join(d, DAY.isoformat(), f"{rid:07d}_2026-08-25_12-00-00_{expt}.hdf5")
        st = os.stat(path)
        summary = RunSummary(
            run_id=rid, experiment_name=expt, experiment_filepath=expt, run_date_str=DAY.isoformat(),
            run_datetime_str="2026-08-25_12-00-00", filepath=path, xvarnames=[xvar], xvardims=(3,),
            data_container_keys=["apd"], has_scope_data=False,
        )
        entries[path] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "summary": summary.to_cache_dict()}
    payload = {"version": 2, "entries": entries, "folder_index": {DAY.isoformat(): [100, 102, 3]}}
    with open(os.path.join(d, ".waxa_browser_cache.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    d = str(tmp_path)
    _write_run(d, 100, "rabi_scan", "t_raman_pulse", np.linspace(0, 40e-6, 5), {"t_tof": 1e-3})
    _write_run(d, 101, "gm_tof", "t_tof", np.linspace(10e-3, 20e-3, 4), {"t_tof_apd": 2e-4})
    _write_run(d, 102, "ramsey", "t_ramsey", np.linspace(0, 2e-3, 3), {"t_tof": 5e-3})
    _write_index_fixture(d)
    monkeypatch.setenv("data", d)
    return d


def _index_stat(d):
    st = os.stat(os.path.join(d, ".waxa_browser_cache.json"))
    return st.st_mtime_ns, st.st_size


def test_parse_run_ids_ranges_and_shorthand():
    assert cli.parse_run_ids(["96468-71"]) == [96468, 96469, 96470, 96471]
    assert cli.parse_run_ids(["5,7", "10-12"]) == [5, 7, 10, 11, 12]


def test_find_filters_by_expt_xvar_and_param(fake_root, capsys):
    before = _index_stat(fake_root)
    cli.main(["find", "--expt", "rabi|ramsey", "--ids"])
    assert capsys.readouterr().out.split() == ["102", "100"]
    cli.main(["find", "--xvar", "^t_tof$", "--ids"])
    assert capsys.readouterr().out.split() == ["101"]
    cli.main(["find", "--param", "t_tof>2e-3", "--ids"])
    assert capsys.readouterr().out.split() == ["102", "101"]
    cli.main(["find", "--data", "apd", "--ids", "100-101"])
    assert capsys.readouterr().out.split() == ["101", "100"]
    assert _index_stat(fake_root) == before  # read-only toward the drive


def test_show_and_lookup_of_unindexed_run(fake_root, capsys):
    _write_run(fake_root, 103, "late_run", "t_hold", np.linspace(0, 1, 2))
    before = _index_stat(fake_root)
    cli.main(["show", "103", "--params", "t_hold"])
    out = capsys.readouterr().out
    assert "run 103" in out and "t_hold" in out
    assert _index_stat(fake_root) == before


def test_count_by_expt(fake_root, capsys):
    cli.main(["count", "--by", "expt", "--json"])
    out = capsys.readouterr().out
    assert '"gm_tof"' in out and '"rabi_scan"' in out
