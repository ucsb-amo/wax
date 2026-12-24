"""AndorParams run-owned fields (trigger_mode, frame_transfer, sensor_roi) and
the Scanner hook that checks them before a run id is reserved."""
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

from waxa.dummy.camera_params import CameraParams
from waxx.control.cameras.camera_param_classes import (AndorParams, APDParams, BaslerParams,
                                                       RunFieldRefused, check_andor_run_fields)

FULL = (0, 512, 0, 512, 1, 1)
REPO = Path(__file__).resolve().parents[3]


def payload_view(params):
    """What INIT_RUN (and so camera_params/ in the file) gets: the filter in
    Expt._serialize_init_payload."""
    return {k: v for k, v in vars(params).items() if not k.startswith('_')}


# -- defaults -----------------------------------------------------------------
def test_defaults_reproduce_today():
    p = AndorParams()
    assert p.trigger_mode == "ext"
    assert p.frame_transfer == 0
    assert p.sensor_roi == FULL
    assert p.baseline_clamp == 1
    assert p.resolution == (512, 512)
    p.prepare_for_run()
    assert p.resolution == (512, 512)
    assert (p.trigger_mode, p.frame_transfer, p.sensor_roi) == ("ext", 0, FULL)


def test_class_constants_are_not_recorded_as_settings():
    view = payload_view(AndorParams())
    for const in ("DETECTOR_SHAPE", "RUN_TRIGGER_MODES", "LIVE_TRIGGER_MODES",
                  "RUN_FRAME_TRANSFER", "ALLOW_SENSOR_CROP"):
        assert const not in view
    for field in ("trigger_mode", "frame_transfer", "sensor_roi", "baseline_clamp"):
        assert field in view


def test_every_recorded_value_is_storable():
    # h5py cannot store None; data_saver drops such keys silently (B2)
    p = AndorParams()
    p.select_imaging_type(0)
    p.prepare_for_run()
    for k, v in payload_view(p).items():
        assert v is not None, k
        assert np.asarray(v).dtype != object, k


# -- refusals -----------------------------------------------------------------
@pytest.mark.parametrize("field, value, words", [
    ("trigger_mode", "int", "runs accept only ('ext',)"),
    ("trigger_mode", "ext_start", "ext_start free-runs"),
    ("trigger_mode", b"ext_exp", "runs accept only"),
    ("trigger_mode", None, "must be a string"),
    ("frame_transfer", 1, "frame transfer is never used"),
    ("frame_transfer", True, "frame transfer is never used"),
    ("frame_transfer", None, "must be an integer"),
    ("frame_transfer", 0.5, "must be an integer"),
    ("sensor_roi", (0, 256, 0, 512, 1, 1), "only the full frame"),
    ("sensor_roi", (0, 512, 128, 384, 1, 1), "only the full frame"),
    ("sensor_roi", (0, 512, 0, 512, 2, 2), "binning 2x2 is not accepted"),
    ("sensor_roi", (0, 512, 0, 512, 1, 4), "binning 1x4 is not accepted"),
    ("sensor_roi", (0, 512, 0, 512), "must be 6 integers"),
    ("sensor_roi", None, "must be 6 integers"),
    ("sensor_roi", "full", "must be 6 integers"),
    ("sensor_roi", (0, 512.5, 0, 512, 1, 1), "must be an integer"),
])
def test_prepare_for_run_refuses_naming_rule_and_value(field, value, words):
    p = AndorParams(**{field: value})
    with pytest.raises(ValueError) as err:
        p.prepare_for_run()
    assert isinstance(err.value, RunFieldRefused)
    assert err.value.field == field
    msg = str(err.value)
    assert msg.startswith(f"AndorParams.{field} = ")
    assert words in msg


def test_readout_indices_and_clamp_are_checked():
    with pytest.raises(RunFieldRefused, match="baseline_clamp"):
        AndorParams(baseline_clamp=2).prepare_for_run()
    with pytest.raises(RunFieldRefused, match="hs_speed"):
        AndorParams(hs_speed=None).prepare_for_run()


def test_live_purpose_accepts_internal_triggers_only():
    assert check_andor_run_fields("int", 0, FULL, purpose="live")[0] == "int"
    assert check_andor_run_fields("software", 0, FULL, purpose="live")[0] == "software"
    with pytest.raises(RunFieldRefused, match="live streaming"):
        check_andor_run_fields("ext", 0, FULL, purpose="live")
    with pytest.raises(RunFieldRefused, match="frame transfer"):
        check_andor_run_fields("int", 1, FULL, purpose="live")


# -- normalisation --------------------------------------------------------------
def test_values_unpacked_from_a_file_are_normalised():
    p = AndorParams(trigger_mode=np.bytes_(b"ext"), frame_transfer=np.int64(0),
                    sensor_roi=np.array([0, 512, 0, 512, 1, 1], dtype=np.int32),
                    baseline_clamp=np.float64(1.0), hs_speed=np.int64(0), vs_speed=np.int32(1),
                    vs_amp=np.uint8(3), preamp=np.int16(2))
    p.prepare_for_run()
    assert p.trigger_mode == "ext" and type(p.trigger_mode) is str
    assert p.frame_transfer == 0 and type(p.frame_transfer) is int
    assert p.sensor_roi == FULL and type(p.sensor_roi) is tuple
    assert all(type(v) is int for v in p.sensor_roi)
    for name in ("baseline_clamp", "hs_speed", "vs_speed", "vs_amp", "preamp"):
        assert type(getattr(p, name)) is int, name
    assert p.resolution == (512, 512) and all(type(v) is int for v in p.resolution)


def test_list_roi_becomes_a_tuple():
    p = AndorParams(sensor_roi=[0, 512, 0, 512, 1, 1])
    p.prepare_for_run()
    assert p.sensor_roi == FULL


# -- APD and Basler --------------------------------------------------------------
def test_apd_keeps_its_one_pixel_resolution():
    apd = APDParams()
    assert apd.resolution == (1, 1)
    apd.prepare_for_run()
    assert apd.resolution == (1, 1)
    apd.trigger_mode = "int"            # nothing applies these for the APD
    apd.prepare_for_run()
    assert apd.resolution == (1, 1)


class _Directory:
    """Stands in for beacon's CameraDirectory: ``find`` gives an entry with the
    given exposure_start_delay_s, or raises ``error``."""
    def __init__(self, delay=None, error=None):
        self.delay, self.error, self.queries = delay, error, []

    def find(self, query, refresh=False):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        from types import SimpleNamespace
        return SimpleNamespace(exposure_start_delay_s=self.delay,
                               server_id="camera_server:test:liveod")


def test_basler_takes_the_cameras_exposure_delay():
    b = BaslerParams(serial_number="40316451", exposure_delay=17e-6)
    d = _Directory(delay=22.5e-6)
    b.prepare_for_run(directory=d)
    assert d.queries == ["40316451"]
    assert b.exposure_delay == 22.5e-6 and b.exposure_delay_source == "camera"
    assert b.exposure_delay_configured == 17e-6
    view = payload_view(b)                       # recorded in camera_params/
    assert view["exposure_delay"] == 22.5e-6 and view["exposure_delay_source"] == "camera"


@pytest.mark.parametrize("directory", [_Directory(delay=None),
                                       _Directory(error=LookupError("no camera server"))])
def test_basler_falls_back_to_the_configured_delay_loudly(directory, capsys):
    b = BaslerParams(exposure_delay=17e-6)
    b.exposure_delay, b.exposure_delay_source = 30e-6, "camera"     # a previous run's
    b.prepare_for_run(directory=directory)
    assert b.exposure_delay == 17e-6 and b.exposure_delay_source == "configured"
    assert "!!" in capsys.readouterr().out


def test_basler_exposure_delay_from_camera_off_never_asks():
    b = BaslerParams(exposure_delay=17e-6, exposure_delay_from_camera=False)
    d = _Directory(delay=22.5e-6)
    b.prepare_for_run(directory=d)
    assert d.queries == [] and b.exposure_delay == 17e-6
    assert b.exposure_delay_source == "configured"


def test_basler_prepare_for_run_touches_only_the_exposure_delay():
    b = BaslerParams()
    before = dict(vars(b))
    b.prepare_for_run(directory=_Directory(delay=20e-6))
    changed = {k for k in before if vars(b)[k] != before[k]}
    assert changed == {"exposure_delay", "exposure_delay_source"}


# -- Scanner hook ---------------------------------------------------------------
def _scanner(camera_params, save_data=True, n_img=3):
    from waxx.base.scanner import Scanner
    sc = Scanner()
    sc.run_info.save_data = save_data
    sc.params.N_img = n_img
    sc.camera_params = camera_params
    return sc


def test_scanner_checks_camera_params_before_allocating_images():
    calls = []

    class Recording(CameraParams):
        def __init__(self):
            super().__init__()
            self.camera_type = "andor"

        def prepare_for_run(self):
            calls.append(hasattr(sc, "images"))
            self.resolution = (4, 6)

    sc = _scanner(Recording())
    sc.prepare_image_array()
    assert calls == [False]                      # before any image array existed
    assert sc.images.shape == (3, 4, 6)          # built from what prepare_for_run set


def test_scanner_refusal_raises_before_images_exist():
    sc = _scanner(AndorParams(frame_transfer=1))
    with pytest.raises(RunFieldRefused, match="frame_transfer"):
        sc.prepare_image_array()
    assert not hasattr(sc, "images")


def test_scanner_andor_images_follow_sensor_roi():
    sc = _scanner(AndorParams())
    sc.prepare_image_array()
    assert sc.images.shape == (3, 512, 512)
    assert sc.images.dtype == np.uint16


def test_scanner_accepts_a_bare_placeholder_and_no_save():
    # waxa's base CameraParams (the placeholder before choose_camera) may lack
    # the method; the hook skips it
    sc = _scanner(CameraParams(), save_data=False)
    sc.prepare_image_array()
    assert sc.images.shape == (1,)
    sc = _scanner(AndorParams(trigger_mode="int"), save_data=False)
    with pytest.raises(RunFieldRefused):        # checked whether or not data is saved
        sc.prepare_image_array()


def test_the_check_runs_before_init_run():
    # finish_prepare_wax: init_xvars (-> prepare_image_array) must come before
    # the INIT_RUN request, so a refusal reserves no run id.  Read from the
    # source (not imported): expt.py pulls in the monitor and device clients.
    import ast
    from waxx.base.scanner import Scanner
    path = REPO / "wax" / "waxx-src" / "waxx" / "base" / "expt.py"
    text = path.read_text(encoding="utf-8")
    funcs = {n.name: ast.get_source_segment(text, n) for n in ast.walk(ast.parse(text))
             if isinstance(n, ast.FunctionDef)}
    src = funcs["finish_prepare_wax"]
    # INIT_RUN is sent by the claim (queue phase 2), which a cold run calls at
    # the end of finish_prepare_wax and a warm one later still
    assert src.index("self.init_xvars(") < src.index("self.claim()")
    assert src.index("self.init_xvars(") < src.index("register_claim(self.claim)")
    assert "self._start_liveod_run()" in funcs["claim"]
    assert ".init_run(" in funcs["_start_liveod_run"]
    assert ".init_run(" not in src
    assert "self.prepare_image_array()" in inspect.getsource(Scanner.init_xvars)


# -- extreme EM gain opt-in ----------------------------------------------------------
def _opt_in(camera_params, extreme):
    from types import SimpleNamespace
    from waxx.base.expt import Expt
    fake = SimpleNamespace(camera_params=camera_params, _extreme_emccd_gain=extreme)
    Expt._apply_extreme_emccd_gain(fake)
    return camera_params


def test_extreme_emccd_gain_defaults_off_and_is_recorded(monkeypatch):
    from waxx.base.expt import Expt
    monkeypatch.setenv("WAXX_OWNER", "person")
    assert Expt._extreme_emccd_gain is False
    assert payload_view(AndorParams())["extreme_emccd_gain"] is False   # in camera_params/
    p = AndorParams()
    p.extreme_emccd_gain = True                     # set by hand: the experiment's flag wins
    assert _opt_in(p, False).extreme_emccd_gain is False
    assert payload_view(_opt_in(AndorParams(), True))["extreme_emccd_gain"] is True
    b = _opt_in(BaslerParams(), True)               # other cameras: untouched
    assert "extreme_emccd_gain" not in vars(b)
    with pytest.raises(TypeError, match="True or False"):
        _opt_in(AndorParams(), "yes")


def test_an_agents_run_never_opts_in(monkeypatch):
    monkeypatch.setenv("WAXX_OWNER", "agent")
    with pytest.raises(RuntimeError, match="agents never use EM gain above 300"):
        _opt_in(AndorParams(), True)
    assert _opt_in(AndorParams(), False).extreme_emccd_gain is False    # off: fine


# -- kexp's camera table -----------------------------------------------------------
def _load_kexp_camera_id():
    # by path, so the test does not import the kexp package (artiq, ...)
    path = REPO / "k-exp" / "kexp" / "config" / "camera_id.py"
    spec = importlib.util.spec_from_file_location("kexp_camera_id_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.cameras


def test_kexp_andor_passes_the_run_fields_explicitly():
    cameras = _load_kexp_camera_id()
    andor = cameras.andor
    assert (andor.trigger_mode, andor.frame_transfer, andor.sensor_roi) == ("ext", 0, FULL)
    assert andor.baseline_clamp == 1
    andor.prepare_for_run()
    assert andor.resolution == (512, 512)
    src = (REPO / "k-exp" / "kexp" / "config" / "camera_id.py").read_text(encoding="utf-8")
    assert "2026-09-26: run-owned fields" in src


def test_kexp_apd_is_unchanged():
    apd = _load_kexp_camera_id().apd
    apd.prepare_for_run()
    assert apd.resolution == (1, 1)
    assert apd.camera_type == "apd"


# -- 4x4 binning -----------------------------------------------------------------
def test_set_binning_sets_area_resolution_and_effective_pixel(capsys):
    p = AndorParams()
    p.select_imaging_type(0)
    p.gain = 50.
    p.set_binning(4)
    for _ in range(2):                          # idempotent
        p.prepare_for_run()
        assert p.sensor_roi == (0, 512, 0, 512, 4, 4)
        assert p.resolution == (128, 128)
        assert p.pixel_size_m == pytest.approx(64e-6)
    assert "saturate" not in capsys.readouterr().out
    p.gain = 300.
    p.prepare_for_run()
    assert "saturate" in capsys.readouterr().out
    p.set_binning(1)
    p.prepare_for_run()
    assert p.sensor_roi == FULL and p.resolution == (512, 512)
    assert p.pixel_size_m == pytest.approx(16e-6)
    for bad in (2, 4.5, None):
        p.set_binning(bad)
        with pytest.raises(RunFieldRefused):
            p.prepare_for_run()
    assert "SENSOR_PIXEL_SIZE_M" not in payload_view(p)


def _waits(p):
    return p.t_light_only_image_delay, p.t_dark_image_delay


def test_set_binning_chooses_the_wait_and_a_hand_set_one_wins():
    p = AndorParams(t_light_only_image_delay=30.e-3, t_dark_image_delay=31.e-3)
    assert _waits(p) == (30.e-3, 31.e-3)            # untouched without set_binning
    p.set_binning(4)
    assert _waits(p) == (12.e-3, 12.e-3)
    p.set_binning(1)
    assert _waits(p) == (30.e-3, 31.e-3)
    p.set_binning(2)                                # refused later; never a short wait
    assert _waits(p) == (30.e-3, 31.e-3)

    p.t_dark_image_delay = 20.e-3                   # by hand before ...
    p.set_binning(4)
    assert _waits(p) == (12.e-3, 20.e-3)
    p.t_light_only_image_delay = 15.e-3             # ... and after
    p.prepare_for_run()
    assert _waits(p) == (15.e-3, 20.e-3)
    assert "_full_image_waits" not in payload_view(p)


def test_set_binning_leaves_the_apd_alone():
    apd = APDParams(t_light_only_image_delay=50.e-3, t_dark_image_delay=50.e-3)
    apd.set_binning(4)
    assert _waits(apd) == (50.e-3, 50.e-3)
    assert apd.sensor_roi == FULL and apd.resolution == (1, 1)


def test_scanner_declares_binned_images():
    cp = AndorParams()
    cp.set_binning(4)
    sc = _scanner(cp)
    sc.prepare_image_array()
    assert sc.images.shape == (3, 128, 128)
