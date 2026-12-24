"""The "default" buttons follow the saved params file: SavedDefaults re-reads
it when it changes, and the device-control GUI takes the new values without
sending anything or touching an edit in progress.  Offscreen Qt, no network."""
import os
import sys
from types import SimpleNamespace

import pytest

from waxx.util.guis import device_control_gui as dc, qt_upkeep
from waxx.util.guis.saved_defaults import SavedDefaults
from waxx.util.device_state.composite import Arg, CompositeDevice, FieldRow, Op, Table, TableRow
from test_composite_panel import fakes, qapp  # noqa: F401


def _write(path, volts, extra=""):
    path.write_text("class ExptParams:\n    def __init__(self):\n"
                    f"        self.v = {volts}\n{extra}", encoding="utf-8")
    # a distinct time for every save, whatever the disk's clock resolution
    _write.t += 1_000_000_000
    os.utime(path, ns=(_write.t, _write.t))


_write.t = 1_700_000_000_000_000_000


class FakeDDS(SimpleNamespace):
    transition = "None"


def build(params):
    dds = FakeDDS(frequency=params.v * 1e8, amplitude=params.v / 10, v_pd=params.v)
    return SimpleNamespace(params=params, dac=SimpleNamespace(coil=SimpleNamespace(v=params.v)),
                           dds=SimpleNamespace(beam=dds, dds_array=[[dds]]))


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "expt_params.py"
    _write(path, 1.0)
    return SavedDefaults(path, "lab_params_under_test", build)


# --- SavedDefaults ---------------------------------------------------------------

def test_reads_once_then_only_after_a_save(saved):
    assert saved.check() and saved.value.params.v == 1.0
    assert not saved.check()
    _write(saved_path(saved), 2.0)
    assert saved.check() and saved.value.params.v == 2.0
    assert "lab_params_under_test" not in sys.modules


def saved_path(saved):
    from pathlib import Path
    return Path(saved.path)


@pytest.mark.parametrize("extra, line", [
    ("        self.x = = 3\n", 4),                    # does not parse
    ("        self.x = 1/0\n", 4),                    # does not run
])
def test_a_bad_file_keeps_the_last_good_values(saved, extra, line):
    saved.check()
    good = saved.value
    _write(saved_path(saved), 2.0, extra)
    assert not saved.check()
    assert saved.value is good
    assert saved.error.startswith(f"line {line}: ")
    assert not saved.check() and saved.error        # still said, file not run again
    _write(saved_path(saved), 3.0)
    assert saved.check() and saved.value.params.v == 3.0 and saved.error == ""


def test_a_param_the_frames_need_is_missing(saved):
    saved.check()
    path = saved_path(saved)
    _write(path, 2.0)
    path.write_text("class ExptParams:\n    pass\n", encoding="utf-8")
    assert not saved.check()
    assert "'v'" in saved.error and saved.value.params.v == 1.0


def test_a_missing_file_is_tried_again(saved):
    saved.check()
    path = saved_path(saved)
    text = path.read_text()
    path.unlink()
    assert not saved.check() and saved.error
    path.write_text(text.replace("1.0", "4.0"))
    assert saved.check() and saved.value.params.v == 4.0 and saved.error == ""


# --- the GUI ------------------------------------------------------------------------

DEVICE = CompositeDevice(
    key="beam", title="Beam",
    fields=(Arg("v", "Setpoint", unit="V", decimals=2, minimum=0., maximum=9.,
                default=lambda ctx: ctx.params.v),
            Arg("w", "Other", unit="V", decimals=2, minimum=0., maximum=20.,
                default=lambda ctx: 2 * ctx.params.v)),
    tables=(Table("rows", "Rows", columns=(Arg("a", "a", minimum=0., maximum=9.),),
                  default=lambda ctx: [[ctx.params.v]]),),
    ops=(Op("set", "Set", args=("v",), code="expt.beam.set({v})"),
         Op("load", "Load", payload=("rows",), host=lambda e, a, p: None, code="expt.beam.trig()")),
    layout=(FieldRow(("v", "w"), ("set",), defaults=("v", "w")), TableRow("rows", ("load",))),
)
CONFIG = {"dds": {"beam": {"frequency": 110e6, "amplitude": 0.4, "v_pd": 5.0, "sw_state": 0,
                           "urukul_idx": 0, "ch": 0, "transition": "None", "dac_ch": 3,
                           "force_update_counter": 0}},
          "dac": {"coil": {"ch": 0, "voltage": 0.5}}, "ttl": {}}


@pytest.fixture
def gui(qapp, monkeypatch, saved):  # noqa: F811
    # another test module's application may have taken the shared filter with it
    monkeypatch.setattr(qt_upkeep, "_WHEEL_GUARD", None)
    for name in ("_setup_update_sender", "_setup_state_listener", "_setup_state_worker",
                 "setup_status_checker", "setup_timer", "request_state"):
        monkeypatch.setattr(dc.DeviceStateGUI, name, lambda self, *a, **k: None)
    old = build(SimpleNamespace(v=0.25))            # what the process imported at start
    g = dc.DeviceStateGUI(dds_frame=old.dds, dac_frame=old.dac, composite_devices=[DEVICE],
                          composite_params=old.params, composite_frames=old, saved_defaults=saved)
    g.config_data = CONFIG
    g.composite_panel.set_config(CONFIG)
    g.update_device_widgets()
    g.sent = []
    for w in g.device_widgets.values():
        w.value_changed.connect(lambda *a: g.sent.append(a))
    yield g
    g.close()


def test_opening_the_panel_reads_the_saved_file(gui):
    assert "1.000 V" in gui.device_widgets["dac.coil"].default_button.toolTip()
    assert gui._defaults_timer.isActive()


def test_a_save_reaches_every_default_button_and_sends_nothing(gui, saved):
    dac, dds = gui.device_widgets["dac.coil"], gui.device_widgets["dds.beam"]
    _write(saved_path(saved), 2.0)
    gui.check_saved_defaults()                       # the timer's call
    assert "2.000 V" in dac.default_button.toolTip()
    assert "200.000 MHz" in dds.default_button.toolTip()
    assert dac.voltage_spinbox.value() == 0.5 and dds.freq_spinbox.value() == 110.0
    assert not dac.has_unsaved_changes and not dds.has_unsaved_changes
    card = gui.composite_panel.cards[0]
    gui.composite_panel.refresh()
    assert "2.00" in card.editors["v"].default_button.toolTip()
    assert gui.sent == [] and gui.composite_panel._sender.sent == []


def test_default_pressed_right_after_a_save_fills_the_new_value(gui, saved):
    dac, dds = gui.device_widgets["dac.coil"], gui.device_widgets["dds.beam"]
    card = gui.composite_panel.cards[0]
    _write(saved_path(saved), 2.0)
    dac.default_button.click()
    assert dac.voltage_spinbox.value() == 2.0
    _write(saved_path(saved), 3.0)
    dds.default_button.click()
    assert (dds.freq_spinbox.value(), dds.amp_spinbox.value(), dds.vpd_spinbox.value()) == (300., .3, 3.)
    _write(saved_path(saved), 4.0)
    card.editors["v"].default_button.click()
    assert card.editors["v"].value() == 4.0
    _write(saved_path(saved), 5.0)
    card.tables["rows"].defaults_button.click()
    assert card.tables["rows"].rows() == [[5.0]]
    assert gui.sent == [] and gui.composite_panel._sender.sent == []


def test_an_edit_in_progress_survives_and_undo_goes_back(gui, saved):
    dac = gui.device_widgets["dac.coil"]
    dac.voltage_spinbox.setValue(3.3)
    _write(saved_path(saved), 2.0)
    gui.check_saved_defaults()
    assert dac.voltage_spinbox.value() == 3.3 and dac.default_button.text() == "undo"
    dac.default_button.click()
    assert dac.voltage_spinbox.value() == 0.5


def test_a_bad_save_is_said_and_the_old_default_stays(gui, saved):
    assert gui.defaults_warning.isHidden()
    _write(saved_path(saved), 2.0, "        oops(\n")
    dac = gui.device_widgets["dac.coil"]
    dac.default_button.click()
    assert dac.voltage_spinbox.value() == 1.0
    assert not gui.defaults_warning.isHidden()
    assert "expt_params.py has an error (line 4" in gui.defaults_warning.text()
    _write(saved_path(saved), 2.0)
    gui.check_saved_defaults()
    assert gui.defaults_warning.isHidden()


def test_channel_cards_rebuilt_later_get_the_new_defaults(gui, saved):
    _write(saved_path(saved), 2.0)
    gui.check_saved_defaults()
    gui.update_device_widgets()
    assert "2.000 V" in gui.device_widgets["dac.coil"].default_button.toolTip()


def test_one_defaults_button_fills_its_fields_and_sends_nothing(gui, saved):
    card = gui.composite_panel.cards[0]
    _write(saved_path(saved), 3.0)
    card.defaults_button.click()
    assert (card.editors["v"].value(), card.editors["w"].value()) == (3.0, 6.0)
    assert card.editors["v"].dirty and card.editors["w"].dirty
    assert gui.composite_panel._sender.sent == []


def test_defaults_naming_an_unknown_field_is_refused():
    from waxx.util.device_state.composite import DefinitionError, OpTable
    with pytest.raises(DefinitionError, match="nope"):
        OpTable([CompositeDevice(key="b", title="B", fields=(Arg("v", "V", default=0.),), ops=(),
                                 layout=(FieldRow(("v",), defaults=("nope",)),))])
