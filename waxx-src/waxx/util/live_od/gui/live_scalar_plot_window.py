"""
Live per-shot scalar plot window for liveOD.

Receives per-shot scalar dicts via ``shot_scalars_signal`` and plots the
selected metric vs shot index or the current xvar value (with correct unit
scaling via ``detect_unit``).

Both the local liveOD window and the remote viewer window use this widget.
"""

import collections
import itertools
import math
import time

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# waxa.units, not waxa.plotting.units: the latter is a shim whose package
# __init__ pulls in matplotlib and scipy -- ~1 s on the GUI thread.
from waxa.units import detect_unit
from waxx.util.dashboard.whats_this import enable_right_click_help, set_help

# ---------------------------------------------------------------------------
# Metric registry
# ---------------------------------------------------------------------------

# (display_label, dict_key, y_multiplier, y_unit_str)
METRICS = [
    ("atom number",            "atom_number",            1.0,  ""),
    ("atom number fit area x", "atom_number_fit_area_x", 1.0,  ""),
    ("atom number fit area y", "atom_number_fit_area_y", 1.0,  ""),
    ("fit σ x",                "fit_sd_x",               1e6,  "µm"),
    ("fit σ y",                "fit_sd_y",               1e6,  "µm"),
    ("fit amp x",              "fit_amp_x",              1.0,  "sum OD"),
    ("fit amp y",              "fit_amp_y",              1.0,  "sum OD"),
    ("fit centre x",           "fit_center_frame_x",     1e6,  "µm"),
    ("fit centre y",           "fit_center_frame_y",     1e6,  "µm"),
]


def _center_in_frame(axis):
    """The fit centre on the camera frame (m at the atoms), from the analyzer's
    crop-relative one: (crop origin px + centre / px size) * px size. Fixed to
    the frame, so moving the ROI or the view does not move it. NaN without a
    pixel calibration (the centre would be in pixels on a µm axis)."""
    i = 0 if axis == "x" else 1

    def get(d):
        try:
            if not d.get("px_calibrated"):
                return float("nan")
            px = float(d["px_size_m"])
            return (float(d["crop_origin_px"][i]) * px + float(d[f"fit_center_{axis}"]))
        except (KeyError, TypeError, ValueError, IndexError):
            return None
    return get


# Metrics worked out here from the scalars dict rather than sent as they are
_DERIVED = {
    "fit_center_frame_x": _center_in_frame("x"),
    "fit_center_frame_y": _center_in_frame("y"),
}

NO_SECOND_METRIC = "(none)"
COLOR_1 = (100, 180, 255)       # left axis and its points
COLOR_2 = (255, 160, 60)        # right axis and its points

# Metrics that require Gaussian fits (vs those that only need integrated OD)
_FIT_KEYS = {
    "atom_number_fit_area_x",
    "atom_number_fit_area_y",
    "fit_sd_x",
    "fit_sd_y",
    "fit_amp_x",
    "fit_amp_y",
    "fit_center_frame_x",
    "fit_center_frame_y",
}


def _metric_tier(key: str) -> str:
    """Return the compute tier ('atom_number' or 'fits') for a metric key.

    The tier says what this metric needs, but the Analyzer computes every
    metric whenever any tier is subscribed -- otherwise switching metric
    mid-run would leave every earlier shot as a NaN and blank the plot. So
    the subscription only decides whether scalars are computed at all, which
    is why closing this window still stops the work.
    """
    return "fits" if key in _FIT_KEYS else "atom_number"


# ---------------------------------------------------------------------------
# Main widget
# ---------------------------------------------------------------------------

class LiveScalarPlotWindow(QWidget):
    """Popup window: live per-shot scalar plot.

    Signals
    -------
    subscription_changed_signal(old_tier, new_tier)
        Emitted when the required compute tier changes due to a metric
        switch, window show, or window close.  ``old_tier`` and/or
        ``new_tier`` may be ``None`` (window appearing / disappearing).
    """

    subscription_changed_signal = pyqtSignal(object, object)  # old_tier, new_tier

    MAX_STORED_SHOTS = 10_000
    # new shots redraw the plot at most this often (2 Hz)
    REFRESH_MIN_INTERVAL_MS = 500

    def __init__(self, parent=None):
        super().__init__(parent)
        enable_right_click_help(self)
        set_help(self,
            "Plots one result from each shot, such as the atom number, as the run goes. You "
            "choose what to plot and what goes along the bottom. \"Clear\" empties the graph, "
            "not the data.",
            title="Live Scalar Plot")
        self.setWindowTitle("Live Scalar Plot")
        self.resize(720, 460)

        self._last_refresh_t = float("-inf")    # time.monotonic() of the last redraw
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self._refresh_plot)

        self._data: collections.deque = collections.deque(maxlen=self.MAX_STORED_SHOTS)
        self._xvarnames: list = []
        self._current_run_id: int = 0
        # Per-xvar unit cache: xvarname -> (unit_str, mult)
        self._unit_cache: dict = {}
        # Track whether we are currently subscribed (for show/hide transitions)
        self._subscribed_tier: str | None = None

        self._setup_ui()
        # Create the native window now, while nobody is waiting on it, so the
        # first click on Plot only has to paint (halves the first open).
        self.winId()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        # Control row
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)

        ctrl.addWidget(QLabel("Metric:"))
        self.metric_combo = QComboBox()
        for label, *_ in METRICS:
            self.metric_combo.addItem(label)
        self.metric_combo.currentIndexChanged.connect(self._on_metric_changed)
        ctrl.addWidget(self.metric_combo)

        # an optional second metric, on its own y axis at the right
        ctrl.addWidget(QLabel("+"))
        self.metric2_combo = QComboBox()
        self.metric2_combo.addItem(NO_SECOND_METRIC)
        for label, *_ in METRICS:
            self.metric2_combo.addItem(label)
        self.metric2_combo.setToolTip("A second metric, plotted against the right-hand axis")
        self.metric2_combo.currentIndexChanged.connect(self._on_metric_changed)
        ctrl.addWidget(self.metric2_combo)

        ctrl.addWidget(QLabel("X axis:"))
        self.xaxis_combo = QComboBox()
        self.xaxis_combo.addItem("shot index")
        self.xaxis_combo.currentIndexChanged.connect(self._refresh_plot)
        ctrl.addWidget(self.xaxis_combo)

        ctrl.addWidget(QLabel("Last N:"))
        self.n_shots_spin = QSpinBox()
        self.n_shots_spin.setRange(1, self.MAX_STORED_SHOTS)
        self.n_shots_spin.setValue(200)
        self.n_shots_spin.valueChanged.connect(self._refresh_plot)
        ctrl.addWidget(self.n_shots_spin)

        self.show_all_check = QCheckBox("show all")
        self.show_all_check.stateChanged.connect(self._on_show_all_changed)
        ctrl.addWidget(self.show_all_check)

        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self._on_clear)
        ctrl.addWidget(self.clear_button)

        ctrl.addStretch()
        layout.addLayout(ctrl)

        # Plot
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._scatter_item = pg.ScatterPlotItem(
            size=7, brush=pg.mkBrush(*COLOR_1, 200), pen=None
        )
        self.plot_widget.addItem(self._scatter_item)

        # Second metric: a ViewBox of its own sharing the x axis, read against the
        # right-hand axis. Each axis is drawn in its points' colour.
        plot_item = self.plot_widget.getPlotItem()
        self._vb2 = pg.ViewBox()
        plot_item.scene().addItem(self._vb2)
        plot_item.getAxis('right').linkToView(self._vb2)
        self._vb2.setXLink(plot_item)
        self._scatter_item2 = pg.ScatterPlotItem(
            size=8, symbol='s', brush=pg.mkBrush(*COLOR_2, 200), pen=None
        )
        self._vb2.addItem(self._scatter_item2)
        plot_item.vb.sigResized.connect(self._sync_second_viewbox)
        self._sync_second_viewbox()
        for axis_name, color in (('left', COLOR_1), ('right', COLOR_2)):
            axis = plot_item.getAxis(axis_name)
            axis.setPen(pg.mkPen(color))
            axis.setTextPen(pg.mkPen(color))
        plot_item.getAxis('right').setGrid(False)   # one grid (the left axis's) is enough
        plot_item.hideAxis('right')
        layout.addWidget(self.plot_widget)

        self.setLayout(layout)

    # ------------------------------------------------------------------
    # Public slots
    # ------------------------------------------------------------------

    def on_shot_scalars(self, scalars: dict):
        """Receive a per-shot scalar dict from Analyzer or ZMQ subscriber."""
        self._data.append(scalars)
        if self.isVisible():        # a hidden window redraws once, on show
            self._schedule_refresh()

    def _schedule_refresh(self):
        """Redraw for new shots at most every REFRESH_MIN_INTERVAL_MS: at once
        when the last redraw is that old, else once when it is (however many
        shots came in between). Redrawing up to MAX_STORED_SHOTS points on the
        GUI thread for every shot is what this avoids."""
        if self._refresh_timer.isActive():
            return
        since = (time.monotonic() - self._last_refresh_t) * 1000.0
        if since >= self.REFRESH_MIN_INTERVAL_MS:
            self._refresh_plot()
        else:
            self._refresh_timer.start(max(1, int(self.REFRESH_MIN_INTERVAL_MS - since)))

    def on_new_run(self, run_id: int, xvarnames: list):
        """Called at the start of each run to reset data and update x-axis choices."""
        self._current_run_id = run_id
        self._data.clear()
        self._unit_cache.clear()
        self.setWindowTitle(f"Live Scalar Plot — run {run_id}")

        # Repopulate x-axis dropdown, preserving previous selection if valid
        prev = self.xaxis_combo.currentText()
        self.xaxis_combo.blockSignals(True)
        self.xaxis_combo.clear()
        self.xaxis_combo.addItem("shot index")
        self._xvarnames = list(xvarnames)
        for name in xvarnames:
            self.xaxis_combo.addItem(name)
        idx = self.xaxis_combo.findText(prev)
        self.xaxis_combo.setCurrentIndex(max(0, idx))
        self.xaxis_combo.blockSignals(False)

        self._refresh_plot()

    # ------------------------------------------------------------------
    # Qt event overrides (subscription lifecycle)
    # ------------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_plot()        # catch up on shots that came in while hidden
        new_tier = self._current_tier()
        if self._subscribed_tier != new_tier:
            self.subscription_changed_signal.emit(self._subscribed_tier, new_tier)
            self._subscribed_tier = new_tier

    def closeEvent(self, event):
        old_tier = self._subscribed_tier
        self._subscribed_tier = None
        if old_tier is not None:
            self.subscription_changed_signal.emit(old_tier, None)
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _second_metric(self):
        """The METRICS entry chosen for the right-hand axis, or None."""
        idx = self.metric2_combo.currentIndex() - 1     # 0 is "(none)"
        return METRICS[idx] if idx >= 0 else None

    def _current_tier(self) -> str:
        keys = [METRICS[self.metric_combo.currentIndex()][1]]
        if self._second_metric() is not None:
            keys.append(self._second_metric()[1])
        return "fits" if any(_metric_tier(k) == "fits" for k in keys) else "atom_number"

    def _sync_second_viewbox(self):
        """Keep the second metric's ViewBox exactly over the plot's own."""
        main_vb = self.plot_widget.getPlotItem().vb
        self._vb2.setGeometry(main_vb.sceneBoundingRect())
        self._vb2.linkedViewChanged(main_vb, self._vb2.XAxis)

    def _on_metric_changed(self, _idx):
        new_tier = self._current_tier()
        if self.isVisible() and self._subscribed_tier != new_tier:
            self.subscription_changed_signal.emit(self._subscribed_tier, new_tier)
            self._subscribed_tier = new_tier
        self._refresh_plot()

    def _on_show_all_changed(self, state):
        self.n_shots_spin.setEnabled(not bool(state))
        self._refresh_plot()

    def _on_clear(self):
        self._data.clear()
        self._unit_cache.clear()
        self._scatter_item.setData([], [])
        self._scatter_item2.setData([], [])
        self.plot_widget.setTitle("")

    def _get_x_unit(self, xvarname: str, values) -> tuple:
        """Return ``(unit_str, mult)`` for *xvarname* using detect_unit with fallback.

        Caches the result per xvarname once ≥3 values are available (the
        magnitude-based ``guess_unit`` heuristic needs actual values to pick
        the right prefix).
        """
        if xvarname in self._unit_cache:
            return self._unit_cache[xvarname]

        result = ("", 1.0)
        finite = [v for v in values if math.isfinite(v)]
        if len(finite) >= 3:
            try:
                unit, mult, _ = detect_unit(
                    xvarnames=[xvarname],
                    xvar_idx=0,
                    xvar_values=np.asarray(finite, dtype=float),
                )
                result = (unit or "", mult if mult else 1.0)
            except Exception:
                pass
            self._unit_cache[xvarname] = result

        return result

    @staticmethod
    def _series(data, key, ymult, xaxis_sel):
        """(xs, ys) for one metric, skipping shots where it or the x value is
        missing or not finite."""
        xs, ys = [], []
        for d in data:
            y_raw = _DERIVED[key](d) if key in _DERIVED else d.get(key)
            if y_raw is None:
                continue
            y_val = float(y_raw) * ymult
            if not math.isfinite(y_val):
                continue
            if xaxis_sel == "shot index":
                x_val = float(d.get("shot_idx", 0))
            else:
                xvar_vals = d.get("xvar_values", {})
                raw_x = xvar_vals.get(xaxis_sel)
                if raw_x is None:
                    continue
                x_val = float(raw_x)
                if not math.isfinite(x_val):
                    continue
            xs.append(x_val)
            ys.append(y_val)
        return xs, ys

    def _recent(self, n: int) -> list:
        """The last ``n`` shots, oldest first, without copying the rest."""
        if n >= len(self._data):
            return list(self._data)
        recent = list(itertools.islice(reversed(self._data), n))
        recent.reverse()
        return recent

    def _refresh_plot(self, *_):
        # any redraw (a control changed, a run started) covers the shots a
        # scheduled one was waiting for
        self._refresh_timer.stop()
        self._last_refresh_t = time.monotonic()
        plot_item = self.plot_widget.getPlotItem()
        second = self._second_metric()
        plot_item.showAxis('right') if second is not None else plot_item.hideAxis('right')

        if not self._data:
            self._scatter_item.setData([], [])
            self._scatter_item2.setData([], [])
            return

        # Slice to requested window
        if self.show_all_check.isChecked():
            data = list(self._data)
        else:
            data = self._recent(self.n_shots_spin.value())

        xaxis_sel = self.xaxis_combo.currentText()
        _label, key, ymult, yunit = METRICS[self.metric_combo.currentIndex()]
        xs, ys = self._series(data, key, ymult, xaxis_sel)
        xs2, ys2 = self._series(data, second[1], second[2], xaxis_sel) if second is not None else ([], [])

        # X-axis unit scaling (one scale for both series)
        xlabel, xmult = "shot index", 1.0
        if xaxis_sel != "shot index":
            unit, xmult = self._get_x_unit(xaxis_sel, xs or xs2)
            xlabel = f"{xaxis_sel} ({unit})" if unit else xaxis_sel

        self._scatter_item.setData(np.array(xs, dtype=float) * xmult, np.array(ys, dtype=float))
        self._scatter_item2.setData(np.array(xs2, dtype=float) * xmult, np.array(ys2, dtype=float))
        self.plot_widget.setLabel("bottom", xlabel)
        self.plot_widget.setLabel("left", f"{_label} ({yunit})" if yunit else _label)
        if second is not None:
            self.plot_widget.setLabel("right", f"{second[0]} ({second[3]})" if second[3] else second[0])
            self._vb2.enableAutoRange(axis=pg.ViewBox.YAxis)
            self._sync_second_viewbox()

        n_skipped = len(data) - len(xs)
        title = f"run {self._current_run_id}"
        if n_skipped > 0:
            title += f"  ({n_skipped} NaN skipped)"
        self.plot_widget.setTitle(title)
