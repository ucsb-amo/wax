import numpy as np
import pandas as pd
import os
import cv2
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor

from waxa.data.server_talk import server_talk as st
from waxa.image_processing.compute_ODs import compute_OD
from waxa.config.img_types import img_types

import h5py

try:
    from PyQt6.QtWidgets import (
        QApplication, QDialog, QVBoxLayout, QHBoxLayout,
        QWidget, QLabel, QComboBox, QSizePolicy, QFrame, QPushButton,
        QMessageBox, QSlider, QToolButton, QMenu,
    )
    from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QShortcut, QKeySequence, QFont, QIcon
    from PyQt6.QtCore import Qt, QRect, QPoint, QTimer, QCoreApplication, QThread
    _PYQT6_AVAILABLE = True
except ImportError:
    _PYQT6_AVAILABLE = False

_ROI_EXCEL_CACHE = {}

def _load_roi_excel_cached(path):
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None

    cached = _ROI_EXCEL_CACHE.get(path)
    if cached is not None and cached['mtime'] == mtime:
        return cached['df']

    df = pd.read_excel(path)
    _ROI_EXCEL_CACHE[path] = {
        'mtime': mtime,
        'df': df,
    }
    return df

# ── Auto-ROI background detection ────────────────────────────────────────────
# Detection only ever reads the raw image stack, so it runs on a worker thread
# started as early as those images exist and is joined only when someone
# actually needs the answer. That keeps it off the critical path: the ROI
# dialog opens immediately and picks the suggestion up when it lands. Jobs are
# kept per run so a second dialog (a recrop, or the dialog's "Auto ROI" button)
# reuses the result instead of recomputing it.
_AUTO_ROI_JOBS = {}
_AUTO_ROI_JOBS_LOCK = threading.Lock()
_AUTO_ROI_CACHE_SIZE = 8

# Label the auto-detected box carries in the dialog's preset dropdown. It is
# in-memory only and is never written to roi.xlsx.
AUTO_PRESET_KEY = "auto (suggested)"
SAVED_PRESET_KEY = "saved (this run)"

# How generous the auto-detected box is, 0 (tight) to 1 (generous). The
# dialog's slider starts here and writes back what the user accepted with, so
# a setting carries from one recrop to the next within a session. Detection
# itself always runs at the module default; the slider reboxes the cached
# score map, which is cheap, rather than rescoring the run.
_auto_roi_conservativeness = None


def _default_conservativeness():
    if _auto_roi_conservativeness is not None:
        return _auto_roi_conservativeness
    from waxa.image_processing.auto_roi import DEFAULT_CONSERVATIVENESS
    return DEFAULT_CONSERVATIVENESS


class _AutoRoiJob():
    """One auto-ROI detection, running on a background thread.

    The result is read through :meth:`wait`; ``done`` is a non-blocking check
    so a GUI can poll it without stalling its event loop. A failed detection
    is stored, not raised -- it must never stop a human from picking an ROI by
    hand.
    """

    def __init__(self, images, n_pwa_per_shot, loader=None):
        self._done = threading.Event()
        self.result = None
        self.error = None
        self.seconds = 0.
        self._loader = loader
        self._thread = threading.Thread(
            target=self._run,
            args=(images, int(n_pwa_per_shot)),
            name="waxa-auto-roi",
            daemon=True,
        )
        self._thread.start()

    def _run(self, images, n_pwa_per_shot):
        t_start = time.perf_counter()
        try:
            from waxa.image_processing.auto_roi import suggest_roi
            if self._loader is not None:
                # Reading the images is part of the background work when the
                # caller only has a file (the data browser).
                images = self._loader()
            self.result = suggest_roi(images=images,
                                      n_pwa_per_shot=n_pwa_per_shot)
        except Exception as e:
            self.error = e
        finally:
            self.seconds = time.perf_counter() - t_start
            self._done.set()

    @property
    def done(self):
        return self._done.is_set()

    def wait(self, timeout=None):
        """Blocks until the detection finishes. Returns True if it has."""
        return self._done.wait(timeout)


def _auto_roi_key(run_id, images, n_pwa_per_shot):
    """Cache key for a run's auto-ROI detection, or None if not applicable.

    The image shape is part of the key so a run reloaded with a different
    frame layout (or a vault pointed at a different chunk) does not pick up a
    stale box.
    """
    if images is None:
        return None
    try:
        shape = tuple(int(n) for n in np.shape(images))
    except Exception:
        return None
    if len(shape) != 3 or shape[0] == 0:
        return None
    try:
        rid = int(np.ravel(run_id)[0]) if np.size(run_id) else None
    except Exception:
        rid = None
    return (rid, shape, int(n_pwa_per_shot))


def _auto_roi_job(key, images, n_pwa_per_shot=1, start=True, loader=None):
    """Returns the (possibly already finished) auto-ROI job for `key`.

    Idempotent: repeated calls for one key hand back the same job, so the
    detection runs once per run however many times a dialog is opened.

    Args:
        key: the key from :func:`_auto_roi_key`.
        images (np.ndarray): the raw image stack, only used on first call.
        n_pwa_per_shot (int): probe-with-atoms frames per shot.
        start (bool): if False, look up an existing job but never start one.
        loader (callable): returns the image stack; used instead of `images`
            when the stack is not in memory yet, and run on the job's thread.

    Returns:
        _AutoRoiJob or None: None when there is nothing to run on.
    """
    if key is None:
        return None
    with _AUTO_ROI_JOBS_LOCK:
        job = _AUTO_ROI_JOBS.get(key)
        if job is not None:
            return job
        if not start or (images is None and loader is None):
            return None
        job = _AutoRoiJob(images, n_pwa_per_shot, loader=loader)
        _AUTO_ROI_JOBS[key] = job
        # A held result is a frame-sized score map, so keep only a handful.
        # Evicting a job in flight is harmless: whoever holds it keeps working.
        while len(_AUTO_ROI_JOBS) > _AUTO_ROI_CACHE_SIZE:
            _AUTO_ROI_JOBS.pop(next(iter(_AUTO_ROI_JOBS)))
        return job


def prefetch_auto_roi(run_id, images, n_pwa_per_shot=1):
    """Starts auto-ROI detection now, so it is ready when the dialog opens.

    Call this as soon as a run's images exist and an ROI dialog is likely.
    Returns immediately; the work happens on a background thread and is a
    no-op when the same run is already running or cached.

    Args:
        run_id (int): the run the images belong to.
        images (np.ndarray): (N_img, H, W) raw camera stack.
        n_pwa_per_shot (int): probe-with-atoms frames per shot.
    """
    return _auto_roi_job(_auto_roi_key(run_id, images, n_pwa_per_shot),
                         images, n_pwa_per_shot)

def _file_auto_roi_job(run_id, file_path):
    """Starts (or looks up) auto-ROI detection for a run known only by file.

    The image stack is read on the job's thread, one frame per h5py call, so
    the GUI thread's own reads (the dialog decoding ODs) interleave with it
    rather than waiting behind one long read of the whole stack.
    """
    try:
        with h5py.File(file_path, 'r', locking=False) as f:
            shape = tuple(int(n) for n in f['data']['images'].shape)
            n_pwa = 1
            if 'params' in f and 'N_pwa_per_shot' in f['params']:
                n_pwa = int(np.ravel(f['params']['N_pwa_per_shot'][()])[0])
    except Exception:
        return None
    if len(shape) != 3 or shape[0] == 0:
        return None

    def loader():
        with h5py.File(file_path, 'r', locking=False) as f:
            dset = f['data']['images']
            out = np.empty(shape, dtype=dset.dtype)
            for i in range(shape[0]):
                out[i] = dset[i]
        return out

    key = (int(run_id), shape, n_pwa)
    return _auto_roi_job(key, None, n_pwa, loader=loader)


def read_saved_roi(file_path):
    """Returns the (roix, roiy) saved in a run's h5 attrs, or None.

    The all -1 "no selection" sentinel counts as no ROI.
    """
    try:
        with h5py.File(file_path, 'r', locking=False) as f:
            roix = [int(v) for v in f.attrs['roix']]
            roiy = [int(v) for v in f.attrs['roiy']]
    except Exception:
        return None
    if all(v == -1 for v in (*roix, *roiy)):
        return None
    return roix, roiy


def write_saved_roi(file_path, roix, roiy):
    """Saves an ROI in a run's h5 attrs, where `read_saved_roi` finds it."""
    with h5py.File(file_path, 'r+') as f:
        f.attrs['roix'] = roix
        f.attrs['roiy'] = roiy


def explicit_roi(roi_id):
    """Returns ([x0, x1], [y0, y1]) if `roi_id` gives the ROI in pixels, else None.

    An explicit ROI is a pair of pixel ranges, ([x0, x1], [y0, y1]), as a
    tuple, list or array of shape (2, 2) holding integer values. Ranges are
    end-exclusive, like ``roix``/``roiy`` everywhere else. None, ints (run ids)
    and strings (roi.xlsx keys, 'auto') return None.

    Raises:
        ValueError: `roi_id` is a sequence or array but not a valid pixel ROI.
    """
    if roi_id is None or isinstance(roi_id, (str, bytes, int, np.integer)):
        return None
    if not isinstance(roi_id, (list, tuple, np.ndarray)):
        return None
    try:
        arr = np.asarray(roi_id, dtype=float)
    except (TypeError, ValueError):
        arr = None
    if arr is None or arr.shape != (2, 2):
        raise ValueError(
            f"An explicit roi_id must be ([x0, x1], [y0, y1]) in pixels; "
            f"got {roi_id!r}.")
    if not np.all(np.isfinite(arr)) or not np.all(arr == np.round(arr)):
        raise ValueError(
            f"Explicit roi_id pixel bounds must be integers; got {roi_id!r}.")
    (x0, x1), (y0, y1) = arr.astype(int).tolist()
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"Explicit roi_id needs 0 <= x0 < x1 and 0 <= y0 < y1; "
            f"got roix={[x0, x1]}, roiy={[y0, y1]}.")
    return [x0, x1], [y0, y1]


def _on_qt_main_thread():
    """True if Qt widgets may be created from the calling thread."""
    app = QApplication.instance()
    if app is None:
        return threading.current_thread() is threading.main_thread()
    return QThread.currentThread() == app.thread()


def pick_roi(run_id, server_talk=None, file_path=None, initial_roi=None,
             suggest_auto_roi=True, parent=None):
    """Opens the ROI dialog for one run and returns the box the user chose.

    GUI-thread only: this is the entry point for Qt applications (the data
    browser) that resolve an ROI before handing work to a background thread.
    It never writes the ROI anywhere.

    Args:
        run_id (int): the run whose ODs are shown.
        server_talk: used to find the file when `file_path` is not given.
        file_path (str): the run's raw h5 file.
        initial_roi (tuple): (roix, roiy) to draw when the dialog opens, e.g.
            the run's saved ROI. It is offered as the "saved" preset and takes
            precedence over the auto suggestion.
        suggest_auto_roi (bool): run auto-ROI detection in the background and
            offer its box as a preset.
        parent (QWidget): dialog parent.

    Returns:
        tuple or None: ([x0, x1], [y0, y1]), or None if the dialog was closed
        without a selection.
    """
    if not _PYQT6_AVAILABLE:
        raise ImportError(
            "PyQt6 is required for the ROI selector. Install it with: pip install PyQt6"
        )
    if not _on_qt_main_thread():
        raise RuntimeError("pick_roi must be called from the Qt main thread.")
    talk = server_talk if server_talk is not None else st()
    if file_path is None:
        file_path, _ = talk.get_data_file(run_id)
    creator = roi_creator(run_id, "", talk, file_path=file_path,
                          initial_roi=initial_roi)
    if suggest_auto_roi:
        # Started after the first OD is decoded, so the dialog's own read of
        # frame 0 never queues behind the stack read.
        creator.auto_roi_job = _file_auto_roi_job(run_id, file_path)
    update_bool, roix, roiy = creator.get_roi_rectangle(parent=parent)
    if not update_bool:
        return None
    return [int(roix[0]), int(roix[1])], [int(roiy[0]), int(roiy[1])]


UNBINNED = (1, 1)


def file_binning(file_path):
    """(hbin, vbin) of a run's images from its recorded sensor_roi; (1, 1) for a
    camera or a file that records none."""
    try:
        with h5py.File(file_path, 'r', locking=False) as f:
            roi = np.ravel(f['camera_params']['sensor_roi'][()])
        hbin, vbin = int(roi[4]), int(roi[5])
    except Exception:
        return UNBINNED
    return max(1, hbin), max(1, vbin)


def _rescale_range(bounds, from_bin, to_bin):
    if from_bin == to_bin or all(int(v) == -1 for v in bounds):
        return list(bounds)
    return [int(bounds[0]) * from_bin // to_bin,
            -(-int(bounds[1]) * from_bin // to_bin)]


def rescale_box(roix, roiy, from_binning, to_binning):
    """(roix, roiy) in the pixels of one (hbin, vbin), in those of another.
    Rounded outward, so a coarser box covers the finer one; the blank box
    [-1, -1] stays blank."""
    return (_rescale_range(roix, from_binning[0], to_binning[0]),
            _rescale_range(roiy, from_binning[1], to_binning[1]))


class ROI():
    def __init__(self,
                 run_id=0,
                 roi_id=None,
                 key="",
                 use_saved_roi=True,
                 lite=False,
                 printouts=True,
                 server_talk=None,
                 current_file_path=None,
                 current_saved_roi=None,
                 images=None,
                 imaging_type=None,
                 n_pwa_per_shot=1):
        
        if server_talk == None:
            self.server_talk = st()
        else:
            self.server_talk = server_talk

        self.roix = [-1,-1]
        self.roiy = [-1,-1]
        self.key = key
        self.run_id = run_id
        self._current_file_path = current_file_path
        self._current_saved_roi = current_saved_roi
        self._images = images
        self._imaging_type = imaging_type
        self._n_pwa_per_shot = n_pwa_per_shot
        self._binning_cache = None
        # Populated when a suggestion is computed; kept so callers (and the
        # headless roi_id='auto' path) can inspect the QC.
        self.auto_roi_result = None
        # Time spent *waiting* on the detection in the foreground. Normally
        # ~0: the work overlaps data loading and the dialog. The wall time the
        # detection itself took is auto_roi_compute_seconds.
        self.auto_roi_seconds = 0.
        self.auto_roi_compute_seconds = 0.
        self.load_roi(roi_id,
                      use_saved=use_saved_roi,
                      lite=lite,
                      printouts=printouts)

    def crop(self,OD):
        """Crops the given ndarray according the ROI.

        Args:
            OD (np.ndarray): The ndarray to be cropped.

        Returns:
            ndarray: The cropped ndarray.
        """        
        # A slice plus one copy of the crop, rather than two take() calls:
        # take() copied the whole input at the first axis (1.6 GB for a
        # Basler run's od_raw) before cropping the second. The copy keeps the
        # result independent of the input, as before.
        y0, y1 = int(self.roiy[0]), int(self.roiy[1])
        x0, x1 = int(self.roix[0]), int(self.roix[1])
        return np.asarray(OD)[..., y0:y1, x0:x1].copy()

    def __deepcopy__(self, memo):
        """Deep-copies the ROI bounds but shares the (large) image stack.

        ``_images`` is a reference to the run's raw camera frames, kept only so
        the selection GUI and auto-ROI can show/detect on them. atomdata
        deep-copies its ROI for every avg/std sibling and every slice, and a
        plain deepcopy duplicated the 600 MB stack each time.
        """
        import copy as _copy
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        shared = ('_images', 'server_talk', 'auto_roi_result')
        for k, v in self.__dict__.items():
            new.__dict__[k] = v if k in shared else _copy.deepcopy(v, memo)
        return new

    def _start_auto_roi(self):
        """Starts (or looks up) this run's background auto-ROI detection.

        Returns immediately. The job is shared per run, so calling this from
        several places costs one detection.

        Returns:
            _AutoRoiJob or None: None when there are no images to work with.
        """
        if self._images is None:
            return None
        key = _auto_roi_key(self.run_id, self._images, self._n_pwa_per_shot)
        return _auto_roi_job(key, self._images, self._n_pwa_per_shot)

    def _auto_roi(self, printouts=True):
        """Waits for an auto-detected ROI suggestion for the loaded images.

        Blocks until the background detection finishes, so this is the path
        for callers that need an answer right now (the headless
        roi_id='auto'). The GUI path uses _start_auto_roi() instead and never
        waits. Returns an AutoRoiResult, or None when there is nothing to work
        with (no images in memory, or the detection raised). Never raises -- a
        failed suggestion must not stop a human from picking an ROI by hand.

        Args:
            printouts (bool): If True, prints the outcome of the detection.
        """
        job = self._start_auto_roi()
        if job is None:
            return None
        t_wait = time.perf_counter()
        job.wait()
        self.auto_roi_seconds = time.perf_counter() - t_wait
        self.auto_roi_compute_seconds = job.seconds
        if job.error is not None:
            if printouts:
                print(f"Auto-ROI detection failed "
                      f"({type(job.error).__name__}: {job.error}).")
            return None
        result = job.result
        self.auto_roi_result = result
        if printouts:
            if result.valid:
                print(f"Auto-ROI suggests roix={result.roix}, roiy={result.roiy} "
                      f"(confidence {result.confidence:.2f}).")
            else:
                print(f"Auto-ROI found nothing to suggest: {result.reason}.")
        return result

    def load_roi(self,roi_id=None,use_saved=True,lite=False,
                 printouts=True,display_ods=None):
        """Loads an ROI according to the provided roi_id.

        Args:
            roi_id (None, int, str, or pixel pair): Specifies which crop to
            use. If None, defaults to the ROI saved in the data if it exists,
            otherwise prompts the user to select an ROI using the GUI. If an
            int, interpreted as an run ID, which will be checked for a saved ROI
            and that ROI will be used. If a string, interprets as a key in the
            roi.xlsx document in the PotassiumData folder. If a pair of pixel
            ranges ([x0, x1], [y0, y1]) (tuple, list or array), that box is
            used directly, in full-frame pixels, end-exclusive.
            printouts (bool): If True, prints out information about the
            ROI loading process.

            use_saved (bool): If False, ignores saved ROI and forces creation of
            a new one.
            display_ods (np.ndarray or None): Pre-computed OD images shaped
            (N_shots, H, W) to pass to the ROI selection GUI. When provided,
            the GUI shows these ODs directly without re-reading from disk or
            recomputing from raw camera images.
        """

        # An ROI given directly in pixels: used as is, never prompts, and is
        # not written anywhere (save_roi_h5 / save_roi_excel do that on request).
        pixel_roi = explicit_roi(roi_id)
        if pixel_roi is not None:
            roix, roiy = pixel_roi
            self._check_explicit_roi_in_frame(roix, roiy, lite=lite,
                                              printouts=printouts)
            self.roix, self.roiy = roix, roiy
            if printouts: print(f"Using ROI given directly: roix={roix}, roiy={roiy}.")
            return

        # Headless auto-detection: never opens the GUI. Used by unattended
        # callers that cannot answer a dialog. 'auto' is therefore a reserved
        # roi.xlsx key.
        if isinstance(roi_id,str) and roi_id == 'auto':
            if lite:
                if printouts: print("roi_id='auto' does not apply to lite data (already cropped).")
                roi_id = None
            else:
                result = self._auto_roi(printouts=printouts)
                if result is not None and result.valid:
                    self.roix, self.roiy = list(result.roix), list(result.roiy)
                    return
                # Fall through to the whole-image default below rather than
                # cropping on a box we do not trust.
                if printouts: print("Falling back to whole image.")
                px, py = self.get_image_size()
                self.roix = [0,px]
                self.roiy = [0,py]
                return

        # Check for ROI saved in the current data file.
        saved_roi_bool = self.read_roi_from_h5(lite=lite,printouts=printouts)
        if roi_id == None:
            if saved_roi_bool and use_saved:
                if printouts: print("Using saved ROI.")
                pass
            elif saved_roi_bool:
                if printouts: print("Saved ROI was found, but is being overridden.")
                if printouts: print("Specify the new ROI.")
                self.select_roi(display_ods=display_ods)
            else:
                if printouts: print("Specify the new ROI.")
                self.select_roi(display_ods=display_ods,suggest_auto_roi=not lite)
        else:
            if saved_roi_bool:
                if printouts: print("Saved ROI was found, but is being overridden.")
                pass

        # Checks for ROI saved in the specified run ID.
        if isinstance(roi_id,int):
            if printouts: print("ROI specified by Run ID. Attempting to load ROI...")
            saved_roi_bool = self.read_roi_from_h5(roi_id,printouts=printouts)
            if saved_roi_bool:
                if printouts: print(f"Using ROI loaded from run {roi_id}.")
            else:
                if printouts: print(f"Specify the new ROI.")
                self.select_roi(display_ods=display_ods,suggest_auto_roi=not lite)

        if isinstance(roi_id,str):
            if printouts: print("ROI specified by string. Referencing roi.xslx spreadsheet (PotassiumData)...")
            roi_exists = self.read_roi_from_excel(roi_id,printouts=printouts)
            if not roi_exists:
                if printouts: print(f"Creating ROI for key {roi_id}.")
                self.select_roi(display_ods=display_ods,suggest_auto_roi=not lite)
                self._update_excel()

        if self.check_for_blank_roi():
            if printouts: print("ROI was not specified. Defaulting to whole image.")
            px, py = self.get_image_size()
            self.roix = [0,px]
            self.roiy = [0,py]

    def _check_explicit_roi_in_frame(self, roix, roiy, lite=False, printouts=True):
        """Raises ValueError if a pixel ROI reaches past the camera frame.

        Array slicing would silently clip such a box, so the crop would not be
        the one that was asked for. The pixel ROI is in full-frame
        coordinates; for lite data, whose images are already cropped, the
        frame size comes from the regular (non-lite) file.
        """
        try:
            if lite:
                fpath, _ = self.server_talk.get_data_file(self.run_id, lite=False)
                with h5py.File(fpath, 'r', locking=False) as f:
                    py, px = f['data']['images'].shape[-2:]
            else:
                px, py = self.get_image_size()
        except Exception as e:
            if printouts:
                print(f"Could not read the frame size to check the ROI "
                      f"({type(e).__name__}: {e}); using it unchecked.")
            return
        if roix[1] > px or roiy[1] > py:
            raise ValueError(
                f"ROI roix={roix}, roiy={roiy} reaches past the {px} x {py} "
                f"(x by y) camera frame of run {self.run_id}.")

    def save_roi_h5(self, lite=False, printouts=False):
        if self._current_file_path is not None:
            fpath = self._current_file_path
        else:
            fpath, _ = self.server_talk.get_data_file(self.run_id, lite=lite)
        write_saved_roi(fpath, self.roix, self.roiy)
        if printouts: print(f"ROI saved to h5 file at {fpath}")

    def save_roi_excel(self,key=""):
        if self.key == "" and key == "":
            raise ValueError("You must specify a key to save the ROI to the spreadsheet.")
        if not isinstance(key,str):
            raise ValueError("The specified key must be a string.")
        
        if not key == "":
            self.key = key
        else:
            # saving will use the key already associated with self.roi.
            pass
        self._update_excel()

    def _binning(self):
        """(hbin, vbin) of this run's images; (1, 1) without a run (liveOD's
        default ROI, run_id 0)."""
        if not self.run_id:
            return UNBINNED
        if self._binning_cache is None:
            fpath = self._current_file_path
            if fpath is None:
                try:
                    fpath, _ = self.server_talk.get_data_file(self.run_id)
                except Exception:
                    return UNBINNED
            self._binning_cache = file_binning(fpath)
        return self._binning_cache

    def get_image_size(self):
        """Gets the size in pixels of the images (horizontal, vertical) in this run.

        Returns:
            px, py: The image dimensions (rows, columns).
        """
        # Fast path: use the images array already loaded by atomdata.
        if self._images is not None:
            py, px = self._images.shape[-2:]
            return px, py
        # Reuse the already-resolved file path when available to avoid
        # re-triggering network drive checks.
        if self._current_file_path is not None:
            fpath = self._current_file_path
        else:
            fpath, _ = self.server_talk.get_data_file(self.run_id)
        with h5py.File(fpath, 'r', locking=False) as f:
            py, px = f['data']['images'].shape[-2:]
        return px, py

    def read_roi_from_h5(self, run_id=[], lite=False, printouts=True):
        """Looks in the hdf5 file with the corresponding run ID and attempts to
        read out a saved ROI. Returns True if successful and False otherwise.

        Args:
            run_id (int): The run ID of the run in which to look for a
            saved ROI.

        Returns:
            bool: Returns True if successful and False otherwise.
        """        
        if run_id == []:
            run_id = self.run_id
        try:
            # Fast path: atomdata already loaded this file and optionally read
            # roix/roiy, so avoid another resolver + file-open roundtrip.
            if run_id == self.run_id and self._current_saved_roi is not None:
                if self._current_saved_roi is False:
                    if printouts: print(f"No ROI saved in run {run_id} (cached).")
                    return False
                roix, roiy = self._current_saved_roi
                self.roix = roix
                self.roiy = roiy
                if printouts: print(f"ROI loaded from run {run_id} (cached).")
                return True

            if run_id == self.run_id and self._current_file_path is not None:
                fpath = self._current_file_path
            else:
                fpath, run_id = self.server_talk.get_data_file(run_id,lite=lite)

            with h5py.File(fpath, 'r', locking=False) as f:
                roix = f.attrs['roix']
                roiy = f.attrs['roiy']
            if run_id != self.run_id:
                # another run's box, in that run's pixels
                roix, roiy = rescale_box(roix, roiy, file_binning(fpath), self._binning())
            self.roix = roix
            self.roiy = roiy
            if printouts: print(f"ROI loaded from run {run_id}.")
            return True
        except Exception as e:
            if printouts: print(f"No ROI saved in run {run_id}.")
            return False
        
    def read_roi_from_excel(self,key,printouts=True):
        """Reads in the ROI with the corresponding key from the roi spreadsheet
        (roi.xlsx in PotassiumData), if it exists. Returns True if successful
        and False otherwise.

        Args:
            key (str): The key of the ROI to retrieve from the spreadsheet.

        Returns:
            bool: Returns True if successful and False otherwise.
        """        
        self.key = key
        if key == "":
            raise ValueError("ROI key must be a non-empty string.")
        roicsv = _load_roi_excel_cached(self.server_talk.roi_csv_path)
        keymatch = roicsv.loc[ roicsv['key'] == self.key ]
        if np.any(keymatch):
            if printouts: print(f"ROI {key} found.")
            self.key = key
            roix = [ keymatch['roix0'].values[0], keymatch['roix1'].values[0] ]
            roiy = [ keymatch['roiy0'].values[0], keymatch['roiy1'].values[0] ]
            # the spreadsheet holds unbinned pixels
            self.roix, self.roiy = rescale_box(roix, roiy, UNBINNED, self._binning())
            return True
        else:
            if printouts: print(f"ROI with key {key} does not exist.")
            return False

    def check_for_blank_roi(self):
        """The ROI selection GUI output is all -1s if no ROI is selected.
        Detects this result so that it can be handled.

        Returns:
            bool: whether or not the ROI selection is valid.
        """        
        return np.all(np.array([*self.roix,*self.roiy]) == -1)
    
    def select_roi(self, run_id=[], display_ods=None, suggest_auto_roi=False):
        """Brings up the GUI to select a new ROI rectangle. The user should
        click and drag (LMB) in order to select a rectangle, then hit Enter to
        submit their selection. RMB clears the rectangle, and Escape/the X
        button will close the window without selecting an ROI (in most cases,
        resulting in an ROI that spans the entire image).

        Args:
            run_id (int, optional): The run_id to use for displaying ODs during
            ROI selection.
            display_ods (np.ndarray or None): Pre-computed OD images shaped
            (N_shots, H, W). When provided, the GUI displays these directly
            without opening the h5 file.
            suggest_auto_roi (bool): If True, offer an auto-detected candidate
            ROI, so the user confirms or adjusts rather than drawing from
            scratch. Detection runs on a background thread and the GUI never
            waits on it: the rectangle is already drawn if the answer is ready
            (the usual case), and appears as soon as it lands otherwise. The
            "Auto ROI" button re-applies it at any time.
        """        
        if run_id == []:
            run_id = self.run_id
        file_path = self._current_file_path if run_id == self.run_id else None
        # Use pre-loaded images/ODs if available for this run (avoids h5 open).
        images = self._images if run_id == self.run_id else None
        imaging_type = self._imaging_type if run_id == self.run_id else None
        auto_job = None
        if suggest_auto_roi and run_id == self.run_id:
            # Started, never waited on: the dialog opens at once and adopts
            # the suggestion as soon as the worker delivers it. Usually the
            # job was already started while the data was loading and is done
            # before the window is even painted.
            auto_job = self._start_auto_roi()
        creator = roi_creator(
            run_id,
            self.key,
            self.server_talk,
            file_path=file_path,
            images=images,
            imaging_type=imaging_type,
            precomputed_ods=display_ods,
            auto_roi_job=auto_job,
        )
        update_bool, roix, roiy = creator.get_roi_rectangle()
        if creator.auto_roi_result is not None:
            self.auto_roi_result = creator.auto_roi_result
        if auto_job is not None:
            self.auto_roi_compute_seconds = auto_job.seconds
        if update_bool:
            self.roix, self.roiy = roix, roiy
        else:
            print("ROI not selected, aborting.")

    def _update_excel(self):
        """Saves the ROI to the excel spreadsheet (roi.xlsx) in the
        PotassiumData folder. If the key already exists, updates the existing
        ROI. If not, creates a new line.
        """        
        key = self.key
        if key == "":
            raise ValueError("The key must be nonempty in order to save the ROI.")

        # Read the excel file
        df = pd.read_excel(self.server_talk.roi_csv_path)
        # kept in unbinned pixels, like every row of the spreadsheet
        roix, roiy = rescale_box(self.roix, self.roiy, self._binning(), UNBINNED)
        new_values = [*roix, *roiy]

        # Check if the label exists
        if key in df.iloc[:, 0].values:
            # Find the index of the row with the given label
            index = df[df.iloc[:, 0] == key].index[0]
            # Replace the row values with new values
            df.iloc[index, 1:] = new_values
        else:
            # Append a new row with the given label and new values
            new_row = pd.DataFrame([[key] + new_values], columns=df.columns)
            df = pd.concat([df, new_row], ignore_index=True)

        # Save the updated dataframe back to the excel file
        df.to_excel(self.server_talk.roi_csv_path, index=False)
        # Invalidate cached spreadsheet after write.
        if self.server_talk.roi_csv_path in _ROI_EXCEL_CACHE:
            del _ROI_EXCEL_CACHE[self.server_talk.roi_csv_path]
        print(f"Updated the spreadsheet ROI with key {key}.")

class _RoiImageWidget(QWidget):
    """Image display area for ROI selection. Handles rendering and forwards
    mouse events to the owning _RoiSelectorDialog."""

    def __init__(self, dialog, parent=None):
        super().__init__(parent)
        self._dialog = dialog
        self._pixmap = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(180, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_pixmap(self, pixmap):
        self._pixmap = pixmap
        self.update()

    def _image_rect(self):
        """QRect within the widget where the image is letterboxed."""
        if self._pixmap is None or self._pixmap.width() <= 0 or self._pixmap.height() <= 0:
            return QRect(0, 0, self.width(), self.height())
        pw, ph = self._pixmap.width(), self._pixmap.height()
        ww, wh = self.width(), self.height()
        scale = min(ww / pw, wh / ph)
        iw, ih = int(pw * scale), int(ph * scale)
        return QRect((ww - iw) // 2, (wh - ih) // 2, iw, ih)

    def widget_to_display(self, px, py):
        """Map widget pixel coordinates to display_image pixel coordinates."""
        rect = self._image_rect()
        dw, dh = self._dialog.display_size()
        lx = max(0, min(px - rect.x(), rect.width() - 1))
        ly = max(0, min(py - rect.y(), rect.height() - 1))
        dx = int(lx * dw / max(rect.width(), 1))
        dy = int(ly * dh / max(rect.height(), 1))
        return max(0, min(dx, dw - 1)), max(0, min(dy, dh - 1))

    def display_to_widget(self, dx, dy):
        """Map display_image pixel coordinates to widget coordinates."""
        rect = self._image_rect()
        dw, dh = self._dialog.display_size()
        wx = rect.x() + int(dx * rect.width() / max(dw, 1))
        wy = rect.y() + int(dy * rect.height() / max(dh, 1))
        return wx, wy

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(20, 20, 20))

        if self._pixmap is not None:
            painter.drawPixmap(self._image_rect(), self._pixmap)

        # ── Active ROI rectangle ───────────────────────────────────────────
        roi_disp = self._dialog.active_roi_in_display_coords()
        if roi_disp is not None:
            dx0, dx1, dy0, dy1 = roi_disp
            wx0, wy0 = self.display_to_widget(dx0, dy0)
            wx1, wy1 = self.display_to_widget(dx1, dy1)
            is_preset = self._dialog.active_roi_source.startswith("preset:")
            pen = QPen(QColor(255, 220, 0) if is_preset else QColor(255, 255, 255), 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRect(QPoint(wx0, wy0), QPoint(wx1, wy1)))

        # ── In-progress ROI drag (dashed white) ───────────────────────────
        drag = self._dialog.drag_rect_in_display_coords()
        if drag is not None:
            dx0, dy0, dx1, dy1 = drag
            wx0, wy0 = self.display_to_widget(dx0, dy0)
            wx1, wy1 = self.display_to_widget(dx1, dy1)
            pen = QPen(QColor(255, 255, 255), 1, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRect(QPoint(wx0, wy0), QPoint(wx1, wy1)))

        # ── In-progress zoom drag (dotted cyan) ───────────────────────────
        zoom_drag = self._dialog.zoom_drag_in_display_coords()
        if zoom_drag is not None:
            dx0, dy0, dx1, dy1 = zoom_drag
            wx0, wy0 = self.display_to_widget(dx0, dy0)
            wx1, wy1 = self.display_to_widget(dx1, dy1)
            pen = QPen(QColor(0, 200, 255), 1, Qt.PenStyle.DotLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRect(QPoint(wx0, wy0), QPoint(wx1, wy1)))

        painter.end()

    def mousePressEvent(self, event):
        dx, dy = self.widget_to_display(event.pos().x(), event.pos().y())
        self._dialog.on_mouse_press(event.button(), dx, dy)
        self.update()

    def mouseMoveEvent(self, event):
        dx, dy = self.widget_to_display(event.pos().x(), event.pos().y())
        self._dialog.on_mouse_move(dx, dy)
        self.update()

    def mouseReleaseEvent(self, event):
        dx, dy = self.widget_to_display(event.pos().x(), event.pos().y())
        self._dialog.on_mouse_release(event.button(), dx, dy)
        self.update()

    def wheelEvent(self, event):
        self._dialog.on_wheel(event.angleDelta().y())
        self.update()

    def keyPressEvent(self, event):
        self._dialog.keyPressEvent(event)

    def resizeEvent(self, event):
        self._dialog.on_canvas_resized()
        self._dialog.place_image_select()
        self.update()


class _RoiSelectorDialog(QDialog):
    """Full PyQt6 ROI selector window.

    Top bar: instructions, preset dropdown, live ROI status, warning.
    Below: resizable image canvas with all mouse interactions.
    """

    def __init__(self, creator, preset_entries, parent=None):
        # Set window flags before calling super().__init__()
        if sys.platform.startswith("win"):
            # Use Qt.WindowType instead of passing to super
            pass
        super().__init__(parent)
        
        if sys.platform.startswith("win"):
            self.setWindowFlags(
                self.windowFlags()
                | Qt.WindowType.WindowStaysOnTopHint
            )
        
        self.creator = creator
        self.preset_entries = list(preset_entries)
        self.preset_keys = [e[0] for e in self.preset_entries]

        # ── Auto-ROI state ────────────────────────────────────────────────
        # Index of the auto-detected box within preset_entries, once it
        # exists. It is appended (never inserted) so no already-issued preset
        # index shifts under the user mid-dialog.
        self._auto_preset_idx = None
        self._auto_poll_timer = None
        # The detection as it came off the worker, at the default
        # conservativeness. The slider reboxes this; creator.auto_roi_result
        # holds whatever the slider currently says.
        self._auto_base_result = None

        # ── Image / zoom state ────────────────────────────────────────────
        # These arrays are only ever read (colorised, resized, indexed for
        # coordinates), so they are held, never copied: a Basler OD is 40 MB
        # and copying it twice per frame change was a good part of the scroll
        # latency.
        self.original_image = creator.image
        self.display_image = self.original_image
        self.zoom_region = None          # (x0, y0, x1, y1) in original coords
        self.img_index = 0
        self._scroll_direction = 1       # which way the user last stepped
        self._render_size = None         # (w, h) the pixmap was last built at

        # ── ROI state ─────────────────────────────────────────────────────
        self.active_roi_bounds = None    # (x0, x1, y0, y1) in original coords
        self.active_roi_source = "none"
        self.warning_message = ""
        self.preset_index = -1

        # ── Drawing state (in display_image pixel coords) ─────────────────
        self._draw_start = None
        self._draw_end = None
        self._is_drawing = False
        self._zoom_start = None
        self._zoom_end = None
        self._is_zooming = False

        # ── Result ────────────────────────────────────────────────────────
        self.result_update_bool = False
        self.result_roix = np.array([-1, -1])
        self.result_roiy = np.array([-1, -1])

        self._build_ui()
        self._setup_hotkeys()
        self._init_initial_roi()
        self._init_auto_roi()
        self._refresh_image()
        # Warm the frames either side of the first one while the user is
        # still looking at it.
        self.creator.prefetch_ods(self.img_index, self._scroll_direction)
        self.setWindowTitle("ROI Selector")
        self._set_emoji_window_icon()
        self.resize(450, 550)

    # ── UI construction ───────────────────────────────────────────────────

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.setStyleSheet(
            "QDialog { background: #0f1117; }"
            "QFrame#top_bar {"
            "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #171c2b, stop:1 #22293d);"
            "  border: 1px solid #3a435e; border-radius: 8px;"
            "}"
            "QLabel#instructions { color: #a8b2c8; font-size: 11px; }"
            "QLabel#group_label { color: #d4d8e8; font-size: 10px; }"
            "QLabel#status_label { color: #ffe18a; font-size: 12px; font-family: Consolas, monospace; }"
            "QLabel#warning_label { color: #ff8a8a; font-size: 11px; }"
            "QComboBox { background: #252c40; color: white; border: 1px solid #576081; "
            "  padding: 2px 6px; font-size: 11px; min-height: 22px; border-radius: 5px; }"
            "QComboBox::drop-down { border: 0px; width: 20px; }"
            "QComboBox::down-arrow { image: none; width: 0px; height: 0px; }"
            "QComboBox QAbstractItemView { background: #252c40; color: white; "
            "  selection-background-color: #3f5b96; border: 1px solid #576081; }"
            "QPushButton {"
            "  background: #2a324a; color: #f3f5fb; border: 1px solid #5f6a90; "
            "  border-radius: 5px; padding: 4px 10px; min-height: 26px; font-size: 11px;"
            "}"
            "QPushButton:hover { background: #364264; }"
            "QPushButton:pressed { background: #20273a; }"
            "QPushButton#accent { background: #3f6fd8; border: 1px solid #82a4f1; }"
            "QPushButton#accent:hover { background: #5582e5; }"
            "QPushButton#mini {"
            "  padding: 0px 2px; min-height: 18px; min-width: 18px;"
            "  font-size: 12px; border-radius: 4px;"
            "}"
            "QPushButton#mini_accent {"
            "  padding: 0px 2px; min-height: 18px; min-width: 18px;"
            "  font-size: 12px; border-radius: 4px;"
            "  background: #3f6fd8; border: 1px solid #82a4f1; color: #f3f5fb;"
            "}"
            "QPushButton#mini_accent:hover { background: #5582e5; }"
            "QSlider::groove:horizontal { height: 4px; background: #3a435e; border-radius: 2px; }"
            "QSlider::sub-page:horizontal { background: #3f6fd8; border-radius: 2px; }"
            "QSlider::handle:horizontal {"
            "  background: #d4d8e8; border: 1px solid #82a4f1; width: 10px;"
            "  margin: -4px 0; border-radius: 5px;"
            "}"
            "QSlider::handle:horizontal:hover { background: #ffffff; }"
            "QSlider:disabled::sub-page:horizontal { background: #2a324a; }"
            "QSlider:disabled::handle:horizontal { background: #5f6a90; border: 1px solid #5f6a90; }"
        )

        # Top bar
        top_bar = QFrame()
        top_bar.setObjectName("top_bar")
        top_bar.setFrameShape(QFrame.Shape.StyledPanel)
        top_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        top_layout = QVBoxLayout(top_bar)
        top_layout.setContentsMargins(8, 6, 8, 6)
        top_layout.setSpacing(6)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(6)

        img_widget = QWidget()
        img_layout = QVBoxLayout(img_widget)
        img_layout.setContentsMargins(0, 0, 0, 0)
        img_layout.setSpacing(2)
        img_buttons_widget = QWidget()
        img_buttons_layout = QHBoxLayout(img_buttons_widget)
        img_buttons_layout.setContentsMargins(0, 0, 0, 0)
        img_buttons_layout.setSpacing(4)
        self.btn_prev_img = self._make_toolbar_button("⬅️", self._action_prev_image, mini=True)
        self.btn_prev_img.setToolTip("Previous image")
        self.btn_next_img = self._make_toolbar_button("➡️", self._action_next_image, mini=True)
        self.btn_next_img.setToolTip("Next image")
        img_buttons_layout.addWidget(self.btn_prev_img)
        img_buttons_layout.addWidget(self.btn_next_img)
        img_layout.addWidget(img_buttons_widget)

        gain_buttons_widget = QWidget()
        gain_buttons_layout = QHBoxLayout(gain_buttons_widget)
        gain_buttons_layout.setContentsMargins(0, 0, 0, 0)
        gain_buttons_layout.setSpacing(4)

        self.btn_dimmer = self._make_toolbar_button("🌙", self._action_dimmer, mini=True)
        self.btn_dimmer.setToolTip("Dimmer (Down Arrow)")
        self.btn_brighter = self._make_toolbar_button("☀️", self._action_brighter, mini=True)
        self.btn_brighter.setToolTip("Brighter (Up Arrow)")
        gain_buttons_layout.addWidget(self.btn_dimmer)
        gain_buttons_layout.addWidget(self.btn_brighter)
        img_layout.addWidget(gain_buttons_widget)

        bold_font = self.btn_prev_img.font()
        bold_font.setBold(True)
        self.btn_prev_img.setFont(bold_font)
        self.btn_next_img.setFont(bold_font)
        self.btn_dimmer.setFont(bold_font)
        self.btn_brighter.setFont(bold_font)

        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(130)
        self.preset_combo.addItem("select preset")
        placeholder_font = QFont(self.preset_combo.font())
        placeholder_font.setItalic(True)
        self.preset_combo.setItemData(0, placeholder_font, Qt.ItemDataRole.FontRole)
        for key in self.preset_keys:
            self.preset_combo.addItem(key)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        self.preset_combo.setToolTip("Choose a saved ROI preset")

        self.btn_auto = self._make_toolbar_button("Auto ROI", self._action_auto_roi, mini=True)
        self.btn_auto.setEnabled(False)

        preset_widget = QWidget()
        preset_layout = QVBoxLayout(preset_widget)
        preset_layout.setContentsMargins(0, 0, 0, 0)
        preset_layout.setSpacing(2)
        preset_layout.addWidget(self.preset_combo)
        preset_layout.addWidget(self.btn_auto)
        preset_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

        self.btn_zoom_out = self._make_toolbar_button("Zoom Out", self._action_zoom_out, mini=True)
        self.btn_zoom_out.setToolTip("Zoom out (Right Mouse Button or Mouse Wheel)")
        self.btn_clear = self._make_toolbar_button("Clear ROI", self._action_clear, mini=True)
        self.btn_clear.setToolTip("Clear current ROI at full scale")
        self.btn_help = self._make_toolbar_button("Instructions", self._show_instructions, mini=True)
        self.btn_help.setMinimumHeight(22)
        self.btn_help.setMaximumHeight(22)
        self.btn_help.setToolTip("Show mouse and keyboard instructions")
        
        zoom_clear_widget = QWidget()
        zoom_clear_layout = QVBoxLayout(zoom_clear_widget)
        zoom_clear_layout.setContentsMargins(0, 0, 0, 0)
        zoom_clear_layout.setSpacing(2)
        zoom_clear_layout.addWidget(self.btn_zoom_out)
        zoom_clear_layout.addWidget(self.btn_clear)
        zoom_clear_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

        self.btn_accept = self._make_toolbar_button("Accept", self._accept_roi, accent=True, mini=True)
        self.btn_accept.setToolTip("Accept ROI (Enter)")
        self.btn_cancel = self._make_toolbar_button("Cancel", self._cancel_dialog, mini=True)
        self.btn_cancel.setToolTip("Cancel ROI selection (Escape)")
        
        action_widget = QWidget()
        action_layout = QVBoxLayout(action_widget)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(2)
        action_layout.addWidget(self.btn_cancel)
        action_layout.addWidget(self.btn_accept)
        action_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

        centered_help_widget = QWidget()
        centered_help_layout = QHBoxLayout(centered_help_widget)
        centered_help_layout.setContentsMargins(0, 0, 0, 0)
        centered_help_layout.setSpacing(0)
        centered_help_layout.addStretch(1)
        centered_help_layout.addWidget(self.btn_help)
        centered_help_layout.addStretch(1)
        centered_help_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        controls_row.addWidget(img_widget)
        controls_row.addWidget(zoom_clear_widget)
        controls_row.addWidget(preset_widget)
        controls_row.addWidget(centered_help_widget, 1)
        controls_row.addWidget(action_widget)
        top_layout.addLayout(controls_row)

        # Auto-ROI conservativeness: how much frame the suggested box takes
        # around the cloud. Reboxing the cached score map is instant, so the
        # box follows the handle live.
        slider_row = QHBoxLayout()
        slider_row.setSpacing(6)
        self.auto_slider_label = QLabel("Auto ROI box:")
        self.auto_slider_label.setObjectName("group_label")
        slider_row.addWidget(self.auto_slider_label)
        tight_label = QLabel("tight")
        tight_label.setObjectName("group_label")
        slider_row.addWidget(tight_label)
        self.auto_slider = QSlider(Qt.Orientation.Horizontal)
        self.auto_slider.setRange(0, 100)
        self.auto_slider.setSingleStep(5)
        self.auto_slider.setPageStep(10)
        self.auto_slider.setValue(int(round(100 * _default_conservativeness())))
        self.auto_slider.setEnabled(False)
        self.auto_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.auto_slider.setToolTip(
            "How conservative the auto-detected ROI is. Left hugs the dense "
            "core of the cloud; right takes its wings, any faint secondary "
            "position, and a wider margin.")
        self.auto_slider.valueChanged.connect(self._on_auto_slider_changed)
        slider_row.addWidget(self.auto_slider, 1)
        generous_label = QLabel("generous")
        generous_label.setObjectName("group_label")
        slider_row.addWidget(generous_label)
        self.auto_slider_value = QLabel("")
        self.auto_slider_value.setObjectName("status_label")
        self.auto_slider_value.setMinimumWidth(34)
        slider_row.addWidget(self.auto_slider_value)
        self._update_auto_slider_value_label()
        top_layout.addLayout(slider_row)

        info_row = QHBoxLayout()
        info_row.setSpacing(8)

        self.roi_label = QLabel("ROI: none")
        self.roi_label.setObjectName("status_label")
        self.roi_label.setMinimumWidth(120)
        info_row.addWidget(self.roi_label)

        self.warning_label = QLabel("")
        self.warning_label.setObjectName("warning_label")
        self.warning_label.setMinimumWidth(140)
        info_row.addWidget(self.warning_label, 1)

        top_layout.addLayout(info_row)

        layout.addWidget(top_bar)

        # Image canvas
        self.image_widget = _RoiImageWidget(self)
        layout.addWidget(self.image_widget)

        self.image_widget.setStyleSheet("border: 1px solid #2f3447; border-radius: 8px;")
        self._build_image_select()

    def _build_image_select(self):
        """Which image the canvas shows, bottom right over it -- the liveOD
        viewer's selector: a button that drops down a checkable list."""
        self.image_select = QToolButton(self.image_widget)
        self.image_select.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.image_select.setFocusPolicy(Qt.FocusPolicy.NoFocus)    # keep the arrows for the canvas
        self.image_select.setCursor(Qt.CursorShape.PointingHandCursor)
        tip = "The image shown here: OD or PWA (atoms + light). The ROI is the same box on either."
        if 'PWA' not in self.creator.display_kinds_available:
            tip += " PWA needs the raw frames, which were not passed in with these ODs."
        self.image_select.setToolTip(tip)
        self.image_select.setStyleSheet(
            "QToolButton { background-color: rgba(0, 0, 0, 170); color: #ffffff; "
            "font-weight: bold; font-size: 10pt; padding: 3px 8px; border: none; "
            "border-radius: 4px; } QToolButton::menu-indicator { image: none; width: 0px; }")
        menu = QMenu(self.image_select)
        self._display_kind_actions = {}
        for name, desc in DISPLAY_IMAGES:
            action = menu.addAction(f"{name} — {desc}")
            action.setCheckable(True)
            action.setChecked(name == self.creator.display_kind)
            action.setEnabled(name in self.creator.display_kinds_available)
            action.triggered.connect(lambda _checked, n=name: self._set_display_kind(n))
            self._display_kind_actions[name] = action
        self.image_select.setMenu(menu)
        self.image_select.setText("PWA ▾")     # sized once for the widest name
        self.image_select.setFixedWidth(self.image_select.sizeHint().width())
        self.image_select.setText(f"{self.creator.display_kind} ▾")
        self.place_image_select()

    def place_image_select(self):
        button = getattr(self, 'image_select', None)
        if button is None:
            return
        margin = 6
        button.adjustSize()
        button.move(self.image_widget.width() - button.width() - margin,
                    self.image_widget.height() - button.height() - margin)
        button.raise_()

    def _set_display_kind(self, kind):
        """Show the OD or the PWA frame. Display only: the ROI, zoom and shot
        index carry over; the brightness starts fresh, since the two have
        nothing in common in scale."""
        for name, action in self._display_kind_actions.items():
            action.setChecked(name == kind)
        if kind != self.creator.display_kind:
            self.creator.set_display_kind(kind)
            self.image_select.setText(f"{kind} ▾")
            self.creator.cmap_juice_factor = 1.0
            self._change_image()
        self._focus_image_canvas()

    def _make_toolbar_button(self, text, callback, accent=False, mini=False):
        btn = QPushButton(text)
        if mini and accent:
            btn.setObjectName("mini_accent")
        elif mini:
            btn.setObjectName("mini")
        elif accent:
            btn.setObjectName("accent")
        btn.clicked.connect(callback)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return btn

    def _set_emoji_window_icon(self):
        icon = QIcon()
        emoji = "🖼️"
        for size in (16, 24, 32, 48, 64):
            pixmap = QPixmap(size, size)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            font = QFont("Segoe UI Emoji")
            font.setPixelSize(max(10, int(size * 0.78)))
            painter.setFont(font)
            painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, emoji)
            painter.end()
            icon.addPixmap(pixmap)

        self.setWindowIcon(icon)
        app = QApplication.instance()
        if app is not None:
            app.setWindowIcon(icon)

    def _show_instructions(self):
        message = (
            "<div style='background:#0f1117;color:#e6e9f5;font-size:12px;line-height:1.45;'>"
            "<table style='width:100%;border-collapse:collapse;'>"
            "<tr>"
            "<td style='vertical-align:top;padding-right:18px;'>"
            "<div style='margin:0 0 8px 0;'><b>Mouse Controls</b></div>"
            "<div style='margin:0 0 0.2em 0;'>LMB + drag: Select ROI rectangle</div>"
            "<div style='margin:0 0 0.2em 0;'>MMB + drag: Draw zoom region</div>"
            "<div style='margin:0 0 0.2em 0;'>MMB release: Zoom in to selected region</div>"
            "<div style='margin:0 0 0.2em 0;'>RMB: Zoom out if zoomed, otherwise clear ROI</div>"
            "<div style='margin:0 0 0.2em 0;'>Mouse wheel: Zoom out to full scale</div>"
            "<div style='margin:0 0 0.2em 0;'>Bottom-right button: Show the OD or the PWA (atoms + light)</div>"
            "</td>"
            "<td style='vertical-align:top;padding-left:18px;'>"
            "<div style='margin:0 0 8px 0;'><b>Keyboard Controls</b></div>"
            "<div style='margin:0 0 0.2em 0;'>Left Arrow: Previous image</div>"
            "<div style='margin:0 0 0.2em 0;'>Right Arrow: Next image</div>"
            "<div style='margin:0 0 0.2em 0;'>Up Arrow: Brighter</div>"
            "<div style='margin:0 0 0.2em 0;'>Down Arrow: Dimmer</div>"
            "<div style='margin:0 0 0.2em 0;'>A: Apply the auto-detected ROI</div>"
            "<div style='margin:0 0 0.2em 0;'>[ / ]: Tighter / more generous auto ROI</div>"
            "<div style='margin:0 0 0.2em 0;'>Enter: Accept ROI</div>"
            "<div style='margin:0 0 0.2em 0;'>Escape: Cancel</div>"
            "</td>"
            "</tr>"
            "</table>"
            "</div>"
        )
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("ROI Selector Instructions")
        msg_box.setTextFormat(Qt.TextFormat.RichText)
        msg_box.setText(message)
        msg_box.setIcon(QMessageBox.Icon.Information)
        msg_box.setStandardButtons(QMessageBox.StandardButton.Close)
        msg_box.setWindowModality(Qt.WindowModality.NonModal)
        msg_box.setModal(False)
        msg_box.setStyleSheet(
            "QMessageBox { background: #0f1117; color: #e6e9f5; }"
            "QLabel { color: #e6e9f5; }"
            "QPushButton {"
            "  background: #2a324a; color: #f3f5fb; border: 1px solid #5f6a90;"
            "  border-radius: 5px; padding: 4px 10px; min-height: 24px;"
            "}"
            "QPushButton:hover { background: #364264; }"
            "QPushButton:pressed { background: #20273a; }"
        )
        self._instructions_box = msg_box
        msg_box.show()

    def _setup_hotkeys(self):
        # Keep arrow hotkeys active even when another child widget (e.g. combo)
        # temporarily owns focus when the dialog first appears.
        self._shortcuts = []

        def bind(key, callback):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)

        bind("Left", self._action_prev_image)
        bind("Right", self._action_next_image)
        bind("Up", self._action_brighter)
        bind("Down", self._action_dimmer)
        bind("A", self._action_auto_roi)
        bind("[", self._action_auto_tighter)
        bind("]", self._action_auto_more_generous)

    def _focus_image_canvas(self):
        # Explicit activation helps foreground modal dialogs on Windows.
        if not self.isVisible():
            return
        handle = self.windowHandle()
        if handle is not None:
            handle.requestActivate()
        self.raise_()
        self.activateWindow()
        self.image_widget.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def showEvent(self, event):
        super().showEvent(event)
        self._focus_image_canvas()
        # Retry focus aggressively on all platforms to ensure it sticks.
        QTimer.singleShot(0, self._focus_image_canvas)
        QTimer.singleShot(25, self._focus_image_canvas)
        QTimer.singleShot(75, self._focus_image_canvas)
        QTimer.singleShot(200, self._focus_image_canvas)

    # ── Image rendering ───────────────────────────────────────────────────

    def display_size(self):
        """Return (width, height) of the current display_image."""
        h, w = self.display_image.shape[:2]
        return w, h

    def _render_size_for_canvas(self):
        """(w, h) to colorise at: the display image shrunk to fit the canvas.

        The canvas is a few hundred pixels across and Qt scales whatever
        pixmap it is handed into that rectangle, so colorising a full Basler
        frame (5 Mpx, ~120 ms with the pixmap conversion) to show 0.2 Mpx of
        it was pure waste. Shrinking first with an area average makes the
        frame change cost the same whatever the sensor. Never upscaled: a
        small image stays at its own resolution and Qt magnifies it as
        before. Coordinates are unaffected -- the mouse mapping goes through
        display_image's shape and the letterboxed rectangle, neither of which
        depends on the pixmap's pixel count.
        """
        h, w = self.display_image.shape[:2]
        ww = max(self.image_widget.width(), 1)
        wh = max(self.image_widget.height(), 1)
        scale = min(ww / w, wh / h)
        if scale >= 1.:
            return w, h
        return max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    def _refresh_image(self):
        size = self._render_size_for_canvas()
        colorized = self.creator._colorize_image(self.display_image, render_size=size)
        h, w = colorized.shape[:2]
        rgb = np.ascontiguousarray(colorized[:, :, ::-1])   # BGR → RGB
        qimage = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
        self.image_widget.set_pixmap(QPixmap.fromImage(qimage))
        self._render_size = size
        self._update_labels()

    def on_canvas_resized(self):
        """Re-renders when the canvas no longer fits the pixmap's resolution.

        The pixmap is built at the canvas's own size, so a bigger canvas
        needs a sharper one and a smaller canvas can drop pixels. Rendering
        is a few milliseconds at that size, so a window drag is fine.
        """
        if self._render_size is None or not hasattr(self, 'display_image'):
            return
        if self._render_size_for_canvas() != self._render_size:
            self._refresh_image()

    def _update_labels(self):
        if self.active_roi_bounds is None:
            self.roi_label.setText("ROI: none")
        else:
            x0, x1, y0, y1 = self.active_roi_bounds
            src = self.active_roi_source
            self.roi_label.setText(f"ROI  x:[{x0}, {x1}]  y:[{y0}, {y1}]  ({src})")
        self.warning_label.setText(self.warning_message)

    # ── Auto-ROI ──────────────────────────────────────────────────────────

    def _init_initial_roi(self):
        """Draws the caller's starting ROI (e.g. the saved one) as a preset.

        Applied before the auto suggestion is wired up, so the auto box, which
        only takes over an untouched dialog, stays an alternative.
        """
        initial = getattr(self.creator, 'initial_roi', None)
        if initial is None:
            return
        roix, roiy = initial
        idx = len(self.preset_entries)
        self.preset_entries.append((SAVED_PRESET_KEY, list(roix), list(roiy)))
        self.preset_keys.append(SAVED_PRESET_KEY)
        self.preset_combo.blockSignals(True)
        self.preset_combo.addItem(SAVED_PRESET_KEY)
        self.preset_combo.blockSignals(False)
        self._apply_preset_and_sync_combo(idx)

    def _init_auto_roi(self):
        """Wires up the auto-detected ROI without ever waiting for it.

        If detection already finished (the usual case -- it is started while
        the run's data is still loading) the box is installed and applied
        before the window is shown. If it is still running, the dialog opens
        anyway and a poll timer adopts the box the moment it lands.
        """
        if self.creator.auto_roi_job is None:
            self._on_auto_roi_ready()
            return
        self._set_auto_button_state('pending')
        self._auto_poll_timer = QTimer(self)
        self._auto_poll_timer.setInterval(50)
        self._auto_poll_timer.timeout.connect(self._poll_auto_roi)
        self._auto_poll_timer.start()
        # It may already be done; check once now so a finished job never costs
        # the user a frame of "Auto ROI ...".
        self._poll_auto_roi()

    def _poll_auto_roi(self):
        if not self.creator.poll_auto_roi():
            return
        self._stop_auto_poll()
        self._on_auto_roi_ready()

    def _stop_auto_poll(self):
        if self._auto_poll_timer is not None:
            self._auto_poll_timer.stop()
            self._auto_poll_timer = None

    def _on_auto_roi_ready(self):
        """Installs the detected box as a preset and applies it if the user
        has not started choosing one of their own.

        Appending rather than inserting matters once the dialog is already up:
        the user may have a preset selected, and shifting the list under them
        would silently point that selection at a different box.
        """
        result = self.creator.auto_roi_result
        if result is None:
            self._set_auto_button_state('unavailable')
            return
        self._auto_base_result = result
        if result.can_rebox:
            self.auto_slider.setEnabled(True)
            # The worker always detects at the default; if the slider was left
            # elsewhere by an earlier dialog, honour that from the start.
            wanted = self._slider_conservativeness()
            if abs(wanted - result.conservativeness) > 1e-9:
                result = self.creator.rebox_auto_roi(wanted)
        if not result.valid:
            # Say why, rather than leaving a dead button: the reason is the
            # useful part ("the score map is scattered over 40% of the
            # frame"). The score map itself stays browsable as the frame past
            # the last shot, so the user can see what the detector saw.
            message = f"No auto ROI: {result.reason}."
            self._set_auto_button_state('unavailable', message)
            if self.active_roi_bounds is None and self.active_roi_source == "none":
                self.warning_message = message
                self._update_labels()
            return

        self._auto_preset_idx = len(self.preset_entries)
        self.preset_entries.append(
            (AUTO_PRESET_KEY, list(result.roix), list(result.roiy)))
        self.preset_keys.append(AUTO_PRESET_KEY)
        self.preset_combo.blockSignals(True)
        self.preset_combo.addItem(AUTO_PRESET_KEY)
        self.preset_combo.blockSignals(False)
        self._set_auto_button_state('ready')

        # Only take over an untouched dialog. Enter then accepts the
        # suggestion outright; Escape discards it as before.
        untouched = (self.active_roi_bounds is None
                     and self.active_roi_source == "none"
                     and not self._is_drawing
                     and self.preset_index < 0)
        if untouched:
            self._apply_preset_and_sync_combo(self._auto_preset_idx)

    def _set_auto_button_state(self, state, reason=""):
        if state == 'pending':
            self.btn_auto.setText("Auto ROI …")
            self.btn_auto.setEnabled(False)
            self.btn_auto.setToolTip("Detecting the atom cloud…")
        elif state == 'ready':
            self.btn_auto.setText("Auto ROI")
            self.btn_auto.setEnabled(True)
            self.btn_auto.setToolTip("Apply the auto-detected ROI (A)")
        else:
            self.btn_auto.setText("No auto ROI")
            self.btn_auto.setEnabled(False)
            self.btn_auto.setToolTip(
                reason or "No auto-detected ROI is available for this run.")

    def _action_auto_roi(self):
        """Re-applies the auto-detected box. Cached, so this never recomputes."""
        if self._auto_preset_idx is None:
            return
        self._apply_preset_and_sync_combo(self._auto_preset_idx)

    # ── Auto-ROI conservativeness slider ──────────────────────────────────

    def _slider_conservativeness(self):
        return self.auto_slider.value() / 100.

    def _update_auto_slider_value_label(self):
        self.auto_slider_value.setText(f"{self.auto_slider.value():d}%")

    def _action_auto_tighter(self):
        if self.auto_slider.isEnabled():
            self.auto_slider.setValue(self.auto_slider.value() - self.auto_slider.singleStep())

    def _action_auto_more_generous(self):
        if self.auto_slider.isEnabled():
            self.auto_slider.setValue(self.auto_slider.value() + self.auto_slider.singleStep())

    def _on_auto_slider_changed(self, value):
        """Reboxes the cached detection at the slider's setting and shows it.

        Moving the slider is a request to see the auto box at that setting,
        so it is applied outright -- even over a hand-drawn rectangle, which
        the user can redraw. The gates are re-run too: a detection the
        default setting called "scattered" can become a valid box once
        tightened, and a valid one can scatter when loosened. In either case
        the box is still shown, with the verdict in the warning label, so the
        user sees what the detector would have done rather than a dead
        button.
        """
        self._update_auto_slider_value_label()
        if self._auto_base_result is None or not self._auto_base_result.can_rebox:
            return
        result = self.creator.rebox_auto_roi(value / 100.)
        bounds = (list(result.roix), list(result.roiy))
        if self._auto_preset_idx is None:
            self._auto_preset_idx = len(self.preset_entries)
            self.preset_entries.append((AUTO_PRESET_KEY,) + bounds)
            self.preset_keys.append(AUTO_PRESET_KEY)
            self.preset_combo.blockSignals(True)
            self.preset_combo.addItem(AUTO_PRESET_KEY)
            self.preset_combo.blockSignals(False)
        else:
            self.preset_entries[self._auto_preset_idx] = (AUTO_PRESET_KEY,) + bounds
        self._set_auto_button_state('ready')
        self._apply_preset_and_sync_combo(self._auto_preset_idx)
        if not result.valid:
            self.warning_message = f"Auto ROI at this setting: {result.reason}."
            self._update_labels()

    # ── Preset helpers ────────────────────────────────────────────────────

    def _on_preset_combo_changed(self, index):
        if index <= 0:
            self.preset_index = -1
            return
        self._apply_preset(index - 1)   # offset for placeholder entry

    def _resolve_preset_bounds(self, roix, roiy, image_shape):
        # Backward compatibility: sentinel ROI (-1,-1,-1,-1) means full image.
        if int(roix[0]) == -1 and int(roix[1]) == -1 and int(roiy[0]) == -1 and int(roiy[1]) == -1:
            h, w = image_shape[:2]
            return (0, w, 0, h), False, True, True

        roi_bounds, was_clamped, valid = self.creator._clamp_roi_to_shape(
            roix, roiy, image_shape
        )
        return roi_bounds, was_clamped, valid, False

    def _apply_preset(self, preset_idx):
        if not (0 <= preset_idx < len(self.preset_entries)):
            return
        key, roix, roiy = self.preset_entries[preset_idx]
        roi_bounds, was_clamped, valid, is_full_image_sentinel = self._resolve_preset_bounds(
            roix, roiy, self.original_image.shape
        )
        self.preset_index = preset_idx
        if not valid:
            self.warning_message = f"Preset '{key}' is invalid for this image size."
            self.active_roi_bounds = None
            self.active_roi_source = f"preset:{key}"
            self._draw_start = self._draw_end = None
            self._is_drawing = False
            self._update_labels()
            self.image_widget.update()
            return
        if is_full_image_sentinel:
            self.warning_message = f"Preset '{key}' uses whole image."
        elif was_clamped:
            self.warning_message = f"Preset '{key}' clamped to image bounds."
        else:
            self.warning_message = ""
        self.active_roi_bounds = roi_bounds
        self.active_roi_source = f"preset:{key}"
        self._draw_start = self._draw_end = None
        self._is_drawing = False
        self._update_labels()
        self.image_widget.update()

    def _apply_preset_and_sync_combo(self, preset_idx):
        self._apply_preset(preset_idx)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(preset_idx + 1)   # +1 for placeholder
        self.preset_combo.blockSignals(False)

    def _reset_combo_to_none(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.blockSignals(False)

    # ── Coordinate query methods (called by _RoiImageWidget.paintEvent) ───

    def active_roi_in_display_coords(self):
        """Return (dx0, dx1, dy0, dy1) in display_image coords, or None."""
        if self.active_roi_bounds is None:
            return None
        return self.creator._map_original_roi_to_display(
            self.active_roi_bounds,
            self.zoom_region,
            self.original_image.shape,
            self.display_image.shape,
        )

    def drag_rect_in_display_coords(self):
        """Return (dx0, dy0, dx1, dy1) for the in-progress ROI drag, or None."""
        if not self._is_drawing or self._draw_start is None or self._draw_end is None:
            return None
        return (self._draw_start[0], self._draw_start[1],
                self._draw_end[0], self._draw_end[1])

    def zoom_drag_in_display_coords(self):
        """Return (dx0, dy0, dx1, dy1) for the in-progress zoom drag, or None."""
        if not self._is_zooming or self._zoom_start is None or self._zoom_end is None:
            return None
        return (self._zoom_start[0], self._zoom_start[1],
                self._zoom_end[0], self._zoom_end[1])

    # ── Mouse event handlers (called from _RoiImageWidget) ────────────────

    def on_mouse_press(self, button, dx, dy):
        if button == Qt.MouseButton.LeftButton:
            self._is_drawing = True
            self._draw_start = (dx, dy)
            self._draw_end = (dx, dy)
            self.active_roi_bounds = None
            self.active_roi_source = "none"
            self.warning_message = ""
            self._reset_combo_to_none()
            self._update_labels()
        elif button == Qt.MouseButton.MiddleButton:
            self._is_zooming = True
            self._zoom_start = (dx, dy)
            self._zoom_end = (dx, dy)
        elif button == Qt.MouseButton.RightButton:
            if self.zoom_region is not None:
                self._action_zoom_out()
            else:
                self._action_clear()

    def on_mouse_move(self, dx, dy):
        if self._is_drawing:
            self._draw_end = (dx, dy)
        elif self._is_zooming:
            self._zoom_end = (dx, dy)

    def on_mouse_release(self, button, dx, dy):
        if button == Qt.MouseButton.LeftButton and self._is_drawing:
            self._is_drawing = False
            self._draw_end = (dx, dy)
            if self._draw_start is not None:
                orig_s = self.creator._map_display_point_to_original(
                    self._draw_start[0], self._draw_start[1],
                    self.zoom_region, self.original_image.shape, self.display_image.shape,
                )
                orig_e = self.creator._map_display_point_to_original(
                    self._draw_end[0], self._draw_end[1],
                    self.zoom_region, self.original_image.shape, self.display_image.shape,
                )
                roi_bounds, _, valid = self.creator._clamp_roi_to_shape(
                    [orig_s[0], orig_e[0]], [orig_s[1], orig_e[1]], self.original_image.shape,
                )
                if valid:
                    self.active_roi_bounds = roi_bounds
                    self.active_roi_source = "manual"
                    self.warning_message = ""
                else:
                    self.active_roi_bounds = None
                    self.active_roi_source = "none"
                self._update_labels()

        elif button == Qt.MouseButton.MiddleButton and self._is_zooming:
            self._is_zooming = False
            if self._zoom_start is not None and self._zoom_end is not None:
                orig_s = self.creator._map_display_point_to_original(
                    self._zoom_start[0], self._zoom_start[1],
                    self.zoom_region, self.original_image.shape, self.display_image.shape,
                )
                orig_e = self.creator._map_display_point_to_original(
                    self._zoom_end[0], self._zoom_end[1],
                    self.zoom_region, self.original_image.shape, self.display_image.shape,
                )
                x0, x1 = sorted([orig_s[0], orig_e[0]])
                y0, y1 = sorted([orig_s[1], orig_e[1]])
                if x1 > x0 and y1 > y0:
                    self.zoom_region = (x0, y0, x1, y1)
                    self.display_image = self.creator._extract_display_image(
                        self.original_image, self.zoom_region
                    )
                    self._refresh_image()
            self._zoom_start = self._zoom_end = None

    def on_wheel(self, delta):
        if self.zoom_region is not None:
            self._action_zoom_out()

    # ── Toolbar button actions ────────────────────────────────────────────

    def _adjust_colormap(self, make_brighter):
        # The fine steps are for a dispersive OD; its atom frame is ordinary counts.
        fine = (self.creator.analysis_type == img_types.DISPERSIVE
                and self.creator.display_kind == 'OD')
        step = 0.001 if fine else 0.2
        max_joos = 0.0005 if fine else 0.05
        if make_brighter:
            self.creator.cmap_juice_factor = max(
                self.creator.cmap_juice_factor - step, max_joos
            )
        else:
            self.creator.cmap_juice_factor = min(
                self.creator.cmap_juice_factor + step, 1.0
            )
        self._refresh_image()

    def _action_prev_image(self):
        self._scroll_direction = -1
        self.img_index = (self.img_index - 1) % self.creator.N_display
        self._change_image()

    def _action_next_image(self):
        self._scroll_direction = 1
        self.img_index = (self.img_index + 1) % self.creator.N_display
        self._change_image()

    def _action_zoom_out(self):
        if self.zoom_region is not None:
            self.zoom_region = None
            self.display_image = self.original_image
            self._refresh_image()

    def _action_clear(self):
        self._draw_start = self._draw_end = None
        self._is_drawing = False
        self._is_zooming = False
        self._zoom_start = self._zoom_end = None
        self.active_roi_bounds = None
        self.active_roi_source = "none"
        self.warning_message = ""
        self._reset_combo_to_none()
        self._update_labels()
        self.image_widget.update()

    def _action_brighter(self):
        self._adjust_colormap(make_brighter=True)

    def _action_dimmer(self):
        self._adjust_colormap(make_brighter=False)

    def _cancel_dialog(self):
        self._stop_auto_poll()
        self.result_update_bool = False
        self.result_roix = np.array([-1, -1])
        self.result_roiy = np.array([-1, -1])
        self.reject()

    # ── Key events ────────────────────────────────────────────────────────

    def keyPressEvent(self, event):
        key = event.key()

        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._accept_roi()
            return
        if key == Qt.Key.Key_Escape:
            self._cancel_dialog()
            return

        if key == Qt.Key.Key_Right:
            self._action_next_image()
        elif key == Qt.Key.Key_Left:
            self._action_prev_image()

        elif key == Qt.Key.Key_Up:
            self._action_brighter()
        elif key == Qt.Key.Key_Down:
            self._action_dimmer()

    # ── Image switching ───────────────────────────────────────────────────

    def _change_image(self):
        self.original_image = self.creator.get_frame(self.img_index)
        self.display_image = self.creator._extract_display_image(
            self.original_image, self.zoom_region
        )
        # Queue the frames the user is heading towards, so the next arrow
        # press finds its OD already computed.
        self.creator.prefetch_ods(self.img_index, self._scroll_direction)
        if self.active_roi_source.startswith("preset:") and 0 <= self.preset_index < len(self.preset_entries):
            key, roix, roiy = self.preset_entries[self.preset_index]
            roi_bounds, was_clamped, valid, is_full_image_sentinel = self._resolve_preset_bounds(
                roix, roiy, self.original_image.shape
            )
            if valid:
                self.active_roi_bounds = roi_bounds
                if is_full_image_sentinel:
                    self.warning_message = f"Preset '{key}' uses whole image."
                else:
                    self.warning_message = f"Preset '{key}' clamped to image bounds." if was_clamped else ""
            else:
                self.active_roi_bounds = None
                self.warning_message = f"Preset '{key}' is invalid for this image size."
        if self.img_index == self.creator.N_img and self.creator._score_map is not None:
            # Not a real shot -- say so, or the score map reads as a strange OD.
            self.warning_message = "Auto-ROI score map (not a shot)."
        self._refresh_image()

    # ── Accept / finalise ─────────────────────────────────────────────────

    def _accept_roi(self):
        self._stop_auto_poll()
        if self.auto_slider.isEnabled():
            global _auto_roi_conservativeness
            _auto_roi_conservativeness = self._slider_conservativeness()
        if self.active_roi_bounds is not None:
            x0, x1, y0, y1 = self.active_roi_bounds
            self.result_update_bool = True
            self.result_roix = np.sort([x0, x1])
            self.result_roiy = np.sort([y0, y1])
        else:
            self.result_update_bool = False
            self.result_roix = np.array([-1, -1])
            self.result_roiy = np.array([-1, -1])
        self.accept()


# ─────────────────────────────────────────────────────────────────────────────
# Frames the dialog keeps decoded, and which neighbours of the shown frame it
# decodes ahead of time (in units of the scroll direction). A Basler OD is
# ~40 MB as float64, so the cache is bounded; three ahead and one behind is
# what a single worker can stay in front of at key-repeat speed.
_OD_CACHE_SIZE = 12
_OD_PREFETCH_OFFSETS = (1, 2, 3, -1)
# What the canvas can show, chosen in its bottom-right corner as in the liveOD
# viewer: (name, tooltip). Display only -- the ROI is the same box either way.
DISPLAY_IMAGES = (("OD", "optical density"),
                  ("PWA", "atoms + light frame"))


class roi_creator():
    window_name = 'recrop'

    def __init__(self, run_id, key, server_talk, file_path=None,
                 images=None, imaging_type=None, precomputed_ods=None,
                 auto_roi_result=None, auto_roi_job=None, initial_roi=None):

        self.key = key
        # (roix, roiy) drawn when the dialog opens, e.g. the run's saved ROI.
        self.initial_roi = initial_roi
        self.run_id = run_id
        self.server_talk = server_talk
        # Decoded ODs by frame index, insertion-ordered so the oldest can be
        # dropped. Filled from the main thread on demand and from a single
        # worker ahead of the scroll; the lock covers the cache and the
        # in-flight table, never the decode itself.
        self._od_cache = {}
        self._od_pending = {}
        self._od_lock = threading.Lock()
        self._od_pool = None
        # An auto-detected ROI suggestion (waxa.image_processing.AutoRoiResult)
        # or None. When present and valid it seeds the dialog's rectangle, and
        # its score map is browsable as one extra frame past the run's shots.
        # auto_roi_job is the same thing not yet finished: the dialog polls it
        # rather than waiting, so detection never delays the window opening.
        self.auto_roi_result = auto_roi_result
        self.auto_roi_job = auto_roi_job
        if auto_roi_result is None and auto_roi_job is not None and auto_roi_job.done:
            self.poll_auto_roi()

        if precomputed_ods is not None:
            # Fast path: caller has already computed ODs — skip h5 open entirely.
            self.h5_file = None
            self._precomputed_ods = precomputed_ods
            self.images = None
            self.N_img = precomputed_ods.shape[0]
            self.analysis_type = imaging_type if imaging_type is not None else img_types.ABSORPTION
        elif images is not None:
            # Fast path: caller has already loaded the raw camera images.
            self.h5_file = None
            self._precomputed_ods = None
            self.images = images
            self.N_img = images.shape[0] // 3
            self.analysis_type = imaging_type if imaging_type is not None else img_types.ABSORPTION
        else:
            # Fallback: open the h5 file from disk.
            self._precomputed_ods = None
            if file_path is None:
                filepath, _ = server_talk.get_data_file(run_id)
            else:
                filepath = file_path
            self.h5_file = h5py.File(filepath, 'r', locking=False)
            self.images = self.h5_file['data']['images']
            self.N_img = self.images.shape[0] // 3
            try:
                self.analysis_type = self.h5_file['run_info']['imaging_type'][()]
            except Exception:
                self.analysis_type = img_types.ABSORPTION

        # What the canvas shows: the OD, or the raw atoms + light frame (PWA).
        # The PWA needs the raw stack; precomputed ODs come without one (and
        # may be repeat-averaged, so they would not line up with raw frames).
        self.display_kinds_available = (
            ('OD', 'PWA') if self.images is not None else ('OD',))
        # A dispersive OD is a weak signal on a large background; the atom
        # frame is easier to frame the cloud on.
        self.display_kind = (
            'PWA' if (self.analysis_type == img_types.DISPERSIVE
                      and 'PWA' in self.display_kinds_available) else 'OD')
        self.image = self.get_frame(0)

        self.drawing = False
        self.start_x, self.start_y = -1, -1
        self.end_x, self.end_y = -1, -1

    @property
    def _score_map(self):
        """The auto-ROI score map, once detection has produced one."""
        return getattr(self.auto_roi_result, 'score_map', None)

    @property
    def N_display(self):
        """Browsable frames: the run's shots, plus the score map if there is one."""
        return self.N_img + (1 if self._score_map is not None else 0)

    def rebox_auto_roi(self, conservativeness):
        """Redraws the auto-detected box at another conservativeness.

        Cheap: reboxes the cached score map rather than rescoring the run.
        The new result replaces auto_roi_result (and is what the caller of
        the dialog gets back), so the box the user accepted is the one that
        is reported.

        Args:
            conservativeness (float): 0 (tight) to 1 (generous).

        Returns:
            AutoRoiResult: the reboxed result, or the current one unchanged
            when there is nothing to rebox.
        """
        result = self.auto_roi_result
        if result is None or not result.can_rebox:
            return result
        from waxa.image_processing.auto_roi import rebox
        self.auto_roi_result = rebox(result, conservativeness)
        return self.auto_roi_result

    def poll_auto_roi(self):
        """Picks up the background auto-ROI result if it has landed.

        Non-blocking. Returns True the first time an outcome (a result or a
        failure) is available, so the dialog can react to it exactly once.
        """
        job = self.auto_roi_job
        if job is None or not job.done:
            return False
        self.auto_roi_job = None
        if job.error is None:
            self.auto_roi_result = job.result
        return True

    def _clip_point(self, x, y, shape):
        y_max, x_max = shape[:2]
        clipped_x = max(min(int(x), x_max - 1), 0)
        clipped_y = max(min(int(y), y_max - 1), 0)
        return clipped_x, clipped_y

    def _map_display_point_to_original(self, x, y, zoom_region, original_shape, display_shape):
        x, y = self._clip_point(x, y, display_shape)
        if zoom_region is None:
            return x, y

        display_h, display_w = display_shape[:2]
        x0, y0, x1, y1 = zoom_region
        zoom_w = max(x1 - x0, 1)
        zoom_h = max(y1 - y0, 1)

        mapped_x = x0 + int(x * zoom_w / display_w)
        mapped_y = y0 + int(y * zoom_h / display_h)
        return self._clip_point(mapped_x, mapped_y, original_shape)

    def _extract_display_image(self, original_image, zoom_region):
        # The unzoomed image is handed back as is: nothing downstream writes
        # to it, and copying a full frame per frame change is not free.
        if zoom_region is None:
            return original_image

        x0, y0, x1, y1 = zoom_region
        if x1 <= x0 or y1 <= y0:
            return original_image

        zoomed_region = original_image[y0:y1, x0:x1]
        if zoomed_region.size == 0:
            return original_image

        return cv2.resize(
            zoomed_region,
            (original_image.shape[1], original_image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    def _colorize_image(self, image, render_size=None):
        """Maps an OD (or score map) to a BGR uint8 image for display.

        Args:
            image (np.ndarray): (H, W) float image.
            render_size (tuple or None): (w, h) to produce. When smaller than
                the image, the image is area-averaged down first and only
                the small one is colorised. The grey levels are set from the
                full image's min and max, so the picture is the same one at
                lower resolution rather than a re-stretched one.

        The mapping: values are clipped to [0, juice * max] and that range is
        stretched over 0..255, with the image's own (non-negative) minimum
        as black. That is what cv2.normalize(NORM_MINMAX) on the clipped
        image used to do; it is spelled out here so it can be computed from
        the full image's statistics and applied to the shrunken one.
        """
        image = np.asarray(image)
        h, w = image.shape[:2]
        if render_size is not None and tuple(render_size) != (w, h):
            src = cv2.resize(np.ascontiguousarray(image), tuple(render_size),
                             interpolation=cv2.INTER_AREA)
        else:
            src = image

        max_pixel_value = float(np.max(image))
        if max_pixel_value <= 0.0:
            normalized_image = np.zeros(src.shape[:2], dtype=np.uint8)
        else:
            threshold = max(self.cmap_juice_factor * max_pixel_value, np.finfo(float).eps)
            low = min(max(float(np.min(image)), 0.0), threshold)
            if threshold - low <= 0.0:
                normalized_image = np.zeros(src.shape[:2], dtype=np.uint8)
            else:
                scaled = (np.clip(src, low, threshold) - low) * (255.0 / (threshold - low))
                normalized_image = np.clip(scaled, 0, 255).astype(np.uint8)
        return cv2.applyColorMap(normalized_image, cv2.COLORMAP_VIRIDIS)

    def set_display_kind(self, kind):
        """Shows ``kind`` ('OD' or 'PWA') from now on. Display only."""
        if kind not in self.display_kinds_available:
            raise ValueError(f"cannot show {kind!r}: one of "
                             f"{list(self.display_kinds_available)}")
        self.display_kind = kind

    def get_od(self, idx):
        """Returns the idx'th OD, whatever the canvas is showing."""
        return self.get_frame(idx, 'OD')

    def get_frame(self, idx, kind=None):
        """Returns the idx'th image for display in the ROI selection GUI.

        Args:
            idx (int): the shot index.
            kind (str or None): 'OD' or 'PWA' (the raw atoms + light frame);
                None for the one the canvas is showing (display_kind).

        Returns:
            np.ndarray: the image to display.
        """
        if kind is None:
            kind = self.display_kind
        if self._score_map is not None and idx == self.N_img:
            # One frame past the last shot: the auto-detection score map, so the
            # suggestion is inspectable rather than magic.
            return self._score_map
        if kind == 'OD' and self._precomputed_ods is not None:
            # Already decoded by the caller; indexing is free, so no cache.
            return self._precomputed_ods[idx]

        key = (kind, idx)
        with self._od_lock:
            frame = self._od_cache.get(key)
            future = self._od_pending.get(key)
        if frame is not None:
            return frame
        if future is not None:
            # The worker is on it (or has just finished): waiting on it is
            # never slower than decoding the same frame again here.
            try:
                frame = future.result()
            except Exception:
                frame = None
        if frame is None:
            frame = self._compute_frame(idx, kind)
            self._remember_frame(key, frame)
        return frame

    def _compute_frame(self, idx, kind):
        """Reads (PWA) or decodes (OD) frame `idx` from the raw image stack.
        Pure; no cache."""
        pwa = self.images[3 * idx]
        if kind == 'PWA':
            # float32 for display: cv2's area resize takes no int32 frames.
            return np.asarray(pwa, dtype=np.float32)
        pwoa = self.images[3 * idx + 1]
        dark = self.images[3 * idx + 2]
        return compute_OD(pwa, pwoa, dark, self.analysis_type)

    def _compute_od(self, idx):
        """Decodes OD `idx` from the raw image stack. Pure; no cache."""
        return self._compute_frame(idx, 'OD')

    def _remember_frame(self, key, frame):
        with self._od_lock:
            self._od_cache.pop(key, None)
            self._od_cache[key] = frame
            while len(self._od_cache) > _OD_CACHE_SIZE:
                self._od_cache.pop(next(iter(self._od_cache)))

    def _prefetch_one(self, key):
        try:
            frame = self._compute_frame(key[1], key[0])
            self._remember_frame(key, frame)
            return frame
        finally:
            with self._od_lock:
                self._od_pending.pop(key, None)

    def prefetch_ods(self, idx, direction=1):
        """Queues the frames the user is scrolling towards on the worker.

        Non-blocking. The frames ahead of `idx` in `direction` (and one
        behind) are decoded on a single background thread and land in the
        cache, so the next arrow press finds its OD ready. Frames still
        queued from an earlier call that are no longer wanted are dropped, so
        a fast scroll does not leave the worker grinding through frames the
        user has already passed. A no-op when the ODs were handed in
        precomputed, since there is then nothing to decode.
        """
        kind = self.display_kind
        if self.images is None or self.N_img <= 1:
            return
        if kind == 'OD' and self._precomputed_ods is not None:
            return
        wanted = []
        for offset in _OD_PREFETCH_OFFSETS:
            j = (idx + direction * offset) % self.N_display
            if j < self.N_img and j != idx and (kind, j) not in wanted:
                wanted.append((kind, j))
        with self._od_lock:
            if self._od_pool is None:
                self._od_pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="waxa-roi-od")
            for key, future in list(self._od_pending.items()):
                if key not in wanted and future.cancel():
                    self._od_pending.pop(key, None)
            for key in wanted:
                if key in self._od_cache or key in self._od_pending:
                    continue
                # Registered under the lock, so the worker's own pop in
                # _prefetch_one cannot run before the entry exists.
                self._od_pending[key] = self._od_pool.submit(self._prefetch_one, key)

    def close(self):
        """Stops the prefetch worker and closes the h5 file, in that order.

        The worker reads from the file, so it has to be drained first: what
        is queued is cancelled, and the one decode possibly in flight is
        allowed to finish (a frame's worth of time at most).
        """
        pool = self._od_pool
        self._od_pool = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if self.h5_file is not None:
            self.h5_file.close()
            self.h5_file = None

    def _clamp_roi_to_shape(self, roix, roiy, image_shape):
        height, width = image_shape[:2]
        raw_x0 = int(min(roix))
        raw_x1 = int(max(roix))
        raw_y0 = int(min(roiy))
        raw_y1 = int(max(roiy))

        x0 = max(0, min(raw_x0, width))
        x1 = max(0, min(raw_x1, width))
        y0 = max(0, min(raw_y0, height))
        y1 = max(0, min(raw_y1, height))

        was_clamped = (x0 != raw_x0) or (x1 != raw_x1) or (y0 != raw_y0) or (y1 != raw_y1)
        valid = (x1 > x0) and (y1 > y0)
        return (x0, x1, y0, y1), was_clamped, valid

    def _map_original_roi_to_display(self, roi_bounds, zoom_region, original_shape, display_shape):
        x0, x1, y0, y1 = roi_bounds
        display_h, display_w = display_shape[:2]

        if zoom_region is None:
            dx0 = max(0, min(int(x0), display_w - 1))
            dx1 = max(0, min(int(x1), display_w - 1))
            dy0 = max(0, min(int(y0), display_h - 1))
            dy1 = max(0, min(int(y1), display_h - 1))
            return dx0, dx1, dy0, dy1

        zx0, zy0, zx1, zy1 = zoom_region
        zoom_w = max(zx1 - zx0, 1)
        zoom_h = max(zy1 - zy0, 1)

        def map_x(x):
            return int((x - zx0) * display_w / zoom_w)

        def map_y(y):
            return int((y - zy0) * display_h / zoom_h)

        dx0 = max(0, min(map_x(x0), display_w - 1))
        dx1 = max(0, min(map_x(x1), display_w - 1))
        dy0 = max(0, min(map_y(y0), display_h - 1))
        dy1 = max(0, min(map_y(y1), display_h - 1))
        return dx0, dx1, dy0, dy1

    def _load_excel_roi_presets(self):
        presets = []
        try:
            roidf = _load_roi_excel_cached(self.server_talk.roi_csv_path)
            expected_cols = {'key', 'roix0', 'roix1', 'roiy0', 'roiy1'}
            if not expected_cols.issubset(set(roidf.columns)):
                return presets

            for _, row in roidf.iterrows():
                key = str(row['key']).strip() if not pd.isna(row['key']) else ""
                if key == "":
                    continue
                try:
                    roix = [int(row['roix0']), int(row['roix1'])]
                    roiy = [int(row['roiy0']), int(row['roiy1'])]
                except Exception:
                    continue
                presets.append((key, roix, roiy))
        except Exception:
            return []
        return presets

    def get_roi_rectangle(self, parent=None):
        """Brings up the GUI to select an ROI over a display of the ODs from a
        given run.

        Controls:
            LMB + drag: Select an ROI rectangle.
            MMB + drag: Draw a dotted-line rectangle for zooming.
            MMB release: Zoom in to the selected region.
            RMB: Zoom out if zoomed; clear the drawn ROI at full scale.
            Mouse wheel scroll down: Zoom back out to full scale.
            L/R arrow keys: Scroll through ODs from the run while keeping zoom.
            Up / Down arrows: Adjust colormap brightness.
            A / the "Auto ROI" button: Apply the auto-detected ROI.
            Auto ROI slider, [ / ]: How conservative the auto-detected box is,
                from tight around the dense core to generous.
            Enter: Submit your selection.
            Escape / "X" button: Close the GUI without submitting selection.

        Args:
            parent (QWidget): dialog parent; defaults to the active window.

        Returns:
            bool: Whether an ROI has been selected.
            tuple: roix, given as [roix0, roix1] (left and right bounds of the ROI).
            tuple: roiy, given as [roiy0, roiy1] (top and bottom bounds of the ROI).
        """
        if not _PYQT6_AVAILABLE:
            raise ImportError(
                "PyQt6 is required for the ROI selector. Install it with: pip install PyQt6"
            )
        # A dialog built on a worker thread deadlocks the application (this
        # froze the data browser's lite creation), so refuse loudly instead.
        if not _on_qt_main_thread():
            self.close()
            raise RuntimeError(
                "The ROI selector must be opened from the Qt main thread. "
                "Resolve the ROI first (waxa.roi.pick_roi) and pass explicit "
                "bounds to the background work.")
        self.cmap_juice_factor = 1.0
        preset_entries = self._load_excel_roi_presets()

        # The auto-detected box is added by the dialog itself, as a preset --
        # immediately if detection has already finished, otherwise the moment
        # the background job delivers. Riding the preset machinery gets it
        # clamping, the preset-coloured rectangle and re-clamping on a frame
        # change for free.
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)

        parent_window = parent if parent is not None else app.activeWindow()
        dialog = _RoiSelectorDialog(self, preset_entries, parent=parent_window)
        try:
            dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
            # Show and activate the dialog before entering the modal loop.
            dialog.show()
            # Process pending events to ensure window is fully rendered.
            QCoreApplication.processEvents()
            dialog._focus_image_canvas()
            # Now enter modal exec with proper focus.
            dialog.exec()
        finally:
            self.close()

        return dialog.result_update_bool, dialog.result_roix, dialog.result_roiy
