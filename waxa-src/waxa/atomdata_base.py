import numpy as np
import datetime
import functools
import json
import h5py
from waxa.calibrations.cross_section import cross_section_for_run
import os
import time
import warnings

from waxa.image_processing.compute_ODs import compute_OD
from waxa.image_processing.compute_gaussian_cloud_params import fit_gaussian_sum_dist
from waxa.roi import ROI, prefetch_auto_roi
from waxa.data.data_saver import DataSaver
from waxa.data.h5_image import create_image_dataset
from waxa.data.camera_frames import stream_frame_keys
from waxa.base import Dealer, xvar
from waxa.data.server_talk import server_talk as st
from waxa.helper.datasmith import *
from waxa.data.run_info import RunInfo
from waxa.config.expt_params import ExptParams
from waxa.dummy.camera_params import CameraParams
from waxa.config.img_types import img_types as img

# Type-checking-only imports so that IDEs (Pylance/Pyright) can offer richer
# autocompletion for the experiment-specific subclasses when they are
# installed alongside waxa. These imports are NEVER executed at runtime, so
# waxa retains zero runtime dependency on kexp. If kexp is not installed,
# the static analyzer simply leaves these names unresolved (no runtime
# effect) and falls back to inferred types.
from typing import TYPE_CHECKING, Union
if TYPE_CHECKING:
    from waxa.config.expt_params import ExptParams as _WaxaExptParams
    from kexp.config.expt_params import ExptParams as _KexpExptParams  # type: ignore[import-not-found]
    from kexp.config.data_vault import DataVault as _KexpDataVault  # type: ignore[import-not-found]
    _ExptParamsHint = Union[_KexpExptParams, _WaxaExptParams]
    _DataVaultHint = _KexpDataVault

# Scan-shaped arrays at or above this size are reduced for the avg/std/sem
# siblings on first access instead of eagerly when the siblings are built.
# Eager reduction of everything cost ~7 s per load on a Basler run, almost all
# of it on the raw frames and the full-frame OD, which are rarely read through
# the siblings. Everything below this size (the cropped od, atom numbers, fit
# results, DataVault keys) is still reduced eagerly, so vars(ad.avg) keeps
# holding the quantities people actually plot.
REPEAT_STAT_LAZY_BYTES = 32 * 1024 ** 2

# The OD of absorption images is computed from raw counts summed over this many
# pixels along each axis (USER 2026-12-23), on the camera and here together:
# frames already binned 4x4 on the camera are used as they are.
# atomdata(..., no_binning=True) turns it off.
OD_BINNING = 4
OD_BINNING_WARNING = ("Warning: images loaded at 4x4 pixel binning when computing OD "
                      "to reduce camera noise bias")

# Bookkeeping keys the lazy siblings carry; never treated as data.
_LAZY_STAT_KEYS = ('_lazy_stat_attrs', '_lazy_stat_resolver')

# How a run file is opened for reading -- see open_run_file. The file is
# written one gzip chunk per frame, with every stream's chunks interleaved in
# arrival order (the run camera's frames and the diagnostic stacks share one
# writer), so no dataset can be read without passing over the whole file.
# Read chunk by chunk, as the default driver does, the lab share serves
# ~15 MB/s and a 500 MB run takes 40 s; read in one sequential pass it serves
# 50-70 MB/s (2026-10-06, run 85125: 39 s -> ~10 s). The bytes read are the
# same either way. When the file fits:
#   'core'   -- HDF5's core driver: one sequential read of the whole file into
#               memory, every dataset then read from there;
#   'warm'   -- one sequential pass through the file so the OS cache holds it,
#               then the ordinary open (bounded memory; as fast while the cache
#               keeps the file);
#   'direct' -- the ordinary chunk-by-chunk open (any size).
# 'auto' picks by file size against the caps below and the memory available
# now; WAXA_H5_READ_MODE forces one mode for the process.
H5_READ_MODES = ('auto', 'core', 'warm', 'direct')
H5_READ_MODE = os.environ.get('WAXA_H5_READ_MODE', 'auto')
H5_CORE_MAX_BYTES = 4 * 1024 ** 3     # 'core' up to this size ...
H5_CORE_MAX_FRACTION = 0.25           # ... and this fraction of available memory
H5_WARM_MAX_FRACTION = 0.5            # 'warm' up to this fraction of available memory
H5_WARM_BLOCK_BYTES = 32 * 1024 ** 2


def _available_memory_bytes():
    """Memory available to this process now, or None when unknown."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def choose_h5_read_mode(path, mode=None, size=None, available=None):
    """The read mode for the run file at ``path``: ``mode`` (default
    H5_READ_MODE) when it names one, else 'auto' picks by the file size
    against H5_CORE_MAX_BYTES / H5_CORE_MAX_FRACTION / H5_WARM_MAX_FRACTION.
    ``size`` and ``available`` stand in for the file size and the available
    memory (for tests)."""
    mode = mode or H5_READ_MODE
    if mode not in H5_READ_MODES:
        raise ValueError(f"unknown h5 read mode {mode!r}; one of {H5_READ_MODES}")
    if mode != 'auto':
        return mode
    if size is None:
        try:
            size = os.path.getsize(path)
        except OSError:
            return 'direct'
    if available is None:
        available = _available_memory_bytes()
    if size <= H5_CORE_MAX_BYTES and (available is None
                                      or size <= H5_CORE_MAX_FRACTION * available):
        return 'core'
    if available is not None and size <= H5_WARM_MAX_FRACTION * available:
        return 'warm'
    return 'direct'


def _warm_file_cache(path, block_bytes=H5_WARM_BLOCK_BYTES):
    """One sequential pass through the file; the OS cache keeps it."""
    with open(path, 'rb', buffering=0) as fh:
        while fh.read(block_bytes):
            pass


# Reads take no HDF5 file lock (locking=False, Jared 2026-12-13): a read-only
# open never needs one, and a held lock can stop liveOD from opening the run it
# is writing. The guard against reading a run that is still being written is
# the file's own state (run_file_state) instead of the lock.
#
# A run file liveOD has not finalized (run_complete False, no run_finalized)
# that changed within this many seconds is taken to be still in progress and
# is not loaded. Older unfinalized files (a run from before the run_finalized
# attr that lost frames, or one whose writer died) load with a warning.
# Finished runs never wait on this: it only sorts files liveOD has not
# finalized. 5 min is well above the gap between writes during a run (one
# write per shot, shots every few seconds to about a minute).
RUN_IN_PROGRESS_QUIET_S = 5 * 60
# An open that fails (a file caught mid-write by another process, a share
# hiccup) is retried this many times, this far apart, before the error stands.
RUN_FILE_OPEN_RETRIES = 3
RUN_FILE_OPEN_RETRY_WAIT_S = 2.0


class RunFileInProgressError(RuntimeError):
    """The run file is still being written; load it after the run ends."""


def run_file_state(f, path, now=None, mtime=None):
    """'finished', 'in_progress' or 'unfinalized' for an open run file.

    finished    -- run_complete is True, run_finalized is True, or the file
                   predates the run_complete attr (lite copies set it True);
    in_progress -- not finalized and changed in the last RUN_IN_PROGRESS_QUIET_S;
    unfinalized -- not finalized, but quiet for longer than that.
    ``now`` / ``mtime`` stand in for the clock and the file's mtime (tests).
    """
    rc = f.attrs.get('run_complete', None)
    if rc is None or bool(rc) or bool(f.attrs.get('run_finalized', False)):
        return 'finished'
    try:
        mtime = os.path.getmtime(path) if mtime is None else mtime
    except OSError:
        return 'in_progress'
    now = time.time() if now is None else now
    return 'in_progress' if now - mtime < RUN_IN_PROGRESS_QUIET_S else 'unfinalized'


def _open_h5_read(path, **kwargs):
    """h5py.File(path, 'r', locking=False, **kwargs), retried on OSError."""
    for attempt in range(RUN_FILE_OPEN_RETRIES + 1):
        try:
            return h5py.File(path, 'r', locking=False, **kwargs)
        except OSError:
            if attempt == RUN_FILE_OPEN_RETRIES:
                raise
            time.sleep(RUN_FILE_OPEN_RETRY_WAIT_S)


def open_run_file(path, mode=None):
    """``(h5py.File open for reading, mode used)`` for the run file at
    ``path``, read the way ``choose_h5_read_mode`` picks. A 'core' open that
    fails (no memory for the file) falls back to 'direct' with a warning.

    No HDF5 file lock is taken. A run still being written raises
    RunFileInProgressError instead of loading partial data; an unfinalized
    file that has been quiet for RUN_IN_PROGRESS_QUIET_S loads with a warning."""
    mode = choose_h5_read_mode(path, mode)
    f = None
    if mode == 'core':
        try:
            f = h5py.File(path, 'r', driver='core', backing_store=False, locking=False)
        except (MemoryError, OSError) as e:
            warnings.warn(f"whole-file read of {path} failed ({e!r}); "
                          "reading it chunk by chunk instead")
            mode = 'direct'
    elif mode == 'warm':
        _warm_file_cache(path)
    if f is None:
        f = _open_h5_read(path)
    state = run_file_state(f, path)
    if state == 'in_progress':
        f.close()
        raise RunFileInProgressError(
            f"{path} is still being written (not finalized, changed in the last "
            f"{RUN_IN_PROGRESS_QUIET_S // 60} min); load it after the run ends.")
    if state == 'unfinalized':
        warnings.warn(f"{path} was never finalized by liveOD (run_complete False, "
                      "no run_finalized); its data may be incomplete.")
    return f, mode

class ScopeTraceArray():
    def __init__(self, scope_key, ch, t, v):
        self.scope_key = scope_key
        self.ch = ch
        self.t = t
        self.v = v

class _RepeatDataVault():
    """DataVault stand-in for the avg/std repeat-statistic siblings.

    Keys that existed when the sibling was built are stored eagerly, except
    those at or above REPEAT_STAT_LAZY_BYTES (``_lazy_keys``, e.g. the
    diagnostic frame stacks): those are reduced on first access, once for the
    avg/std pair (``_shared_cache``), and then kept like the eager ones. Keys
    added to the parent's DataVault *afterwards* -- e.g. a quantity computed
    in a notebook and assigned back with ``ad.data.sz = ...`` -- are reduced
    on demand by ``__getattr__`` too, so ``ad.avg.data.sz`` works without
    rebuilding the siblings; those are recomputed on every access rather than
    cached, so they track later edits to the parent array.

    Constructed without a source it is a plain container (a ``keys`` list plus
    array attributes), which is how the non-sibling call sites use it.
    """

    def __init__(self, source=None, reducer=None, xvar_idx=None, n_repeats=1,
                 lazy_keys=(), shared_cache=None):
        self._keys = []
        self._source = source
        self._reducer = reducer
        self._xvar_idx = xvar_idx
        self._n_repeats = n_repeats
        self._lazy_keys = set(lazy_keys)
        self._shared_cache = shared_cache

    @property
    def keys(self):
        if self._source is None:
            return self._keys
        # Mirror the parent so keys added after this sibling was built are
        # listed; __getattr__ reduces them when they are actually read.
        return list(dict.fromkeys(self._keys + list(self._source.data.keys)))

    @keys.setter
    def keys(self, value):
        self._keys = list(value)

    def __getattr__(self, key):
        # Only reached when key is absent from __dict__, i.e. it was added to
        # the parent DataVault after this sibling was built.
        if key.startswith('_'):
            raise AttributeError(key)
        source = self.__dict__.get('_source')
        reducer = self.__dict__.get('_reducer')
        if source is None or reducer is None:
            raise AttributeError(key)
        value = getattr(source.data, key)
        if not source._is_scan_shaped_numeric_array(value):
            return value
        d = self.__dict__
        cache = d.get('_shared_cache')
        if key in d.get('_lazy_keys', ()) and cache is not None:
            # Present when the siblings were built, too large to reduce then:
            # reduced once for the pair, then kept like the eager keys.
            if key not in cache:
                cache[key] = source._reduce_repeat_ndarray_mean_std(
                    value, d['_xvar_idx'], d['_n_repeats'])
            result = cache[key][0 if reducer == 'mean' else 1]
            d[key] = result
            return result
        mean_val, std_val = source._reduce_repeat_ndarray_mean_std(
            value, d['_xvar_idx'], d['_n_repeats'],
        )
        return mean_val if reducer == 'mean' else std_val

class _RepeatSEMDataProxy():
    def __init__(self, source, sem_divisor):
        self._source = source
        self._sem_divisor = sem_divisor

    def __getattr__(self, key):
        value = getattr(self._source, key)
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            return value / self._sem_divisor
        return value

    @property
    def keys(self):
        return self._source.keys

class _RepeatZeroDataProxy():
    def __init__(self, source):
        self._source = source

    def __getattr__(self, key):
        value = getattr(self._source, key)
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            return np.zeros_like(value)
        if np.isscalar(value) and np.issubdtype(np.asarray(value).dtype, np.number):
            return np.zeros_like(value)
        return value

    @property
    def keys(self):
        return self._source.keys

class _RepeatZeroAtomdataProxy():
    def __init__(self, source):
        self._source = source

    def _zero_like_scope_data(self, scope_data):
        zero_scope = dict()
        for scope_key, channel_dict in scope_data.items():
            zero_scope[scope_key] = dict()
            for ch, trace in channel_dict.items():
                t = trace.t
                v = trace.v
                if isinstance(t, np.ndarray) and np.issubdtype(t.dtype, np.number):
                    t = np.zeros_like(t)
                if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
                    v = np.zeros_like(v)
                zero_scope[scope_key][ch] = ScopeTraceArray(scope_key, ch, t, v)
        return zero_scope

    def __getattr__(self, name):
        if name == 'data':
            return _RepeatZeroDataProxy(self._source.data)
        if name == 'scope_data' and hasattr(self._source, 'scope_data'):
            return self._zero_like_scope_data(self._source.scope_data)

        value = getattr(self._source, name)
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            return np.zeros_like(value)
        if np.isscalar(value) and np.issubdtype(np.asarray(value).dtype, np.number):
            return np.zeros_like(value)
        return value

class _RepeatPassthroughAtomdataProxy():
    def __init__(self, source):
        self._source = source

    def __getattr__(self, name):
        return getattr(self._source, name)

class _RepeatLazyDataProxy():
    def __init__(self, source_data, parent_proxy):
        self._source_data = source_data
        self._parent_proxy = parent_proxy

    def __getattr__(self, key):
        return self._parent_proxy._get_data_field(key)

    @property
    def keys(self):
        return self._source_data.keys

class _RepeatLazyScopeChannelProxy():
    def __init__(self, scope_key, ch, source_trace, parent_proxy):
        self.scope_key = scope_key
        self.ch = ch
        self._source_trace = source_trace
        self._parent_proxy = parent_proxy

    def __getattr__(self, name):
        if name in ['t', 'v']:
            return self._parent_proxy._get_scope_field(self.scope_key, self.ch, name)
        return getattr(self._source_trace, name)

class _RepeatLazyScopeDataProxy():
    def __init__(self, source_scope_data, parent_proxy):
        self._source_scope_data = source_scope_data
        self._parent_proxy = parent_proxy
        self._scope_cache = {}

    def __getitem__(self, scope_key):
        if scope_key not in self._scope_cache:
            channel_dict = {}
            for ch, trace in self._source_scope_data[scope_key].items():
                channel_dict[ch] = _RepeatLazyScopeChannelProxy(scope_key, ch, trace, self._parent_proxy)
            self._scope_cache[scope_key] = channel_dict
        return self._scope_cache[scope_key]

    def keys(self):
        return self._source_scope_data.keys()

    def items(self):
        for scope_key in self._source_scope_data.keys():
            yield scope_key, self[scope_key]

    def __iter__(self):
        return iter(self._source_scope_data)

class _RepeatLazyParamsProxy():
    def __init__(self, source_params, overrides):
        self._source_params = source_params
        self._overrides = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._source_params, name)

class _RepeatLazyStatAtomdataProxy():
    def __init__(self, source, xvar_idx, n_repeats, stat_kind, shared_cache):
        self._source = source
        self._xvar_idx = xvar_idx
        self._n_repeats = n_repeats
        self._stat_kind = stat_kind
        self._shared_cache = shared_cache

        self.xvarnames = source.xvarnames
        self.xvars = [np.asarray(x) for x in source.xvars]
        self.Nvars = len(self.xvars)
        self.xvardims = np.array([len(x) for x in self.xvars], dtype=int)

        self.xvars[xvar_idx] = source._get_unique_repeated_xvar(xvar_idx, n_repeats)
        self.xvardims[xvar_idx] = len(self.xvars[xvar_idx])

        param_overrides = {
            'N_repeats': 1
        }
        for idx, key in enumerate(self.xvarnames):
            param_overrides[key] = self.xvars[idx]
        self.params = _RepeatLazyParamsProxy(source.params, param_overrides)
        self.p = self.params

        self.sort_idx = np.array([])
        self.sort_N = np.array([])

        self.data = _RepeatLazyDataProxy(source.data, self)
        if hasattr(source, 'scope_data'):
            self.scope_data = _RepeatLazyScopeDataProxy(source.scope_data, self)

    def _select_stat(self, mean_val, std_val):
        if self._stat_kind == 'mean':
            return mean_val
        return std_val

    def _compute_and_cache(self, cache_key, value):
        if cache_key not in self._shared_cache:
            mean_val, std_val = self._source._reduce_repeat_ndarray_mean_std(
                value,
                self._xvar_idx,
                self._n_repeats,
            )
            self._shared_cache[cache_key] = (mean_val, std_val)
        return self._shared_cache[cache_key]

    def _get_data_field(self, key):
        value = getattr(self._source.data, key)
        if self._source._is_scan_shaped_numeric_array(value):
            cache_key = ('data', key)
            mean_val, std_val = self._compute_and_cache(cache_key, value)
            return self._select_stat(mean_val, std_val)
        return value

    def _get_scope_field(self, scope_key, ch, axis):
        trace = self._source.scope_data[scope_key][ch]
        value = getattr(trace, axis)
        if self._source._is_scan_shaped_numeric_array(value):
            cache_key = ('scope', scope_key, ch, axis)
            mean_val, std_val = self._compute_and_cache(cache_key, value)
            return self._select_stat(mean_val, std_val)
        return value

    def __getattr__(self, name):
        value = getattr(self._source, name)
        if self._source._is_scan_shaped_numeric_array(value):
            cache_key = ('attr', name)
            mean_val, std_val = self._compute_and_cache(cache_key, value)
            return self._select_stat(mean_val, std_val)
        return value

def _decimate_last_axis(arr, decimate, smooth):
    """Downsample the trailing (sample) axis of *arr* by an integer factor.

    ``smooth=True`` block-averages each group of ``decimate`` samples (acts as
    a low-pass filter); ``smooth=False`` keeps every ``decimate``-th sample.
    """
    n = int(decimate)
    arr = np.asarray(arr)
    if n <= 1:
        return arr
    if smooth:
        npts = arr.shape[-1] - (arr.shape[-1] % n)
        if npts == 0:
            return arr[..., :0]
        return arr[..., :npts].reshape(*arr.shape[:-1], npts // n, n).mean(axis=-1)
    return arr[..., ::n]


def _read_scope_dataset(dset, decimate, smooth):
    """Read an HDF5 scope dataset, decimating the sample axis if requested.

    Plain-stride decimation is applied during the h5py read, so the full-size
    array is never materialized in memory; block averaging necessarily reads
    the full array first.
    """
    if not decimate or int(decimate) <= 1:
        return dset[()]
    if smooth:
        return _decimate_last_axis(dset[()], decimate, True)
    return dset[..., ::int(decimate)]


def _rows_bitwise_equal(rows):
    """True if every row of a 2-D array equals the first row (NaN == NaN)."""
    if rows.shape[0] <= 1:
        return True
    first = rows[0]
    if np.issubdtype(rows.dtype, np.floating):
        eq = (rows == first) | (np.isnan(rows) & np.isnan(first))
    else:
        eq = rows == first
    return bool(np.all(eq))


def _collapse_shared_time_axes(t):
    """Collapse identical per-shot time axes into a zero-copy broadcast view.

    Given a fully materialized ``(*shot_dims, Npts)`` array whose per-shot
    axes are all identical, return ``np.broadcast_to(axis_1d, t.shape)`` — the
    same shape and indexing, but every shot references one shared 1-D axis and
    the duplicated buffer can be freed.  If the axes differ, *t* is returned
    unchanged.  Used for backward compatibility with files that stored a full
    per-shot ``t``.
    """
    t = np.asarray(t)
    if t.ndim < 2 or t.size == 0:
        return t
    rows = t.reshape(-1, t.shape[-1])
    if not _rows_bitwise_equal(rows):
        return t
    row = rows[0].copy()  # detach from the big buffer so it can be freed
    return np.broadcast_to(row, t.shape)


def format_scope_data(dataset, old_method=False, decimate=None, smooth_decimate=True):
    """Scope data formatter optimized for fast loading.

    Data MUST be materialized while h5py file is open (references become invalid after file close).
    Uses direct h5py indexing for efficient per-channel loading instead of np.take on full array.

    Time-axis handling: newer files store the time axis deduplicated (see
    ``waxa.data.data_saver.write_scope_time_axes``) — either a single 1-D
    ``t`` shared by every shot, or ``(n_unique, Npts)`` unique axes plus an
    int ``t_map`` giving each shot's axis.  The shared case is reconstructed
    as a read-only ``np.broadcast_to`` view shaped ``(*xvardims, Npts)``:
    indexing is unchanged, but ``t[idx]`` for every shot references the same
    underlying 1-D axis (in-place writes to ``t`` raise; rebind instead).
    Legacy files with a full per-shot ``t`` are collapsed to the same view on
    load when all axes are identical.

    decimate : int or None
        If given, downsample the sample axis of both ``t`` and ``v`` by this
        factor.  ``smooth_decimate=True`` block-averages each group of
        ``decimate`` samples; ``False`` keeps every ``decimate``-th sample.
    """
    scope_dict = dict()

    for scope_key in dataset.keys():
        this_scope_data = dict()
        if old_method:
            # Old format: single array with (channels, time/value, shots)
            data_array = _read_scope_dataset(dataset[scope_key], decimate, smooth_decimate)
            data_array: np.ndarray
            for ch in range(data_array.shape[-3]):
                ch_data = np.take(data_array, ch, -3)
                t = _collapse_shared_time_axes(np.take(ch_data, 0, axis=-2))
                v = np.take(ch_data, 1, axis=-2)
                this_scope_data[ch] = ScopeTraceArray(scope_key, ch, t, v)
            scope_dict[scope_key] = this_scope_data
        if not old_method:
            # New format: separate 't' and 'v' datasets
            grp = dataset[scope_key]
            # Materialize once while the HDF5 file is open; channel axis is -2.
            v_data = _read_scope_dataset(grp['v'], decimate, smooth_decimate)
            n_channels = v_data.shape[-2]
            shot_shape = v_data.shape[:-2]

            t_raw = _read_scope_dataset(grp['t'], decimate, smooth_decimate)
            if 't_map' in grp:
                # Deduplicated format: unique axes + per-shot index map.
                t_map = grp['t_map'][()]
                if t_raw.shape[0] == 1:
                    t = np.broadcast_to(np.ascontiguousarray(t_raw[0]),
                                        t_map.shape + t_raw.shape[-1:])
                else:
                    t = np.asarray(t_raw)[t_map]
            elif np.ndim(t_raw) == 1:
                # Shared format: one axis for every shot.
                t = np.broadcast_to(t_raw, shot_shape + t_raw.shape)
            else:
                # Legacy per-shot axes: collapse to a shared view if identical.
                t = _collapse_shared_time_axes(t_raw)

            for ch in range(n_channels):
                v = np.take(v_data, ch, axis=-2)
                this_scope_data[ch] = ScopeTraceArray(scope_key, ch, t, v)

            scope_dict[scope_key] = this_scope_data

    return scope_dict

def unpack_group(file,group_key,obj):
    """Looks in an open h5 file in the group specified by key, and iterates over
    every dataset in that h5 group, and for each dataset assigns an attribute of
    the object obj" with that dataset's key and value.

    Args:
        file (h5py.File, h5py dataset): An open h5py file object or dataset.
        group_key (str): The key of the group in the h5py file.
        obj (object): Any object to be populated with attributes by the fields
        in the provided dataset. 
    """            
    g = file[group_key]
    keys = list(g.keys())
    for k in keys:
        vars(obj)[k] = g[k][()]

#: Root attributes that are not run records (source texts and fields with an
#: attribute of their own); everything else that is a string lands in
#: ``atomdata.run_records``.
_NON_RECORD_ATTRS = frozenset({
    'expt_file', 'params_file', 'cooling_file', 'imaging_file', 'control_file',
    'camera_overrides', 'aux_frames_dropped', 'roix', 'roiy', 'xvarnames',
})


def read_json_attr(attrs, key) -> dict:
    """A root attribute holding JSON text, as a dict ({} when absent, empty
    or unreadable). Never raises."""
    try:
        val = attrs.get(key, None)
        if val is None:
            return {}
        if isinstance(val, np.ndarray) and val.shape == ():
            val = val.item()
        if isinstance(val, bytes):
            val = val.decode("utf-8", errors="replace")
        if not isinstance(val, str) or not val.strip():
            return {}
        out = json.loads(val)
        return out if isinstance(out, dict) else {}
    except Exception:
        return {}


def read_camera_overrides(attrs) -> dict:
    """liveOD's record of the camera settings a run got that differ from what
    it asked for (a driver clamp, or settings persisted in liveOD), from the
    file's root attribute ``camera_overrides`` (JSON). ``{}`` when the file has
    none: every applied value was the requested one, or the file predates the
    record. A record that cannot be parsed comes back as ``{"unreadable": ...}``
    rather than as nothing."""
    import json
    if 'camera_overrides' not in attrs:
        return {}
    raw = attrs['camera_overrides']
    if isinstance(raw, bytes):
        raw = raw.decode(errors='replace')
    try:
        record = json.loads(str(raw))
        if not isinstance(record, dict):
            raise ValueError(f"not a JSON object: {type(record).__name__}")
        return record
    except Exception as exc:
        return {"unreadable": f"{type(exc).__name__}: {exc}", "raw": str(raw)}

def incomplete_banner(run_id, reason, n_got, n_exp) -> str:
    """The ``!!`` block printed when a run file says data_complete=False.

    Only a run that got fewer images than it expected has empty last slots and,
    after the first missing frame, a shifted shot assignment; a run flagged for
    another reason (a frame-alignment suspicion, frames not the declared shape,
    a grab error) may have every image. ``n_got`` / ``n_exp``: the file's
    images_received / images_expected, or None where the file does not say.
    """
    bar = '!' * 72
    lines = [f"!! RUN {run_id} IS INCOMPLETE: {reason}"]
    try:
        got, exp = int(n_got), int(n_exp)
    except (TypeError, ValueError):
        got = exp = None
    if got is None:
        lines += ["!! The file does not record how many images arrived. Do not trust",
                  "!! per-shot image data from this run until the reason is understood."]
    elif got < exp:
        lines += [f"!! {got} of {exp} images arrived. Images are stored in arrival order,",
                  "!! so after the first missing frame the shot assignment is shifted and",
                  "!! the last slots are empty. Do not trust per-shot image data from this run."]
    else:
        lines += [f"!! All {exp} images arrived, but the run was flagged (reason above): do not",
                  "!! trust per-shot image data from this run until the reason is understood."]
    return "\n".join([bar] + lines + [bar])

def camera_overrides_banner(run_id, record) -> str:
    """The one-line ``!!`` notice for a run whose camera settings differ from
    its camera_params, or ``""`` when they do not."""
    if not record:
        return ""
    if 'unreadable' in record:
        return (f"!! run {run_id}: the file's camera_overrides record could not be read "
                f"({record['unreadable']}); the camera's settings may differ from "
                f"ad.camera_params (the request)")
    fields = record.get('fields') or {}
    if not fields:
        return ""
    parts = [f"{key} {f.get('requested')} -> {f.get('applied')} ({f.get('origin', '?')})"
             for key, f in fields.items()]
    return (f"!! run {run_id}: camera settings differ from ad.camera_params "
            f"(the request): " + ", ".join(parts))

def read_aux_frames_dropped(attrs) -> dict:
    """The experiment's record of per-shot auxiliary data (camera stream /
    diagnostic frames, ``ad.data.<key>`` and ``<key>_meta``) that never
    reached the run's file, from the root attribute ``aux_frames_dropped``
    (JSON): ``{"queue_max_bytes", "peak_bytes", "retries", "keys": {key:
    {"sent", "dropped", "reasons", "first_dropped_slots", "clears_sent",
    "clears_failed", "clear_fail_reasons", "first_clear_failed_slots"}}}``.
    A dropped slot holds the container's fill (frame zeros, NaN record).
    ``{}`` when the file has none: the run had no stream-only data, or
    predates the record -- not "nothing dropped". A record that cannot be
    parsed comes back as ``{"unreadable": ...}`` rather than as nothing."""
    import json
    if 'aux_frames_dropped' not in attrs:
        return {}
    raw = attrs['aux_frames_dropped']
    if isinstance(raw, bytes):
        raw = raw.decode(errors='replace')
    try:
        record = json.loads(str(raw))
        if not isinstance(record, dict):
            raise ValueError(f"not a JSON object: {type(record).__name__}")
        return record
    except Exception as exc:
        return {"unreadable": f"{type(exc).__name__}: {exc}", "raw": str(raw)}

def aux_frames_dropped_banner(run_id, record) -> str:
    """The one-line ``!!`` notice for a run whose per-shot auxiliary data
    did not all reach the file, or ``""`` when nothing was dropped."""
    if not record:
        return ""
    if 'unreadable' in record:
        return (f"!! run {run_id}: the file's aux_frames_dropped record could not be "
                f"read ({record['unreadable']}); auxiliary camera frames may be missing")
    parts = []
    for key, t in sorted((record.get('keys') or {}).items()):
        if not isinstance(t, dict):
            continue
        dropped, clears = int(t.get('dropped') or 0), int(t.get('clears_failed') or 0)
        if dropped:
            parts.append(f"{key} {dropped} dropped {t.get('reasons') or {}}")
        if clears:
            parts.append(f"{key} {clears} warm-up slot clears not sent (an earlier frame "
                         f"may remain at {t.get('first_clear_failed_slots')})")
    if not parts:
        return ""
    return (f"!! run {run_id}: per-shot auxiliary data never reached the file (those "
            f"slots hold the fill value; see ad.aux_frames_dropped): " + "; ".join(parts))

def operator_override_banner(run_id, attrs) -> str:
    """The one-line ``!!`` notice for a run during which an operator
    overrode an auxiliary camera frame's exposure / gain (the
    ``operator_overrides`` of its ``camera_stream_<key>`` provenance
    records), or ``""``. Each frame's ``<key>_meta`` holds the exposure and
    gain it was taken at."""
    import json
    seen, parts = set(), []
    for name in sorted(k for k in attrs.keys() if str(k).startswith('camera_stream_')):
        raw = attrs[name]
        if isinstance(raw, bytes):
            raw = raw.decode(errors='replace')
        try:
            rec = json.loads(str(raw))
        except Exception:
            continue
        if not isinstance(rec, dict) or not rec.get('operator_overrides'):
            continue
        cam = rec.get('camera_id') or rec.get('serial') or name
        if cam in seen:
            continue                        # one record per camera, repeated per key
        seen.add(cam)
        said = ", ".join((f"{c.get('values')} by {c.get('by') or '?'}" if c.get('values')
                          else "cleared") for c in rec['operator_overrides'])
        parts.append(f"{cam} ({said}; frames under it {rec.get('operator_override_frames') or {}})")
    if not parts:
        return ""
    return (f"!! run {run_id}: an operator overrode auxiliary camera settings during the run "
            f"(each frame's <key>_meta has what it was taken at; see ad.run_records): "
            + "; ".join(parts))

class analysis_tags():
    """A simple container to hold analysis tags for analysis logic.
    """    
    def __init__(self,roi_id,imaging_type):
        self.roi_id = roi_id
        self.imaging_type = imaging_type
        self.xvars_shuffled = False
        self.transposed = False
        self.averaged = False
        self.repeats_reassigned = False

class atom_number_apd():
    def __init__(self, n_up, n_down):
        self.n_up = n_up
        self.n_down = n_down
        self.n_total = n_up + n_down
        self.frac_up = n_up / (self.n_total)
        self.frac_down = n_up / (self.n_total)

    def calibration(self):
        # for later
        pass

class expt_code():
    """A simple container to organize experiment text.
    """    
    def __init__(self,
                 experiment,
                 params,
                 cooling,
                 imaging,
                 control,
                 base_files=None):
        self.experiment = experiment
        self.params = params
        self.cooling = cooling
        self.imaging = imaging
        self.control = control
        self.base_files = base_files if base_files is not None else {}

class atomdata_base():
    '''
    Use to store and do basic analysis on data for every experiment.
    '''

    # Class-level annotation purely for IDE autocompletion. Resolves to
    # kexp.config.data_vault.DataVault when kexp is installed, otherwise the
    # name remains unresolved (no runtime effect — see TYPE_CHECKING block).
    if TYPE_CHECKING:
        data: "_DataVaultHint"

    _no_binning = False

    def __init__(self,
                idx=0,
                roi_id=None,
                path = "",
                lite = False,
                skip_saved_roi = False,
                transpose_idx = [],
                avg_repeats = False,
                ignore_images = False,
                decimate_scope_data = None,
                smooth_decimate = True,
                server_talk = st(),
                no_binning = False):
        '''
        Returns the atomdata stored in the `idx`th newest file at `path`.

        Parameters
        ----------
        idx: int
            If a positive value is specified, it is interpreted as a run_id (as
            stored in run_info.run_id), and that data is found and loaded. If zero
            or a negative number are given, data is loaded relative to the most
            recent dataset (idx=0).
        roi_id: None, int, string, or pixel pair
            Specifies which crop to use. If roi_id=None, defaults to the ROI saved in
            the data if it exists, otherwise prompts the user to select an ROI using
            the GUI. If an int, interpreted as an run ID, which will be checked for
            a saved ROI and that ROI will be used. If a string, interprets as a key
            in the roi.xlsx document in the PotassiumData folder. If a pair of pixel
            ranges ([x0, x1], [y0, y1]) (tuple, list or array), that box is used
            directly (full-frame pixels, end-exclusive). Ignored when lite=True.
        path: str
            The full path to the file to be loaded. If not specified, loads the file
            as dictated by `idx`.
        skip_saved_roi: bool
            If true, ignore saved ROI in the data file.
        decimate_scope_data: int or None
            If given, load only every `decimate_scope_data`-th sample of each
            scope trace (both t and v) to save memory. A value of 0 (or None)
            loads all samples with no decimation or averaging.
        smooth_decimate: bool
            Only used when `decimate_scope_data` is set. If True (default),
            each group of `decimate_scope_data` samples is block-averaged
            (low-pass filters the trace); if False, plain stride sampling
            keeps every `decimate_scope_data`-th sample.
        no_binning: bool
            If False (default), the OD of absorption images is computed from
            the raw counts summed in 4x4 pixel blocks, and a warning says so;
            negative OD is kept (USER 2026-12-23). If True, it is computed
            pixel by pixel and OD < 0 is set to 0. The frames (`images`,
            `img_atoms`, ...) are the raw ones either way.

        Returns
        -------
        ad: atomdata
        '''

        self._lite = lite
        self._ignore_images = ignore_images
        self._no_binning = bool(no_binning)
        if decimate_scope_data is not None:
            decimate_scope_data = int(decimate_scope_data)
            if decimate_scope_data < 0:
                raise ValueError("decimate_scope_data must be a non-negative integer.")
            if decimate_scope_data == 0:
                # 0 means "load everything" — same as None.
                decimate_scope_data = None
        self._decimate_scope_data = decimate_scope_data
        self._smooth_decimate = bool(smooth_decimate)
        # When loading lite data, ignore any passed roi_id since lite files
        # are already pre-cropped to a specific ROI at creation time.
        if lite:
            roi_id = None

        # Lightweight profiling aid for load/analysis latency investigations.
        self._timing_enabled = True
        self._timing = {}

        # for syntax highlighting, overloaded later. The type annotations
        # below let IDEs surface kexp's ExptParams / DataVault attributes
        # when kexp is installed (see TYPE_CHECKING block at top of file);
        # otherwise they fall back to the waxa base classes.
        self.params: "_ExptParamsHint" = ExptParams()
        self.p: "_ExptParamsHint" = self.params
        self.camera_params = CameraParams()
        self.run_info = RunInfo()

        self.avg = None
        self.std = None
        self.sem = None
        self._repeat_sem_source = None
        self._repeat_sem_divisor = None
        self._repeat_zero_proxy = None
        self._repeat_lazy_stat_context = None
        self._data_file_path = None
        self._saved_roi_from_file = False
        # Runs taken 2026-10-10 .. 2026-11 with the interleaved readout
        # sub-scan (waxx SubScan, removed 2026-11-04): its description (root
        # attr cal_scan) and its raw containers by file key (cal_*, taken out
        # of ad.data at load: their first axis is the sub-scan's slot, not the
        # scan grid). Read-only legacy; empty for every other run.
        self.cal_scan = {}
        self.legacy_cal_data = {}

        self.server_talk = server_talk

        t_init = time.perf_counter()
        t_stage = time.perf_counter()
        self._load_data(idx, path, lite=lite, roi_id=roi_id,
                        ignore_images=ignore_images,
                        skip_saved_roi=skip_saved_roi)
        self._timing['init_load_data_s'] = time.perf_counter() - t_stage

        ### Helper objects
        t_stage = time.perf_counter()
        self._ds = DataSaver(data_dir=self._regular_data_dir(), server_talk=self.server_talk)
        self._dealer = self._init_dealer()
        self._analysis_tags = analysis_tags(roi_id,self.run_info.imaging_type)
        if self._has_images and self._od_block() > 1:
            print(OD_BINNING_WARNING)
        if self._has_images:
            self.roi = ROI(run_id = self.run_info.run_id,
                           roi_id = roi_id,
                           use_saved_roi = not skip_saved_roi,
                           lite = self._lite,
                           server_talk=self.server_talk,
                           current_file_path=self._data_file_path,
                           current_saved_roi=self._saved_roi_from_file,
                           images=self.images,
                           imaging_type=self.run_info.imaging_type,
                           n_pwa_per_shot=int(getattr(self.params,'N_pwa_per_shot',1)))
        else:
            self.roi = None
        self._timing['init_setup_helpers_roi_s'] = time.perf_counter() - t_stage
        # Auto-ROI detection runs on a worker thread started back in
        # _load_data, so this is only the time actually spent *waiting* on it
        # here (normally ~0 -- it overlaps the rest of the load and the ROI
        # dialog). Its own wall time is roi.auto_roi_compute_seconds.
        self._timing['init_suggest_roi_wait_s'] = getattr(self.roi,'auto_roi_seconds',0.)
        self._timing['init_suggest_roi_compute_s'] = getattr(self.roi,'auto_roi_compute_seconds',0.)

        t_stage = time.perf_counter()
        self._unshuffle_old_data()
        self._timing['init_unshuffle_old_data_s'] = time.perf_counter() - t_stage

        t_stage = time.perf_counter()
        self._initial_analysis(transpose_idx,avg_repeats)
        self._timing['init_initial_analysis_s'] = time.perf_counter() - t_stage
        self._timing['init_total_s'] = time.perf_counter() - t_init

        if self._timing_enabled:
            print(
                (
                    "[atomdata timing] init total={:.3f}s | load_data={:.3f}s | "
                    "setup+roi={:.3f}s | suggest_roi_wait={:.3f}s | unshuffle_old={:.3f}s | "
                    "initial_analysis={:.3f}s"
                ).format(
                    self._timing['init_total_s'],
                    self._timing['init_load_data_s'],
                    self._timing['init_setup_helpers_roi_s'],
                    self._timing['init_suggest_roi_wait_s'],
                    self._timing['init_unshuffle_old_data_s'],
                    self._timing['init_initial_analysis_s'],
                )
            )

    ###
    @property
    def run_id(self):
        """Run id(s) in this dataset as a sorted, unique 1D int array.

        A plain atomdata stores a scalar run_id and an AtomdataVault stores a
        list of them; both come back here as an ``np.r_``-style array so
        plotting/labelling code can treat them the same way.
        """
        rid = getattr(getattr(self, 'run_info', None), 'run_id', None)
        if rid is None:
            return np.array([], dtype=np.int64)
        return np.unique(np.r_[rid].astype(np.int64))

    @property
    def run_id_title(self):
        """Title string like ``run id 1234 to 1240, 1250 to 1252``.

        Consecutive run ids collapse into a ``first to last`` range; each gap
        in the run ids starts a new comma-separated range. A range holding a
        single run id is printed as just that number.
        """
        rids = self.run_id
        if rids.size == 0:
            return 'run id (unknown)'
        groups = np.split(rids, np.flatnonzero(np.diff(rids) != 1) + 1)
        ranges = [f"{g[0]}" if g.size == 1 else f"{g[0]} to {g[-1]}"
                  for g in groups]
        return 'run id ' + ', '.join(ranges)

    def recrop(self,roi_id=None,use_saved=False):
        if not getattr(self, '_has_images', True):
            print("no images in dataset, no roi to crop")
            return
        """Selects a new ROI and re-runs the analysis. Uses the same logic as
        kexp.ROI.load_roi.

        For lite atomdata, rebuilds the lite file from the full original data
        using the new ROI, then reloads and re-analyzes.

        Args:
            roi_id (None, int, str, or pixel pair): Specifies which crop to
            use. If None, defaults to the ROI saved in the data if it exists,
            otherwise prompts the user to select an ROI using the GUI. If an
            int, interpreted as an run ID, which will be checked for a saved ROI
            and that ROI will be used. If a string, interprets as a key in the
            roi.xlsx document in the PotassiumData folder. If a pair of pixel
            ranges ([x0, x1], [y0, y1]), that box is used directly (full-frame
            pixels, end-exclusive).

            use_saved (bool): If False, ignores saved ROI and forces creation of
            a new one. Default is False.
        """
        if self._lite:
            self.regenerate_lite_copy(roi_id=roi_id, use_saved=use_saved)
        else:
            # Hand the GUI the full-frame ODs only if they already exist;
            # otherwise it computes the OD of each displayed frame from the
            # raw images on demand, which is far cheaper than materializing
            # od_raw for the whole run just to browse a few frames.
            od_raw = vars(self).get('od_raw')
            od_flat = (od_raw.reshape(-1, *od_raw.shape[-2:])
                       if od_raw is not None else None)
            self.roi.load_roi(roi_id, use_saved, display_ods=od_flat)
            self.analyze_ods()
            self._refresh_repeat_statistics()

    def regenerate_lite_copy(self, roi_id=None, use_saved=False):
        """Rebuilds this atomdata's lite file from the full original data.

        Selects a new ROI (prompting the GUI if ``roi_id`` is None and no
        saved ROI is being used), writes it into the regular (non-lite) h5
        file, rebuilds the lite file from the full original images using
        that ROI, then reloads and re-analyzes this instance from the
        freshly-written lite data.

        Args:
            roi_id (None, int, str, or pixel pair): Specifies which crop to
            use. If None, defaults to the ROI saved in the data if it exists,
            otherwise prompts the user to select an ROI using the GUI. If an
            int, interpreted as an run ID, which will be checked for a saved
            ROI and that ROI will be used. If a string, interprets as a key in
            the roi.xlsx document in the PotassiumData folder. If a pair of
            pixel ranges ([x0, x1], [y0, y1]), that box is used directly
            (full-frame pixels, end-exclusive).

            use_saved (bool): If False, ignores saved ROI and forces creation
            of a new one. Default is False.
        """
        if not self._lite:
            print("not a lite dataset, nothing to regenerate")
            return
        # Get new ROI (prompts GUI if roi_id is None and no saved ROI).
        self.roi.load_roi(roi_id, use_saved, lite=True)
        # Save the new ROI into the regular (non-lite) h5 file so
        # create_lite_copy can read it back.
        self.roi.save_roi_h5(lite=False, printouts=False)
        # Rebuild the lite file from the full original images.
        self.server_talk.create_lite_copy(
            self.run_info.run_id,
            roi_id=self.run_info.run_id,
            use_saved_roi=True,
        )
        # Reload the freshly-written lite data.
        self._load_data(self.run_info.run_id, "", lite=True)
        self._dealer = self._init_dealer()
        self._sort_images()
        vars(self).pop('od_raw', None)
        self.analyze_ods()
        self._refresh_repeat_statistics()

    ### ROI management
    def save_roi_excel(self,key=""):
        if not getattr(self, '_has_images', True):
            print("no images in dataset, no roi to save")
            return
        self.roi.save_roi_excel(key)

    def save_roi_h5(self,printouts=False):
        if not getattr(self, '_has_images', True):
            print("no images in dataset, no roi to save")
            return
        self.roi.save_roi_h5(lite=self._lite,printouts=printouts)

    def save_lite_copy(self, roi_id=None, use_saved_roi=True, force_reread=False, ignore_images=None,
                       include_streams=False):
        """Creates a lite (ROI-cropped) copy of this run's data file.

        Fast path: builds the lite HDF5 file directly from the arrays already
        loaded in this atomdata instance (``self.images``,
        ``self.image_timestamps``, ``self.data.*``, ``self.params``, etc.),
        avoiding a second read of the original file. Only the heavy passthrough
        sections that atomdata doesn't keep in a re-writable form (the
        ``scope_data`` subgroup and source-text attrs like ``expt_file`` /
        ``params_file`` / ``base_class_*``) are copied verbatim from the source
        file with cheap, targeted ``h5py`` copies.

        Parameters
        ----------
        roi_id : None, int, str, or pixel pair ([x0, x1], [y0, y1])
            If None (default), uses the ROI currently loaded in this atomdata
            instance. Otherwise a temporary ROI is loaded for cropping
            (``self.roi`` is not mutated) and used for the fast in-memory path.
        use_saved_roi : bool
            Passed through to ROI lookup when ``roi_id`` is given, and to the
            legacy disk-based fallback when ``force_reread=True``.
        force_reread : bool
            When True, skip the in-memory fast path and always rebuild the
            lite file by re-reading the source HDF5 (legacy behaviour via
            ``server_talk.create_lite_copy``).
        ignore_images : bool or None
            If True, write a lite file without camera images or ROI metadata.
            If None, follows this atomdata object's ``_ignore_images`` state.
        include_streams : bool
            The camera-stream frame stacks (the per-shot diagnostic images,
            ``ad.data.img_<name>`` with a ``<name>_meta`` record beside them)
            are left out of the lite copy by default: they are most of a run
            file and not what a lite copy is for. Their per-shot records stay,
            so ``frames_present`` / ``frame_meta`` still answer. True keeps the
            frames. The keys left out are listed in the lite file's root
            attribute ``lite_dropped_keys`` (JSON; ``ad.run_records``).
        """
        if ignore_images is None:
            ignore_images = bool(getattr(self, '_ignore_images', False))

        # Legacy disk-based path — only used when explicitly requested.
        if force_reread and not ignore_images:
            if roi_id is None:
                self.roi.save_roi_h5(lite=self._lite, printouts=False)
                use_saved_roi = True
            self.server_talk.create_lite_copy(
                self.run_info.run_id,
                roi_id=roi_id,
                use_saved_roi=use_saved_roi,
                include_streams=include_streams,
            )
            return

        # ---- guards: in-memory arrays must still match on-disk layout ----
        if self._lite:
            raise RuntimeError(
                "save_lite_copy: this atomdata was loaded from a lite file "
                "(already cropped); nothing to do."
            )
        tags = self._analysis_tags
        if getattr(tags, 'averaged', False) \
                or getattr(tags, 'transposed', False) \
                or getattr(tags, 'repeats_reassigned', False):
            raise RuntimeError(
                "save_lite_copy: cannot save while the in-memory data has been "
                "transformed (averaged / transposed / repeats reassigned). "
                "Reload the run fresh or pass force_reread=True."
            )
        import os as _os

        # ---- compute destination path ----
        lite_path, lite_folder = self._ds._data_path(self.run_info, lite=True)
        _os.makedirs(lite_folder, exist_ok=True)

        # ---- produce unshuffled local copies without mutating self.* ----
        # If the in-memory arrays are currently shuffled, run the dealer
        # unshuffle helpers on local copies. The dealer's unscramble_images()
        # and _unscramble_timestamps() reassign the dealer's own attributes,
        # so we save/restore them around the call.
        has_images = getattr(self, '_has_images', True) and not ignore_images

        if has_images:
            if tags.xvars_shuffled:
                _saved_imgs = self._dealer.images
                _saved_ts = self._dealer.image_timestamps
                try:
                    self._dealer.images = self.images
                    self._dealer.image_timestamps = self.image_timestamps
                    images_ush = self._dealer.unscramble_images(reshuffle=False)
                    ts_ush = self._dealer._unscramble_timestamps(reshuffle=False)
                finally:
                    self._dealer.images = _saved_imgs
                    self._dealer.image_timestamps = _saved_ts
            else:
                images_ush = self.images
                ts_ush = self.image_timestamps

            # Crop images to ROI. ROI.crop operates on the last two axes, so it
            # vectorises naturally over any leading shape. When roi_id is given,
            # construct a temporary ROI so self.roi is not mutated.
            if roi_id is None:
                crop_roi = self.roi
            else:
                crop_roi = ROI(
                    run_id=self.run_info.run_id,
                    roi_id=roi_id,
                    use_saved_roi=use_saved_roi,
                    lite=False,
                    printouts=False,
                    server_talk=self.server_talk,
                    current_file_path=self._data_file_path,
                    current_saved_roi=self._saved_roi_from_file,
                    images=self.images,
                    imaging_type=self.run_info.imaging_type,
                )
            cropped_images = crop_roi.crop(images_ush)
            px = int(np.diff(crop_roi.roix)[0])
            py = int(np.diff(crop_roi.roiy)[0])

        # ---- write the lite HDF5 file ----
        with h5py.File(self._data_file_path, 'r', locking=False) as f_src, \
                h5py.File(lite_path, 'w') as f_lite:

            # data group
            data_grp = f_lite.create_group('data')
            if has_images:
                create_image_dataset(data_grp, 'images', data=cropped_images)
                data_grp.create_dataset('image_timestamps', data=ts_ush)

            # DataVault keys — already in memory, unshuffle on the fly. The
            # camera-stream frame stacks stay behind unless asked for.
            dropped = [] if include_streams else stream_frame_keys(self.data.keys)
            n_xvars = len(self.xvarnames)
            for key in self.data.keys:
                if key in dropped:
                    continue
                val = vars(self.data)[key]
                if not isinstance(val, np.ndarray):
                    val = np.asarray(val)
                if tags.xvars_shuffled:
                    ndims_per_shot = max(0, val.ndim - n_xvars)
                    val = self._dealer._unshuffle_ndarray(
                        val, exclude_dims=ndims_per_shot, reshuffle=False,
                    )
                create_image_dataset(data_grp, key, data=val)

            # a legacy sub-scan's containers (not in ad.data; small, never
            # shuffled); its cal_scan attr is copied with the other root attrs
            for key, val in getattr(self, 'legacy_cal_data', {}).items():
                create_image_dataset(data_grp, key, data=np.asarray(val))

            # sort metadata (kept in shuffled-order form in the file)
            if isinstance(self.sort_idx, np.ndarray) and self.sort_idx.size > 0:
                data_grp.create_dataset('sort_idx', data=self.sort_idx)
                data_grp.create_dataset('sort_N', data=self.sort_N)

            # per-shot end timestamps if present
            ts_end = getattr(self, 'timestamp_shot_end', None)
            if isinstance(ts_end, np.ndarray) and ts_end.size > 0:
                data_grp.create_dataset('timestamp_shot_end', data=ts_end)

            # scope_data subgroup — copy from source, downcast float64 → float32
            # and apply gzip compression to reduce lite file size.
            if 'data' in f_src and 'scope_data' in f_src['data']:
                scope_grp = data_grp.create_group('scope_data')
                for scope_label, scope_item in f_src['data']['scope_data'].items():
                    this_scope = scope_grp.create_group(scope_label)
                    for ch_key in scope_item.keys():
                        arr = scope_item[ch_key][()]
                        if arr.dtype == np.float64:
                            arr = arr.astype(np.float32)
                        this_scope.create_dataset(
                            ch_key, data=arr, compression='gzip', compression_opts=4
                        )

            # params / camera_params / run_info groups — rebuild from in-memory
            # objects via the existing DataSaver helper.
            self._ds._class_attr_to_dataset(
                f_lite.create_group('params'), self.params,
            )
            self._ds._class_attr_to_dataset(
                f_lite.create_group('camera_params'), self.camera_params,
            )
            self._ds._class_attr_to_dataset(
                f_lite.create_group('run_info'), self.run_info,
            )

            # File-level attrs: copy everything from source, then override
            # ROI / has_images / run_complete to reflect the lite layout.
            for k in f_src.attrs.keys():
                try:
                    f_lite.attrs[k] = f_src.attrs[k]
                except Exception:
                    pass
            if has_images:
                f_lite.attrs['roix'] = [0, px]
                f_lite.attrs['roiy'] = [0, py]
            else:
                for attr in ('roix', 'roiy'):
                    if attr in f_lite.attrs:
                        del f_lite.attrs[attr]
            f_lite.attrs['has_images'] = has_images
            f_lite.attrs['run_complete'] = True
            if dropped:
                import json as _json
                f_lite.attrs['lite_dropped_keys'] = _json.dumps(dropped)

        note = f' ({len(dropped)} camera-stream frame stacks left out)' if dropped else ''
        print(f'Lite version of run {self.run_info.run_id} saved at {lite_path}.{note}')

    # Alias: create_lite_copy and save_lite_copy do the same thing.
    def create_lite_copy(self, roi_id=None, use_saved_roi=True, force_reread=False, ignore_images=None,
                         include_streams=False):
        """Alias for :meth:`save_lite_copy`."""
        return self.save_lite_copy(
            roi_id=roi_id,
            use_saved_roi=use_saved_roi,
            force_reread=force_reread,
            ignore_images=ignore_images,
            include_streams=include_streams,
        )

    ### Analysis

    def acquisition_order(self):
        """Flat indices of the shots in the order they were taken: a stable
        argsort of ``timestamp_shot_end``; ``arange`` (with a printed note)
        when the run has no per-shot times."""
        ts = np.asarray(getattr(self, 'timestamp_shot_end', np.array([])), dtype=float).ravel()
        n = int(np.prod(self.xvardims)) if len(self.xvardims) else ts.size
        if (ts.size == n and np.any(np.isfinite(ts))
                and getattr(self.run_info, 'shot_order', None) is not None):
            # shuffle='block': a shot never taken has a NaN time and sorts last
            return np.argsort(ts, kind='stable')
        if ts.size != n or not np.all(np.isfinite(ts)):
            print(f"[atomdata] run {self.run_info.run_id}: no complete per-shot times; "
                  f"acquisition_order() is the file order")
            return np.arange(n)
        return np.argsort(ts, kind='stable')

    def _clear_image_analysis_attrs(self):
        for attr in (
            'img_atoms', 'img_light', 'img_dark',
            'img_timestamp_atoms', 'img_timestamp_light', 'img_timestamp_dark',
            'od_raw', 'od', 'sum_od_x', 'sum_od_y',
            'integrated_od', 'atom_number', 'atom_number_density',
            'atom_number_fit_area_x', 'atom_number_fit_area_y',
            'atom_cross_section', 'atom_cross_section_source',
            'cloudfit_x', 'cloudfit_y',
            'fit_sd_x', 'fit_sd_y', 'fit_center_x', 'fit_center_y',
            'fit_amp_x', 'fit_amp_y', 'fit_offset_x', 'fit_offset_y',
            'fit_area_x', 'fit_area_y',
            'axis_x', 'axis_y', 'axis_camera_x', 'axis_camera_y',
            'axis_camera_px_x', 'axis_camera_px_y',
        ):
            setattr(self, attr, None)

    def _initial_analysis(self,transpose_idx,avg_repeats):
        if not getattr(self, '_has_images', True):
            self._clear_image_analysis_attrs()
            self._refresh_repeat_statistics()
            return

        t0 = time.perf_counter()

        t_stage = time.perf_counter()
        self._sort_images()
        t_sort = time.perf_counter() - t_stage

        if transpose_idx:
            self._analysis_tags.transposed = True
            t_stage = time.perf_counter()
            self.transpose_data(transpose_idx=False,reanalyze=False)
            t_transpose = time.perf_counter() - t_stage
        else:
            t_transpose = 0.0

        # No full-frame OD pass here any more: analyze_ods computes the OD on
        # the ROI crop directly, and od_raw is materialized only on demand.
        if avg_repeats:
            t_stage = time.perf_counter()
            self.avg_repeats(reanalyze=False)
            t_avg_repeats = time.perf_counter() - t_stage
        else:
            t_avg_repeats = 0.0

        t_stage = time.perf_counter()
        self.analyze_ods()
        t_analyze_ods = time.perf_counter() - t_stage

        t_stage = time.perf_counter()
        self._refresh_repeat_statistics()
        t_repeat_stats = time.perf_counter() - t_stage
        t_total = time.perf_counter() - t0

        self._timing['initial_analysis_sort_images_s'] = t_sort
        self._timing['initial_analysis_transpose_s'] = t_transpose
        self._timing['initial_analysis_avg_repeats_s'] = t_avg_repeats
        self._timing['initial_analysis_analyze_ods_s'] = t_analyze_ods
        self._timing['initial_analysis_refresh_repeat_stats_s'] = t_repeat_stats
        self._timing['initial_analysis_total_s'] = t_total

        if self._timing_enabled:
            print(
                (
                    "[atomdata timing] initial_analysis total={:.3f}s | sort_images={:.3f}s | "
                    "transpose={:.3f}s | avg_repeats={:.3f}s | "
                    "analyze_ods={:.3f}s | refresh_repeat_stats={:.3f}s"
                ).format(
                    t_total,
                    t_sort,
                    t_transpose,
                    t_avg_repeats,
                    t_analyze_ods,
                    t_repeat_stats,
                )
            )

    def analyze(self):
        if not getattr(self, '_has_images', True):
            self._clear_image_analysis_attrs()
            self._refresh_repeat_statistics()
            return

        t0 = time.perf_counter()

        # analyze() is called after the raw frames were re-dealt, transposed
        # or had their repeats reassigned, so any materialized full-frame OD
        # is stale. Drop it; analyze_ods recomputes od from the frames.
        self._invalidate_od_raw()

        t_stage = time.perf_counter()
        self.analyze_ods()
        t_analyze_ods = time.perf_counter() - t_stage

        t_stage = time.perf_counter()
        self._refresh_repeat_statistics()
        t_repeat_stats = time.perf_counter() - t_stage
        t_total = time.perf_counter() - t0

        self._timing['analyze_analyze_ods_s'] = t_analyze_ods
        self._timing['analyze_refresh_repeat_stats_s'] = t_repeat_stats
        self._timing['analyze_total_s'] = t_total

        if self._timing_enabled:
            print(
                (
                    "[atomdata timing] analyze total={:.3f}s | "
                    "analyze_ods={:.3f}s | refresh_repeat_stats={:.3f}s"
                ).format(
                    t_total,
                    t_analyze_ods,
                    t_repeat_stats,
                )
            )

    def _od_block(self):
        """The block of pixels (n x n) whose counts are summed for the OD: what
        is left of OD_BINNING after the camera's own binning, 1 with
        ``no_binning`` and for images that are not absorption images."""
        if self._no_binning or self._analysis_tags.imaging_type != img.ABSORPTION:
            return 1
        sensor_roi = np.ravel(getattr(self.camera_params, 'sensor_roi', ()))
        on_camera = int(sensor_roi[4]) if sensor_roi.size == 6 else 1
        return max(1, OD_BINNING // on_camera)

    def compute_raw_ods(self):
        """Computes the full-frame ODs into ``od_raw``.

        If not absorption analysis, OD = (pwa - dark)/(pwoa - dark). This is no
        longer part of the load: ``od_raw`` is a property that calls this the
        first time it is read (see ``_compute_od`` for why).
        """
        self.od_raw = compute_OD(self.img_atoms,self.img_light,self.img_dark,
                                 imaging_type=self._analysis_tags.imaging_type,
                                 block=self._od_block(), clip=self._no_binning)

    def _invalidate_od_raw(self):
        """Forget a materialized full-frame OD (it will be recomputed on demand)."""
        vars(self).pop('od_raw', None)

    def _compute_od(self):
        """The OD on the ROI crop.

        When ``od_raw`` has been materialized (after avg_repeats /
        revert_repeats, collapse_to_unique, or an explicit compute_raw_ods) it
        is cropped, so those paths keep their exact semantics. Otherwise the
        raw frames are cropped *first* and the OD is computed on the crop
        only. The result is identical -- OD is a per-pixel function, or one of
        the pixel's block, and the crop is widened to whole blocks -- but on
        a Basler run it is ~30x less work than the full-frame OD that used to
        be computed, cropped, and 99% discarded (1.6 GB of float64 per 88
        shots). A lite file holds no pixels outside its crop and its blocks
        start at the crop's corner, so its OD differs slightly.
        """
        imaging_type = self._analysis_tags.imaging_type
        block = self._od_block()
        od_raw = vars(self).get('od_raw')
        if od_raw is not None:
            # Lite frames were cropped when the lite file was made; never
            # crop them a second time.
            return od_raw if self._lite else self.roi.crop(od_raw)
        if self._lite:
            od = compute_OD(self.img_atoms, self.img_light, self.img_dark,
                            imaging_type=imaging_type, block=block, clip=self._no_binning)
            # Already the whole (cropped) frame, and small: keep it as od_raw.
            vars(self)['od_raw'] = od
            return od
        y0, y1, x0, x1 = (int(v) for v in (*self.roi.roiy, *self.roi.roix))
        yb, xb = y0 - y0 % block, x0 - x0 % block           # whole blocks
        wide = np.s_[..., yb:y1 + -y1 % block, xb:x1 + -x1 % block]
        od = compute_OD(self.img_atoms[wide], self.img_light[wide], self.img_dark[wide],
                        imaging_type=imaging_type, block=block, clip=self._no_binning)
        return od[..., y0 - yb:y1 - yb, x0 - xb:x1 - xb].copy()

    def analyze_ods(self):
        """Computes the cropped OD, sum_ods, gaussian fits to sum_ods, and
        populates fit results.
        """
        self.od = self._compute_od()
        self.sum_od_x = np.sum(self.od,self.od.ndim-2)
        self.sum_od_y = np.sum(self.od,self.od.ndim-1)

        self.axis_camera_px_x = np.arange(self.sum_od_x.shape[-1])
        self.axis_camera_px_y = np.arange(self.sum_od_y.shape[-1])

        self.axis_camera_x = self.camera_params.pixel_size_m * self.axis_camera_px_x
        self.axis_camera_y = self.camera_params.pixel_size_m * self.axis_camera_px_y

        self.axis_x = self.axis_camera_x / self.camera_params.magnification
        self.axis_y = self.axis_camera_y / self.camera_params.magnification

        self.cloudfit_x = fit_gaussian_sum_dist(self.sum_od_x,self.camera_params)
        self.cloudfit_y = fit_gaussian_sum_dist(self.sum_od_y,self.camera_params)

        self._remap_fit_results()

        self.compute_apd_atom_number()

        if self._analysis_tags.imaging_type == img.ABSORPTION:
            self.compute_atom_number()

        self.integrated_od = np.sum(np.sum(self.od,-2),-1)

    def compute_apd_atom_number(self):
        if 'post_shot_absorption' in self.data.keys:
            v = self.data.post_shot_absorption
            if np.all(v == 0.):
                return
            
            v_up = v[:,0]
            v_down = v[:,1]
            v_light = v[:,2]
            v_dark = v[:,3]

            light_only = v_light - v_dark
            up_only = v_up - v_dark
            down_only = v_down - v_dark

            # Only keep physically valid points for log argument > 0
            ratio_up = np.where((up_only > 0) & (light_only > 0), up_only / light_only, np.nan)
            ratio_down = np.where((down_only > 0) & (light_only > 0), down_only / light_only, np.nan)

            number_up = -np.log(ratio_up)
            number_down = -np.log(ratio_down)

            # calibrate later

            self.atom_number_apd = atom_number_apd(number_up, number_down)

    def _sort_images(self):
        imgs_tuple = self._dealer.deal_data_ndarray(self.images)
        self.img_atoms = imgs_tuple[0]
        self.img_light = imgs_tuple[1]
        self.img_dark = imgs_tuple[2]

        img_timestamp_tuple = self._dealer.deal_data_ndarray(self.image_timestamps)
        self.img_timestamp_atoms = img_timestamp_tuple[0]
        self.img_timestamp_light = img_timestamp_tuple[1]
        self.img_timestamp_dark = img_timestamp_tuple[2]
        
        if self.params.N_pwa_per_shot > 1:
            self.xvarnames = np.append(self.xvarnames,'idx_pwa')
            self.xvars.append(np.arange(self.params.N_pwa_per_shot))
            self.xvardims = np.append(self.xvardims,self.params.N_pwa_per_shot)
            self.Nvars += 1
            np.append(self.sort_idx,np.arange(self.params.N_pwa_per_shot))
            if not self.params.N_pwa_per_shot in self.sort_N:
                np.append(self.sort_N,self.params.N_pwa_per_shot)
        else:
            self.img_atoms = self._dealer.strip_shot_idx_axis(self.img_atoms)[0]
            self.img_light = self._dealer.strip_shot_idx_axis(self.img_light)[0]
            self.img_dark = self._dealer.strip_shot_idx_axis(self.img_dark)[0]

            self.img_timestamp_atoms = self._dealer.strip_shot_idx_axis(self.img_timestamp_atoms)[0]
            self.img_timestamp_light = self._dealer.strip_shot_idx_axis(self.img_timestamp_light)[0]
            self.img_timestamp_dark = self._dealer.strip_shot_idx_axis(self.img_timestamp_dark)[0]

    ### Physics
    def compute_atom_number(self):
        """Atom number from the OD, with a per-shot cross section.

        The cross section is chosen per shot from the recorded outer-coil
        current at imaging (``data.i_outer_imaging``, A): high-field value at
        or above ``I_OUTER_HF_THRESHOLD_A``, the (uncalibrated) low-field value
        below it, and the pre-record assumption (high field) for runs or vault
        chunks that carry no record. Rules and provenance live in
        ``waxa.calibrations.cross_section``.

        Sets ``atom_cross_section`` (m^2, shape ``xvardims``) and
        ``atom_cross_section_source`` (str, same shape). Note that
        ``atom_cross_section`` used to be a scalar; ``np.unique`` it for a
        one-line report.
        """
        sigma, source = cross_section_for_run(getattr(self, 'data', None),
                                              self.xvardims)
        self.atom_cross_section = sigma
        self.atom_cross_section_source = source
        dx_pixel = self.camera_params.pixel_size_m / self.camera_params.magnification

        self.atom_number_fit_area_x = self.fit_area_x * dx_pixel / sigma
        self.atom_number_fit_area_y = self.fit_area_y * dx_pixel / sigma

        # od is (*xvardims, py, px); broadcast sigma over the image axes
        self.atom_number_density = self.od * dx_pixel**2 / sigma[..., None, None]
        self.atom_number = np.sum(np.sum(self.atom_number_density,-2),-1)

    def _resolve_xvar_value_to_indices(self, xvar_value, which_xvar_idx, xvar_tolerance=0.05):
        """Resolve an xvar_value specification to integer indices into self.xvars[which_xvar_idx].

        Args:
            xvar_value: One of:
                - scalar: index of the closest xvar value; warns if at the edge of the axis.
                - tuple (min, max): all indices whose xvar value falls in [min, max] ± tolerance.
                - list or ndarray: for each requested value, the nearest index within tolerance.
            which_xvar_idx (int): The xvar axis to search.
            xvar_tolerance (float or None): Fraction of the robust mean spacing between
                consecutive xvar values used as the absolute matching tolerance.
                The mean is computed after discarding diffs whose absolute value exceeds
                3× the standard deviation of all diffs (outlier removal).
                Defaults to 0.05 (5%).

        Returns:
            np.ndarray of int: selected indices (1-D).
        """
        import warnings
        xvals = np.asarray(self.xvars[which_xvar_idx])

        # Robust mean spacing: discard diff outliers (|diff| > 3σ) before taking the mean.
        diffs = np.abs(np.diff(xvals))
        if len(diffs) > 0:
            diff_std = float(np.std(diffs))
            diff_mean = float(np.mean(diffs))
            if diff_std > 0:
                robust_diffs = diffs[diffs <= diff_mean + 3.0 * diff_std]
            else:
                robust_diffs = diffs
            mean_spacing = float(np.mean(robust_diffs)) if len(robust_diffs) > 0 else diff_mean
        else:
            mean_spacing = 0.0

        fraction = float(xvar_tolerance)
        tol = fraction * mean_spacing

        if np.isscalar(xvar_value) and not isinstance(xvar_value, (list, tuple, np.ndarray)):
            idx = int(np.argmin(np.abs(xvals - xvar_value)))
            if idx == 0 or idx == len(xvals) - 1:
                warnings.warn(
                    f"slice_atomdata: xvar_value={xvar_value!r} matched the edge of "
                    f"xvars[{which_xvar_idx}] (index {idx}, value {xvals[idx]:.6g}). "
                    f"Axis range: [{xvals[0]:.6g}, {xvals[-1]:.6g}].",
                    stacklevel=3,
                )
            return np.array([idx], dtype=int)

        elif isinstance(xvar_value, tuple):
            if len(xvar_value) != 2:
                raise ValueError(
                    f"slice_atomdata: xvar_value tuple must have exactly 2 elements "
                    f"(min, max); got {len(xvar_value)}."
                )
            vmin, vmax = float(xvar_value[0]), float(xvar_value[1])
            mask = (xvals >= vmin - tol) & (xvals <= vmax + tol)
            indices = np.where(mask)[0]
            if len(indices) == 0:
                raise ValueError(
                    f"slice_atomdata: no xvar values found in range "
                    f"({vmin:.6g}, {vmax:.6g}) ± {tol:.4g} on axis {which_xvar_idx}. "
                    f"Axis range: [{xvals[0]:.6g}, {xvals[-1]:.6g}]."
                )
            return indices.astype(int)

        else:
            # list or array of values
            requested = np.asarray(xvar_value).ravel()
            indices = []
            for v in requested:
                dists = np.abs(xvals - v)
                idx = int(np.argmin(dists))
                if dists[idx] > tol:
                    raise ValueError(
                        f"slice_atomdata: no xvar value matched {v:.6g} within "
                        f"tolerance {tol:.4g} on axis {which_xvar_idx}. "
                        f"Closest is {xvals[idx]:.6g} (distance {dists[idx]:.4g})."
                    )
                indices.append(idx)
            return np.array(indices, dtype=int)

    @property
    def camera_overrides(self) -> dict:
        """The camera settings this run got that differ from ``camera_params``
        (which is the request): liveOD's record, the file's root attribute
        ``camera_overrides`` -- ``{"schema", "camera_key", "persist_since",
        "fields": {name: {"requested", "applied", "origin"}}}``, origin
        "clamped" or "persist". ``{}`` when every applied value was the
        requested one, or for a file from before the record existed."""
        return vars(self).get('_camera_overrides') or {}

    @camera_overrides.setter
    def camera_overrides(self, value):
        self._camera_overrides = dict(value or {})

    @property
    def aux_frames_dropped(self) -> dict:
        """Per-shot auxiliary data (camera stream / diagnostic frames) that
        never reached the run's file: the experiment's record, the file's
        root attribute ``aux_frames_dropped`` (see read_aux_frames_dropped;
        per key ``dropped``, ``reasons``, ``first_dropped_slots``). Those
        slots hold the fill value. ``{}`` when the file has no record (no
        stream-only data, or a file from before the record existed)."""
        return vars(self).get('_aux_frames_dropped') or {}

    @aux_frames_dropped.setter
    def aux_frames_dropped(self, value):
        self._aux_frames_dropped = dict(value or {})

    def slice_atomdata(self, which_shot_idx=0, which_xvar_idx=0, ignore_repeats=False,
                       xvar_value=None, xvar_tolerance=0.05):
        """Slices along a given xvar index at a particular value (which_shot_idx) of
        that xvar, and returns an atomdata of reduced dimensionality as if that
        variable had been held constant.

        If the data has repeats on the axis being sliced:
          - Multi-axis scans (Nvars > 1): the repeats are automatically moved one
            axis deeper before slicing, so the result retains all repeats on the
            adjacent axis.
          - Single-axis scans (Nvars == 1): all shots whose xvar value equals the
            value at which_shot_idx are returned together (i.e. all repeats of
            that unique value), unless ignore_repeats=True.

        If the data has repeats on a different axis, they are left untouched and
        appear on the same axis in the returned atomdata.

        Args:
            which_shot_idx (int or list): The index (or indices) into the xvar
            specified by which_xvar_idx to select. When selecting a single index
            from a multi-axis scan this reduces the dimensionality by one.
            Ignored when xvar_value is provided.
            which_xvar_idx (int): The index of the xvar axis to slice along.
            ignore_repeats (bool): Only relevant for single-axis scans with
            repeats. When True, return only the single shot at which_shot_idx
            rather than all repeats of the corresponding unique value.
            xvar_value: If provided, overrides which_shot_idx. Can be:
                - scalar: select the xvar index closest to this value; warns if
                  the match is at the edge of the axis.
                - tuple (min, max): select all xvar indices whose value falls
                  within [min, max] ± xvar_tolerance.
                - list or ndarray: select the xvar index nearest to each
                  requested value, within xvar_tolerance.
            xvar_tolerance (float or None): Fraction of the robust mean spacing
                between consecutive xvar values used as the absolute matching
                tolerance (outlier diffs > 3σ removed before computing the mean).
                Defaults to 0.05 (5%).

        Returns:
            atomdata: The sliced atomdata object.
        """
        # Resolve xvar_value → which_shot_idx when the caller supplies a value.
        if xvar_value is not None and which_shot_idx != 0:
            raise ValueError(
                "slice_atomdata: specify either 'xvar_value' or 'which_shot_idx', not both."
            )
        if xvar_value is not None:
            which_shot_idx = self._resolve_xvar_value_to_indices(
                xvar_value, which_xvar_idx, xvar_tolerance=xvar_tolerance
            )

        # Fix #1: copy from self in memory — no disk reload.
        ad = self._copy_self_for_slice()

        # Normalize which_shot_idx early so the rest of the logic uses ndarrays.
        which_shot_idx = ensure_ndarray(which_shot_idx, enforce_1d=True)

        # Fix #3: derive repeat info from self (already loaded) rather than
        # re-deriving on the freshly created ad.
        _has_repeats = False
        _repeat_axis = -1
        _n_repeats = 1
        if not self._analysis_tags.averaged:
            try:
                _repeat_axis, _n_repeats = self._get_repeat_axis_info()
                _has_repeats = True
            except ValueError:
                pass

        if _has_repeats and _repeat_axis == which_xvar_idx:
            if ad.Nvars > 1:
                # Move repeats one axis deeper so the slice axis becomes clean.
                # Normalize which_shot_idx in case it references a repeated
                # position in the original (longer) axis.
                which_shot_idx = np.unique(which_shot_idx // _n_repeats)
                _target = (which_xvar_idx + 1
                           if which_xvar_idx + 1 < ad.Nvars
                           else which_xvar_idx - 1)
                ad.reassign_repeats(_target)
            elif not ignore_repeats:
                # Single-axis scan: expand the selection to include all repeats
                # for every selected index value (supports list inputs).
                # Fix #4: avoid allocating an O(N×M) comparison matrix by
                # iterating over the (typically small) set of selected values.
                xvals = np.asarray(ad.xvars[0])
                selected_vals = xvals[which_shot_idx]
                if np.issubdtype(xvals.dtype, np.number):
                    xvals_float = xvals.astype(float)
                    selected_float = np.asarray(selected_vals, dtype=float)
                    mask = np.zeros(len(xvals), dtype=bool)
                    for val in selected_float:
                        mask |= np.isclose(xvals_float, val)
                else:
                    mask = np.isin(xvals, selected_vals)
                which_shot_idx = np.where(mask)[0]

        # N_repeats on the returned atomdata: stays non-1 whenever repeats
        # survive the slice (i.e. in every case except a single-axis slice
        # with ignore_repeats=True that strips the only repeat axis).
        _repeats_survive = _has_repeats and not (
            _repeat_axis == which_xvar_idx
            and ad.Nvars == 1
            and ignore_repeats
        )
        ad.params.N_repeats = _n_repeats if _repeats_survive else 1

        # replace the param for the xvar being sliced with the slice value
        vars(ad.params)[ad.xvarnames[which_xvar_idx]] = ad.xvars[which_xvar_idx][which_shot_idx]

        def remap_sort_idx_to_sequential(x):
            # Fix #5: vectorized via searchsorted instead of a dict + list-comp loop.
            x = np.asarray(x)
            valid_mask = x != -1
            valid_vals = x[valid_mask]
            unique_sorted = np.unique(valid_vals)
            new_indices = np.searchsorted(unique_sorted, valid_vals)
            result = np.full(len(x), -1, dtype=int)
            result[valid_mask] = new_indices
            return result

        def grab_these_sort_idx(indices, which_xvar_idx=0):
            src = ad.sort_idx[which_xvar_idx]
            taken = src[indices]
            n_pad = len(src) - len(taken)
            if n_pad > 0:
                # Fix #7: pre-allocate instead of concatenate.
                result = np.empty(len(src), dtype=src.dtype)
                result[:len(taken)] = taken
                result[len(taken):] = -1
                return result
            return taken

        # remove the xvars, xvarnames, and xvardims entry for that xvar
        keys = ['xvars','xvarnames','xvardims']
        # only remove the sort_N and sort_idx for this xvar if is the only one of
        # its length (otherwise another xvar also uses that sort_idx list)
        sliced_xvardim = ad.xvardims[which_xvar_idx]

        if not self._analysis_tags.averaged and ad.sort_idx.size != 0:
            shuffled = True
            sort_N_idx = np.where(ad.sort_N == sliced_xvardim)[0][0]
        else:
            shuffled = False
            
        if len(which_shot_idx) == 1 and ad.Nvars > 1:
            # if you are slicing out a single shot, remove the xvar to reduce
            # the dimensionality of the dataset
            if shuffled:
                if np.sum(ad.xvardims == sliced_xvardim) == 1:
                    ad.sort_N = remove_element_by_index(ad.sort_N, sort_N_idx)
                    ad.sort_idx = remove_element_by_index(ad.sort_idx, sort_N_idx)

            for k in keys:
                vars(ad)[k] = remove_element_by_index(vars(ad)[k],
                                                        which_xvar_idx)
            # decrement the number of variables by one
            ad.Nvars -= 1
        else:
            # otherwise, just slice the xvar without reducing atomdata dimensionality
            if shuffled:
                ad.sort_N[sort_N_idx] = len(which_shot_idx)
                ad.sort_idx[sort_N_idx] = grab_these_sort_idx(which_shot_idx,which_xvar_idx)
                # you left out some sort_idx elements, so remap the sort_idx to
                # sequential integers starting from 0.
                ad.sort_idx[sort_N_idx] = remap_sort_idx_to_sequential(ad.sort_idx[sort_N_idx])

            ad.xvars[which_xvar_idx] = np.take(ad.xvars[which_xvar_idx],
                                               indices=which_shot_idx,
                                               axis=0)
            ad.xvardims[which_xvar_idx] = len(ad.xvars[which_xvar_idx])

        def slice_ndarray(array):
            sliced_array = np.take(array,
                                   indices=which_shot_idx,
                                   axis=which_xvar_idx)
            if ad.Nvars < self.Nvars and sliced_array.shape[which_xvar_idx] == 1:
                sliced_array = np.squeeze(sliced_array, axis=which_xvar_idx)
            return sliced_array

        # Fix #6: use getattr/setattr (avoids repeated vars() dict lookups).
        # Slice raw image arrays.
        for k in ('img_atoms', 'img_light', 'img_dark',
                  'img_timestamp_atoms', 'img_timestamp_light', 'img_timestamp_dark'):
            arr = getattr(ad, k, None)
            if arr is not None:
                setattr(ad, k, slice_ndarray(arr))

        # Per-shot end times (empty on runs that did not record them).
        if self._is_scan_shaped_numeric_array(getattr(self, 'timestamp_shot_end', None)):
            ad.timestamp_shot_end = slice_ndarray(ad.timestamp_shot_end)

        # Slice DataVault — read from ad so reassign_repeats rearrangements are respected.
        for k in ad.data.keys:
            setattr(ad.data, k, slice_ndarray(getattr(ad.data, k)))

        # Slice scope_data — read from ad for the same reason.
        if ad.scope_data:
            for k in ad.scope_data.keys():
                for ch in ad.scope_data[k].keys():
                    ad.scope_data[k][ch].t = slice_ndarray(ad.scope_data[k][ch].t)
                    ad.scope_data[k][ch].v = slice_ndarray(ad.scope_data[k][ch].v)

        # Fix #2: skip analyze() by slicing the already-computed analysis arrays
        # directly.  After reassign_repeats (if called) ad already holds fresh
        # analysis arrays; otherwise they mirror self.  Either way slicing is
        # equivalent to running analyze() on the sliced images and is much faster.
        # Read through vars(): od_raw is a property that would otherwise
        # materialize the full-frame OD just to slice it. Left absent, the
        # slice computes its own od_raw on demand from its sliced frames.
        for attr in (
            'od_raw', 'od', 'sum_od_x', 'sum_od_y',
            'integrated_od', 'atom_number', 'atom_number_density',
            'atom_number_fit_area_x', 'atom_number_fit_area_y',
            'atom_cross_section', 'atom_cross_section_source',
            'cloudfit_x', 'cloudfit_y',
            'fit_sd_x', 'fit_sd_y', 'fit_center_x', 'fit_center_y',
            'fit_amp_x', 'fit_amp_y', 'fit_offset_x', 'fit_offset_y',
            'fit_area_x', 'fit_area_y',
        ):
            arr = vars(ad).get(attr)
            if arr is not None:
                try:
                    setattr(ad, attr, slice_ndarray(arr))
                except Exception:
                    pass

        # atom_number_apd stores scan-shaped arrays inside a custom container.
        if getattr(ad, 'atom_number_apd', None) is not None:
            apd = ad.atom_number_apd
            ad.atom_number_apd = atom_number_apd(
                slice_ndarray(apd.n_up),
                slice_ndarray(apd.n_down),
            )

        ad.params.N_img = np.prod(ad.xvardims)
        ad.params.N_shots = int(ad.params.N_shots / sliced_xvardim)
        ad.params.N_shots_with_repeats = int(ad.params.N_shots_with_repeats / sliced_xvardim)

        ad._refresh_repeat_statistics()

        return ad

    def _copy_self_for_slice(self):
        """Create a lightweight in-memory copy for slice_atomdata.

        Copies metadata and array references from self without triggering a full
        reload from disk.  Mutable bookkeeping attributes (params, xvars,
        sort_idx, …) are deep-copied so the original is not affected; large
        array-valued attributes are copied by reference and sliced by the caller.
        """
        from copy import deepcopy

        # A lazily-reduced stat sibling (ad.avg / ad.std / ad.sem) resolves
        # some of its arrays on first access. Resolve the ones the slice
        # needs now, so the copy below sees plain arrays. od_raw is left out:
        # the slice computes its own from its sliced frames if ever asked.
        lazy = vars(self).get('_lazy_stat_attrs')
        if lazy:
            for name in list(lazy):
                if name not in ('od_raw',) and name not in vars(self):
                    getattr(self, name)

        ad = object.__new__(self.__class__)

        # Metadata — deep-copied so mutations in the slice are independent.
        ad.params = deepcopy(self.params)
        ad.p = ad.params
        ad.camera_params = deepcopy(self.camera_params)
        ad.run_info = deepcopy(self.run_info)
        ad.roi = deepcopy(self.roi)
        ad._analysis_tags = analysis_tags(
            self._analysis_tags.roi_id, self._analysis_tags.imaging_type
        )
        ad._analysis_tags.xvars_shuffled = self._analysis_tags.xvars_shuffled
        ad._analysis_tags.transposed = self._analysis_tags.transposed
        ad._analysis_tags.averaged = self._analysis_tags.averaged
        ad._analysis_tags.repeats_reassigned = self._analysis_tags.repeats_reassigned

        # Scan bookkeeping — deep-copied for independent mutation.
        ad.xvarnames = deepcopy(self.xvarnames)
        ad.xvars = [np.array(x, copy=True) for x in self.xvars]
        ad.Nvars = self.Nvars
        ad.xvardims = self.xvardims.copy()
        ad.sort_idx = (
            self.sort_idx.copy()
            if isinstance(self.sort_idx, np.ndarray)
            else np.array([])
        )
        ad.sort_N = (
            self.sort_N.copy()
            if isinstance(self.sort_N, np.ndarray)
            else np.array([])
        )

        # Infrastructure / lightweight scalars — shallow copy.
        ad._lite = self._lite
        ad._ds = self._ds
        ad.server_talk = self.server_talk
        ad._dealer = self._dealer
        ad._timing_enabled = False
        ad._timing = {}
        ad.avg = None
        ad.std = None
        ad.sem = None
        ad._repeat_sem_source = None
        ad._repeat_sem_divisor = None
        ad._repeat_zero_proxy = None
        ad._repeat_lazy_stat_context = None
        ad._data_file_path = self._data_file_path
        ad._saved_roi_from_file = self._saved_roi_from_file
        ad._has_images = getattr(self, '_has_images', True)

        for attr in (
            'experiment_code', '_camera_overrides', '_aux_frames_dropped',
            'axis_x', 'axis_y', 'axis_camera_x', 'axis_camera_y',
            'axis_camera_px_x', 'axis_camera_px_y',
            'cal_scan', 'legacy_cal_data',
        ):
            if hasattr(self, attr):
                setattr(ad, attr, getattr(self, attr))

        # Raw images — shallow references; caller will slice.
        for attr in (
            'images', 'image_timestamps',
            'img_atoms', 'img_light', 'img_dark',
            'img_timestamp_atoms', 'img_timestamp_light', 'img_timestamp_dark',
        ):
            if hasattr(self, attr):
                setattr(ad, attr, getattr(self, attr))

        # DataVault — shallow copies of arrays; caller will slice.
        ad.data = _RepeatDataVault()
        ad.data.keys = list(self.data.keys)
        for k in self.data.keys:
            setattr(ad.data, k, getattr(self.data, k))

        # Scope data — new ScopeTraceArray wrappers around the same underlying
        # arrays; caller will update .t and .v after slicing.
        if hasattr(self, 'scope_data'):
            ad.scope_data = {
                sk: {
                    ch: ScopeTraceArray(sk, ch, tr.t, tr.v)
                    for ch, tr in ch_dict.items()
                }
                for sk, ch_dict in self.scope_data.items()
            }
        else:
            ad.scope_data = {}

        # Pre-computed analysis results — shallow refs; caller will slice.
        # Membership is tested on vars() rather than with hasattr(): od_raw is
        # a property, and hasattr() would materialize the full-frame OD.
        for attr in (
            'od_raw', 'od', 'sum_od_x', 'sum_od_y',
            'integrated_od', 'atom_number', 'atom_number_density',
            'atom_number_fit_area_x', 'atom_number_fit_area_y',
            'atom_cross_section', 'atom_cross_section_source',
            'cloudfit_x', 'cloudfit_y',
            'fit_sd_x', 'fit_sd_y', 'fit_center_x', 'fit_center_y',
            'fit_amp_x', 'fit_amp_y', 'fit_offset_x', 'fit_offset_y',
            'fit_area_x', 'fit_area_y',
            'atom_number_apd',
        ):
            if attr in vars(self):
                setattr(ad, attr, vars(self)[attr])

        # Fallback: copy any remaining attributes by reference (e.g.
        # subclass-specific bookkeeping such as AtomdataVault's
        # _merge_overlap/_uniform_roi/_scope_merge/...) so overridden methods
        # on subclasses keep working after a slice. Anything explicitly set
        # above (including deliberate resets like ad.avg = None) takes
        # precedence and is left untouched. The lazy-sibling bookkeeping is
        # never carried over: it would resolve against the unsliced source.
        for key, value in vars(self).items():
            if key not in vars(ad) and key not in _LAZY_STAT_KEYS:
                vars(ad)[key] = value

        return ad

    ### Averaging and transpose

    def _storage_key(self,key):
        return "_" + key + "_stored"

    def _sem_scale_value(self, value, sem_divisor):
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            return value / sem_divisor
        return value

    def _sem_scale_scope_data(self, scope_data, sem_divisor):
        scaled_scope = dict()
        for scope_key, channel_dict in scope_data.items():
            scaled_scope[scope_key] = dict()
            for ch, trace in channel_dict.items():
                t = trace.t
                v = trace.v
                if isinstance(t, np.ndarray) and np.issubdtype(t.dtype, np.number):
                    t = t / sem_divisor
                if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
                    v = v / sem_divisor
                scaled_scope[scope_key][ch] = ScopeTraceArray(scope_key, ch, t, v)
        return scaled_scope

    def _copy_metadata_to_repeat_sibling(self, ad_out, xvar_idx, n_repeats, reducer=None):
        from copy import deepcopy

        ad_out._lite = self._lite
        ad_out._no_binning = self._no_binning
        ad_out.server_talk = self.server_talk
        ad_out._ds = self._ds
        ad_out._dealer = None
        ad_out.images = self.images
        ad_out.image_timestamps = self.image_timestamps
        ad_out.experiment_code = self.experiment_code
        ad_out.camera_overrides = self.camera_overrides
        ad_out.aux_frames_dropped = self.aux_frames_dropped

        ad_out.params = deepcopy(self.params)
        ad_out.p = ad_out.params
        ad_out.camera_params = deepcopy(self.camera_params)
        ad_out.run_info = deepcopy(self.run_info)
        ad_out.roi = deepcopy(self.roi)

        ad_out.xvarnames = deepcopy(self.xvarnames)
        ad_out.xvars = [np.array(x, copy=True) for x in self.xvars]
        ad_out.Nvars = len(ad_out.xvars)
        ad_out.xvardims = np.array([len(x) for x in ad_out.xvars], dtype=int)

        ad_out.xvars[xvar_idx] = self._get_unique_repeated_xvar(xvar_idx, n_repeats)
        ad_out.xvardims[xvar_idx] = len(ad_out.xvars[xvar_idx])
        for idx, key in enumerate(ad_out.xvarnames):
            vars(ad_out.params)[key] = ad_out.xvars[idx]
        ad_out.params.N_repeats = 1

        ad_out.sort_idx = np.array([])
        ad_out.sort_N = np.array([])

        ad_out.data = _RepeatDataVault(self, reducer, xvar_idx, n_repeats)
        ad_out.avg = None
        ad_out.std = None
        ad_out.sem = None
        ad_out._repeat_sem_source = None
        ad_out._repeat_sem_divisor = None

        ad_out._analysis_tags = analysis_tags(self._analysis_tags.roi_id, self._analysis_tags.imaging_type)
        ad_out._analysis_tags.xvars_shuffled = False
        ad_out._analysis_tags.transposed = self._analysis_tags.transposed
        ad_out._analysis_tags.averaged = False
        ad_out._analysis_tags.repeats_reassigned = self._analysis_tags.repeats_reassigned

    def _reduce_repeat_ndarray(self, arr: np.ndarray, xvar_idx: int, n_repeats: int, reducer: str):
        arr = self._group_repeats(np.asarray(arr), xvar_idx, n_repeats)
        split_shape = (*arr.shape[0:xvar_idx], -1, n_repeats, *arr.shape[(xvar_idx+1):])
        reshaped = arr.reshape(split_shape)
        if reducer == 'mean':
            return np.mean(reshaped, axis=xvar_idx+1, dtype=np.float64)
        if reducer == 'std':
            return np.std(reshaped, axis=xvar_idx+1, dtype=np.float64)
        raise ValueError(f'Unknown repeat reducer: {reducer}')

    def _is_scan_shaped_numeric_array(self, value):
        if not isinstance(value, np.ndarray):
            return False
        if not np.issubdtype(value.dtype, np.number):
            return False
        if value.ndim < self.Nvars:
            return False
        return tuple(value.shape[:self.Nvars]) == tuple(self.xvardims)

    def _build_repeat_stat_atomdata(self, xvar_idx, n_repeats, reducer='mean'):
        ad_out = object.__new__(self.__class__)
        self._copy_metadata_to_repeat_sibling(ad_out, xvar_idx, n_repeats, reducer)

        reduce_op = lambda x: self._reduce_repeat_ndarray(x, xvar_idx, n_repeats, reducer)

        for key, value in vars(self).items():
            if key in ['avg', 'std', 'sem',
                       '_repeat_sem_source', '_repeat_sem_divisor',
                       'params', 'p', 'camera_params', 'run_info', 'roi',
                       'data', 'scope_data', '_analysis_tags', '_dealer',
                       '_ds', 'server_talk']:
                continue
            if self._is_scan_shaped_numeric_array(value):
                vars(ad_out)[key] = reduce_op(value)
            elif key not in vars(ad_out):
                vars(ad_out)[key] = value

        for key in self.data.keys:
            value = vars(self.data)[key]
            if self._is_scan_shaped_numeric_array(value):
                vars(ad_out.data)[key] = reduce_op(value)
            else:
                vars(ad_out.data)[key] = value

        if hasattr(self, 'scope_data'):
            ad_out.scope_data = self.scope_data

        return ad_out

    def _reduce_repeat_ndarray_mean_std(self, arr: np.ndarray, xvar_idx: int, n_repeats: int):
        arr = np.asarray(arr)
        if n_repeats == 1:
            # Fast path for no-repeat runs: mean is identity, std is exactly zero.
            if 0 in arr.strides:
                # Broadcast (shared-axis) array, e.g. a deduplicated scope time
                # axis: keep the zero-copy view instead of materializing a
                # float64 copy; the zero std is a broadcast view as well.
                return arr, np.broadcast_to(np.zeros((), dtype=np.float64), arr.shape)
            mean_val = arr.astype(np.float64, copy=False)
            std_val = np.zeros_like(mean_val)
            return mean_val, std_val
        if arr.ndim > xvar_idx and arr.strides[xvar_idx] == 0:
            # The repeat axis is broadcast — every repeat references identical
            # data, so the mean is just the (length-reduced) view and the std
            # is exactly zero. Slicing keeps the zero-stride (shared) layout.
            idx = [slice(None)] * arr.ndim
            idx[xvar_idx] = slice(0, None, n_repeats)
            mean_val = arr[tuple(idx)]
            return mean_val, np.broadcast_to(np.zeros((), dtype=np.float64), mean_val.shape)
        arr = self._group_repeats(arr, xvar_idx, n_repeats)
        split_shape = (*arr.shape[0:xvar_idx], -1, n_repeats, *arr.shape[(xvar_idx+1):])
        reshaped = arr.reshape(split_shape)
        mean_val = np.mean(reshaped, axis=xvar_idx+1, dtype=np.float64)
        std_val = np.std(reshaped, axis=xvar_idx+1, dtype=np.float64)
        return mean_val, std_val

    def _reduce_scope_data_mean_std(self, scope_data, xvar_idx, n_repeats):
        """(avg_scope, std_scope) dicts of ScopeTraceArray, reduced over repeats."""
        avg_scope = {}
        std_scope = {}
        for scope_key, channel_dict in scope_data.items():
            avg_scope[scope_key] = {}
            std_scope[scope_key] = {}
            for ch, trace in channel_dict.items():
                t = trace.t
                v = trace.v
                if self._is_scan_shaped_numeric_array(t):
                    t_avg, t_std = self._reduce_repeat_ndarray_mean_std(t, xvar_idx, n_repeats)
                else:
                    t_avg = t
                    t_std = t
                if self._is_scan_shaped_numeric_array(v):
                    v_avg, v_std = self._reduce_repeat_ndarray_mean_std(v, xvar_idx, n_repeats)
                else:
                    v_avg = v
                    v_std = v
                avg_scope[scope_key][ch] = ScopeTraceArray(scope_key, ch, t_avg, v_avg)
                std_scope[scope_key][ch] = ScopeTraceArray(scope_key, ch, t_std, v_std)
        return avg_scope, std_scope

    @staticmethod
    def _install_lazy_stats(siblings, lazy_attrs, resolve):
        """Arm ``siblings`` to reduce ``lazy_attrs`` on first access.

        ``resolve(name, kind)`` must return the reduced value for one sibling
        kind. Access goes through ``atomdata_base.__getattr__`` (plain
        attributes) and the ``od_raw`` property; the value is then cached in
        the sibling's __dict__ like any eagerly reduced one.
        """
        for sib, kind in siblings:
            vars(sib)['_lazy_stat_attrs'] = set(lazy_attrs)
            vars(sib)['_lazy_stat_resolver'] = functools.partial(resolve, kind=kind)

    def _build_repeat_stat_atomdata_pair(self, xvar_idx, n_repeats):
        ad_avg = object.__new__(self.__class__)
        ad_std = object.__new__(self.__class__)
        self._copy_metadata_to_repeat_sibling(ad_avg, xvar_idx, n_repeats, 'mean')
        self._copy_metadata_to_repeat_sibling(ad_std, xvar_idx, n_repeats, 'std')

        skip_keys = ['avg', 'std', 'sem',
                     '_repeat_sem_source', '_repeat_sem_divisor',
                     'params', 'p', 'camera_params', 'run_info', 'roi',
                     'data', 'scope_data', '_analysis_tags', '_dealer',
                     '_ds', 'server_talk', *_LAZY_STAT_KEYS]

        # Small arrays are reduced now; large ones (the raw frames, a
        # materialized od_raw, ...) on first access -- see REPEAT_STAT_LAZY_BYTES.
        lazy_attrs = set()
        for key, value in vars(self).items():
            if key in skip_keys:
                continue
            if self._is_scan_shaped_numeric_array(value):
                if value.nbytes >= REPEAT_STAT_LAZY_BYTES:
                    lazy_attrs.add(key)
                    continue
                mean_val, std_val = self._reduce_repeat_ndarray_mean_std(value, xvar_idx, n_repeats)
                vars(ad_avg)[key] = mean_val
                vars(ad_std)[key] = std_val
            else:
                if key not in vars(ad_avg):
                    vars(ad_avg)[key] = value
                if key not in vars(ad_std):
                    vars(ad_std)[key] = value

        # od_raw is itself computed on demand, so the siblings must never
        # force it: ad.avg.od_raw materializes the source's od_raw and
        # reduces it only when actually read.
        if getattr(self, '_has_images', True) and 'od_raw' not in vars(ad_avg):
            lazy_attrs.add('od_raw')

        # DataVault keys: small ones now, large ones (the diagnostic frame
        # stacks) on first access, once for the pair -- see _RepeatDataVault.
        lazy_data_keys = set()
        shared_data = {}
        for key in self.data.keys:
            value = vars(self.data)[key]
            if self._is_scan_shaped_numeric_array(value):
                if value.nbytes >= REPEAT_STAT_LAZY_BYTES:
                    lazy_data_keys.add(key)
                    continue
                mean_val, std_val = self._reduce_repeat_ndarray_mean_std(value, xvar_idx, n_repeats)
                vars(ad_avg.data)[key] = mean_val
                vars(ad_std.data)[key] = std_val
            else:
                vars(ad_avg.data)[key] = value
                vars(ad_std.data)[key] = value
        for sib in (ad_avg, ad_std):
            sib.data._lazy_keys = lazy_data_keys
            sib.data._shared_cache = shared_data

        if hasattr(self, 'scope_data'):
            if self.scope_data:
                # Scope traces can be as large as the images; reduce on demand.
                lazy_attrs.add('scope_data')
            else:
                ad_avg.scope_data = {}
                ad_std.scope_data = {}

        shared = {}

        def _resolve(name, kind):
            if name not in shared:
                if name == 'scope_data':
                    shared[name] = self._reduce_scope_data_mean_std(
                        self.scope_data, xvar_idx, n_repeats)
                else:
                    shared[name] = self._reduce_repeat_ndarray_mean_std(
                        getattr(self, name), xvar_idx, n_repeats)
            mean_val, std_val = shared[name]
            return mean_val if kind == 'mean' else std_val

        self._install_lazy_stats(((ad_avg, 'mean'), (ad_std, 'std')),
                                 lazy_attrs, _resolve)
        return ad_avg, ad_std

    def _build_repeat_sem_atomdata(self, std, n_repeats):
        ad_sem = object.__new__(self.__class__)
        ad_sem._repeat_sem_source = std
        ad_sem._repeat_sem_divisor = np.sqrt(n_repeats)
        ad_sem.avg = None
        ad_sem.std = None
        ad_sem.sem = None
        return ad_sem

    def _clear_repeat_statistics(self):
        self.avg = None
        self.std = None
        self.sem = None
        self._repeat_lazy_stat_context = None

    def _materialize_repeat_std_sem(self):
        return

    def _refresh_repeat_statistics(self):
        try:
            xvar_idx, n_repeats = self._get_repeat_axis_info()
            _ = self._get_unique_repeated_xvar(xvar_idx, n_repeats)
        except Exception as e:
            if any(np.unique(np.asarray(x)).size < np.size(x) for x in self.xvars):
                warnings.warn(
                    f"Repeated xvar values found but not averaged ({e}): ad.avg is "
                    f"the shots unaveraged and ad.std / ad.sem are zero.",
                    stacklevel=2,
                )
            self.avg = _RepeatPassthroughAtomdataProxy(self)
            zero_proxy = _RepeatZeroAtomdataProxy(self)
            self.std = zero_proxy
            self.sem = zero_proxy
            self._repeat_lazy_stat_context = None
            return

        self.avg, self.std = self._build_repeat_stat_atomdata_pair(xvar_idx, n_repeats)
        self.sem = self._build_repeat_sem_atomdata(self.std, n_repeats)
        self._repeat_lazy_stat_context = None

    def _get_repeat_axis_info(self):
        repeat_axes = []
        repeat_counts = []
        for axis_idx, values in enumerate(self.xvars):
            values = np.asarray(values)
            _, counts = np.unique(values, return_counts=True)
            repeated_counts = counts[counts > 1]
            if repeated_counts.size == 0:
                continue
            unique_counts = np.unique(repeated_counts)
            if unique_counts.size != 1:
                raise ValueError('Number of repeats per value of an xvar must be the same for all values.')
            repeat_axes.append(axis_idx)
            repeat_counts.append(int(unique_counts[0]))

        if len(repeat_axes) == 0:
            raise ValueError('No repeated xvar axis was found in this atomdata.')
        if len(repeat_axes) > 1:
            raise ValueError(f'Found repeated values on multiple xvar axes: {repeat_axes}.')
        return repeat_axes[0], repeat_counts[0]

    def _repeat_group_order(self, xvar_idx, n_repeats):
        """The shot order along `xvar_idx` that puts each value's repeats next
        to each other, or None when they already are.

        They are for N_repeats (np.repeat) and for every shuffle=True run (the
        values are sorted before the shuffle). They are not when the xvar itself
        interleaves its repeats, e.g. np.tile(values, N) with shuffle=False
        (#209). Groups come in order of first appearance, and the shots within
        a group in the order they were taken.
        """
        values = np.asarray(self.xvars[xvar_idx])
        if values.size % n_repeats != 0:
            raise ValueError('Repeated xvar length must be divisible by the repeat count.')
        reshaped = values.reshape(-1, n_repeats)
        if np.all(reshaped == reshaped[:, :1]):
            return None
        _, first, inverse, counts = np.unique(values, return_index=True,
                                              return_inverse=True, return_counts=True)
        if not np.all(counts == n_repeats):
            raise ValueError('Number of repeats per value of an xvar must be the same for all values.')
        rank_by_first_shot = np.argsort(np.argsort(first))
        return np.argsort(rank_by_first_shot[np.ravel(inverse)], kind='stable')

    def _group_repeats(self, arr, xvar_idx, n_repeats):
        """arr with its repeats along `xvar_idx` made consecutive (see
        _repeat_group_order); arr itself when they already are."""
        order = self._repeat_group_order(xvar_idx, n_repeats)
        if order is None:
            return arr
        return np.take(arr, order, axis=xvar_idx)

    def _get_unique_repeated_xvar(self, xvar_idx, n_repeats, require_consecutive=False):
        values = np.asarray(self.xvars[xvar_idx])
        order = self._repeat_group_order(xvar_idx, n_repeats)
        if order is not None:
            if require_consecutive:
                raise ValueError('Repeated xvar values must be grouped consecutively to reassign repeats.')
            values = values[order]
        return values.reshape(-1, n_repeats)[:, 0]

    def _resolve_repeat_axis(self, xvar_idx=None):
        """Resolves the axis over which repeats should be reduced.

        Returns (xvar_idx, n_repeats), or (None, 1) when this atomdata has no
        repeat axis (already repeat-averaged, or N_repeats == 1) -- the
        *_array methods treat that as a pass-through. Pass xvar_idx explicitly
        to disambiguate when more than one xvar carries repeated values.
        """
        if xvar_idx is not None:
            _, counts = np.unique(np.asarray(self.xvars[xvar_idx]), return_counts=True)
            ucounts = np.unique(counts)
            if ucounts.size != 1:
                raise ValueError('Number of repeats per value of an xvar must be the same for all values.')
            return xvar_idx, int(ucounts[0])
        try:
            return self._get_repeat_axis_info()
        except ValueError:
            return None, 1

    def _check_scan_shaped(self, arr, method_name):
        """Validates that arr can be reduced over the scan axes, with a
        readable error instead of a cryptic reshape failure."""
        arr = np.asarray(arr)
        if not self._is_scan_shaped_numeric_array(arr):
            raise ValueError(
                f"{method_name} expects a scan-shaped numeric array whose leading "
                f"dimensions are {tuple(int(d) for d in self.xvardims)}; "
                f"got shape {arr.shape}."
            )
        return arr

    @staticmethod
    def _pack_array_stats(avg, std, sem, return_std, return_sem):
        """Assembles the avg_array return value from the requested pieces."""
        out = [avg]
        if return_std:
            out.append(std)
        if return_sem:
            out.append(sem)
        return tuple(out) if len(out) > 1 else avg

    def avg_array(self, arr, xvar_idx=None, return_std=True, return_sem=True):
        """Repeat-averages a scan-shaped array, with its spread over repeats.

        The standalone counterpart of the `atomdata.avg` / `.std` / `.sem`
        siblings, for quantities derived after those siblings were built:

            y = (ad.data.apd - ad.data.apd_no_atoms)[:,0]
            y_avg, y_std, y_sem = ad.avg_array(y)
            plt.errorbar(ad.avg.xvars[0], y_avg, yerr=y_sem)

        Args:
            arr (np.ndarray): array whose leading dimensions are self.xvardims.
            xvar_idx (int, optional): which xvar axis holds the repeats. By
                default the repeated axis is found automatically.
            return_std (bool, optional): include the standard deviation over
                repeats. Defaults to True.
            return_sem (bool, optional): include the standard error of the
                mean over repeats. Defaults to True.

        Returns:
            tuple: (avg, std, sem) by default, where avg is arr with the
            repeat axis collapsed to its unique values. Clearing return_std or
            return_sem drops that entry; with both cleared the averaged array
            is returned bare rather than as a 1-tuple. If there is no repeat
            axis, avg is arr unchanged and std/sem are zeros.
        """
        arr = self._check_scan_shaped(arr, 'avg_array')
        xvar_idx, n_repeats = self._resolve_repeat_axis(xvar_idx)
        if xvar_idx is None:
            avg = arr.astype(np.float64, copy=False)
            std = np.zeros(arr.shape, dtype=np.float64)
            sem = np.zeros(arr.shape, dtype=np.float64)
        elif return_std or return_sem:
            avg, std = self._reduce_repeat_ndarray_mean_std(arr, xvar_idx, n_repeats)
            sem = std / np.sqrt(n_repeats)
        else:
            avg = self._reduce_repeat_ndarray(arr, xvar_idx, n_repeats, 'mean')
            std = sem = None
        return self._pack_array_stats(avg, std, sem, return_std, return_sem)

    def std_array(self, arr, xvar_idx=None):
        """Standard deviation over repeats of a scan-shaped array.

        Population std (ddof=0), matching the `atomdata.std` sibling. See
        avg_array for arguments. Returns zeros if there is no repeat axis.
        """
        arr = self._check_scan_shaped(arr, 'std_array')
        xvar_idx, n_repeats = self._resolve_repeat_axis(xvar_idx)
        if xvar_idx is None:
            return np.zeros(arr.shape, dtype=np.float64)
        _, std_val = self._reduce_repeat_ndarray_mean_std(arr, xvar_idx, n_repeats)
        return std_val

    def sem_array(self, arr, xvar_idx=None):
        """Standard error of the mean over repeats of a scan-shaped array.

        std_array / sqrt(N_repeats), matching the `atomdata.sem` sibling. See
        avg_array for arguments. Returns zeros if there is no repeat axis.
        """
        arr = self._check_scan_shaped(arr, 'sem_array')
        xvar_idx, n_repeats = self._resolve_repeat_axis(xvar_idx)
        if xvar_idx is None:
            return np.zeros(arr.shape, dtype=np.float64)
        _, std_val = self._reduce_repeat_ndarray_mean_std(arr, xvar_idx, n_repeats)
        return std_val / np.sqrt(n_repeats)

    def _reassign_repeat_ndarray(self, arr, source_xvar_idx, target_xvar_idx, n_repeats, old_xvardims):
        arr = np.asarray(arr)
        old_xvardims = tuple(np.asarray(old_xvardims, dtype=int))
        if arr.ndim < len(old_xvardims):
            raise ValueError('Array does not have enough dimensions to match the scan axes.')
        if tuple(arr.shape[:len(old_xvardims)]) != old_xvardims:
            raise ValueError('Array leading dimensions do not match the current xvar dimensions.')

        source_size = old_xvardims[source_xvar_idx]
        if source_size % n_repeats != 0:
            raise ValueError('Repeat axis length must be divisible by the repeat count.')

        n_lead = len(old_xvardims)
        if (arr.ndim > n_lead and arr.size
                and all(arr.strides[i] == 0 for i in range(n_lead))):
            # All scan axes are broadcast (a shared scope time axis):
            # reassignment only permutes/reshapes those axes, which is a no-op
            # on identical entries. Compute the output shape on a tiny probe
            # array and rebuild the zero-copy view instead of materializing.
            probe = self._reassign_repeat_ndarray(
                np.empty(old_xvardims, dtype=np.uint8),
                source_xvar_idx, target_xvar_idx, n_repeats, old_xvardims,
            )
            row = np.ascontiguousarray(arr[(0,) * n_lead])
            return np.broadcast_to(row, probe.shape + arr.shape[n_lead:])

        expanded_shape = list(old_xvardims)
        expanded_shape[source_xvar_idx] = source_size // n_repeats
        expanded_shape.insert(source_xvar_idx + 1, n_repeats)
        arr = arr.reshape(*expanded_shape, *arr.shape[len(old_xvardims):])

        expanded_axes = []
        for axis_idx in range(len(old_xvardims)):
            expanded_axis = axis_idx
            if axis_idx > source_xvar_idx:
                expanded_axis += 1
            expanded_axes.append(expanded_axis)

        repeat_axis = source_xvar_idx + 1
        transpose_idx = []
        for axis_idx, expanded_axis in enumerate(expanded_axes):
            transpose_idx.append(expanded_axis)
            if axis_idx == target_xvar_idx:
                transpose_idx.append(repeat_axis)

        trailing_axes = list(range(len(old_xvardims) + 1, arr.ndim))
        arr = np.transpose(arr, transpose_idx + trailing_axes)

        new_xvardims = list(old_xvardims)
        new_xvardims[source_xvar_idx] //= n_repeats
        new_xvardims[target_xvar_idx] *= n_repeats
        arr = arr.reshape(*new_xvardims, *arr.shape[(len(old_xvardims) + 1):])
        return arr

    def reassign_repeats(self, xvar_idx):
        """Move repeated shots from their current xvar axis to another axis.

        This only supports data that is already unshuffled, with repeats created
        by consecutive np.repeat calls on a single xvar axis.

        Args:
            xvar_idx (int): The xvar index that should own the repeats after the
            reassignment.
        """
        if self._analysis_tags.xvars_shuffled:
            raise ValueError('Repeat reassignment only supports unshuffled atomdata. Call unshuffle() first.')

        if not isinstance(xvar_idx, (int, np.integer)):
            raise TypeError('xvar_idx must be an integer.')
        if xvar_idx < 0 or xvar_idx >= len(self.xvars):
            raise IndexError('xvar_idx is out of range for this atomdata.')

        source_xvar_idx, n_repeats = self._get_repeat_axis_info()
        if source_xvar_idx == xvar_idx:
            return
        # before anything is reshaped: interleaved repeats would be regrouped wrongly
        unique_source_values = self._get_unique_repeated_xvar(
            source_xvar_idx, n_repeats, require_consecutive=True)

        old_xvardims = np.array(self.xvardims, dtype=int)
        if getattr(self, '_has_images', True):
            keys = [
                'img_atoms', 'img_light', 'img_dark',
                'img_timestamp_atoms', 'img_timestamp_light', 'img_timestamp_dark'
            ]
            for key in keys:
                vars(self)[key] = self._reassign_repeat_ndarray(
                    vars(self)[key],
                    source_xvar_idx,
                    xvar_idx,
                    n_repeats,
                    old_xvardims
                )

        if self._is_scan_shaped_numeric_array(getattr(self, 'timestamp_shot_end', None)):
            self.timestamp_shot_end = self._reassign_repeat_ndarray(
                self.timestamp_shot_end, source_xvar_idx, xvar_idx, n_repeats,
                old_xvardims)

        for key in self.data.keys:
            value = vars(self.data)[key]
            if self._is_scan_shaped_numeric_array(value):
                vars(self.data)[key] = self._reassign_repeat_ndarray(value,
                                                                     source_xvar_idx,
                                                                     xvar_idx,
                                                                     n_repeats,
                                                                     old_xvardims)

        if hasattr(self,'scope_data'):
            for scope_key in self.scope_data.keys():
                for ch in self.scope_data[scope_key].keys():
                    for ax in ['t', 'v']:
                        value = vars(self.scope_data[scope_key][ch])[ax]
                        if self._is_scan_shaped_numeric_array(value):
                            vars(self.scope_data[scope_key][ch])[ax] = self._reassign_repeat_ndarray(
                                value,
                                source_xvar_idx,
                                xvar_idx,
                                n_repeats,
                                old_xvardims
                            )

        self.xvars[source_xvar_idx] = unique_source_values
        self.xvars[xvar_idx] = np.repeat(np.asarray(self.xvars[xvar_idx]), n_repeats)
        self.xvardims = np.array([len(x) for x in self.xvars], dtype=int)
        self.Nvars = len(self.xvars)
        for axis_idx, key in enumerate(self.xvarnames):
            vars(self.params)[key] = self.xvars[axis_idx]

        new_n_repeats = np.ones(self.Nvars, dtype=int)
        new_n_repeats[xvar_idx] = n_repeats
        self.params.N_repeats = new_n_repeats

        self.sort_idx = np.array([])
        self.sort_N = np.array([])
        self._dealer = self._init_dealer()
        # img_atoms/light/dark are already in (*new_xvardims, H, W) form after
        # _reassign_repeat_ndarray — no need to re-stack and re-deal.
        # self.images is left stale; unshuffle/reshuffle after reassign_repeats
        # is not supported.
        if getattr(self, '_has_images', True):
            self.analyze()
        else:
            self._clear_image_analysis_attrs()
            self._refresh_repeat_statistics()
        self._analysis_tags.repeats_reassigned = True

    def avg_repeats(self,xvars_to_avg=[],reanalyze=True):
        """Deprecated. Does nothing.

        In-place repeat averaging has been replaced by the repeat-statistic
        sibling atomdata objects, which are always available: `ad.avg` (mean
        over repeats), `ad.std` (population std), and `ad.sem` (standard
        error of the mean). E.g. plot `ad.avg.atom_number` with error bars
        from `ad.sem.atom_number`.
        """
        warnings.warn(
            "atomdata.avg_repeats() is deprecated and no longer does anything. "
            "Repeat statistics are always available on the sibling atomdata "
            "objects ad.avg, ad.std, and ad.sem — e.g. use ad.avg.atom_number "
            "with error bars from ad.sem.atom_number.",
            FutureWarning,
            stacklevel=2,
        )
                
    def _avg_repeated_ndarray(self,arr:np.ndarray,xvar_idx,N_repeats_for_this_xvar=-1):
        i = xvar_idx
        if N_repeats_for_this_xvar == - 1:
            # N = self.params.N_repeats[i]
            _, counts = np.unique(self.xvars[xvar_idx], return_counts=True)
            ucounts = np.unique(counts)
            if ucounts.size == 1:
                N = ucounts[0]
            else:
                raise ValueError('Number of repeats per value of an xvar must be the same for all values.')
        else:
            N = N_repeats_for_this_xvar
        arr = np.mean( arr.reshape(*arr.shape[0:i],-1,N,*arr.shape[(i+1):]), axis=i+1, dtype=np.float64)
        return arr
    
    def revert_repeats(self):
        if self._analysis_tags.averaged:
            def retrieve_values(struct,keylist):
                for key in keylist:
                    newkey = self._storage_key(key)
                    vars(struct)[key] = vars(struct)[newkey]
            def retrieve_scope_dict():
                if hasattr(self,'scope_data'):
                    for k in self._store_scope_keys:
                        newkey = self._storage_key(k)
                        self.scope_data[k] = self.scope_data[newkey]
            retrieve_values(self,self._store_keys)
            retrieve_values(self.params,self._store_param_keys)
            retrieve_values(self.data,self._store_data_keys)
            retrieve_scope_dict()

            if getattr(self, '_has_images', True):
                self.analyze_ods()
            else:
                self._clear_image_analysis_attrs()
            self._analysis_tags.averaged = False
            self._refresh_repeat_statistics()
        else:
            print("Atomdata is not repeat averaged. In-place repeat averaging "
                  "(avg_repeats) is deprecated — use ad.avg (and ad.std, ad.sem) instead.")

    def transpose_data(self,new_xvar_idx=[], reanalyze=True):
        """Swaps xvar order, then reruns the analysis.

        Args:
            new_xvar_idx (list): The list of indices specifying the new order of
            the original xvars. 
            
            For example, in a run with four xvars, specifying [0,2,1,3] means
            that the second and third xvar will be swapped, while the first and
            fourth remain unchanged.

            No list needs to be provided for the case of one or two xvars. In
            the case of one xvar, does nothing.

            new_var_idx can also be set to True in the case of one or two xvars,
            for convenience.
        """        
        if self._analysis_tags.averaged:
            raise ValueError("This function was written poorly and doesn't work on repeat averaged data. You can revert_repeats, transpose, then re-average.")

        Nvars = len(self.xvars)

        if new_xvar_idx == [] or new_xvar_idx == True:
            if Nvars == 1:
                raise ValueError('There is only one variable -- no dimensions to permute.')
                
            elif Nvars == 2:
                new_xvar_idx = [1,0] # by default, flip for just two vars
            else:
                raise ValueError('For more than two variables, you must specify the new xvar order.')
        elif len(new_xvar_idx) != Nvars:
            raise ValueError('You must specify a list of axis indices that match the number of xvars.')

        # for things of a listlike nature which have one element per xvar, and so
        # should have the elements along the first dimension reorderd according
        # to the new_xvar_idx (instead of their axes swapped).
        def reorder_listlike(struct,keys):
            for key in keys:
                attr = vars(struct)[key]
                new_attr = [attr[i] for i in new_xvar_idx]
                if isinstance(attr,np.ndarray):
                    new_attr = np.array(new_attr)
                vars(struct)[key] = new_attr

        # checked before xvardims is reordered below
        transpose_ts_end = self._is_scan_shaped_numeric_array(
            getattr(self, 'timestamp_shot_end', None))

        listlike_keys = ['xvars','xvarnames','xvardims']
        reorder_listlike(self,listlike_keys)

        if isinstance(self.params, np.ndarray):
            param_keys = ['N_repeats']
            reorder_listlike(self.params,param_keys)

        # for things of an ndarraylike nature which have one axis per xvar, and
        # so should have the order of their axes switched.
        def transpose_ndattr(attr):
            ndim = np.ndim(attr)
            # figure out how many extra indices each has. add them to the new
            # axis index list without changing their order.
            dims_to_add = ndim - Nvars
            axes_idx_to_add = [Nvars+i for i in range(dims_to_add)]
            new_idx = np.concatenate( (new_xvar_idx, axes_idx_to_add) ).astype(int)
            attr = np.transpose(attr,new_idx)
            return attr

        def reorder_ndarraylike(struct,keylist):
            for key in keylist:
                attr = vars(struct)[key]
                vars(struct)[key] = transpose_ndattr(attr)

        def transpose_scopedata():
            if hasattr(self, 'scope_data'):
                key_list = list(self.scope_data.keys())
                for k in key_list:
                    for ch in self.scope_data[k]:
                        reorder_ndarraylike(self.scope_data[k][ch],['t','v'])

        if getattr(self, '_has_images', True):
            ndarraylike_keys = ['img_atoms','img_light','img_dark']
            reorder_ndarraylike(self,ndarraylike_keys)
        reorder_ndarraylike(self.data,self.data.keys)
        if transpose_ts_end:
            reorder_ndarraylike(self,['timestamp_shot_end'])
        transpose_scopedata()

        self._dealer = self._init_dealer()

        if reanalyze and getattr(self, '_has_images', True):
            self.analyze()
        elif not getattr(self, '_has_images', True):
            self._clear_image_analysis_attrs()
            self._refresh_repeat_statistics()

        self._analysis_tags.transposed = not self._analysis_tags.transposed

    ### Data handling

    def _remap_fit_results(self):
        try:
            fits_x = self.cloudfit_x
            self.fit_sd_x = self._extract_attr(fits_x,'sigma')
            self.fit_center_x = self._extract_attr(fits_x,'x_center')
            self.fit_amp_x = self._extract_attr(fits_x,'amplitude')
            self.fit_offset_x = self._extract_attr(fits_x,'y_offset')
            self.fit_area_x = self._extract_attr(fits_x,'area')

            fits_y = self.cloudfit_y
            self.fit_sd_y = self._extract_attr(fits_y,'sigma')
            self.fit_center_y = self._extract_attr(fits_y,'x_center')
            self.fit_amp_y = self._extract_attr(fits_y,'amplitude')
            self.fit_offset_y = self._extract_attr(fits_y,'y_offset')
            self.fit_area_y = self._extract_attr(fits_y,'area')
            
        except Exception as e:
            print(e)
            print("Unable to extract fit parameters. The gaussian fit must have failed")

    def _extract_attr(self,ndarray,attr):
        linarray = np.reshape(ndarray,np.size(ndarray))
        vals = [vars(y)[attr] for y in linarray]
        out = np.reshape(vals,ndarray.shape+(-1,))
        if out.shape[-1] == 1:
            out = np.reshape(out, ndarray.shape)
        return out

    def _map(self,ndarray,func):
        linarray = np.reshape(ndarray,np.size(ndarray))
        vals = [func(y) for y in linarray]
        return np.reshape(vals,ndarray.shape+(-1,))
    
    def _unpack_xvars(self):
        # fetch the arrays for each xvar from parameters

        if not isinstance(self.xvarnames,list) and not isinstance(self.xvarnames,np.ndarray):
            self.xvarnames = [self.xvarnames]

        xvarnames = self.xvarnames

        self.Nvars = len(xvarnames)
        xvars = []
        for i in range(self.Nvars):
            xvars.append(vars(self.params)[xvarnames[i]])
        
        # figure out dimensions of each xvar
        self.xvardims = np.zeros(self.Nvars,dtype=int)
        for i in range(self.Nvars):
            if np.ndim(xvars[i]) == 0:
                raise ValueError(f'Run {self.run_info.run_id} did not have a scanned parameter.')
            self.xvardims[i] = np.int32(len(xvars[i]))

        return xvars
    
    ## Unshuffling

    def _shuff(self, reshuffle_bool):
        if getattr(self, 'images', None) is not None and np.asarray(self.images).size > 0:
            self.images = self._dealer.unscramble_images(reshuffle=reshuffle_bool)
        self._dealer._unshuffle_struct(self, reshuffle=reshuffle_bool)
        self._dealer._unshuffle_struct(self.params, reshuffle=reshuffle_bool)
        self._dealer._unshuffle_struct(self.data,
                                       only_treat_first_Nvar_axes=True,
                                       reshuffle=reshuffle_bool)
        if hasattr(self,'scope_data'):
            self._dealer._unshuffle_scopedata_dict(self.scope_data)
        self.xvars = self._unpack_xvars()

    def reshuffle(self):
        if self._analysis_tags.repeats_reassigned:
            raise ValueError("Cannot reshuffle after repeats have been reassigned.")
        if self._analysis_tags.xvars_shuffled == False:
            self._shuff(reshuffle_bool=True)
            _has_images = getattr(self, 'images', None) is not None and np.asarray(self.images).size > 0
            if _has_images:
                self._sort_images()
            self.analyze()
            self._analysis_tags.xvars_shuffled = True
        else:
            print("Data is already in shuffled order.")

    def unshuffle(self,reanalyze=True):
        if self._analysis_tags.xvars_shuffled == True:
            self._shuff(reshuffle_bool=False)
            if reanalyze:
                _has_images = getattr(self, 'images', None) is not None and np.asarray(self.images).size > 0
                if _has_images:
                    self._sort_images()
                self.analyze()
            self._analysis_tags.xvars_shuffled = False
        else:
            print("Data is already in unshuffled order.")

    def _unshuffle_old_data(self):
        """Unshuffles data that was taken before we started saving data in
        sorted order (before 2024/10/02).
        """        
        if datetime.datetime(*self.run_info.run_datetime[:3]) < datetime.datetime(2024,10,2):
            self._analysis_tags.xvars_shuffled = True
            self.unshuffle(reanalyze=False)

    ### Setup

    def _regular_data_dir(self):
        """Return the non-lite data directory from server_talk.

        ``server_talk.data_dir`` toggles between the regular and ``_lite``
        directory as a side effect of file lookups, so derive the regular
        path explicitly rather than reading whatever state happens to be
        current.
        """
        st_dir = self.server_talk.data_dir
        if getattr(self.server_talk, '_lite', False):
            st_dir = os.path.dirname(st_dir)
        return st_dir

    def _init_dealer(self) -> Dealer:
        dealer = Dealer()
        dealer.params = self.params
        dealer.run_info = self.run_info
        dealer.images = self.images
        dealer.image_timestamps = self.image_timestamps
        dealer.sort_idx = self.sort_idx
        dealer.sort_N = self.sort_N
        # reconstruct the xvar objects
        for idx in range(len(self.xvarnames)):
            this_xvar = xvar(self.xvarnames[idx],
                             self.xvars[idx],
                             position=idx)
            if np.any(self.sort_idx):
                sort_idx_idx = np.where(self.sort_N == len(this_xvar.values))[0][0]
                this_xvar.sort_idx = self.sort_idx[sort_idx_idx]
            else:
                this_xvar.sort_idx = []
            dealer.scan_xvars.append(this_xvar)
            dealer.xvardims.append(len(this_xvar.values))
        dealer.N_xvars = len(self.xvardims)
        return dealer

    def _load_data(self, idx=0, path = "", lite=False, roi_id=None,
                   _allow_lite_autocreate=True, ignore_images=False,
                   skip_saved_roi=False):
        t_load_total = time.perf_counter()
        timing = {}

        def _regenerate_lite_from_regular():
            t_stage = time.perf_counter()
            self._load_data(
                idx,
                path,
                lite=False,
                roi_id=roi_id,
                _allow_lite_autocreate=False,
                ignore_images=ignore_images,
                skip_saved_roi=skip_saved_roi,
            )
            timing['fallback_full_load_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            # Build the minimal helper state save_lite_copy() needs.
            # __init__ will re-create these after _load_data returns;
            # that's fine — they're cheap.
            self._ds = DataSaver(data_dir=self._regular_data_dir(), server_talk=self.server_talk)
            self._dealer = self._init_dealer()
            self._analysis_tags = analysis_tags(roi_id, self.run_info.imaging_type)
            if getattr(self, '_has_images', True):
                self.roi = ROI(
                    run_id=self.run_info.run_id,
                    roi_id=roi_id,
                    use_saved_roi=True,
                    lite=False,
                    printouts=False,
                    server_talk=self.server_talk,
                    current_file_path=self._data_file_path,
                    current_saved_roi=self._saved_roi_from_file,
                    images=self.images,
                    imaging_type=self.run_info.imaging_type,
                )
            # self._lite is still True from __init__ (the user asked for
            # lite); flip it temporarily so save_lite_copy() sees the full
            # uncropped data we just loaded. If ignore_images=True,
            # save_lite_copy writes only non-image datasets and skips ROI.
            _saved_lite_flag = self._lite
            self._lite = False
            try:
                self.save_lite_copy(ignore_images=ignore_images)
            finally:
                self._lite = _saved_lite_flag
            timing['fallback_create_lite_copy_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            regenerated_file, regenerated_rid = self.server_talk.get_data_file(
                self.run_info.run_id, "", lite=True
            )
            timing['get_data_file_retry_lite_s'] = time.perf_counter() - t_stage
            return regenerated_file, regenerated_rid

        try:
            t_stage = time.perf_counter()
            file, rid = self.server_talk.get_data_file(idx, path, lite)
            timing['get_data_file_initial_s'] = time.perf_counter() - t_stage
        except ValueError as e:
            timing['get_data_file_initial_s'] = time.perf_counter() - t_stage
            msg = str(e)
            lite_missing = ("was not found" in msg or "lite copy does not exist" in msg)
            if lite and _allow_lite_autocreate and lite_missing:
                # Missing lite file: load regular data, generate lite copy, then retry lite load.
                file, rid = _regenerate_lite_from_regular()
            else:
                raise

        if lite and _allow_lite_autocreate:
            try:
                is_valid_hdf5 = h5py.is_hdf5(file)
                if is_valid_hdf5:
                    with h5py.File(file, 'r'):
                        pass
            except Exception:
                is_valid_hdf5 = False
            if not is_valid_hdf5:
                print(f"[atomdata] Existing lite file is not readable HDF5; regenerating: {file}")
                try:
                    os.remove(file)
                except FileNotFoundError:
                    pass
                file, rid = _regenerate_lite_from_regular()

        self._data_file_path = file
        self._saved_roi_from_file = False
        self.scope_data = {}

        t_stage = time.perf_counter()
        # One sequential read of the whole file when it fits (see open_run_file).
        try:
            f, self._h5_read_mode = open_run_file(file)
        except RunFileInProgressError:
            if path != "":
                raise  # an explicit file path is loaded as asked, or not at all
            # Asked by run id (or relative index) for the run still being
            # taken: load the newest finished run instead, and say so loudly.
            # Only this error path does the extra lookup; a normal load is
            # unchanged. (idx <= 0 already lands on the newest finished run.)
            prev_rid = self.server_talk.get_completed_run_id_by_relative_index(
                0, lite=False, use_fresh_scan=True, skip_check=True)
            if prev_rid is None:
                raise
            print("\n" + "!" * 72 + f"\n!! {file} is still being taken; loading the newest "
                  f"finished run instead: {prev_rid}\n" + "!" * 72 + "\n")
            file, rid = self.server_talk.get_data_file(prev_rid, "", lite)
            self._data_file_path = file
            f, self._h5_read_mode = open_run_file(file)
        with f:
            timing['h5_open_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            self.params = ExptParams()
            self.p = self.params
            self.camera_params = CameraParams()
            self.run_info = RunInfo()

            unpack_group(f,'params',self.params)
            unpack_group(f,'camera_params',self.camera_params)
            unpack_group(f,'run_info',self.run_info)

            # N_repeats must always be an int. HDF5 may store it as a
            # 0-d array, a 1-element array, a multi-element array, or a
            # list — normalise here. Multi-element arrays are reduced by
            # taking the product (e.g. [2, 3] → 6).
            _nr = self.params.N_repeats
            if hasattr(_nr, '__len__'):
                _nr_arr = np.asarray(_nr).ravel()
                _nr = int(np.prod(_nr_arr)) if _nr_arr.size > 1 else int(_nr_arr[0])
            self.params.N_repeats = int(_nr)
            timing['h5_unpack_headers_s'] = time.perf_counter() - t_stage

            print(self.run_info.run_id)

            t_stage = time.perf_counter()
            # Read before the images: whether this run already carries an ROI
            # decides whether the selection GUI (and so the auto-ROI
            # detection) is coming, and it is two attribute reads.
            if 'roix' in f.attrs and 'roiy' in f.attrs:
                self._saved_roi_from_file = [f.attrs['roix'], f.attrs['roiy']]
            timing['h5_saved_roi_attrs_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            # has_images=False means no camera images were captured (e.g.
            # save_data=True but setup_camera=False).  Old files that pre-date
            # this attribute always have images, so we default to whether the
            # 'images' dataset actually exists in the file.
            self._has_images = bool(f.attrs.get('has_images', 'images' in f['data']))
            if ignore_images:
                self._has_images = False
            # A run liveOD finalized with frames missing (camera timed out, a
            # trigger dropped): the file says so, and so must the load.  Frames
            # are stored by arrival index, so once one is missing every later
            # frame sits one slot early -- the shot assignment of the images
            # is not to be trusted.
            self.run_info.data_complete = bool(f.attrs.get('data_complete', True))
            self.run_info.incomplete_reason = str(f.attrs.get('incomplete_reason', ''))
            if not self.run_info.data_complete:
                print("\n" + incomplete_banner(self.run_info.run_id, self.run_info.incomplete_reason,
                                               f.attrs.get('images_received', None),
                                               f.attrs.get('images_expected', None)) + "\n")
            # Camera settings that differed from what the run asked for, which
            # liveOD records only when something did. camera_params (above) is
            # the request, and stays so.
            self.camera_overrides = read_camera_overrides(f.attrs)
            _banner = camera_overrides_banner(self.run_info.run_id, self.camera_overrides)
            if _banner:
                print(_banner)
            # Per-shot auxiliary frames the experiment could not get into the
            # file (its bounded send queue dropped them, or liveOD refused):
            # recorded with counts and reasons; those slots hold the fill.
            self.aux_frames_dropped = read_aux_frames_dropped(f.attrs)
            _banner = aux_frames_dropped_banner(self.run_info.run_id, self.aux_frames_dropped)
            if _banner:
                print(_banner)
            _banner = operator_override_banner(self.run_info.run_id, f.attrs)
            if _banner:
                print(_banner)
            if self._has_images:
                self.images = f['data']['images'][()]
                self.image_timestamps = f['data']['image_timestamps'][()]
            else:
                self.images = np.array([])
                self.image_timestamps = np.array([])
            self.xvarnames = f.attrs['xvarnames'][()]
            self.xvars = self._unpack_xvars()
            timing['h5_read_core_arrays_s'] = time.perf_counter() - t_stage

            # The ROI selection GUI is about to open: start auto-detecting the
            # cloud now, on a worker thread, so the suggestion is ready by the
            # time the window is. It overlaps the rest of this load (the data
            # vault and, usually, the scope traces). Gated on actually needing
            # it -- a run that already carries an ROI never pays for this.
            # roi_id given as an int or a string may still prompt; those paths
            # start the job themselves when they open the dialog.
            # (isinstance first: roi_id may be an array, see roi.explicit_roi.)
            _will_prompt_for_roi = ((isinstance(roi_id, str) and roi_id == 'auto')
                                    or (roi_id is None
                                        and (skip_saved_roi
                                             or not self._saved_roi_from_file)))
            if self._has_images and not lite and _will_prompt_for_roi:
                prefetch_auto_roi(self.run_info.run_id, self.images,
                                  int(getattr(self.params, 'N_pwa_per_shot', 1)))

            class DataVault():
                def __init__(self):
                    self.keys = []
            self.data = DataVault()

            t_stage = time.perf_counter()
            all_keys = list(f['data'].keys())
            filtered_keys = [k for k in all_keys if k not in ['images', 'image_timestamps', 'sort_N', 'sort_idx', 'scope_data', 'timestamp_shot_end']]

            n_xvar_axes = len(self.xvars) if self.xvars is not None else 0
            for k in filtered_keys:
                data_k = f['data'][k][()]
                data_k: np.ndarray

                # Drop trailing size-1 per-shot axes, so a container holding one
                # value per shot loads as (*xvardims) rather than (*xvardims,1).
                # Newer files are already saved squeezed (see
                # waxx.config.data_vault.DataContainer.squeeze_axes); this also
                # normalizes files written before that was enabled. The leading
                # xvar axes are never touched.
                while data_k.ndim > n_xvar_axes and data_k.shape[-1] == 1:
                    data_k = data_k.reshape(data_k.shape[:-1])

                vars(self.data)[k] = data_k
                self.data.keys.append(k)
            # A legacy interleaved sub-scan's containers (root attr cal_scan,
            # 2026-10-10 .. 2026-11): their first axis is the sub-scan's slot,
            # not the scan grid, so they leave ad.data here -- no grid-shaped
            # loop (slices, repeats, reshuffle, the vault) ever sees them --
            # and stay as raw arrays in ad.legacy_cal_data.
            self.cal_scan = read_json_attr(f.attrs, 'cal_scan')
            self.legacy_cal_data = {}
            _prefix = self.cal_scan.get('prefix') if isinstance(self.cal_scan, dict) else None
            if _prefix:
                for k in [k for k in self.data.keys if k.startswith(_prefix)]:
                    self.legacy_cal_data[k] = vars(self.data).pop(k)
                    self.data.keys.remove(k)
            timing['h5_read_datavault_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            if 'timestamp_shot_end' in all_keys:
                self.timestamp_shot_end = f['data']['timestamp_shot_end'][()]
            else:
                self.timestamp_shot_end = np.array([])
            timing['h5_read_timestamp_shot_end_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            try:
                attrs = f.attrs

                def _attr_text(key, default=""):
                    val = attrs.get(key, default)
                    if val is None:
                        return default
                    if isinstance(val, bytes):
                        return val.decode("utf-8", errors="replace")
                    if isinstance(val, np.ndarray):
                        if val.shape == ():
                            scalar = val.item()
                            if isinstance(scalar, bytes):
                                return scalar.decode("utf-8", errors="replace")
                            return str(scalar)
                        return str(val)
                    return str(val)

                experiment_text = _attr_text('expt_file', "")
                params_text = _attr_text('params_file', "")

                # Legacy keys are preserved for older files; new files store
                # all base-class sources under base_class_<module_name>.
                base_files = {}
                for attr_key in attrs.keys():
                    if attr_key.startswith('base_class_'):
                        base_files[attr_key] = _attr_text(attr_key, "")

                cooling_text = _attr_text('cooling_file', _attr_text('base_class_cooling', ""))
                imaging_text = _attr_text('imaging_file', _attr_text('base_class_image', ""))
                control_text = _attr_text('control_file', _attr_text('base_class_control', ""))
            except Exception:
                experiment_text = ""
                params_text = ""
                cooling_text = ""
                imaging_text = ""
                control_text = ""
                base_files = {}
            self.experiment_code = expt_code(experiment_text,
                                                params_text,
                                                cooling_text,
                                                imaging_text,
                                                control_text,
                                                base_files=base_files)
            # Every other text record the run stored at the file root -- the
            # experiment's _extra_file_texts: camera_stream_<key>,
            # slm_at_start, device_state_at_start, dds_init, ... -- as
            # strings (the JSON ones parse with json.loads). Source texts are
            # in experiment_code, camera_overrides has its own attribute.
            self.run_records = {}
            try:
                for attr_key in f.attrs.keys():
                    if (attr_key in _NON_RECORD_ATTRS
                            or attr_key.startswith('base_class_')):
                        continue
                    val = f.attrs[attr_key]
                    if isinstance(val, np.ndarray) and val.shape == ():
                        val = val.item()
                    if isinstance(val, bytes):
                        val = val.decode("utf-8", errors="replace")
                    if isinstance(val, str):
                        self.run_records[attr_key] = val
            except Exception:
                pass
            timing['h5_read_experiment_text_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            if 'sort_idx' in all_keys and 'sort_N' in all_keys:
                self.sort_idx = f['data']['sort_idx'][()]
                self.sort_N = f['data']['sort_N'][()]
            else:
                self.sort_idx = np.array([])
                self.sort_N = np.array([])
            timing['h5_read_sort_metadata_s'] = time.perf_counter() - t_stage

            t_stage = time.perf_counter()
            try:
                if 'scope_data' in all_keys:
                    d = f['data']['scope_data']
                    SCOPE_DATA_CHANGE_EPOCH = datetime.datetime(2026,1,16,0)
                    old_method_bool = datetime.datetime(*self.run_info.run_datetime[:4]) < SCOPE_DATA_CHANGE_EPOCH

                    self.scope_data = format_scope_data(
                        d, old_method=old_method_bool,
                        decimate=getattr(self, '_decimate_scope_data', None),
                        smooth_decimate=getattr(self, '_smooth_decimate', True),
                    )
            except Exception as e:
                print(e)
            timing['h5_read_scope_data_s'] = time.perf_counter() - t_stage

        timing['load_total_s'] = time.perf_counter() - t_load_total
        self._timing.update({f'load_{k}': v for k, v in timing.items()})

        if self._timing_enabled:
            print(
                (
                    "[atomdata timing] load total={:.3f}s | get_data_file(initial)={:.3f}s | "
                    "h5_open[{}]={:.3f}s | headers={:.3f}s | core_arrays={:.3f}s | "
                    "datavault={:.3f}s | scope_data={:.3f}s"
                ).format(
                    timing.get('load_total_s', 0.0),
                    timing.get('get_data_file_initial_s', 0.0),
                    getattr(self, '_h5_read_mode', '?'),
                    timing.get('h5_open_s', 0.0),
                    timing.get('h5_unpack_headers_s', 0.0),
                    timing.get('h5_read_core_arrays_s', 0.0),
                    timing.get('h5_read_datavault_s', 0.0),
                    timing.get('h5_read_scope_data_s', 0.0),
                )
            )

            if 'get_data_file_retry_lite_s' in timing or 'fallback_create_lite_copy_s' in timing:
                print(
                    (
                        "[atomdata timing] load fallback | full_load={:.3f}s | "
                        "create_lite_copy={:.3f}s | get_data_file(retry_lite)={:.3f}s"
                    ).format(
                        timing.get('fallback_full_load_s', 0.0),
                        timing.get('fallback_create_lite_copy_s', 0.0),
                        timing.get('get_data_file_retry_lite_s', 0.0),
                    )
                )

    @property
    def od_raw(self):
        """The full-frame OD stack, computed on first read.

        The load computes the OD on the ROI crop only (see ``_compute_od``);
        the full frames are only needed by the recrop GUI, ``avg_repeats`` and
        the like, so they are materialized here on demand and then cached in
        ``__dict__`` like an ordinary attribute. Assigning to ``od_raw`` stores
        the given array; ``_invalidate_od_raw`` forgets it.
        """
        d = vars(self)
        if 'od_raw' in d:
            return d['od_raw']
        lazy = d.get('_lazy_stat_attrs')
        if lazy and 'od_raw' in lazy:
            # A stat sibling: reduce the source's od_raw rather than computing
            # an OD of the already-reduced frames.
            return self.__getattr__('od_raw')
        if not getattr(self, '_has_images', True) or d.get('img_atoms') is None:
            return None
        self.compute_raw_ods()
        return d['od_raw']

    @od_raw.setter
    def od_raw(self, value):
        vars(self)['od_raw'] = value

    @od_raw.deleter
    def od_raw(self):
        vars(self).pop('od_raw', None)

    def __getattr__(self, name):
        # Reached only when normal lookup fails. The avg/std/sem siblings
        # defer their large arrays to here (see _install_lazy_stats); the
        # resolved value is cached so this runs once per attribute.
        d = object.__getattribute__(self, '__dict__')
        lazy = d.get('_lazy_stat_attrs')
        if lazy and name in lazy:
            value = d['_lazy_stat_resolver'](name)
            d[name] = value
            return value
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'")

    def __getattribute__(self, name):
        if name in ['_repeat_sem_source',
                    '_repeat_sem_divisor',
                    '_sem_scale_value',
                    '_sem_scale_scope_data',
                    '_repeat_lazy_stat_context',
                    '_materialize_repeat_std_sem',
                    'run_id',
                    'run_id_title',
                    '__dict__',
                    '__class__']:
            return object.__getattribute__(self, name)

        if name in ['std', 'sem']:
            local_dict = object.__getattribute__(self, '__dict__')
            if local_dict.get(name, None) is None and local_dict.get('_repeat_lazy_stat_context', None) is not None:
                object.__getattribute__(self, '_materialize_repeat_std_sem')()
            return object.__getattribute__(self, name)

        sem_source = object.__getattribute__(self, '__dict__').get('_repeat_sem_source', None)
        if sem_source is not None:
            if name == 'data':
                sem_divisor = object.__getattribute__(self, '_repeat_sem_divisor')
                return _RepeatSEMDataProxy(sem_source.data, sem_divisor)
            if name == 'scope_data':
                sem_divisor = object.__getattribute__(self, '_repeat_sem_divisor')
                if hasattr(sem_source, 'scope_data'):
                    return object.__getattribute__(self, '_sem_scale_scope_data')(sem_source.scope_data, sem_divisor)
                return {}

            local_dict = object.__getattribute__(self, '__dict__')
            if name in local_dict:
                return object.__getattribute__(self, name)

            source_value = getattr(sem_source, name)
            sem_divisor = object.__getattribute__(self, '_repeat_sem_divisor')
            return object.__getattribute__(self, '_sem_scale_value')(source_value, sem_divisor)

        return object.__getattribute__(self, name)

# class ConcatAtomdata(atomdata):
#     def __init__(self,rids=[],roi_id=None,lite=False):

#         self.params = ExptParams()
#         self.camera_params = CameraParams()
#         self.run_info = RunInfo()

#         file, rid = st.get_data_file(rids[0],lite=lite)
#         with h5py.File(file,'r') as f:
#             params = ExptParams()
#             unpack_group(f,'params',params)
#             self.xvarnames = f.attrs['xvarnames'][()]

#             images = f['data']['images'][()]
#             image_timestamps = f['data']['image_timestamps'][()]

#             self.images = np.zeros( np.shape(rids) + images.shape,
#                                     dtype=images.dtype )
#             self.image_timestamps = np.zeros( np.shape(rids) + image_timestamps.shape,
#                                               dtype=image_timestamps.dtype)

#         self.sort_idx = []
#         self.sort_N = []

#         for rid in rids:
#             file, rid = st.get_data_file(rid,lite=lite)
    
#             print(f"run id {rid}")
#             with h5py.File(file,'r') as f:
#                 params = ExptParams()
#                 camera_params = CameraParams()
#                 run_info = RunInfo()
#                 unpack_group(f,'params',params)
#                 unpack_group(f,'camera_params',camera_params)
#                 unpack_group(f,'run_info',run_info)
#                 self.images = f['data']['images'][()]
#                 self.image_timestamps = f['data']['image_timestamps'][()]
#                 self.xvarnames = f.attrs['xvarnames'][()]
#                 self.xvars = self._unpack_xvars()
#                 try:
#                     experiment_text = f.attrs['expt_file']
#                     params_text = f.attrs['params_file']
#                     cooling_text = f.attrs['cooling_file']
#                     imaging_text = f.attrs['imaging_file']
#                 except:
#                     experiment_text = ""
#                     params_text = ""
#                     cooling_text = ""
#                     imaging_text = ""
#                 self.experiment_code = expt_code(experiment_text,
#                                                 params_text,
#                                                 cooling_text,
#                                                 imaging_text)
                    

