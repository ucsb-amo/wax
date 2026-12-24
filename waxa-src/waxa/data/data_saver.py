import numpy as np
import os
import pickle
import time
import h5py
from waxa.data.shot_order import SCHEME, by_slot, payload_order

from waxa.data.server_talk import server_talk as st
from waxa.data.h5_image import create_image_dataset

# __DEFAULT_KEY = "no_one_will_ever_use_this_key000111"

from waxa.dummy.expt import Expt as DummyExpt

# --- END_RUN save resilience ------------------------------------------
# The data drive is a network share.  A transient SMB drop surfaces from
# h5py as OSError (errno 22, "Invalid argument" — Windows' catch-all for
# ERROR_NETNAME_DELETED) or as RuntimeError from a failed H5Fclose, and is
# usually over within seconds.  Delays (s) between successive attempts:
SAVE_RETRY_DELAYS_S = (2.0, 5.0, 15.0)

# Exceptions worth retrying an end-of-run save for.  h5py reports I/O
# failures as OSError and id/close failures as RuntimeError.
_RETRYABLE_SAVE_EXC = (OSError, RuntimeError)

# Where the END_RUN payload is stashed while the save is in flight.  Local
# disk on purpose: the failure mode being guarded against is the data drive
# going away, so the stash must not live on the data drive.
PENDING_SAVE_DIRNAME = "pending_saves"


def dedup_time_axes(t):
    """Group per-shot scope time axes into unique rows plus a per-shot map.

    Parameters
    ----------
    t : np.ndarray
        Per-shot time axes shaped ``(*shot_dims, Npts)``.

    Returns
    -------
    (t_unique, t_map):
        ``t_unique`` is ``(n_unique, Npts)`` holding the distinct axes in
        first-occurrence order; ``t_map`` is ``(*shot_dims,)`` of int64
        indices into ``t_unique`` giving each shot its axis.

    Rows are compared bitwise, so axes that are NaN-padded the same way
    (e.g. aborted shots) group together.
    """
    t = np.ascontiguousarray(t)
    shot_shape = t.shape[:-1]
    npts = int(t.shape[-1]) if t.ndim else 0
    rows = t.reshape(-1, npts)
    if rows.shape[0] == 0 or npts == 0:
        return rows.copy(), np.zeros(shot_shape, dtype=np.int64)
    void_rows = rows.view(np.dtype((np.void, rows.dtype.itemsize * npts))).ravel()
    _, first_idx, inverse = np.unique(void_rows, return_index=True, return_inverse=True)
    # np.unique sorts by byte value; reorder groups by first occurrence.
    order = np.argsort(first_idx)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    t_unique = rows[first_idx[order]].copy()
    t_map = rank[np.asarray(inverse).ravel()].reshape(shot_shape)
    return t_unique, t_map


def write_scope_time_axes(group, t):
    """Write the time-axis dataset(s) for one scope group, deduplicated.

    Most runs use the same time base for every shot, so storing one axis per
    shot wastes space.  Written formats (detected on load by
    ``waxa.atomdata_base.format_scope_data``):

    * all shots share one axis → 1-D ``t`` of shape ``(Npts,)``
    * several distinct axes     → ``t`` of shape ``(n_unique, Npts)`` plus an
      int ``t_map`` of shape ``(*shot_dims,)`` mapping each shot to its axis.
      The caller passes ``t`` already unshuffled, so the map is stored in
      final shot order and survives shuffled scans.
    """
    t = np.asarray(t)
    if t.ndim <= 1:
        group.create_dataset('t', data=t, compression='gzip', compression_opts=4)
        return
    t_unique, t_map = dedup_time_axes(t)
    if t_unique.shape[0] == 1:
        group.create_dataset('t', data=t_unique[0], compression='gzip', compression_opts=4)
    else:
        group.create_dataset('t', data=t_unique, compression='gzip', compression_opts=4)
        group.create_dataset('t_map', data=t_map)

def _note_slash(problems: list, group: str, key) -> None:
    """A ``/`` in a dataset name makes h5py create nested groups (``params/a/b``
    for the key ``a/b``): the value is stored, but not under the name it had.
    Said in the run file's PROBLEMS list (see DataSaver._populate_data_file)."""
    if "/" in str(key):
        problems.append(f"{group}/{key}: '/' in the name -- stored as nested groups "
                        f"({group}/{str(key).strip('/')}), not as one dataset named {key!r}")


class DataSaver():
    def __init__(self,
                 data_dir="",
                 expt_repo_src_directory="",
                 expt_params_relative_filepath="",
                 base_class_relative_dirpath="",
                 server_talk=None):
        
        self._data_dir = data_dir
        self._expt_repo_path = expt_repo_src_directory
        self._expt_params_path = os.path.join(expt_repo_src_directory,
                                              expt_params_relative_filepath)
        self._base_class_dir = os.path.join(expt_repo_src_directory,
                                            base_class_relative_dirpath)

        if server_talk == None:
            server_talk = st(data_dir=data_dir)
        else:
            server_talk = server_talk
        self.server_talk = server_talk
        # the PROBLEMS of the last reserve_run_id_and_path's fill
        self.last_fill_problems = []

    def save_data(self,expt:DummyExpt,expt_filepath="",data_object=None):

        # from wax.base.sub.dealer import Dealer
        # expt: Dealer

        if expt.setup_camera:
            
            pwd = os.getcwd()
            os.chdir(self._data_dir)
            
            fpath, _ = self._data_path(expt.run_info)

            if data_object:
                f = data_object
            else:
                f = h5py.File(fpath,'r+')
            
                    
            if expt.sort_idx:
                # these were read in by liveOD, so we replace the expt empty arrays
                expt.images = np.array(f['data']['images'])
                expt.image_timestamps = np.array(f['data']['image_timestamps'])

                # I think these two lines are redundant, should already happen in prepare
                expt.xvardims = [len(xvar.values) for xvar in expt.scan_xvars]
                expt.N_xvars = len(expt.xvardims)

                expt._unshuffle_struct(expt) # this usually does nothing
                # now replace the data from the h5 with the unscrambled data
                f['data']['images'][...] = expt.unscramble_images()
                f['data']['image_timestamps'][...] = expt._unscramble_timestamps()
                expt._unshuffle_struct(expt.params)

            self._save_data_vault(f,expt)
            self._save_scope_data(f,expt)

            del f['params']
            params_dset = f.create_group('params')
            self._class_attr_to_dataset(params_dset,expt.params)

            if expt_filepath:
                f['run_info']['experiment_filepath'][...] = expt_filepath
                f.attrs['experiment_filepath'] = expt_filepath

            self._save_expt_files_text(f,expt_filepath)

            f.close()
            print("Parameters saved, data closed.")
            os.chdir(pwd)

    def get_xvardims(self,expt:DummyExpt):
        return [len(xvar.values) for xvar in expt.scan_xvars]
    
    def pad_sort_idx(self,expt:DummyExpt):
        maxN = np.max(expt.sort_N)
        for i in range(len(expt.sort_idx)):
            N_to_pad = maxN - len(expt.sort_idx[i])
            expt.sort_idx[i] = np.append(expt.sort_idx[i], [-1]*N_to_pad).astype(int)

    def create_data_file(self,expt:DummyExpt):

        pwd = os.getcwd()

        self.server_talk.check_for_mapped_data_dir()
        os.chdir(self._data_dir)

        fpath, folder = self._data_path(expt.run_info)

        if not os.path.exists(folder):
            os.mkdir(folder)

        expt.run_info.filepath = fpath
        expt.run_info.xvarnames = expt.xvarnames

        f = h5py.File(fpath,'w')
        data = f.create_group('data')

        f.attrs['camera_ready'] = 0
        f.attrs['camera_ready_ack'] = 0
        
        f.attrs['xvarnames'] = expt.xvarnames
        create_image_dataset(data, 'images', data=expt.images)
        data.create_dataset('image_timestamps',data=expt.image_timestamps)
        for key in expt.data.keys:
            this_dc = vars(expt.data)[key]
            this_data = this_dc._run_data
            if getattr(this_dc, 'stream_only', False):
                # a zero-memory view of the fill (no copy kept in the
                # experiment process): the dataset is made from shape and
                # fill, never by materializing the view
                create_image_dataset(data, key, shape=this_data.shape,
                                     dtype=this_data.dtype,
                                     fillvalue=this_dc._fill_value)
                continue
            create_image_dataset(data, key, data=this_data)

        if expt.sort_idx:
            # pad with [-1]s to allow saving in hdf5 (avoid staggered array)
            self.pad_sort_idx(expt)
            data.create_dataset('sort_idx',data=expt.sort_idx)
            data.create_dataset('sort_N',data=expt.sort_N)
        
        # store run info as attrs
        self._class_attr_to_attr(f,expt.run_info)
        # also store run info as dataset
        runinfo_dset = f.create_group('run_info')
        self._class_attr_to_dataset(runinfo_dset,expt.run_info)
        params_dset = f.create_group('params')
        self._class_attr_to_dataset(params_dset,expt.params)
        cam_dset = f.create_group('camera_params')
        self._class_attr_to_dataset(cam_dset,expt.camera_params)
        
        f.close()

        os.chdir(pwd)

        return fpath
        
    def _save_data_vault(self,
                         h5File:h5py.File,
                         expt:DummyExpt):
        f = h5File
        for key in expt.data.keys:
            this_dc = vars(expt.data)[key]
            if getattr(this_dc, 'stream_only', False):
                # nothing kept in memory to save: the file holds what it holds
                # (its fill, made in create_data_file)
                continue
            if this_dc._external_data_bool:
                # overwrite with data from hdf5 in case populated by a process outside expt
                this_data = f['data'][key][...]
            else:
                # otherwise, take the data that was stuck into the array during the expt
                this_data = this_dc._run_data
            if this_dc._external_data_bool or this_dc._data_gotten:
                if expt.sort_idx:
                    # unshuffle if shuffled
                    ndims_per_shot = len(this_data.shape) - len(expt.scan_xvars)
                    this_data = expt._unshuffle_ndarray(this_data,exclude_dims=ndims_per_shot)
                f['data'][key][...] = this_data

    def _save_scope_data(self,
                         h5File:h5py.File,
                         expt:DummyExpt):
        f = h5File
        if expt.scope_data._scope_trace_taken:
            scope_data = f['data'].create_group('scope_data')
            for scope in expt.scope_data.scopes:
                data = scope.reshape_data()
                # data comes out as shape (n0,...,nN,Nch,2,Npts)
                # ni = values for ith xvar
                # Nch = # scope channels the user captured from
                # 2 = axis for picking time or voltage axis
                # Npts = points per scan
                if expt.sort_idx:
                    data = expt._unshuffle_ndarray(data,exclude_dims=3)
                data = data.astype(np.float32)
                this_scope_data = scope_data.create_group(scope.label)
                # time/voltage axis always -2, take the first one for each capture
                # only take one time axis for all the channels on a given shot
                # resulting shape: (n0,...,nN,Npts)
                t = np.take(np.take(data,0,axis=-2),0,axis=-2)
                # take the voltage values
                # resulting shape: (n0,...,nN,Nch,Npts)
                v = np.take(data,1,-2)
                write_scope_time_axes(this_scope_data, t)
                this_scope_data.create_dataset('v', data=v, compression='gzip', compression_opts=4)

    def _save_expt_files_text(self,
                              h5File:h5py.File,
                              expt_filepath):
        
        self._check_for_expt_files()

        f = h5File
        f.attrs["expt_file"] = self._read_text_file_safe(expt_filepath, "experiment") if expt_filepath else ""
        f.attrs["params_file"] = self._read_text_file_safe(self._expt_params_path, "params")
        
        # Save all .py files from the base class directory
        if self._base_class_dir and os.path.isdir(self._base_class_dir):
            try:
                filenames = sorted(os.listdir(self._base_class_dir))
            except Exception as e:
                print(f"Failed to list base class directory {self._base_class_dir}: {e}")
                filenames = []

            for filename in filenames:
                if filename.endswith('.py') and not filename.startswith('__'):
                    filepath = os.path.join(self._base_class_dir, filename)
                    if os.path.isfile(filepath):
                        key = f"base_class_{filename[:-3]}"  # remove .py extension
                        f.attrs[key] = self._read_text_file_safe(filepath, filename)

    def _check_for_expt_files(self):
        if not os.path.isfile(self._expt_params_path):
            print(f'expt_params file not found at {self._expt_params_path}, saving contents skipped')
            self._expt_params_path = ""
        if not os.path.isdir(self._base_class_dir):
            print(f'base class directory not found at {self._base_class_dir}, saving base class files skipped')
            self._base_class_dir = ""

    def _read_text_file_safe(self, filepath, label="file"):
        if not filepath:
            return ""
        if not os.path.isfile(filepath):
            print(f'{label} file not found at {filepath}, saving contents skipped')
            return ""
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception as e:
            print(f'Unable to read {label} file at {filepath}: {e}')
            return ""

    def _class_attr_to_dataset(self,dset,obj):
        try:
            keys = list(vars(obj)) 
            for key in keys:
                if not key.startswith("_"):
                    value = vars(obj)[key]
                    try:
                        dset.create_dataset(key, data=value)
                    except Exception as e:
                        print(f"Failed to save attribute \"{key}\" of {obj}.")
                        print(e)
        except Exception as e:
            print(e)

    def _class_attr_to_attr(self,dset,obj):
        try:
            keys = list(vars(obj))  
            for key in keys:
                value = vars(obj)[key]
                dset.attrs[key] = value
        except Exception as e:
            print(e)

    def _data_path(self,run_info,lite=False):
        this_data_dir = self._data_dir
        run_id_str = f"{str(run_info.run_id).zfill(7)}"
        expt_class = self._bytes_to_str(run_info.expt_class)
        datetime_str = self._bytes_to_str(run_info.run_datetime_str)
        if lite:
            run_id_str += "_lite"
            this_data_dir = os.path.join(self._data_dir,"_lite")
        filename = run_id_str + "_" + datetime_str + "_" + expt_class + ".hdf5"
        filepath_folder = os.path.join(this_data_dir,
                                       self._bytes_to_str(run_info.run_date_str))
        filepath = os.path.join(filepath_folder,filename)
        return filepath, filepath_folder

    def _update_run_id(self,run_info):
        self.server_talk.update_run_id(run_info)

    def _get_rid(self):
        return self.server_talk.get_run_id()
    
    def _bytes_to_str(self,attr):
        if isinstance(attr,bytes):
            attr = attr.decode("utf-8")
        return attr

    # ------------------------------------------------------------------
    # Server-side methods (called by LiveODServer, not the experiment)
    # ------------------------------------------------------------------

    def reserve_run_id_and_path(self, payload: dict):
        """Atomically reserve a unique run_id and return ``(run_id, filepath)``.

        The claim is made by creating the HDF5 file in exclusive mode (``'x'``
        — create, fail if exists).  Because exclusive creation is atomic on the
        (shared) filesystem, two liveOD servers driving different hardware but
        writing to the same data drive can never obtain the same run_id: only
        one ``'x'`` create wins, and the loser retries with the next id.

        The starting candidate is seeded from ``max(counter, on-disk max)``, so
        the run_id counter file acts only as a fast monotonic floor (preventing
        id reuse after a reset deletes an in-progress file) while the filesystem
        is the true source of truth.

        The file is populated *completely* (``data`` / ``run_info`` / ``params``
        / ``camera_params``) inside the same exclusive open that claims the id.
        This matters: an earlier design left a bare stub here and re-opened the
        path with a truncating ``'w'`` on a background thread.  That second open
        could lose the HDF5 file lock to any concurrent reader of the newest
        data file (``server_talk._is_completed_run``), and the failure was
        invisible, so the ``data`` group was silently never created and every
        image of the run was dropped.  One open, no stub window, no background
        thread.
        """
        st = self.server_talk
        # the fill's PROBLEMS for this run (see _populate_data_file); liveOD
        # hands them back in the INIT_RUN / START_RUN reply
        self.last_fill_problems = []
        st.check_for_mapped_data_dir()

        try:
            counter = int(st.get_run_id())
        except Exception:
            counter = 0
        fs_max = st.get_latest_run_id_any()
        candidate = max(counter, (fs_max + 1) if fs_max is not None else 0, 1)

        class _RunInfoProxy:
            pass
        ri = _RunInfoProxy()
        ri.run_date_str = str(payload.get("run_date_str", ""))
        ri.run_datetime_str = str(payload.get("run_datetime_str", ""))
        ri.expt_class = str(payload.get("expt_class", "expt"))

        while True:
            ri.run_id = candidate
            fpath, folder = self._data_path(ri)
            os.makedirs(folder, exist_ok=True)
            try:
                f = h5py.File(fpath, "x")
            except (FileExistsError, OSError):
                if os.path.exists(fpath):
                    # Another run already claimed this id — try the next one.
                    candidate += 1
                    continue
                raise
            # The id is ours.  Fill in the full structure before releasing the
            # handle so no other process can ever observe a file without a
            # 'data' group.  If that fails, delete the file so the id is not
            # left claimed by an unusable corpse, and let the caller refuse to
            # start the run.
            try:
                self.last_fill_problems = self._populate_data_file(f, payload, candidate)
            except Exception:
                try:
                    f.close()
                except Exception:
                    pass
                try:
                    os.remove(fpath)
                except Exception:
                    pass
                raise
            else:
                f.close()
            break

        # Advance the monotonic floor to the next id.
        st.set_run_id(candidate + 1)
        return candidate, fpath

    def compute_data_filepath_from_payload(self, payload: dict, run_id: int) -> str:
        """Return the HDF5 file path for a run without creating the file.

        Pure string computation — no I/O, no network calls.  Safe to call
        on any thread including the ZMQ REP handler thread.
        """
        class _RunInfoProxy:
            pass
        ri = _RunInfoProxy()
        ri.run_id = run_id
        ri.run_date_str = str(payload.get("run_date_str", ""))
        ri.run_datetime_str = str(payload.get("run_datetime_str", ""))
        ri.expt_class = str(payload.get("expt_class", "expt"))
        fpath, _ = self._data_path(ri)
        return fpath

    def create_data_file_from_payload(self, payload: dict, run_id: int) -> str:
        """Create an HDF5 data file from an INIT_RUN payload.

        Legacy entry point, kept for callers that need to (re)create a data file
        at a known run_id without going through ``reserve_run_id_and_path``.
        The liveOD server no longer uses it: file creation now happens inside
        the exclusive open that reserves the run_id, so there is no window in
        which the file exists without its ``data`` group.
        """
        self.server_talk.check_for_mapped_data_dir()
        fpath = self.compute_data_filepath_from_payload(payload, run_id)
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        f = h5py.File(fpath, "w")
        try:
            self._populate_data_file(f, payload, run_id)
        finally:
            f.close()
        return fpath

    def _populate_data_file(self, f: "h5py.File", payload: dict, run_id: int,
                            quiet: bool = False) -> list:
        """Write the full run structure into an already-open HDF5 handle.

        Creates the ``data``, ``run_info``, ``params`` and ``camera_params``
        groups plus the top-level attrs.  The caller owns *f* and is
        responsible for closing it.

        When ``capture_images=False`` the ``images`` / ``image_timestamps``
        datasets are omitted and ``f.attrs['has_images']`` is set to
        ``False`` so that ``atomdata`` can skip image analysis on load.

        Returns the PROBLEMS met (2026-10-14): one line per value that is not
        in the file as the payload had it -- a params / camera_params value
        h5py cannot store, a DataVault container that could not be
        pre-allocated, a run_info value dropped (that one used to be silent),
        a ``/`` in a key (h5py makes nested groups of it: ``params/a/b``). The
        file is written exactly as before and the old prints stay; the list is
        for whoever started the run (INIT_RUN's reply, RESERVE_RUN's dry run).
        Still raised, as before: an unknown DataVault dtype, a DataVault entry
        without a shape, a non-integer imaging_type, xvarnames h5py cannot
        store. ``quiet``: no prints (the dry run: its lines would read as the
        run in progress's).
        """
        problems = []
        say = (lambda text: None) if quiet else print
        # ------ minimal run_info proxy --------------------------------
        class _RunInfoProxy:
            pass

        ri = _RunInfoProxy()
        ri.run_id = run_id
        ri.run_date_str = str(payload.get("run_date_str", ""))
        ri.run_datetime_str = str(payload.get("run_datetime_str", ""))
        ri.expt_class = str(payload.get("expt_class", "expt"))
        ri.imaging_type = int(payload.get("imaging_type", 0))
        ri.save_data = int(payload.get("save_data_flag", 1))
        ri.save_on_underflow = int(payload.get("save_on_underflow", 0))
        ri.filepath = []
        ri.xvarnames = list(payload.get("xvarnames", []))
        ri.experiment_filepath = ""

        capture_images = bool(payload.get("capture_images", False))

        # ------ write HDF5 -------------------------------------------
        data_grp = f.create_group("data")

        f.attrs["has_images"] = capture_images
        f.attrs["xvarnames"] = list(payload.get("xvarnames", []))
        f.attrs["run_complete"] = False

        # Images pre-allocation is intentionally deferred to SaveWorker.
        # Pre-allocating a large dataset here (e.g. 300 × 1024 × 1024 × 2 B ≈ 600 MB on a NAS)
        # would hold the file open — and now block the INIT_RUN reply — for many seconds.
        # SaveWorker creates the images/image_timestamps datasets lazily on its first write,
        # after the file is already usable.
        # Store shape/dtype as HDF5 attributes so the lazy path can use them if needed.
        if capture_images:
            images_shape = tuple(payload.get("images_shape", (0,)))
            images_dtype = str(payload.get("images_dtype", "uint16"))
            ts_shape = tuple(payload.get("image_timestamps_shape", (0,)))
            f.attrs["images_shape"] = list(images_shape)
            f.attrs["images_dtype"] = images_dtype

        # DataVault pre-allocation (image stacks chunked + compressed)
        for key, info in payload.get("datavault_shapes", {}).items():
            shape = tuple(info["shape"])
            dtype = np.dtype(info["dtype"])
            if shape:
                # the container's fill value, so a slot nothing ever wrote
                # reads back as "no data" (NaN, -1) rather than HDF5's zero
                kw = {}
                if info.get("fill") is not None:
                    kw["fillvalue"] = info["fill"]
                _note_slash(problems, "data", key)
                try:
                    create_image_dataset(data_grp, key, shape=shape, dtype=dtype, **kw)
                except Exception as exc:
                    say(f"[DataSaver] Could not pre-allocate DataVault '{key}': {exc}")
                    problems.append(f"data/{key}: DataVault container not pre-allocated "
                                    f"(shape {list(shape)}, dtype {dtype.str}): {exc}")

        # Sort index / sort N
        sort_idx_raw = payload.get("sort_idx", [])
        sort_N_raw = payload.get("sort_N", [])
        if sort_idx_raw:
            sort_idx_arrays = [np.array(s) for s in sort_idx_raw]
            maxN = max(len(s) for s in sort_idx_arrays)
            padded = np.full((len(sort_idx_arrays), maxN), -1, dtype=int)
            for i, s in enumerate(sort_idx_arrays):
                padded[i, : len(s)] = s
            data_grp.create_dataset("sort_idx", data=padded)
            data_grp.create_dataset("sort_N", data=np.array(sort_N_raw))

        # run_info group + attrs
        problems.extend(self._run_info_proxy_to_h5(f, ri))
        order = payload_order(payload)
        if order is not None:
            f["run_info"].create_dataset("shot_order", data=order)
            f["run_info"].create_dataset("scan_order_scheme", data=SCHEME)

        # params initial snapshot
        # A value h5py cannot store (None, a dict, a mixed list) is left out of
        # the group, so it is missing when the run is loaded: say which one.
        params_grp = f.create_group("params")
        for key, val in payload.get("params", {}).items():
            _note_slash(problems, "params", key)
            try:
                params_grp.create_dataset(key, data=val)
            except Exception as exc:
                say(f"[DataSaver] WARNING: params/{key} not stored "
                      f"({type(val).__name__} value): {exc}")
                problems.append(f"params/{key} not stored ({type(val).__name__} value): {exc}")

        # camera_params group
        cam_grp = f.create_group("camera_params")
        for key, val in payload.get("camera_params", {}).items():
            _note_slash(problems, "camera_params", key)
            try:
                cam_grp.create_dataset(key, data=val)
            except Exception as exc:
                say(f"[DataSaver] WARNING: camera_params/{key} not stored "
                      f"({type(val).__name__} value): {exc}")
                problems.append(f"camera_params/{key} not stored ({type(val).__name__} "
                                f"value): {exc}")
        return problems

    def dry_run_fill(self, payload: dict) -> dict:
        """The run file's fill (``_populate_data_file``) into an HDF5 file that
        lives in memory only (``driver='core'``, nothing on any disk), for
        liveOD's RESERVE_RUN: what INIT_RUN / START_RUN would meet, before any
        run id is used. ``{"problems": [...], "error": str | None}`` --
        ``error`` is what would make the real fill raise (and the run start be
        refused). The data drive itself is not checked here (space,
        permissions): see ``data_dir_reachable``. Prints nothing (the real
        fill's prints would read as the run in progress's). Never raises."""
        import uuid  # noqa: PLC0415
        problems, error = [], None
        # the name is only the in-memory file's label: with backing_store=False
        # the core driver never creates, reads or writes it on disk
        name = f"liveod_dry_run_{uuid.uuid4().hex}.h5"
        try:
            with h5py.File(name, "w", driver="core", backing_store=False) as f:
                problems = self._populate_data_file(f, payload, 0, quiet=True)
        except Exception as exc:                      # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        return {"problems": list(problems or []), "error": error}

    def data_dir_reachable(self):
        """``(ok, text)``: is the data directory there? Read-only (unlike
        server_talk.check_for_mapped_data_dir, nothing is re-mapped)."""
        path = self._data_dir
        try:
            if path and os.path.isdir(path):
                return True, ""
        except Exception as exc:                      # noqa: BLE001
            return False, f"data directory {path!r} cannot be checked: {exc}"
        return False, f"data directory {path!r} not found"

    # Params that must never be unshuffled — they describe the scan itself
    # rather than per-shot results.
    _PROTECTED_PARAM_KEYS = {
        'xvarnames', 'sort_idx', 'sort_N', 'images', 'image_timestamps',
        'xvars', 'N_repeats', 'N_shots', 'N_shots_with_repeats',
        'scan_xvars', 'xvardims', 'data',
    }

    def save_data_from_payload(self, payload: dict, filepath: str, shot_timestamps=None,
                               incomplete=None):
        """Write final experiment data to an existing HDF5 file.

        This is the server-side counterpart of ``save_data``.  It is
        called by ``LiveODServer`` after receiving the END_RUN message.

        The work is split into three phases so a transient failure of the
        (network) data drive can be retried without corrupting the file:

        1. **read** — pull the values that have to come *from* the file
           (images, timestamps, externally-written DataVault arrays).
           Retriable because nothing has been written yet.
        2. **compute** — unshuffle everything in memory.  No I/O.
        3. **write** — write the results back.  Retriable because every
           write is derived from phase 2's in-memory values and never from
           a re-read of a possibly half-written file.

        The 100s-of-MB in-place image rewrite is deliberately the last thing
        written before ``run_complete``, so a drop during that long window
        still leaves a file whose params, source texts and DataVault are
        already final.

        Parameters
        ----------
        shot_timestamps:
            Optional list/array of Unix timestamps (one per shot) recorded
            server-side.  When provided they are reshaped, unshuffled, and
            written as ``data/timestamp_shot_end`` — before ``run_complete``
            is set to ``True``.
        incomplete:
            None when every frame the run asked for arrived.  Otherwise a dict
            (``reason``, ``images_expected``, ``images_received``) from the
            liveOD server, and the file is finalized *without* ``run_complete``:
            ``run_finalized=True`` says nothing more will be written, and
            ``data_complete=False`` / ``incomplete_reason`` say what is missing.
            Frames are stored by arrival index, so after a dropped trigger the
            later frames sit one slot early and the last slots are empty; the
            flag is how a reader learns not to trust the shot assignment.
        """
        inputs = self._retry_io(
            lambda: self._read_end_run_inputs(filepath, payload),
            filepath, "end-of-run read",
        )
        outputs = self._compute_end_run_outputs(payload, inputs, shot_timestamps)
        self._retry_io(
            lambda: self._write_end_run_outputs(filepath, payload, outputs, incomplete),
            filepath, "end-of-run write",
        )
        if incomplete:
            print(f"[DataSaver] Parameters saved, data closed. RUN INCOMPLETE: {incomplete.get('reason', '')}")
        else:
            print("[DataSaver] Parameters saved, data closed.")

    # ------------------------------------------------------------------
    # End-of-run save: read / compute / write phases
    # ------------------------------------------------------------------

    def _read_end_run_inputs(self, filepath: str, payload: dict) -> dict:
        """Phase 1: read everything the end-of-run save needs *from* the file.

        Kept separate from the write phase so that a retry never re-reads
        data it may itself have partially overwritten.
        """
        sort_idx_raw = payload.get("sort_idx", [])
        capture_images = bool(payload.get("capture_images", False))

        images = None
        image_timestamps = None
        external = {}

        # filepath is absolute; do not os.chdir (process-global — it would race
        # with any other thread in this process).
        with h5py.File(filepath, "r") as f:
            # A file without a 'data' group means creation never completed —
            # fail with a diagnostic rather than a bare KeyError from every
            # f["data"] access below.
            if "data" not in f:
                raise ValueError(
                    f"Data file {filepath} has no 'data' group — file creation "
                    "never completed, so no run data can be saved."
                )

            applied = bool(f.attrs.get("unshuffle_applied", False))
            torn = bool(f.attrs.get("unshuffle_in_progress", False))

            # Only the shuffled case needs any of this: without sort_idx the
            # file-resident arrays are already in final order, and reading them
            # back just to write them again would be pure risk.
            if sort_idx_raw and not applied and not torn:
                if capture_images and "images" in f["data"] and f["data"]["images"].size > 0:
                    images = f["data"]["images"][()]
                    image_timestamps = f["data"]["image_timestamps"][()]

                for key, dc_info in payload.get("datavault", {}).items():
                    # Data written into the file during the run (pushed
                    # through liveOD). Written at its final index already
                    # (final_order): nothing to read back or reorder.
                    if (bool(dc_info.get("external")) and key in f["data"]
                            and not dc_info.get("final_order")):
                        external[key] = f["data"][key][()]

        if torn:
            print(
                f"[DataSaver] WARNING: 'unshuffle_in_progress' is set on {filepath} "
                "— a previous save died partway through the in-place rewrite, so shot "
                "ordering of data/images and of externally-written DataVault arrays is "
                "UNRELIABLE.  Leaving them untouched and keeping the flag set."
            )

        return {
            "images": images,
            "image_timestamps": image_timestamps,
            "external": external,
            "torn": torn,
        }

    def _compute_end_run_outputs(self, payload: dict, inputs: dict, shot_timestamps) -> dict:
        """Phase 2: unshuffle everything in memory.  No I/O, so nothing here
        can fail because of the network."""
        sort_idx_raw = payload.get("sort_idx", [])
        sort_N_raw = payload.get("sort_N", [])
        n_xvars = len(payload.get("xvardims", []))

        # --- images ---
        images = inputs["images"]
        image_timestamps = inputs["image_timestamps"]
        if images is not None:
            images, image_timestamps = self._unshuffle_images_from_payload(
                images, image_timestamps, payload
            )

        # --- DataVault ---
        # Split by provenance: payload-derived arrays can be rewritten any
        # number of times, whereas externally-written ones are read back out
        # of the file and so must only ever be unshuffled once (they go in the
        # bracketed section of the write phase alongside the images).
        datavault = {}
        datavault_external = {}
        for key, dc_info in payload.get("datavault", {}).items():
            if bool(dc_info.get("external")):
                if key not in inputs["external"]:
                    continue
                this_data = inputs["external"][key]
                sink = datavault_external
            elif bool(dc_info.get("data_gotten")):
                this_data = np.asarray(dc_info["data"])
                sink = datavault
            else:
                continue

            if sort_idx_raw:
                ndims_per_shot = max(0, len(this_data.shape) - n_xvars)
                this_data = self._unshuffle_single_array(
                    this_data, sort_idx_raw, sort_N_raw,
                    exclude_dims=ndims_per_shot,
                )
            sink[key] = this_data

        # --- final params (overwrite initial snapshot) ---
        # Unshuffle all array-valued params, mirroring what the old
        # save_data() path did via _unshuffle_struct(params).
        params = {}
        for key, val in payload.get("params", {}).items():
            if sort_idx_raw and key not in self._PROTECTED_PARAM_KEYS:
                try:
                    arr = np.asarray(val)
                    if arr.dtype.kind in ('f', 'i', 'u', 'c') and arr.ndim >= 1:
                        val = self._unshuffle_single_array(
                            arr, sort_idx_raw, sort_N_raw, exclude_dims=0
                        )
                except Exception:
                    pass  # leave val unchanged if array conversion fails
            params[key] = val

        # --- shot timestamps (server-side, one per shot) ---
        ts_shot_end = None
        if shot_timestamps:
            ts_shot_end = np.array(shot_timestamps, dtype=np.float64)
            order = payload_order(payload)
            if order is not None:
                ts_shot_end = by_slot(ts_shot_end, order, np.nan)
            xvardims = list(payload.get("xvardims", []))
            if xvardims and int(np.prod(xvardims)) == len(ts_shot_end):
                ts_shot_end = ts_shot_end.reshape(xvardims)
            if sort_idx_raw:
                ts_shot_end = self._unshuffle_single_array(
                    ts_shot_end, sort_idx_raw, sort_N_raw, exclude_dims=0
                )

        return {
            "images": images,
            "image_timestamps": image_timestamps,
            "torn": inputs["torn"],
            "datavault": datavault,
            "datavault_external": datavault_external,
            "params": params,
            "scope": self._compute_scope_data_from_payload(payload, sort_idx_raw, sort_N_raw),
            "timestamp_shot_end": ts_shot_end,
        }

    def _write_end_run_outputs(self, filepath: str, payload: dict, out: dict,
                               incomplete=None) -> None:
        """Phase 3: write phase-2 results.  Safe to re-run after a failure —
        every value written comes from *out*, never from the file itself."""
        expt_filepath = str(payload.get("expt_filepath", ""))

        with h5py.File(filepath, "r+") as f:
            # --- small, cheap metadata first ---
            # All of this is kilobytes and lands in well under a second, so a
            # drop during the big image write below cannot take it down too.

            # final params (overwrite initial snapshot)
            if "params" in f:
                del f["params"]
            params_grp = f.create_group("params")
            for key, val in out["params"].items():
                try:
                    params_grp.create_dataset(key, data=val)
                except Exception as exc:
                    print(f"[DataSaver] Failed to save param '{key}': {exc}")

            # experiment filepath
            if expt_filepath:
                f.attrs["experiment_filepath"] = expt_filepath
                if "experiment_filepath" in f["run_info"]:
                    try:
                        f["run_info"]["experiment_filepath"][()] = expt_filepath
                    except Exception:
                        pass

            # source file texts
            f.attrs["expt_file"] = payload.get("expt_file_text", "")
            f.attrs["params_file"] = payload.get("params_file_text", "")
            for key, text in payload.get("base_class_texts", {}).items():
                f.attrs[key] = text
            # extra provenance texts (e.g. the generated OPX/QUA program):
            # {attr_name: text}, written as file attrs like the sources above
            for key, text in payload.get("extra_file_texts", {}).items():
                f.attrs[key] = text

            # DataVault (payload-derived — safe to rewrite any number of times)
            for key, arr in out["datavault"].items():
                if key in f["data"]:
                    f["data"][key][...] = arr

            # scope data
            self._write_scope_data(f, out["scope"])

            # shot timestamps
            if out["timestamp_shot_end"] is not None:
                grp = f["data"]
                if "timestamp_shot_end" in grp:
                    del grp["timestamp_shot_end"]
                grp.create_dataset("timestamp_shot_end", data=out["timestamp_shot_end"])

            # --- in-place rewrite of file-resident arrays, last ---
            # These are the only writes that cannot be reconstructed from the
            # payload: their source is the file itself, so applying them twice
            # would shuffle the data rather than unshuffle it.  They are done
            # together, after everything else, bracketed by a flushed marker —
            # so a process death mid-write leaves the file explicitly flagged
            # as having an unknown shot order rather than silently mixing
            # shuffled and unshuffled shots.  The images dominate this window
            # (100s of MB); the DataVault arrays are along for the ride.
            if out["images"] is not None or out["datavault_external"]:
                f.attrs["unshuffle_in_progress"] = True
                f.flush()
                for key, arr in out["datavault_external"].items():
                    if key in f["data"]:
                        f["data"][key][...] = arr
                if out["images"] is not None:
                    f["data"]["images"][...] = out["images"]
                    f["data"]["image_timestamps"][...] = out["image_timestamps"]
                f.attrs["unshuffle_in_progress"] = False

            # True ⇒ every file-resident array is in final (unshuffled) order.
            # Also set for runs that were never shuffled, where it holds
            # trivially — so the attr always answers the question.
            if not out["torn"]:
                f.attrs["unshuffle_applied"] = True

            # --- mark the file as finalized ---
            # run_finalized: the server is done with this file, nothing more
            # will be written.  data_complete: every frame the run asked for is
            # in it.  run_complete (the older, single flag) is only set when
            # both hold; a run that lost frames keeps it False so that code
            # which knows nothing of the newer attrs skips the file rather than
            # trusting it.
            f.attrs["run_finalized"] = True
            if incomplete:
                f.attrs["data_complete"] = False
                f.attrs["incomplete_reason"] = str(incomplete.get("reason", ""))
                f.attrs["images_expected"] = int(incomplete.get("images_expected", 0))
                f.attrs["images_received"] = int(incomplete.get("images_received", 0))
                f.attrs["run_complete"] = False
            else:
                f.attrs["data_complete"] = True
                f.attrs["run_complete"] = True

    # ------------------------------------------------------------------
    # End-of-run save: retry plumbing
    # ------------------------------------------------------------------

    def _retry_io(self, fn, filepath: str, what: str):
        """Call *fn*, retrying on network-flavoured HDF5 failures.

        Between attempts the data dir is re-checked (which re-runs the
        drive-mapping batch file on Windows — the right remediation for a
        dropped share) and any HDF5 file id left behind by the failed close
        is dropped.
        """
        attempts = 1 + len(SAVE_RETRY_DELAYS_S)
        for attempt in range(attempts):
            if attempt:
                time.sleep(SAVE_RETRY_DELAYS_S[attempt - 1])
            try:
                return fn()
            except _RETRYABLE_SAVE_EXC as exc:
                print(f"[DataSaver] {what} failed (attempt {attempt + 1}/{attempts}): {exc}")
                if attempt == attempts - 1:
                    raise
                # A dropped SMB handle cannot be reused — drop the dead id
                # before reopening, then try to bring the share back.
                self._force_close_stale_handles(filepath)
                try:
                    self.server_talk.check_for_mapped_data_dir()
                except Exception as map_exc:
                    print(f"[DataSaver] ... could not re-check the data dir: {map_exc}")

    @staticmethod
    def _force_close_stale_handles(filepath: str) -> None:
        """Drop HDF5 file ids left open for *filepath* by a failed close.

        When a share disappears mid-write ``H5Fclose`` fails and h5py can keep
        the (now dead) file id registered, so the next open of the same path
        fails with a lock error caused by this process itself.  Safe to call
        here because the server only saves after DataHandler is done with the
        file.  Best-effort: never raises.
        """
        try:
            from h5py import h5f
            target = os.path.normcase(os.path.abspath(filepath))
            for fid in h5f.get_obj_ids(h5f.OBJ_ALL, h5f.OBJ_FILE):
                try:
                    name = h5f.get_name(fid)
                    if isinstance(name, bytes):
                        name = name.decode("utf-8", errors="replace")
                    if os.path.normcase(os.path.abspath(name)) != target:
                        continue
                    while fid.valid:
                        fid.close()
                except Exception:
                    continue
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Private helpers shared by server-side methods
    # ------------------------------------------------------------------

    def _run_info_proxy_to_h5(self, f: "h5py.File", ri) -> list:
        """Write run_info fields to HDF5 attrs and run_info group. Returns the
        values that could not be written (left out, as they always were)."""
        problems = []
        for key in vars(ri):
            try:
                f.attrs[key] = getattr(ri, key)
            except Exception as exc:
                problems.append(f"run_info attribute {key} not stored "
                                f"({type(getattr(ri, key)).__name__} value): {exc}")
        runinfo_grp = f.create_group("run_info")
        for key in vars(ri):
            try:
                runinfo_grp.create_dataset(key, data=getattr(ri, key))
            except Exception as exc:
                problems.append(f"run_info/{key} not stored "
                                f"({type(getattr(ri, key)).__name__} value): {exc}")
        return problems

    @staticmethod
    def _unshuffle_single_array(
        arr: np.ndarray,
        sort_idx_raw: list,
        sort_N_raw: list,
        exclude_dims: int = 0,
    ) -> np.ndarray:
        """Unshuffle a single ndarray using sort metadata lists.

        Replicates the core logic of ``Dealer._unshuffle_ndarray`` as a
        standalone function so the server does not need a live ``Dealer``
        instance.
        """
        if not isinstance(arr, np.ndarray) or not sort_idx_raw:
            return arr
        sort_idx = [np.array(s) for s in sort_idx_raw]
        sort_N = [int(n) for n in sort_N_raw]
        ndims = arr.ndim
        last_dim = max(0, ndims - exclude_dims)
        for dim in range(last_dim):
            N = arr.shape[dim]
            if N in sort_N:
                i = sort_N.index(N)
                shuf = sort_idx[i].copy()
                shuf = shuf[shuf >= 0].astype(int)
                unshuf = np.zeros_like(shuf)
                unshuf[shuf] = np.arange(len(shuf))
                arr = arr.take(unshuf, axis=dim)
        return arr

    @staticmethod
    def _unshuffle_images_from_payload(
        images: np.ndarray,
        image_timestamps: np.ndarray,
        payload: dict,
    ):
        """Unshuffle images and timestamps acquired in shuffled xvar order.

        Mirrors the logic of ``Dealer.unscramble_images`` /
        ``_unscramble_timestamps`` using only the metadata in *payload*.
        """
        sort_idx_raw = payload.get("sort_idx", [])
        sort_N_raw = payload.get("sort_N", [])
        if not sort_idx_raw:
            return images, image_timestamps

        sort_idx = [np.array(s) for s in sort_idx_raw]
        sort_N = [int(n) for n in sort_N_raw]
        N_shots = int(payload["N_shots_with_repeats"])
        Nps = int(payload["N_pwa_per_shot"])
        xvardims = list(payload.get("xvardims", [N_shots]))

        def _unshuffle(arr, exclude_dims=0):
            ndims = arr.ndim
            last_dim = max(0, ndims - exclude_dims)
            for dim in range(last_dim):
                N = arr.shape[dim]
                if N in sort_N:
                    i = sort_N.index(N)
                    shuf = sort_idx[i].copy()
                    shuf = shuf[shuf >= 0].astype(int)
                    unshuf = np.zeros_like(shuf)
                    unshuf[shuf] = np.arange(len(shuf))
                    arr = arr.take(unshuf, axis=dim)
            return arr

        img_shape = images.shape[1:]   # (H, W)
        N_img = images.shape[0]        # = N_shots * (Nps + 2)

        # Split into pwa / pwoa / dark  →  shape (N_shots, Nps+2, H, W)
        imgs_4d = images.reshape(N_shots, Nps + 2, *img_shape)
        pwa  = imgs_4d[:, 0:Nps]
        pwoa = np.expand_dims(imgs_4d[:, Nps],     1).repeat(Nps, axis=1)
        dark = np.expand_dims(imgs_4d[:, Nps + 1], 1).repeat(Nps, axis=1)

        # Reshape to (*xvardims, Nps, H, W) then unshuffle xvar axes
        pwa  = _unshuffle(pwa.reshape(*xvardims,  Nps, *img_shape), exclude_dims=3)
        pwoa = _unshuffle(pwoa.reshape(*xvardims, Nps, *img_shape), exclude_dims=3)
        dark = _unshuffle(dark.reshape(*xvardims, Nps, *img_shape), exclude_dims=3)

        # Stack back to (N_img, H, W)
        pwa  = pwa.reshape(N_shots,  Nps, *img_shape)
        pwoa = pwoa.reshape(N_shots, Nps, *img_shape)
        dark = dark.reshape(N_shots, Nps, *img_shape)
        out  = np.empty((N_img,) + img_shape, dtype=images.dtype)
        for shot_i in range(N_shots):
            base = shot_i * (Nps + 2)
            out[base : base + Nps] = pwa[shot_i]
            out[base + Nps]        = pwoa[shot_i, 0]
            out[base + Nps + 1]    = dark[shot_i, 0]

        # Timestamps  (shape: N_img → scalars per image)
        ts_4d  = image_timestamps.reshape(N_shots, Nps + 2)
        ts_pwa  = _unshuffle(ts_4d[:, 0:Nps].reshape(*xvardims, Nps))
        ts_pwoa = _unshuffle(
            np.expand_dims(ts_4d[:, Nps], 1).repeat(Nps, axis=1).reshape(*xvardims, Nps)
        )
        ts_dark = _unshuffle(
            np.expand_dims(ts_4d[:, Nps + 1], 1).repeat(Nps, axis=1).reshape(*xvardims, Nps)
        )

        ts_pwa  = ts_pwa.reshape(N_shots,  Nps)
        ts_pwoa = ts_pwoa.reshape(N_shots, Nps)
        ts_dark = ts_dark.reshape(N_shots, Nps)
        ts_out  = np.empty(N_img, dtype=image_timestamps.dtype)
        for shot_i in range(N_shots):
            base = shot_i * (Nps + 2)
            ts_out[base : base + Nps] = ts_pwa[shot_i]
            ts_out[base + Nps]        = ts_pwoa[shot_i, 0]
            ts_out[base + Nps + 1]    = ts_dark[shot_i, 0]

        return out, ts_out

    def _compute_scope_data_from_payload(
        self,
        payload: dict,
        sort_idx_raw: list,
        sort_N_raw: list,
    ) -> list:
        """Unshuffle and downcast scope traces from the END_RUN payload.

        Pure computation — returns ``[(label, t, v), ...]`` for
        :meth:`_write_scope_data` to write.
        """
        if not payload.get("scope_data_taken", False):
            return []
        traces = []
        for scope_info in payload.get("scope_data", []):
            label = str(scope_info["label"])
            if scope_info.get("pushed") or scope_info.get("data") is None:
                continue        # written during the run, in final order
            data = np.asarray(scope_info["data"])
            if data.ndim < 3 or data.size == 0:
                print(f"[DataSaver] WARNING: skipping scope '{label}' — data has unexpected shape {data.shape}")
                continue
            if sort_idx_raw:
                data = self._unshuffle_single_array(
                    data, sort_idx_raw, sort_N_raw, exclude_dims=3
                )
            order = payload_order(payload)
            if order is not None:       # the traces come in the order taken
                data = by_slot(data.reshape(-1, *data.shape[-3:]), order, 0).reshape(data.shape)
            data = data.astype(np.float32)
            t = np.take(np.take(data, 0, axis=-2), 0, axis=-2)
            v = np.take(data, 1, axis=-2)
            traces.append((label, t, v))
        return traces

    @staticmethod
    def _write_scope_data(f: "h5py.File", scope_traces: list) -> None:
        """Write pre-computed scope traces into an open HDF5 file.

        Re-creates the group, so a retry after a partially written attempt
        starts from a clean slate instead of failing on an existing name.
        """
        if not scope_traces:
            return
        scope_data_grp = f["data"].require_group("scope_data")
        for label, t, v in scope_traces:
            if label in scope_data_grp:
                del scope_data_grp[label]
            this_scope = scope_data_grp.create_group(label)
            write_scope_time_axes(this_scope, t)
            this_scope.create_dataset("v", data=v, compression='gzip', compression_opts=4)


# ----------------------------------------------------------------------
# Pending-save stash
# ----------------------------------------------------------------------
# The END_RUN payload is the only copy of the run's final params: the
# experiment sends it once and drops it.  If the end-of-run save fails (the
# data drive is a network share and does occasionally vanish mid-write) the
# payload would be lost and the run permanently stuck with its INIT_RUN
# params snapshot.  Stashing it locally first turns that unrecoverable loss
# into a deferred retry via retry_pending_save().


def pending_save_dir() -> str:
    """Return (creating if needed) the local directory holding stashed payloads."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    path = os.path.join(base, "waxx", PENDING_SAVE_DIRNAME)
    os.makedirs(path, exist_ok=True)
    return path


# A stashed payload keeps the run's final params and small containers; an
# array bigger than this (an auxiliary camera stack, scope traces) is left
# out, with a note, so the stash stays a small local write.
STASH_MAX_ARRAY_BYTES = 8 * 1024 * 1024


def _payload_without_bulk(payload: dict) -> dict:
    """A shallow copy of an END_RUN payload with every array above
    STASH_MAX_ARRAY_BYTES replaced by None (``stash_dropped`` says so)."""
    out = dict(payload)
    dv = {}
    dropped = []
    for key, info in (payload.get("datavault") or {}).items():
        info = dict(info)
        data = info.get("data")
        if isinstance(data, np.ndarray) and data.nbytes > STASH_MAX_ARRAY_BYTES:
            info["data"] = None
            info["stash_dropped"] = True
            dropped.append(key)
        dv[key] = info
    out["datavault"] = dv
    scopes = []
    for info in (payload.get("scope_data") or []):
        info = dict(info)
        data = info.get("data")
        if isinstance(data, np.ndarray) and data.nbytes > STASH_MAX_ARRAY_BYTES:
            info["data"] = None
            info["stash_dropped"] = True
            dropped.append(f"scope {info.get('label', '?')}")
        scopes.append(info)
    out["scope_data"] = scopes
    if dropped:
        out["stash_dropped"] = dropped
    return out


def stash_end_run_payload(payload: dict, filepath: str, run_id, shot_timestamps=None,
                          incomplete=None) -> str:
    """Pickle an END_RUN payload to local disk before the save is attempted.

    Returns the stash path, or ``""`` if stashing failed — a stash failure
    must never prevent the save itself from being attempted.  ``incomplete``
    (see ``save_data_from_payload``) travels with it so a retried save marks
    the file the same way the original would have.
    """
    try:
        stash_path = os.path.join(pending_save_dir(), f"{int(run_id):07d}_endrun.pkl")
        with open(stash_path, "wb") as fh:
            pickle.dump(
                {
                    "run_id": int(run_id),
                    "filepath": str(filepath),
                    "payload": _payload_without_bulk(payload),
                    "shot_timestamps": list(shot_timestamps or []),
                    "incomplete": dict(incomplete) if incomplete else None,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return stash_path
    except Exception as exc:
        print(f"[DataSaver] WARNING: could not stash END_RUN payload: {exc}")
        return ""


def clear_end_run_payload(stash_path: str) -> None:
    """Delete a stashed payload after its save succeeded.  Never raises."""
    if not stash_path:
        return
    try:
        os.remove(stash_path)
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"[DataSaver] WARNING: could not remove stashed payload {stash_path}: {exc}")


def list_pending_saves() -> list:
    """Return the paths of all stashed END_RUN payloads, oldest run first."""
    try:
        d = pending_save_dir()
        names = [n for n in os.listdir(d) if n.endswith("_endrun.pkl")]
    except Exception:
        return []
    return [os.path.join(d, n) for n in sorted(names)]


def retry_pending_save(stash_path: str, data_saver=None) -> bool:
    """Re-run the end-of-run save for a stashed payload.

    Use after a save failed (e.g. the data drive dropped out) once the drive
    is back.  Removes the stash on success.  Returns True if the save
    completed.
    """
    with open(stash_path, "rb") as fh:
        stashed = pickle.load(fh)

    filepath = stashed["filepath"]
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Data file for run {stashed['run_id']} is gone: {filepath}"
        )

    if data_saver is None:
        data_saver = DataSaver(data_dir=os.getenv("data") or "")

    data_saver.save_data_from_payload(
        stashed["payload"], filepath,
        shot_timestamps=stashed.get("shot_timestamps") or None,
        incomplete=stashed.get("incomplete") or None,
    )
    clear_end_run_payload(stash_path)
    print(f"[DataSaver] Pending save for run {stashed['run_id']} completed.")
    return True