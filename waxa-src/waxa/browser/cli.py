"""Read-only command-line search over taken runs, built on the data browser's index.

The Qt data browser (``waxa.browser``) keeps a summary of every completed run
in ``<data>/.waxa_browser_cache.json``: run id, date, experiment name, scan
variables with their ranges, repeats, data-container keys, lite copy, and the
tags and comment set in the browser.  This CLI searches that index without a
GUI, so a terminal or a Claude session can find runs in about a second.

It writes no file anywhere: the index is read through a subclass of
``MetadataCache`` whose ``save`` does nothing, HDF5 files are opened with
mode "r", and output goes to stdout only.

Usage (from ``code/``)::

    python -m waxa.browser.cli find --expt rabi --since 2026-12-01
    python -m waxa.browser.cli find --xvar t_raman --data apd --last 20
    python -m waxa.browser.cli find 104580-104589
    python -m waxa.browser.cli find --expt ramsey --param "t_ramsey>1e-3"
    python -m waxa.browser.cli show 104589 --params "raman|t_tof"
    python -m waxa.browser.cli count --by expt --since 2026-11-01
    python -m waxa.browser.cli info

Runs taken after the browser last scanned are not in the index; ``--scan``
reads the date folders in the ``--since/--until`` range (default: the last 3
days) with the browser's own ``RunScanner`` and merges them in, without
saving.
"""

from __future__ import annotations

import os

# This process only reads, so it never needs HDF5 file locks, and a held lock
# can block liveOD from opening the run it is writing.  HDF5 1.14 reads this at
# every file open, so it covers opens made through code imported before this
# line too; the explicit locking=False on each open is the primary guarantee.
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import argparse
import json
import re
import sys
import threading
from datetime import date, datetime, timedelta

import h5py
import numpy as np

from .cache import MetadataCache
from .run_summary import RunSummary
from .scanner import (
    RunScanner,
    _build_value_record,
    _scan_hdf5_files,
    find_nearest_run_date_and_id,
)

DRIVE_TIMEOUT_S = 8.0
PARAM_OPEN_LIMIT = 400  # --param opens one file per candidate; refuse more without --force


# ---------------------------------------------------------------------------
# Index access (read-only)
# ---------------------------------------------------------------------------


class ReadOnlyMetadataCache(MetadataCache):
    """The browser's MetadataCache, loaded from ``cache_path`` and never saved."""

    def __init__(self, data_dir: str, cache_path: str | None = None):
        self._override_path = cache_path
        super().__init__(data_dir)

    def _load(self):
        if self._override_path:
            self.cache_path = self._override_path
        super()._load()

    def save(self):  # never write the shared index
        self._dirty = False

    def save_if_dirty(self, min_interval_s=None):
        self._dirty = False

    def summaries(self) -> list[RunSummary]:
        with self._lock:
            entries = list(self._entries.values())
        out = []
        for entry in entries:
            payload = entry.get("summary") if isinstance(entry, dict) else None
            if not isinstance(payload, dict):
                continue
            try:
                out.append(RunSummary.from_cache_dict(payload))
            except Exception:
                continue
        return out


def _bounded(fn, timeout_s: float):
    """Run fn() in a daemon thread; return (ok, value).  A hung share returns (False, None)."""
    box = {}

    def target():
        try:
            box["value"] = fn()
        except Exception as exc:  # pragma: no cover - reported to the user
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        return False, None
    if "error" in box:
        raise box["error"]
    return True, box.get("value")


def resolve_data_dir(arg: str | None) -> str:
    data_dir = arg or os.getenv("data")
    if not data_dir:
        sys.exit("No data directory: set the 'data' environment variable or pass --data-dir.")
    ok, exists = _bounded(lambda: os.path.isdir(data_dir), DRIVE_TIMEOUT_S)
    if not ok:
        sys.exit(f"Data directory {data_dir} did not answer within {DRIVE_TIMEOUT_S:.0f} s (share down?). Stopping.")
    if not exists:
        sys.exit(f"Data directory {data_dir} does not exist or is not mounted.")
    return data_dir


def load_index(data_dir: str) -> tuple[ReadOnlyMetadataCache, dict]:
    """Load the browser index read-only (MetadataCache._load opens it with mode "r")."""
    remote = os.path.join(data_dir, MetadataCache.FILENAME)
    info = {"index_path": remote}
    ok, st = _bounded(lambda: os.stat(remote) if os.path.isfile(remote) else None, DRIVE_TIMEOUT_S)
    if not ok:
        sys.exit(f"Index {remote} did not answer within {DRIVE_TIMEOUT_S:.0f} s. Stopping.")
    if st is None:
        print(f"warning: no browser index at {remote}; only --scan and run-id lookups will find runs.", file=sys.stderr)
        return ReadOnlyMetadataCache(data_dir, cache_path=os.devnull), info
    info["index_mtime"] = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")

    return ReadOnlyMetadataCache(data_dir, cache_path=remote), info


def scan_range(data_dir: str, cache: ReadOnlyMetadataCache, since: date, until: date) -> list[RunSummary]:
    """The browser's RunScanner over [since, until]: cached summaries plus a read of uncached files."""
    scanner = RunScanner(data_dir, since, until, cache=cache)
    return list(scanner.scan())


def lookup_run_ids(data_dir: str, cache: ReadOnlyMetadataCache, run_ids: list[int]) -> list[RunSummary]:
    """Summaries for run ids missing from the index, found by the browser's folder binary search."""
    found = []
    by_date: dict[date, set[int]] = {}
    for rid in run_ids:
        # The nearest id's folder is the one to list even when the folder
        # index (possibly stale) says the id is absent.
        _best, folder_date = find_nearest_run_date_and_id(data_dir, rid, cache=cache)
        if folder_date is not None:
            by_date.setdefault(folder_date, set()).add(rid)
    for folder_date, wanted in by_date.items():
        scanner = RunScanner(data_dir, folder_date, folder_date, cache=cache)
        folder = os.path.join(data_dir, folder_date.isoformat())
        for rid, path, _ in _scan_hdf5_files(folder, with_stat=False):
            if rid in wanted:
                summary, _status = scanner._read_summary_status(path)
                if summary is not None:
                    found.append(summary)
    return found


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def parse_run_ids(tokens: list[str]) -> list[int]:
    ids: list[int] = []
    for token in tokens:
        for part in token.split(","):
            part = part.strip()
            if not part:
                continue
            m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
            if m:
                lo, hi = int(m.group(1)), int(m.group(2))
                if hi < lo:  # 96468-71 shorthand
                    hi = int(m.group(1)[: len(m.group(1)) - len(m.group(2))] + m.group(2))
                ids.extend(range(lo, hi + 1))
            elif part.isdigit():
                ids.append(int(part))
            else:
                sys.exit(f"Not a run id or range: {part!r}")
    return ids


def parse_date(text: str | None) -> date | None:
    if not text:
        return None
    text = text.strip().lower()
    if text == "today":
        return date.today()
    if text == "yesterday":
        return date.today() - timedelta(days=1)
    m = re.fullmatch(r"(\d+)d", text)
    if m:
        return date.today() - timedelta(days=int(m.group(1)))
    for fmt in ("%Y-%m-%d", "%Y-%m"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    sys.exit(f"Bad date {text!r}: use YYYY-MM-DD, YYYY-MM, today, yesterday or Nd (N days ago).")


def _summary_date(s: RunSummary) -> date | None:
    try:
        return datetime.strptime(s.run_date_str[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


PARAM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(==|=|!=|<=|>=|<|>|~)?\s*(.*?)\s*$")


def _param_matches(values: np.ndarray, op: str | None, rhs: str) -> bool:
    if op is None:
        return True
    flat = np.asarray(values).reshape(-1)
    if op == "~":
        return any(re.search(rhs, str(v.decode() if isinstance(v, bytes) else v), re.I) for v in flat)
    try:
        target = float(rhs)
        nums = flat.astype(float)
    except (TypeError, ValueError):
        text = [str(v.decode() if isinstance(v, bytes) else v) for v in flat]
        if op in ("=", "=="):
            return rhs in text
        if op == "!=":
            return rhs not in text
        return False
    tol = 1e-9 * max(1.0, abs(target))
    if op in ("=", "=="):
        return bool(np.any(np.abs(nums - target) <= tol))
    if op == "!=":
        return bool(np.all(np.abs(nums - target) > tol))
    return bool(np.any({"<": nums < target, ">": nums > target, "<=": nums <= target, ">=": nums >= target}[op]))


def filter_params(summaries: list[RunSummary], specs: list[str], force: bool) -> list[RunSummary]:
    parsed = []
    for spec in specs:
        m = PARAM_RE.match(spec)
        if not m:
            sys.exit(f"Bad --param {spec!r}: use NAME, NAME=VAL, NAME>VAL, NAME<VAL, NAME!=VAL or NAME~REGEX.")
        parsed.append((m.group(1), m.group(2), m.group(3)))
    if len(summaries) > PARAM_OPEN_LIMIT and not force:
        sys.exit(
            f"--param would open {len(summaries)} files on the share (limit {PARAM_OPEN_LIMIT}). "
            "Narrow with --expt/--since/--xvar first, or pass --force."
        )
    kept = []
    for s in summaries:
        try:
            with h5py.File(s.filepath, "r", locking=False) as f:
                params = f["params"] if "params" in f else {}
                ok = True
                for name, op, rhs in parsed:
                    if name not in params:
                        ok = False
                        break
                    if not _param_matches(params[name][()], op, rhs):
                        ok = False
                        break
        except OSError:
            continue
        if ok:
            kept.append(s)
    return kept


def apply_filters(summaries: list[RunSummary], args) -> list[RunSummary]:
    ids = set(parse_run_ids(args.runs)) if args.runs else None
    since, until = parse_date(args.since), parse_date(args.until)
    flags = re.I
    expt = re.compile(args.expt, flags) if args.expt else None
    xvar = re.compile(args.xvar, flags) if args.xvar else None
    tag = re.compile(args.tag, flags) if args.tag else None
    comment = re.compile(args.comment, flags) if args.comment else None
    data_key = re.compile(args.data, flags) if args.data else None

    out = []
    for s in summaries:
        if ids is not None and s.run_id not in ids:
            continue
        d = _summary_date(s)
        if since and (d is None or d < since):
            continue
        if until and (d is None or d > until):
            continue
        if expt and not (expt.search(s.experiment_name) or expt.search(s.experiment_filepath)):
            continue
        if xvar and not any(xvar.search(name) for name in s.xvarnames):
            continue
        if args.nvars is not None and len([n for n in s.xvarnames if str(n).strip()]) != args.nvars:
            continue
        if tag and not any(tag.search(t) for t in s.tags):
            continue
        if comment and not comment.search(s.comment or ""):
            continue
        if data_key and not any(data_key.search(k) for k in s.data_container_keys):
            continue
        if args.scope and not s.has_scope_data:
            continue
        if args.lite and not s.has_lite:
            continue
        if args.min_shots and _n_shots(s) < args.min_shots:
            continue
        out.append(s)
    return out


def _n_shots(s: RunSummary) -> int:
    n = 1
    for dim in s.xvardims:
        n *= int(dim)
    return n


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _xvar_text(s: RunSummary) -> str:
    if not s.xvarnames:
        return "-"
    details = {d.get("name"): d for d in s.xvar_details}
    parts = []
    for name, dim in zip(s.xvarnames, s.xvardims):
        d = details.get(name)
        if d and d.get("min") not in (None, "NA"):
            unit = f" {d['unit']}" if d.get("unit") else ""
            rng = d["min"] if d["min"] == d["max"] else f"{d['min']}..{d['max']}"
            parts.append(f"{name}[{dim}] {rng}{unit}")
        else:
            parts.append(f"{name}[{dim}]")
    return "; ".join(parts)


def print_table(summaries: list[RunSummary], wide: bool):
    if not summaries:
        print("no runs match")
        return
    expt_w = min(32, max(10, max(len(s.experiment_name) for s in summaries)))
    print(f"{'run':>7}  {'when':<16}  {'experiment':<{expt_w}}  {'rep':>3}  {'fl':<2}  scan")
    for s in summaries:
        flags = ("L" if s.has_lite else "") + ("S" if s.has_scope_data else "")
        name = s.experiment_name if len(s.experiment_name) <= expt_w else s.experiment_name[: expt_w - 1] + "~"
        when = (s.run_datetime_str or s.run_date_str).replace("_", " ")
        when = when[:10] + " " + when[11:16].replace("-", ":") if len(when) >= 16 else when
        line = f"{s.run_id:>7}  {when:<16}  {name:<{expt_w}}  {s.n_repeats:>3}  {flags:<2}  {_xvar_text(s)}"
        extra = []
        if s.tags:
            extra.append("tags=" + ",".join(s.tags))
        if s.comment:
            extra.append("comment=" + s.comment.replace("\n", " ")[: (200 if wide else 60)])
        if wide:
            extra.append("data=" + ",".join(s.data_container_keys))
        if extra:
            line += "  | " + "  ".join(extra)
        print(line)
    print(f"({len(summaries)} run(s); fl: L = lite copy, S = scope traces)")


def _json_rows(summaries: list[RunSummary]) -> str:
    return json.dumps([s.to_cache_dict() for s in summaries], indent=1)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _collect(args, data_dir) -> tuple[list[RunSummary], dict]:
    cache, info = load_index(data_dir)
    by_path = {s.filepath: s for s in cache.summaries()}
    if args.scan:
        since = parse_date(args.since) or (date.today() - timedelta(days=2))
        until = parse_date(args.until) or date.today()
        for s in scan_range(data_dir, cache, since, until):
            by_path[s.filepath] = s
    summaries = list(by_path.values())
    if getattr(args, "runs", None):
        wanted = set(parse_run_ids(args.runs))
        missing = sorted(wanted - {s.run_id for s in summaries})
        if missing and len(missing) <= 200:
            summaries.extend(lookup_run_ids(data_dir, cache, missing))
    return summaries, info


def cmd_find(args):
    data_dir = resolve_data_dir(args.data_dir)
    summaries, _ = _collect(args, data_dir)
    rows = apply_filters(summaries, args)
    rows.sort(key=lambda s: s.run_id, reverse=not args.oldest_first)
    if args.param:
        # cheap filters first, then open only what is left, newest first
        if not args.all:
            rows = rows[: max(args.last * 20, args.last)]
        rows = filter_params(rows, args.param, args.force)
    if not args.all:
        rows = rows[: args.last]
    if args.json:
        print(_json_rows(rows))
    elif args.paths:
        for s in rows:
            print(s.filepath)
    elif args.ids:
        print(" ".join(str(s.run_id) for s in rows))
    else:
        print_table(rows, args.wide)


def cmd_count(args):
    data_dir = resolve_data_dir(args.data_dir)
    summaries, _ = _collect(args, data_dir)
    rows = apply_filters(summaries, args)
    groups: dict[str, list[RunSummary]] = {}
    for s in rows:
        if args.by == "expt":
            keys = [s.experiment_name or "?"]
        elif args.by == "xvar":
            keys = [n for n in s.xvarnames if str(n).strip()] or ["(no scan)"]
        elif args.by == "date":
            keys = [s.run_date_str[:10]]
        elif args.by == "month":
            keys = [s.run_date_str[:7]]
        else:
            keys = s.tags or ["(untagged)"]
        for k in keys:
            groups.setdefault(k, []).append(s)
    items = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]) if args.by not in ("date", "month") else kv[0])
    if args.json:
        print(json.dumps({k: {"n": len(v), "first": min(x.run_id for x in v), "last": max(x.run_id for x in v),
                              "first_date": min(x.run_date_str for x in v), "last_date": max(x.run_date_str for x in v)}
                          for k, v in items}, indent=1))
        return
    if not items:
        print("no runs match")
        return
    key_w = min(40, max(len(k) for k, _ in items))
    print(f"{args.by:<{key_w}}  {'runs':>6}  {'first':>7}  {'last':>7}  dates")
    for k, v in items[: (None if args.all else args.last)]:
        ids = [x.run_id for x in v]
        dates = sorted(x.run_date_str[:10] for x in v)
        span = dates[0] if dates[0] == dates[-1] else f"{dates[0]}..{dates[-1]}"
        print(f"{k[:key_w]:<{key_w}}  {len(v):>6}  {min(ids):>7}  {max(ids):>7}  {span}")
    print(f"({len(items)} group(s), {len(rows)} run(s))")


def _lite_path(data_dir: str, s: RunSummary) -> str | None:
    folder = os.path.join(data_dir, "_lite", s.run_date_str[:10])
    for _rid, path, _ in _scan_hdf5_files(folder, with_stat=False):
        if _rid == s.run_id:
            return path
    return None


def cmd_show(args):
    data_dir = resolve_data_dir(args.data_dir)
    args.scan = False
    summaries, _ = _collect(args, data_dir)
    wanted = set(parse_run_ids(args.runs))
    rows = sorted((s for s in summaries if s.run_id in wanted), key=lambda s: s.run_id)
    if not rows:
        sys.exit("run not found (not in the index, and no completed run with that id on the drive)")
    pattern = re.compile(args.params, re.I) if args.params else None
    out = []
    for s in rows:
        record = s.to_cache_dict()
        record["lite_path"] = _lite_path(data_dir, s) if s.has_lite else None
        groups = {}
        attrs = {}
        if not args.no_file:
            with h5py.File(s.filepath, "r", locking=False) as f:
                for key in ("expt_class", "run_datetime_str", "xvarnames"):
                    if key in f.attrs:
                        v = f.attrs[key]
                        attrs[key] = v.decode() if isinstance(v, bytes) else (v.tolist() if hasattr(v, "tolist") else v)
                for group in args.groups:
                    if group not in f:
                        continue
                    recs = []
                    for key in sorted(f[group].keys()):
                        item = f[group][key]
                        if not isinstance(item, h5py.Dataset):
                            recs.append({"name": key, "shape": "-", "dtype": "group", "preview": f"group: {', '.join(sorted(item.keys()))}"})
                            continue
                        if pattern and not pattern.search(key):
                            continue
                        if key in ("images", "scope_data"):
                            shape = str(tuple(item.shape))
                            recs.append({"name": key, "shape": shape, "dtype": str(item.dtype), "preview": "(not read)"})
                            continue
                        recs.append(_build_value_record(group, key, item))
                    groups[group] = recs
        record["attrs"] = attrs
        record["groups"] = groups
        out.append(record)
    if args.json:
        print(json.dumps(out, indent=1, default=str))
        return
    for r in out:
        print(f"run {r['run_id']}  {r['experiment_name']}  {r['run_datetime_str']}")
        print(f"  file        {r['filepath']}")
        if r["lite_path"]:
            print(f"  lite        {r['lite_path']}")
        print(f"  experiment  {r['experiment_filepath']}")
        print(f"  repeats     {r['n_repeats']}   scope {'yes' if r['has_scope_data'] else 'no'}")
        for d in r["xvar_details"]:
            unit = f" ({d['unit']})" if d.get("unit") else ""
            print(f"  xvar        {d['name']}{unit}  n={d['n']}  {d['min']}..{d['max']}  [{d['preview']}]")
        if r["tags"] or r["comment"]:
            print(f"  tags        {', '.join(r['tags'])}   comment: {r['comment']}")
        print(f"  data keys   {', '.join(r['data_container_keys'])}")
        print(f"  load with   atomdata({r['run_id']}, roi_id='auto', lite={'True' if r['lite_path'] else 'False'})")
        for group, recs in r["groups"].items():
            label = f"{group} matching /{args.params}/" if args.params else group
            print(f"  -- {label} ({len(recs)}) --")
            w = min(36, max((len(x['name']) for x in recs), default=4))
            for x in recs:
                print(f"    {x['name']:<{w}}  {x.get('shape', ''):<10}  {' '.join(str(x['preview']).split())}")
        print()


def cmd_info(args):
    data_dir = resolve_data_dir(args.data_dir)
    cache, info = load_index(data_dir)
    rows = cache.summaries()
    print(f"data dir      {data_dir}")
    print(f"index         {info['index_path']}  (written {info.get('index_mtime', '?')})")
    if rows:
        ids = [s.run_id for s in rows]
        dates = sorted(s.run_date_str[:10] for s in rows)
        print(f"runs indexed  {len(rows)}  (ids {min(ids)}..{max(ids)}, {dates[0]} .. {dates[-1]})")
    folders = cache.folder_index()
    if folders:
        last = max(folders)
        print(f"newest folder in index {last}: ids {folders[last][0]}..{folders[last][1]} ({folders[last][2]} files)")
    print("runs newer than the index: add --scan (reads the last 3 days, or --since/--until).")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _add_common(p):
    p.add_argument("--data-dir", help="run data root (default: the 'data' environment variable)")
    p.add_argument("--json", action="store_true", help="JSON output")


def _add_filters(p, runs_positional=True):
    if runs_positional:
        p.add_argument("runs", nargs="*", help="run ids: 104589, 104580-104589, 96468-71, or comma lists")
    p.add_argument("-e", "--expt", help="regex on experiment name or file path (case-insensitive)")
    p.add_argument("-x", "--xvar", help="regex matching any scan variable name")
    p.add_argument("--nvars", type=int, help="exact number of scan axes")
    p.add_argument("--since", help="YYYY-MM-DD, YYYY-MM, today, yesterday, or Nd")
    p.add_argument("--until", help="same forms as --since (inclusive)")
    p.add_argument("--tag", help="regex on browser tags")
    p.add_argument("--comment", help="regex on the browser comment")
    p.add_argument("--data", help="regex: run has a matching data container key (apd, b, i_outer_imaging, ...)")
    p.add_argument("--scope", action="store_true", help="only runs with scope traces")
    p.add_argument("--lite", action="store_true", help="only runs with a lite copy")
    p.add_argument("--min-shots", type=int, help="product of the scan dims at least this")
    p.add_argument("--scan", action="store_true",
                   help="also read runs missing from the index in --since..--until (default last 3 days)")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m waxa.browser.cli",
        description="Read-only search of taken runs through the data browser's index.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("find", help="list runs matching filters (newest first)")
    _add_common(p)
    _add_filters(p)
    p.add_argument("-p", "--param", action="append", default=[],
                   help="filter on params/<NAME>: NAME, NAME=VAL, NAME>VAL, NAME<VAL, NAME!=VAL, NAME~REGEX "
                        "(opens each candidate file; repeatable)")
    p.add_argument("--force", action="store_true", help=f"allow --param to open more than {PARAM_OPEN_LIMIT} files")
    p.add_argument("-n", "--last", type=int, default=50, help="show at most this many (default 50)")
    p.add_argument("--all", action="store_true", help="no row limit")
    p.add_argument("--oldest-first", action="store_true")
    p.add_argument("-w", "--wide", action="store_true", help="add data keys and full comments")
    p.add_argument("--paths", action="store_true", help="print file paths only")
    p.add_argument("--ids", action="store_true", help="print run ids only, space separated")
    p.set_defaults(func=cmd_find)

    p = sub.add_parser("show", help="one or more runs in detail, with params read from the file")
    _add_common(p)
    p.add_argument("runs", nargs="+", help="run ids or ranges")
    p.add_argument("--params", help="regex: only params/data keys matching this")
    p.add_argument("--groups", nargs="+", default=["params"],
                   help="HDF5 groups to list (params, camera_params, data); default params")
    p.add_argument("--no-file", action="store_true", help="index summary only, do not open the HDF5 file")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("count", help="group matching runs by experiment, xvar, date, month or tag")
    _add_common(p)
    _add_filters(p)
    p.add_argument("--by", choices=["expt", "xvar", "date", "month", "tag"], default="expt")
    p.add_argument("-n", "--last", type=int, default=60, help="show at most this many groups")
    p.add_argument("--all", action="store_true")
    p.set_defaults(func=cmd_count)

    p = sub.add_parser("info", help="where the index is and how current it is")
    _add_common(p)
    p.set_defaults(func=cmd_info)
    return parser


def main(argv=None):
    os.environ.setdefault("WAXA_READ_ONLY", "1")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
