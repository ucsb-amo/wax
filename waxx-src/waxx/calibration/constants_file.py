"""Edit module-level constants in a calibration source file (``name = literal``).

``waxx.calibration.writeback`` writes ``self.<key> = ...`` lines of a params class. This module is for
the constants of ``@portable`` conversion functions, which are plain module-level assignments. The
caller decides whether a result may be written (flags, vetoes); this module only edits the file.

Each edit keeps the old line as a comment and puts the new line below it. It is made under the
file's lock, checked by parsing the new text, replaced in one step, and read back; if the file does not
read back as written, the original bytes are restored.
"""

from __future__ import annotations

import ast
import re

from ._lock import file_lock, replace_bytes
from .precision import NUM_RE


def read_literals(text, names, *, literal=NUM_RE, shown="<number>") -> dict:
    """{name: (line index, literal text)} for the one active assignment of each name.
    ``literal``: regex of the literal. Raises ValueError when a name does not have exactly one."""
    lines = text.splitlines()
    out = {}
    for name in names:
        pat = re.compile(rf"^{name}\s*=\s*(?P<lit>{literal})\s*(?:#.*)?$")
        hits = [(i, m.group("lit")) for i, ln in enumerate(lines) if (m := pat.match(ln))]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} active '{name} = {shown}' lines (need exactly one)")
        out[name] = hits[0]
    return out


def module_values(text, names) -> dict:
    """The value each constant ends up with when the module runs (last module-level assignment)."""
    vals = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            vals[node.targets[0].id] = ast.literal_eval(node.value)
    return vals


def write_constants(path, names, new_lines, *, read=None, check=None, dry_run=False) -> dict:
    """Write new values. Returns {written, file, old_lines, new_lines, reason} (and the new ``text`` on a dry run).

    ``new_lines(found)`` gets the ``read_literals`` result and returns {name: (literal text, comment)}.
    ``read(text)`` replaces ``read_literals(text, names)``. ``check(values)`` gets the parsed new values
    and returns a reason to refuse, or None; every literal is also checked against the parsed file.
    """
    rep = {"written": False, "file": str(path), "old_lines": [], "new_lines": [], "reason": ""}
    with file_lock(path):
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        eol = "\r\n" if "\r\n" in text else "\n"
        lines = text.split(eol)
        try:
            found = read(text) if read is not None else read_literals(text, names)
        except ValueError as e:
            rep["reason"] = str(e)
            return rep
        new = new_lines(found)
        # bottom-up, so an insert does not move the lines above it
        for name, (idx, _) in sorted(found.items(), key=lambda kv: -kv[1][0]):
            lit, comment = new[name]
            old_line, new_line = lines[idx], f"{name} = {lit} {comment}"
            lines[idx] = "# " + old_line
            lines.insert(idx + 1, new_line)
            rep["old_lines"].insert(0, old_line)
            rep["new_lines"].insert(0, new_line)
        new_text = eol.join(lines)
        got = module_values(new_text, names)
        for name, (lit, _) in new.items():
            if got.get(name) != ast.literal_eval(lit):
                rep["reason"] = f"verification failed: {name} would be {got.get(name)!r}, not {lit}"
                return rep
        reason = check(got) if check is not None else None
        if reason:
            rep["reason"] = reason
            return rep
        if dry_run:
            rep["reason"] = "dry run"
            rep["text"] = new_text
            return rep
        new_raw = new_text.encode("utf-8")
        replace_bytes(path, new_raw)
        if path.read_bytes() != new_raw:
            replace_bytes(path, raw)
            rep["reason"] = "the file did not read back as written; original restored"
            return rep
    rep["written"] = True
    return rep
