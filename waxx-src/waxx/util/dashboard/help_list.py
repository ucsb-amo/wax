"""One list of every "What is this?" text, read from the source files.

For proofreading only: the texts live beside the things they explain (see
``whats_this.py``); change them there and make the list again::

    python -m waxx.util.dashboard.help_list <folder> [<folder> ...] > help_texts.md

Reads the files without importing them, so it needs no Qt and no lab.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Entry:
    file: str
    line: int
    title: str
    text: str
    colors: str = ""


def _const(node) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _entry(node: ast.AST, file: str) -> "Entry | None":
    if isinstance(node, ast.Assign):                    # HELP = "..." on a framework panel
        name = getattr(node.targets[0], "id", "")
        text = _const(node.value)
        return Entry(file, node.lineno, "(panel)", text) if name == "HELP" and text else None
    if not isinstance(node, ast.Call):
        return None
    called = getattr(node.func, "id", getattr(node.func, "attr", ""))
    kw = {k.arg: _const(k.value) for k in node.keywords if k.arg}
    if called == "set_help" and len(node.args) > 1:
        text = _const(node.args[1])
    elif called == "HelpText" and node.args:
        text = _const(node.args[0])
    else:                                               # a spec: ServerSpec(help=...), ...
        text = kw.get("help", "")
        if called in ("add_argument", "add_parser"):   # a command line's own help
            return None
        kw = {"title": kw.get("label", "") or (_const(node.args[0]) if node.args else ""),
              "colors": kw.get("help_colors", "")}
    return Entry(file, node.lineno, kw.get("title", ""), text, kw.get("colors", "")) if text else None


def collect(folders: Iterable[Path]) -> list[Entry]:
    out: list[Entry] = []
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.py")):
            source = path.read_text(encoding="utf-8-sig", errors="replace")
            if "help" not in source.lower():
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            name = path.relative_to(folder).as_posix()
            found = [e for e in (_entry(n, name) for n in ast.walk(tree)) if e is not None]
            out += sorted(found, key=lambda e: e.line)
    return out


def as_markdown(entries: Iterable[Entry]) -> str:
    lines = ["# \"What is this?\" texts", "",
             "Made from the code by `waxx.util.dashboard.help_list`. Edit the code, not this list.", ""]
    file = None
    for e in entries:
        if e.file != file:
            file = e.file
            lines += [f"## {file}", ""]
        lines.append(f"- **{e.title}** (line {e.line}): {e.text}"
                     + (f" *Colors:* {e.colors}" if e.colors else ""))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(as_markdown(collect(Path(a) for a in (sys.argv[1:] or ["."]))))
