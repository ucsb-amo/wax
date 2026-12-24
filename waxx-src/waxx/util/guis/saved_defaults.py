"""Default values from a params file, re-read when the saved file changes.

Python imports ``expt_params.py`` once per process, so a GUI that stays open
for days keeps offering the defaults it started with.  :class:`SavedDefaults`
runs the saved file again whenever it has changed and builds what the GUI
needs from the fresh params.

The imported module is left alone (nothing is reloaded or put in
``sys.modules``): the rest of the process keeps the params it has.  Only the
params file itself is re-read, not what it imports.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

_LOG = logging.getLogger(__name__)


def _reason(exc: Exception, path: str) -> str:
    """Why the file could not be used, in a few words, with the line number
    when the error is in the file itself."""
    line = None
    if isinstance(exc, SyntaxError):
        line, text = exc.lineno, exc.msg
    else:
        text = f"{type(exc).__name__}: {exc}"
        tb = exc.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == path:
                line = tb.tb_lineno
            tb = tb.tb_next
    return f"line {line}: {text}" if line else str(text)


class SavedDefaults:
    """The params class in ``path``, re-read when the saved file changes.

    ``build(params)`` turns a params instance into whatever the GUI uses; its
    result is :attr:`value`.  A file that fails to run or to build (half
    written, a typo) leaves :attr:`value` as it was and sets :attr:`error`
    until a good version is saved.
    """

    def __init__(self, path: str, module_name: str, build: Callable[[Any], Any],
                 class_name: str = "ExptParams"):
        self.path = str(path)
        self.module_name = module_name
        self.class_name = class_name
        self._build = build
        self._seen: tuple | None = None
        self.value: Any = None
        self.error = ""

    @property
    def file_name(self) -> str:
        return os.path.basename(self.path)

    def _signature(self) -> tuple:
        st = os.stat(self.path)
        return st.st_mtime_ns, st.st_size

    def check(self) -> bool:
        """Re-read the file if it changed since the last call (the first call
        always reads it).  True when :attr:`value` is new."""
        try:
            before = self._signature()
            if before == self._seen:
                return False
            with open(self.path, "rb") as f:
                source = f.read()
            if self._signature() != before:
                return False                # being written now; next call reads it
        except OSError as exc:
            # Not marked as seen: tried again on the next call.
            self.error = _reason(exc, self.path)
            return False
        self._seen = before
        try:
            # The module's real name, so that inspect finds the source file.
            namespace = {"__name__": self.module_name, "__file__": self.path}
            exec(compile(source, self.path, "exec"), namespace)
            value = self._build(namespace[self.class_name]())
        except Exception as exc:
            self.error = _reason(exc, self.path)
            _LOG.warning("%s could not be used, keeping the defaults from before: %s",
                         self.path, self.error)
            return False
        self.value = value
        self.error = ""
        return True


__all__ = ["SavedDefaults"]
