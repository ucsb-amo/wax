"""Small Qt habits for GUIs that run for days (the dashboards).

* :func:`set_style_if_changed` -- ``setStyleSheet`` re-parses the sheet and
  re-polishes the widget (and its children) on every call, even with the
  same string; refresh paths that run every second should only restyle on a
  change.
* :func:`delete_later` -- a ``QMenu(self)`` / ``QMessageBox(self)`` built per
  right-click or per confirm is parented to a long-lived widget and lives as
  long as it does unless deleted; call this once its result has been read
  (deletion is deferred to the event loop, so reading it afterwards in the
  same function is safe).  Objects without ``deleteLater`` (test stand-ins)
  are left alone.
* :func:`wheel_needs_focus` -- a spin box changes its value on any wheel event
  over it, focused or not; on a value that reaches hardware that is an
  accident.  After this call the wheel works only once the box was clicked.
"""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, Qt

from waxx.util.dashboard.restyle import set_style


def set_style_if_changed(widget, css: str) -> bool:
    """``widget.setStyleSheet(css)`` unless it already has exactly ``css``.
    Returns True when it restyled. (The dashboard's ``restyle.set_style``.)"""
    return set_style(widget, css)


def delete_later(obj) -> None:
    """``obj.deleteLater()`` if it has one."""
    fn = getattr(obj, "deleteLater", None)
    if fn is not None:
        try:
            fn()
        except RuntimeError:          # already deleted
            pass


class _WheelGuard(QObject):
    """Wheel events reach a spinbox/combo only while it has focus; otherwise
    they go to the scroll area.  Scrolling a page never edits a value."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            event.ignore()
            return True
        return False


_WHEEL_GUARD = None


def wheel_guard() -> _WheelGuard:
    """The one event filter all guarded widgets share."""
    global _WHEEL_GUARD
    if _WHEEL_GUARD is None:
        _WHEEL_GUARD = _WheelGuard()
    return _WHEEL_GUARD


def wheel_needs_focus(widget) -> None:
    """Ignore the wheel over *widget* until it was clicked (or tabbed to)."""
    widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)     # the default lets the wheel take focus
    widget.installEventFilter(wheel_guard())


__all__ = ["delete_later", "set_style_if_changed", "wheel_guard", "wheel_needs_focus"]
