"""Settings › General › Show tooltips (#594): hover tips on or off.

One event filter on the QApplication drops tooltip events while tips are
off, so no ``setToolTip(...)`` needs to change: it covers every widget,
item view, menu, dialog and pyqtgraph plot. A tip that carries
information shown nowhere else (e.g. the whole of a value shortened to
fit, or why a transform wasn't applied) is marked with
:func:`always_show` and is shown either way.
"""
from __future__ import annotations

from PyQt6 import QtCore, QtWidgets

ALWAYS = "nm_always_tip"  # the widget property always_show sets


def always_show(widget: QtWidgets.QWidget) -> None:
    """Show *widget*'s tip (and its children's) even with tips off."""
    widget.setProperty(ALWAYS, True)


class _ToolTipFilter(QtCore.QObject):
    """Drops QEvent.ToolTip unless tips are on or the widget is marked."""

    def __init__(self, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self.shown = True

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802 (Qt)
        if self.shown or event.type() != QtCore.QEvent.Type.ToolTip:
            return False
        widget = obj if isinstance(obj, QtWidgets.QWidget) else None
        while widget is not None:  # e.g. an item view's viewport: the view
            if widget.property(ALWAYS):
                return False
            widget = widget.parentWidget()
        QtWidgets.QToolTip.hideText()
        return True  # not shown


def _filter() -> _ToolTipFilter | None:
    """The application's filter, installed the first time it's needed."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        return None
    found = app.findChild(_ToolTipFilter)
    if found is None:
        found = _ToolTipFilter(app)  # lives as long as the application
        app.installEventFilter(found)
    return found


def set_shown(on: bool) -> None:
    """Show hover tips (True) or only those marked :func:`always_show`."""
    found = _filter()
    if found is not None:
        found.shown = bool(on)


def shown() -> bool:
    """True when hover tips are shown."""
    found = _filter()
    return True if found is None else found.shown


__all__ = ["ALWAYS", "always_show", "set_shown", "shown"]
