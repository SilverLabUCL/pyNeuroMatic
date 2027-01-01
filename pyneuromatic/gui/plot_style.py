"""A trace style (#465, #467) as pyqtgraph draws it: the keys of Settings ›
Plot (``plot_trace_color``, ``plot_trace_line``...) to pens and symbols.
Shared by the Plot, Main2 and the tool plots."""
from __future__ import annotations

from PyQt6 import QtCore, QtGui

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover - optional GUI dependency
    pg = None

PEN_STYLES = {
    "solid": QtCore.Qt.PenStyle.SolidLine,
    "dash": QtCore.Qt.PenStyle.DashLine,
    "dot": QtCore.Qt.PenStyle.DotLine,
    "dash-dot": QtCore.Qt.PenStyle.DashDotLine,
}
SYMBOLS = {"circle": "o", "square": "s", "triangle": "t", "diamond": "d",
           "plus": "+", "cross": "x", "star": "star"}


def style_color(name: str, default: str) -> QtGui.QColor:
    """*name* as a colour, or *default* if it isn't one (e.g. a typo in the
    settings file)."""
    color = QtGui.QColor(name)
    return color if color.isValid() else QtGui.QColor(default)


def line_pen(color, width: float, line: str = "solid"):
    """A pen for a line *line* ("solid", "dash"...), or None for "none"."""
    if line == "none":
        return None
    return pg.mkPen(color, width=width, style=PEN_STYLES.get(line, PEN_STYLES["solid"]))


def symbol_kwargs(color, symbol: str, size: float) -> dict:
    """pyqtgraph plot() arguments for symbols *symbol* in *color*; {} for "none"."""
    if symbol == "none":
        return {}
    return {"symbol": SYMBOLS.get(symbol, "o"), "symbolSize": size,
            "symbolPen": pg.mkPen(color), "symbolBrush": pg.mkBrush(color)}


__all__ = ["PEN_STYLES", "SYMBOLS", "line_pen", "style_color", "symbol_kwargs"]
