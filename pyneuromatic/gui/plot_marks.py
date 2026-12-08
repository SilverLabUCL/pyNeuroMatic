"""A tool's measurements drawn over the current trace (#463).

A tool tab reports what to draw for the trace shown
(:meth:`ToolTabWidget.plot_marks`), e.g. the level Stats measured across its
window, or the point where it found the max. The Plot shows only the marks
of the tool chosen in the tool rail, and draws them again when the trace or
the tool's settings change. Drawing them never writes a command or changes
data: it's a preview of what Run would measure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PyQt6 import QtCore

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover - optional GUI dependency
    pg = None


@dataclass
class PlotMark:
    """A line through *x*, *y* ("line"), or markers at them ("points"); or
    "residuals": drawn in a pane above the trace (its own y axis, a zero
    line), e.g. a fit's data − fit (#589)."""

    kind: str
    x: list[float]
    y: list[float]
    color: str
    dashed: bool = False
    label: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("line", "points", "residuals"):
            raise ValueError(
                f"kind must be 'line', 'points' or 'residuals', not {self.kind!r}")


class MarkOverlay(QtCore.QObject):
    """Draws a tool's marks over a pyqtgraph plot; residuals marks in
    *residuals_widget* (a plot above it), shown while the tool's
    ``residuals_pane()`` is True, with residuals to draw or not: it stays put
    as traces with and without fits are stepped through."""

    def __init__(self, plot_widget: Any, parent: QtCore.QObject | None = None,
                 residuals_widget: Any = None) -> None:
        super().__init__(parent)
        self._plot_widget = plot_widget
        self._residuals_widget = residuals_widget
        self.residuals: list[PlotMark] = []  # drawn in the residuals pane (#589)
        self._source: Any = None
        self._data: Any = None
        self._visible = True
        self.items: list[Any] = []  # the plot items drawn
        self.marks: list[PlotMark] = []  # what they show

    @property
    def visible(self) -> bool:
        return self._visible

    def set_visible(self, visible: bool) -> None:
        self._visible = visible
        self.redraw()

    def set_source(self, tool: Any) -> None:
        """Show the marks of *tool* (a tool tab), or none."""
        if tool is self._source:
            return
        if self._source is not None:
            self._source.marks_changed.disconnect(self.redraw)
        self._source = tool
        if tool is not None:
            tool.marks_changed.connect(self.redraw)
        self.redraw()

    def set_data(self, data: Any) -> None:
        """The trace shown (as plotted: transformed, if the channel is)."""
        self._data = data

    def redraw(self) -> None:
        for item in self.items:
            if item.scene() is not None:
                self._plot_widget.removeItem(item)
        self.items, self.marks = [], []
        marks: list[PlotMark] = []
        if not (self._plot_widget is None or pg is None or not self._visible
                or self._source is None or self._data is None):
            try:
                marks = list(self._source.plot_marks(self._data))
            except Exception:  # a preview: a measurement that fails shows nothing
                marks = []
        pane = False
        if self._visible and self._source is not None:
            try:
                pane = bool(getattr(self._source, "residuals_pane", lambda: False)())
            except Exception:
                pane = False
        self._draw_residuals([m for m in marks if m.kind == "residuals"], pane)
        for mark in (m for m in marks if m.kind != "residuals"):
            # A solid level stands out over a noisy trace; a dashed one is a guide
            pen = pg.mkPen(mark.color, width=1.5 if mark.dashed else 2.5,
                           style=QtCore.Qt.PenStyle.DashLine if mark.dashed
                           else QtCore.Qt.PenStyle.SolidLine)
            if mark.kind == "points":
                item = pg.PlotDataItem(mark.x, mark.y, pen=None, symbol="o", symbolSize=9,
                                       symbolPen=pg.mkPen(mark.color, width=1.5),
                                       symbolBrush=None)
            else:
                item = pg.PlotDataItem(mark.x, mark.y, pen=pen)
            item.setZValue(10)  # over the traces
            self._plot_widget.addItem(item, ignoreBounds=True)
            self.items.append(item)
            self.marks.append(mark)

    def _draw_residuals(self, marks: list[PlotMark], pane: bool = True) -> None:
        """The residuals pane (#589), shown while *pane*: *marks* as points
        with a dashed zero line, its y axis symmetric around 0; just the
        zero line with none."""
        widget = self._residuals_widget
        self.residuals = marks if pane else []
        if widget is None or pg is None:
            return
        widget.clear()
        if not pane:
            widget.hide()
            self._align_axes(False)
            return
        peak = 0.0
        for mark in marks:
            widget.addItem(pg.PlotDataItem(
                mark.x, mark.y, pen=pg.mkPen(mark.color, width=1),
                symbol="o", symbolSize=3, symbolPen=None,
                symbolBrush=pg.mkBrush(mark.color), connect="finite"))
            finite = [abs(v) for v in mark.y if v == v and abs(v) != float("inf")]
            peak = max([peak, *finite])
        zero = pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(
            "#888888", width=1, style=QtCore.Qt.PenStyle.DashLine))
        widget.addItem(zero, ignoreBounds=True)
        peak = peak or 1.0
        widget.setYRange(-peak, peak, padding=0.1)
        widget.show()
        self._align_axes(True)

    def _align_axes(self, on: bool) -> None:
        """The two plots' left axes the same width, so their x line up."""
        if self._residuals_widget is None:
            return
        width = None
        if on:
            width = max(self._plot_widget.getAxis("left").width(),
                        self._residuals_widget.getAxis("left").width(), 50)
        for plot in (self._plot_widget, self._residuals_widget):
            plot.getAxis("left").setWidth(width)


__all__ = ["MarkOverlay", "PlotMark"]
