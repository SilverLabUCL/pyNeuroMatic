"""A tool's measurements drawn over the current trace (#463).

A tool tab reports what to draw for the trace shown
(:meth:`ToolTabWidget.plot_marks`), e.g. the level Stats measured across its
window, or the point where it found the max. The Plot shows only the marks
of the tool chosen in the tool rail, and draws them again when the trace or
the tool's settings change. Drawing them never writes a command or changes
data: it's a preview of what Run would measure.

Points marks with a *key* can be clicked (#602): the tool's
``mark_clicked(key, xs, add)`` is told which (e.g. Spike1's saved spikes,
to select and delete).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PyQt6 import QtCore

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover - optional GUI dependency
    pg = None


# What a tool finds on the trace (#602, #604): not saved (a preview, e.g.
# Spike1's crossings, Fit1's Fit this trace) in red; saved in its subfolder
# in green (blue is the tools' X ranges and levels)
UNSAVED_COLOR = "#dc2626"
SAVED_COLOR = "#16a34a"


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
    filled: bool = False  # points: filled (e.g. saved spikes), else hollow
    size: int = 9  # points: symbol size (pixels)
    outline: str | None = None  # points: their edge, if not *color*
    key: str = ""  # points: clickable, the tool told (mark_clicked) (#602)
    width: float | None = None  # lines: pixels, if not the default (e.g. 1: thin, #659)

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
            width = mark.width if mark.width is not None else (1.5 if mark.dashed else 2.5)
            pen = pg.mkPen(mark.color, width=width,
                           style=QtCore.Qt.PenStyle.DashLine if mark.dashed
                           else QtCore.Qt.PenStyle.SolidLine)
            if mark.kind == "points":
                item = pg.PlotDataItem(
                    mark.x, mark.y, pen=None, symbol="o", symbolSize=mark.size,
                    symbolPen=pg.mkPen(mark.outline or mark.color,
                                       width=2.0 if mark.outline else 1.5),
                    symbolBrush=pg.mkBrush(mark.color) if mark.filled else None)
                if mark.key and hasattr(self._source, "mark_clicked"):
                    item.sigPointsClicked.connect(
                        lambda _item, points, event, key=mark.key: self._clicked(
                            key, points, event))
            else:
                item = pg.PlotDataItem(mark.x, mark.y, pen=pen)
            item.setZValue(10)  # over the traces
            self._plot_widget.addItem(item, ignoreBounds=True)
            self.items.append(item)
            self.marks.append(mark)

    def _clicked(self, key: str, points, event) -> None:
        """Points of mark *key* clicked: the tool is told their x (Shift or
        Cmd/Ctrl: added to what's selected)."""
        if self._source is None:
            return
        modifiers = event.modifiers() if hasattr(event, "modifiers") else None
        add = bool(modifiers is not None and modifiers & (
            QtCore.Qt.KeyboardModifier.ShiftModifier
            | QtCore.Qt.KeyboardModifier.ControlModifier))
        event.accept()
        xs, source = [float(p.pos().x()) for p in points], self._source
        # Once pyqtgraph is done with the click: the tool redraws the marks,
        # deleting the item clicked, still in use until then (#602)
        QtCore.QTimer.singleShot(0, lambda: source.mark_clicked(key, xs, add))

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


__all__ = ["MarkOverlay", "PlotMark", "SAVED_COLOR", "UNSAVED_COLOR"]
