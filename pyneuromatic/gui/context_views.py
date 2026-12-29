"""Shared pieces of the Plot and Table context panels.

Both panels have a tab bar of channel views (A, B, ...) followed by tool views
(Stats, ...) that appear while the current folder has results from that tool.
"""
from __future__ import annotations

import math
import os
import re
import warnings
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover - optional GUI dependency
    pg = None

from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_dataseries import NMDataSeries
from pyneuromatic.gui import list_order, table_format
from pyneuromatic.gui.range_dialog import RangeDialog
from pyneuromatic.gui.transform_dialog import MARK, MARK_COLOR, steps_tooltip
from pyneuromatic.gui.selection_model import (
    epoch_scope_label,
    scoped_epoch_names,
    source_object,
)

# Tab label used for the data view when a single data array is selected
DATA_VIEW = "Data"

# A "curves" plot (#715): its curves' colour if none given, and the grey of
# the traces behind them (e.g. the data a fit fits; Main2's background)
CURVES_COLOR = "#000000"
BACKGROUND_COLOR = "#c3ced3"

# Rainbow: epochs coloured red to violet in order, in at most this many
# colours, each drawn as one line (fast for thousands of epochs)
RAINBOW_COLORS = 64


def rainbow_color(fraction: float) -> QtGui.QColor:
    """Red (0) to violet (1)."""
    return QtGui.QColor.fromHsvF(0.8 * min(max(fraction, 0.0), 1.0), 0.9, 0.85)


# A band around a trace: its spread, by the rule Stdv_ (or SEM_) + its name,
# e.g. Stdv_Avg_RecordA for Main's Avg_RecordA, Stdv_RecordA0 for RecordA0
SPREAD_KINDS = {"stdv": "Plot ± Stdv", "sem": "Plot ± SEM"}


def spread_of(folder: Any, name: str | None, kind: str) -> np.ndarray | None:
    """Array *name*'s spread in *folder* (#571): ``"stdv"``, its Stdv_
    array (or the root of its Var_ array); ``"sem"``, its SEM_ array.
    None if *folder* has none."""
    data = getattr(folder, "data", None)
    if data is None or not name:
        return None
    if kind == "sem":
        found = data.get("SEM_" + name)
        return None if found is None or found.nparray is None else np.asarray(
            found.nparray, dtype=float)
    found = data.get("Stdv_" + name)
    if found is not None and found.nparray is not None:
        return np.asarray(found.nparray, dtype=float)
    found = data.get("Var_" + name)
    if found is not None and found.nparray is not None:
        return np.sqrt(np.asarray(found.nparray, dtype=float))
    return None


class ChannelToolBar(QtWidgets.QTabBar):
    """Tab bar of channel views followed by tool views.

    Each tab carries ``(kind, name)`` with kind ``"channel"`` or ``"tool"``.
    Tabs are drawn natively (no colour of their own: a coloured tool tab
    couldn't be read when selected, #523).
    """

    view_changed = QtCore.pyqtSignal(str, str)  # kind, name
    # A tab clicked (not one the app chose), even the current one: the
    # tool's panel follows (#600)
    view_clicked = QtCore.pyqtSignal(str, str)  # kind, name

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setShape(QtWidgets.QTabBar.Shape.RoundedNorth)
        self.setUsesScrollButtons(True)
        self.setExpanding(False)
        self._channels: list[str] = []
        self._tools: list[str] = []
        # A tool's tab text, if not its name (e.g. Stats: "Stats2", the
        # results it shows, #523)
        self.tool_labels: dict[str, str] = {}
        # A tool tab selected only because there was no channel (e.g. Stats2,
        # always listed, #523): a channel is selected once there is one
        self._tool_by_default = False
        self.currentChanged.connect(self._on_current_changed)
        self.tabBarClicked.connect(self._on_clicked)
        self.hide()

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt)
        # No wider than its tabs: room for scroll buttons is only needed when
        # the tabs don't fit (macOS centres the tabs in any extra width)
        hint = super().minimumSizeHint()
        return QtCore.QSize(min(hint.width(), self.sizeHint().width()), hint.height())

    @property
    def channel_names(self) -> list[str]:
        return list(self._channels)

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def current_view(self) -> tuple[str, str] | None:
        index = self.currentIndex()
        return self.tabData(index) if index >= 0 else None

    def set_views(
        self,
        channels: list[str],
        tools: list[str],
        current_channel: str | None = None,
    ) -> None:
        """Show *channels* then *tools*, without emitting :attr:`view_changed`.

        A selected tool stays selected while it is listed; otherwise
        *current_channel* (or the first view) is selected.
        """
        previous = self.current_view()
        self.blockSignals(True)
        if channels != self._channels or tools != self._tools:
            while self.count():
                self.removeTab(0)
            for name in channels:
                self.setTabData(self.addTab(name), ("channel", name))
            for name in tools:
                label = self.tool_labels.get(name, name)
                index = self.addTab(label)
                self.setTabData(index, ("tool", name))
                self.setTabToolTip(index, f"{label} results")
            self._channels = list(channels)
            self._tools = list(tools)
        kept_tool = (previous is not None and previous[0] == "tool" and previous[1] in tools
                     and not (self._tool_by_default and channels))
        # Still by default while kept with no channel (the plot and table
        # panels both set the shared bar's views)
        self._tool_by_default = self._tool_by_default and kept_tool
        if kept_tool:
            target = previous
        elif current_channel in channels:
            target = ("channel", current_channel)
        elif channels:
            target = ("channel", channels[0])
        elif tools:
            target = ("tool", tools[0])
            self._tool_by_default = True
        else:
            target = None
        if target is not None:
            self.setCurrentIndex(self._index_of(target))
        self.blockSignals(False)
        self._show_if_used()

    def set_not_shown(self, not_shown: bool) -> None:
        """Hide the tabs while the panel shown isn't a view of them (the
        Browser, #537); else shown when there are tabs."""
        self._not_shown = not_shown
        self._show_if_used()

    def _show_if_used(self) -> None:
        self.setVisible(self.count() > 0 and not getattr(self, "_not_shown", False))

    # A channel tab's text (its name and label), at most this wide (#413)
    CHANNEL_TAB_WIDTH = 160

    def mark_channels(self, channels) -> None:
        """Show *channels* (a data series', by name) with their labels ("A
        Vm", #413), marked if they have filters or transforms on ("A Vm ƒ";
        their steps in the tooltip)."""
        for index in range(self.count()):
            kind, name = self.tabData(index)
            if kind == "channel":
                channel = channels.get(name)
                steps = steps_tooltip(channel) if channel is not None else ""
                title = channel.title if channel is not None else name
                # A long label cut short ("A Membrane pot…"): the tab no wider
                # than this; the whole of it in the tooltip
                text = self.fontMetrics().elidedText(
                    title, QtCore.Qt.TextElideMode.ElideRight, self.CHANNEL_TAB_WIDTH)
                self.setTabText(index, f"{text} {MARK}" if steps else text)
                # Red: one or more steps are on (a tab's text has one colour)
                self.setTabTextColor(index, QtGui.QColor(MARK_COLOR) if steps else QtGui.QColor())
                tip = "\n".join(t for t in (title if text != title else "", steps) if t)
                self.setTabToolTip(index, tip)

    def select_tool(self, name: str) -> bool:
        index = self._index_of(("tool", name))
        if index < 0:
            return False
        # Chosen, even if it's already selected (e.g. Stats2 followed while
        # it was the only tab): kept once a channel appears
        self._tool_by_default = False
        self.setCurrentIndex(index)
        return True

    def select_channel(self, name: str) -> bool:
        index = self._index_of(("channel", name))
        if index < 0:
            return False
        self._tool_by_default = False
        self.setCurrentIndex(index)
        return True

    def _index_of(self, view: tuple[str, str]) -> int:
        for index in range(self.count()):
            if self.tabData(index) == view:
                return index
        return -1

    def _on_clicked(self, index: int) -> None:
        if index >= 0:  # not the bar's empty space
            kind, name = self.tabData(index)
            self.view_clicked.emit(kind, name)

    def _on_current_changed(self, index: int) -> None:
        self._tool_by_default = False  # chosen (a click, select_tool): kept
        if index >= 0:
            kind, name = self.tabData(index)
            self.view_changed.emit(kind, name)


def no_view_label(kind: str, parent: QtWidgets.QWidget) -> QtWidgets.QLabel:
    """A panel's page for a tool with no view of *kind* ("plot" or "table")."""
    label = QtWidgets.QLabel("", parent)
    label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    label.setProperty("kind", kind)
    return label


def show_tool_page(stack: QtWidgets.QStackedWidget, pages: dict, note: QtWidgets.QLabel,
                    name: str) -> None:
    """Show tool *name*'s page in *stack*, or *note* if it has none here."""
    page = pages.get(name)
    if page is None:
        note.setText(f"{name} has no {note.property('kind')}")
        page = note
    stack.setCurrentWidget(page)


def _any_finite_point(x, y) -> bool:
    """True if some point (x, y) has both finite; x None: y's index."""
    try:
        ys = np.asarray(y, dtype=float)
        finite = np.isfinite(ys)
        if x is not None:
            xs = np.asarray(x, dtype=float)
            if xs.shape == ys.shape:
                finite &= np.isfinite(xs)
    except (TypeError, ValueError):
        return True  # not numbers: pyqtgraph's to say
    return bool(finite.any())


def _tick_symbol() -> QtGui.QPainterPath:
    """A raster's tick: a vertical line, the symbol's height (#529)."""
    path = QtGui.QPainterPath()
    path.moveTo(0.0, -0.5)
    path.lineTo(0.0, 0.5)
    return path


def _whole_numbers(x, n: int) -> bool:
    """True if the points' x (None: their index) are all whole numbers."""
    if x is None:
        return True
    try:
        values = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return False
    finite = values[np.isfinite(values)]
    return finite.size > 0 and bool(np.all(finite == np.round(finite)))


def _whole_number_axis():
    """A pyqtgraph bottom axis that can show whole numbers only (a row index
    or epoch number): ticks at 1, 2, 5, 10... apart, no minor ticks. Off
    (``whole_numbers = False``), the usual axis."""

    class WholeNumberAxis(pg.AxisItem):
        whole_numbers = False

        def tickSpacing(self, minVal, maxVal, size):  # noqa: N802, N803 (pyqtgraph)
            levels = super().tickSpacing(minVal, maxVal, size)
            if not self.whole_numbers or not levels:
                return levels
            spacing = max(levels[0][0], 1.0)
            magnitude = 10.0 ** math.floor(math.log10(spacing))
            step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= spacing)
            return [(step, 0.0)]  # whole numbers 1, 2, 5, 10, 20... apart; no minor ticks

        def tickStrings(self, values, scale, spacing):  # noqa: N802 (pyqtgraph)
            if not self.whole_numbers:
                return super().tickStrings(values, scale, spacing)
            return [f"{int(round(v))}" for v in values]

    return WholeNumberAxis(orientation="bottom")


class ValuesPlot(QtWidgets.QWidget):
    """Plot of values that are not traces, e.g. a Stats results column.

    Its ⋯ menu (and right-click), as the main Plot's (#467): Rescale, Auto
    Range, Keep This Range, Set Range..., Grid, Export.... A range is kept
    for each column plotted (its kind and axis labels, e.g. the points of
    "EV_amp (mV)" against "event"), for the session; the other columns
    fit their data."""

    EMPTY_TITLE = "Use Plot or Histogram in Stats2"

    def __init__(self, parent: QtWidgets.QWidget | None = None,
                 empty_title: str | None = None) -> None:
        super().__init__(parent)
        if empty_title is not None:  # e.g. Spike2's
            self.EMPTY_TITLE = empty_title
        # (kind, x label, y label) -> (x range, y range), each (min, max) or None
        self._kept: dict[tuple, tuple] = {}
        self._key: tuple | None = None  # the column plotted
        self._build_menu()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if pg is not None:
            # x of a points plot: a row index or epoch number, whole numbers
            self.x_axis = _whole_number_axis()
            self.plot_widget = pg.PlotWidget(self, axisItems={"bottom": self.x_axis})
            self.plot_widget.setBackground("w")
            self.plot_widget.setTitle(self.EMPTY_TITLE)
            plot_item = self.plot_widget.getPlotItem()
            # Not pyqtgraph's "A" button or axis menu: the ⋯ menu's ranges
            plot_item.hideButtons()
            plot_item.getViewBox().raiseContextMenu = self._on_right_click
            self.graph_button = QtWidgets.QToolButton(self.plot_widget)
            self.graph_button.setText("⋯")
            self.graph_button.setToolTip("Graph functions")
            self.graph_button.setAutoRaise(True)
            self.graph_button.setStyleSheet(
                "QToolButton::menu-indicator { image: none; width: 0px; }")
            self.graph_button.setMenu(self.graph_menu)
            self.graph_button.setPopupMode(
                QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
            self.graph_button.move(2, 2)
            top = 2 + self.graph_button.sizeHint().height() + 4
            plot_item.setContentsMargins(0, max(22, top), 4, 0)  # below the ⋯
            layout.addWidget(self.plot_widget)
        else:  # pragma: no cover - optional GUI dependency
            self.plot_widget = None
            self.graph_button = None
            label = QtWidgets.QLabel("Install pyqtgraph to enable plots.", self)
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
        self._update_range_actions()

    # --- the ⋯ menu (#467) ----------------------------------------------------

    def _build_menu(self) -> None:
        self.graph_menu = QtWidgets.QMenu("Graph", self)
        self.graph_menu.setToolTipsVisible(True)
        self.rescale_action = self.graph_menu.addAction("Rescale")
        self.rescale_action.setToolTip("Fit the axes to the data (a range kept: to it)")
        self.rescale_action.triggered.connect(lambda _checked=False: self.rescale())
        self.auto_range_action = self.graph_menu.addAction("Auto Range")
        self.auto_range_action.setCheckable(True)
        self.auto_range_action.setChecked(True)
        # Ticked: the kept ranges forgotten; unticked: the range shown kept
        self.auto_range_action.triggered.connect(
            lambda checked: self.auto_range() if checked else self.keep_range())
        self.keep_range_action = self.graph_menu.addAction("Keep This Range")
        self.keep_range_action.triggered.connect(lambda _checked=False: self.keep_range())
        self.set_range_action = self.graph_menu.addAction("Set Range...")
        self.set_range_action.triggered.connect(lambda _checked=False: self.set_range())
        self.graph_menu.addSeparator()
        self.grid_action = self.graph_menu.addAction("Grid")
        self.grid_action.setCheckable(True)
        self.grid_action.toggled.connect(self._show_grid)
        self.graph_menu.addSeparator()
        self.export_action = self.graph_menu.addAction("Export...")
        self.export_action.setToolTip(
            "Save the plot as an image (PNG, SVG...) or its data (CSV)")
        self.export_action.triggered.connect(lambda _checked=False: self._export_plot())
        self.graph_menu.aboutToShow.connect(self._update_range_actions)

    def _on_right_click(self, event) -> None:
        self._popup(self.graph_menu, event.screenPos().toPoint())

    def _popup(self, menu: QtWidgets.QMenu, pos: QtCore.QPoint) -> None:
        """Show *menu* at *pos* (replaced in tests)."""
        menu.popup(pos)

    def _show_grid(self, show: bool) -> None:
        if self.plot_widget is not None:
            self.plot_widget.showGrid(x=show, y=show, alpha=0.3)

    def _export_plot(self) -> None:
        if self.plot_widget is None:
            return
        scene = self.plot_widget.scene()
        scene.contextMenuItem = self.plot_widget.getPlotItem()
        scene.showExportDialog()

    def owner_text(self) -> str:
        """The column plotted, e.g. "Points: EV_amp (mV) vs event"; "" if none."""
        if self._key is None:
            return ""
        kind, xlabel, ylabel = self._key
        return f"{kind.capitalize()}: {ylabel or 'Y'} vs {xlabel or 'X'}"

    def kept_ranges(self) -> tuple:
        """(x range, y range) kept for the column plotted, each (min, max) or None."""
        return self._kept.get(self._key, (None, None))

    def _set_kept(self, x_range, y_range) -> None:
        if self._key is None:
            return
        if x_range is None and y_range is None:
            self._kept.pop(self._key, None)
        else:
            self._kept[self._key] = (x_range, y_range)
        self._apply_ranges()

    def _apply_ranges(self) -> None:
        """The column's kept ranges on the axes; auto-range for one not kept."""
        if self.plot_widget is None:
            return
        view = self.plot_widget.getPlotItem().getViewBox()
        x_range, y_range = self.kept_ranges()
        if x_range is not None:
            view.setXRange(*x_range, padding=0)
        else:
            view.enableAutoRange(axis=view.XAxis)
        if y_range is not None:
            view.setYRange(*y_range, padding=0)
        else:
            view.enableAutoRange(axis=view.YAxis)
        self._update_range_actions()

    def rescale(self) -> None:
        """Fit the axes to the data again (after zooming or panning); an axis
        with a range kept: back to it."""
        self._apply_ranges()

    def keep_range(self) -> None:
        """Keep This Range: the X and Y ranges shown, for this column."""
        if self.plot_widget is None or self._key is None:
            return
        (x0, x1), (y0, y1) = self.plot_widget.getPlotItem().getViewBox().viewRange()
        self._set_kept((x0, x1), (y0, y1))

    def set_range(self) -> None:
        """Set Range...: this column's X and Y ranges typed (or auto)."""
        if self.plot_widget is None or self._key is None:
            return
        shown = self.plot_widget.getPlotItem().getViewBox().viewRange()
        answer = self._ask_ranges(self.kept_ranges(), shown, self.owner_text())
        if answer is not None:
            self._set_kept(*answer)

    def _ask_ranges(self, kept, shown, owner) -> tuple | None:
        """The Set Range dialog (replaced in tests): (x range, y range), each
        (min, max) or None for auto; None if cancelled."""
        dialog = RangeDialog(kept, shown, owner, self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        return dialog.ranges()

    def auto_range(self) -> None:
        """Auto Range: this column's kept ranges forgotten."""
        self._set_kept(None, None)

    def _update_range_actions(self) -> None:
        """Auto Range ticked while the column has no range kept; the range
        items off with nothing plotted."""
        plotted = self._key is not None and self.plot_widget is not None
        for action in (self.rescale_action, self.auto_range_action,
                       self.keep_range_action, self.set_range_action):
            action.setEnabled(plotted)
        x_range, y_range = self.kept_ranges()
        self.auto_range_action.setChecked(x_range is None and y_range is None)
        if not plotted:
            self.auto_range_action.setToolTip("Nothing plotted")
            return
        owner = self.owner_text()
        kept = [f"{axis} kept: {r[0]:.6g} to {r[1]:.6g}"
                for axis, r in (("X", x_range), ("Y", y_range)) if r is not None]
        self.auto_range_action.setToolTip(
            f"{owner}: " + ("; ".join(kept) + ". Tick to fit the data again" if kept
                            else "the axes fit the data. Untick to keep the range shown"))
        self.keep_range_action.setToolTip(
            f"{owner}: keep the X and Y ranges shown, whenever this is plotted")
        self.set_range_action.setToolTip(f"{owner}: type the X and Y ranges (or auto)")

    # --- plotting --------------------------------------------------------------

    def show_values(
        self,
        title: str,
        y,
        x=None,
        xlabel: str = "",
        ylabel: str = "",
        style: str = "points",
        color: str | None = None,
        background=None,
    ) -> None:
        """Plot *y* against *x* (or index), or as a histogram.

        ``style`` is ``"points"``, ``"histogram"`` (x holds the bin edges,
        one more than y), ``"raster"`` (a tick at each spike: x its time,
        y its epoch, #529), ``"waveforms"`` (y and x are lists, a trace
        each, drawn on top of each other in a rainbow, with their mean, #530),
        ``"curves"`` (y and x are lists, drawn on top of each other in
        *color*, over *background*'s (x, y) traces in grey: e.g. Fit2's fit
        curves over the data they fit, #715) or ``"line"`` (a trace, e.g.
        an event template, #673).
        """
        if self.plot_widget is None:
            return
        self.plot_widget.clear()
        # A histogram's x is its bin edges; points are at whole numbers (a row
        # index or epoch number)
        self.x_axis.whole_numbers = style == "points" and _whole_numbers(x, len(y))
        self.x_axis.picture = None  # redraw the ticks
        self.x_axis.update()
        if style == "histogram":
            self.plot_widget.plot(
                x,
                y,
                stepMode="center",
                fillLevel=0,
                brush=pg.mkBrush("#93c5fd"),
                pen=pg.mkPen(color="#2563eb", width=1),
            )
        elif style == "waveforms":
            self._plot_waveforms(y, x)
        elif style == "curves":
            self._plot_curves(y, x, color or CURVES_COLOR, background or [])
        elif not _any_finite_point(x, y):
            pass  # e.g. a new Fit subfolder's FT_ array, all NaN: no points
            # (pyqtgraph warns "All-NaN slice" sizing them)
        elif style == "line":  # a trace, e.g. an event template (#673)
            if x is None:
                x = list(range(len(y)))
            self.plot_widget.plot(x, y, pen=pg.mkPen(color="#2563eb", width=2))
        elif style == "raster":
            self.plot_widget.plot(
                x,
                y,
                pen=None,
                symbol=_tick_symbol(),
                symbolSize=12,
                # A line 1 pixel wide (pyqtgraph's "|" is a rectangle)
                symbolPen=pg.mkPen(color="#2563eb", width=1, cosmetic=True),
                symbolBrush=None,
            )
        else:
            if x is None:
                x = list(range(len(y)))
            self.plot_widget.plot(
                x,
                y,
                pen=pg.mkPen(color="#78909c", width=1),
                symbol="o",
                symbolSize=6,
                symbolBrush=pg.mkBrush("#2563eb"),
                symbolPen=None,
                connect="finite",
            )
        self.plot_widget.setLabel("bottom", xlabel)
        self.plot_widget.setLabel("left", ylabel)
        self.plot_widget.setTitle(title)
        # The column's kept range, or fitted (not a zoom of the last column)
        self._key = (style, xlabel, ylabel)
        self._apply_ranges()

    def _plot_joined(self, ys, xs, color: str, width: float = 1):
        """Traces *ys* against *xs* as one line in *color*, NaN between
        them, drawn as segments: fast for thousands (a line each took
        seconds, #530; a path of many pieces can crash Qt's stroker)."""
        gap = np.array([np.nan])
        pairs = [(np.asarray(x, float), np.asarray(y, float)) for x, y in zip(xs, ys)]
        if not pairs:
            return None
        line = self.plot_widget.plot(
            np.concatenate([part for x, _y in pairs for part in (x, gap)]),
            np.concatenate([part for _x, y in pairs for part in (y, gap)]),
            pen=pg.mkPen(color=color, width=width), connect="finite")
        line.setClipToView(True)
        line.curve.setSegmentedLineMode("on")
        return line

    def _plot_curves(self, ys, xs, color: str, background) -> None:
        """Curves on top of each other in *color*, over the *background*
        traces ((x, y) each) in grey: e.g. fits over their data (#715)."""
        if background:
            self._plot_joined([y for _x, y in background], [x for x, _y in background],
                              BACKGROUND_COLOR)
        self._plot_joined(ys, xs, color)

    def _plot_waveforms(self, ys, xs) -> None:
        """Traces on top of each other, in a rainbow, and their mean (NaNs
        left out) if they share their x values, in black."""
        # In a rainbow, in order (red first), a line per colour, NaN between
        # the traces: thousands of spikes draw at once (a line each took
        # seconds, #530); drawn as segments (a path of many pieces can crash
        # Qt's stroker)
        gap = np.array([np.nan])
        n = len(ys)
        colors = min(n, RAINBOW_COLORS)
        for c in range(colors):
            members = [i for i in range(n) if i * colors // n == c]
            x_all = np.concatenate([part for i in members
                                    for part in (np.asarray(xs[i], float), gap)])
            y_all = np.concatenate([part for i in members
                                    for part in (np.asarray(ys[i], float), gap)])
            fraction = (c + 0.5) / colors if colors > 1 else 0.0
            line = self.plot_widget.plot(
                x_all, y_all, pen=pg.mkPen(color=rainbow_color(fraction), width=1),
                connect="finite")
            line.curve.setSegmentedLineMode("on")
        same_x = len(ys) > 1 and all(
            len(x) == len(xs[0]) and np.allclose(x, xs[0], equal_nan=True) for x in xs)
        if same_x:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN points
                mean = np.nanmean(np.vstack(ys), axis=0)
            self.plot_widget.plot(xs[0], mean, pen=pg.mkPen(color="#000000", width=2),
                                  connect="finite")  # black: over the rainbow

    def clear(self, title: str | None = None) -> None:
        """Nothing plotted: the hint again (or *title*, e.g. no results yet)."""
        if self.plot_widget is None:
            return
        self.plot_widget.clear()
        self.plot_widget.setLabel("bottom", "")
        self.plot_widget.setLabel("left", "")
        self.plot_widget.setTitle(self.EMPTY_TITLE if title is None else title)
        self._key = None
        self._update_range_actions()


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


class ChannelTableModel(QtCore.QAbstractTableModel):
    """Data arrays side by side: an x column, then one column per array.

    Cells are formatted only when Qt asks for them, so long recordings with
    many epochs stay responsive. Values can be edited, except the x column
    and arrays in a locked data series.

    With a channel set (:meth:`set_transform`), the arrays are shown with its
    filters and transforms, read-only; each array is transformed when first
    shown.
    """

    data_edited = QtCore.pyqtSignal(object)  # the NMData that changed

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._columns: list[NMData] = []
        self._rows = 0
        self._channel = None  # shown with this channel's filters and transforms
        self._transformed: dict[tuple[int, str], Any] = {}  # (array, steps): values
        # Each column's data series whose lock protects it, found once (#698:
        # flags() is asked for every row of a column selected)
        self._guards: dict[int, list] = {}

    @property
    def arrays(self) -> list[NMData]:
        return list(self._columns)

    def set_arrays(self, arrays: list[NMData]) -> None:
        self.beginResetModel()
        self._columns = [d for d in arrays if d.nparray is not None]
        self._rows = max((d.nparray.size for d in self._columns), default=0)
        self._transformed.clear()
        self._guards.clear()
        self.endResetModel()

    @property
    def transform_channel(self):
        return self._channel

    def set_transform(self, channel) -> None:
        """Show the arrays with *channel*'s filters and transforms (None: as
        they are)."""
        if channel is self._channel:
            self.refresh()  # its steps may have changed
            return
        self._channel = channel
        self._transformed.clear()
        self.refresh()

    def _values(self, column: int):
        """The values shown in *column* (1 or more)."""
        data = self._columns[column - 1]
        channel = self._channel
        if channel is None or not channel.transform_on:
            return data.nparray
        key = (id(data), repr([t.to_dict() for t in channel.transform]))
        if key not in self._transformed:
            try:
                self._transformed[key] = channel.transformed(data).nparray
            except Exception:  # the panel says why; show the values as they are
                self._transformed[key] = data.nparray
        return self._transformed[key]

    def rowCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:
        return 0 if parent.isValid() else self._rows

    def columnCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:
        if parent.isValid() or not self._columns:
            return 0
        return 1 + len(self._columns)

    def _x_value(self, row: int) -> float | None:
        # The x column follows the first array's x scale
        first = self._columns[0]
        if first.xarray is not None:
            return first.xarray[row] if row < first.xarray.size else None
        return first.xscale.start + row * first.xscale.delta

    def data(self, index: QtCore.QModelIndex, role: int = QtCore.Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        if role == QtCore.Qt.ItemDataRole.TextAlignmentRole:
            return int(
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            )
        Role = QtCore.Qt.ItemDataRole
        if role not in (Role.DisplayRole, Role.EditRole, Role.ForegroundRole, Role.ToolTipRole):
            return None
        row, column = index.row(), index.column()
        if column == 0:
            value = self._x_value(row)
        else:
            values = self._values(column)
            value = values[row] if row < values.size else None
        if role == Role.EditRole and value is not None:
            return repr(float(value))  # full precision while editing
        text, is_nan = table_format.cell(value)
        if role == Role.ForegroundRole:  # NaN in grey (Settings > Tables)
            color = table_format.nan_foreground() if is_nan else None
            return QtGui.QBrush(color) if color is not None else None
        if role == Role.ToolTipRole:
            return table_format.nan_tooltip() if is_nan else None
        return text

    @staticmethod
    def guarding_series(data: NMData) -> list:
        """The data series whose lock protects *data*: those it's in, and
        those whose x array it is (protected as their arrays are)."""
        container = getattr(data._parent, "data", None)
        if container is None or data.name not in container:
            return []
        return container.dataseries_of(data.name) + container.xarray_series(data.name)

    @classmethod
    def is_locked(cls, data: NMData) -> bool:
        """True if *data* belongs to a locked data series."""
        return any(ds.locked for ds in cls.guarding_series(data))

    def _column_locked(self, column: int) -> bool:
        """Whether column *column*'s array is locked: its series found once,
        their lock read each time (so locking one applies at once)."""
        guards = self._guards.get(column)
        if guards is None:
            guards = self._guards[column] = self.guarding_series(self._columns[column - 1])
        return any(ds.locked for ds in guards)

    def _editable(self, index: QtCore.QModelIndex) -> bool:
        if not index.isValid() or index.column() == 0 or self._channel is not None:
            return False  # transformed values can't be edited
        data = self._columns[index.column() - 1]
        return index.row() < data.nparray.size and not self._column_locked(index.column())

    # A table model's own flags (QAbstractTableModel's), and editable
    _CELL_FLAGS = (QtCore.Qt.ItemFlag.ItemIsSelectable | QtCore.Qt.ItemFlag.ItemIsEnabled
                   | QtCore.Qt.ItemFlag.ItemNeverHasChildren)
    _EDITABLE_FLAGS = _CELL_FLAGS | QtCore.Qt.ItemFlag.ItemIsEditable

    def flags(self, index: QtCore.QModelIndex) -> QtCore.Qt.ItemFlag:
        # Asked for every row of a column selected (#698), so as little as can
        # be (as _editable, inline): a column's lock found once
        if not index.isValid():
            return QtCore.Qt.ItemFlag.NoItemFlags
        column = index.column()
        if column == 0 or self._channel is not None:
            return self._CELL_FLAGS
        if index.row() >= self._columns[column - 1].nparray.size:
            return self._CELL_FLAGS  # past its end
        return self._CELL_FLAGS if self._column_locked(column) else self._EDITABLE_FLAGS

    def setData(
        self,
        index: QtCore.QModelIndex,
        value: Any,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> bool:
        if role != QtCore.Qt.ItemDataRole.EditRole or not self._editable(index):
            return False
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        data = self._columns[index.column() - 1]
        if data.nparray.dtype.kind != "f":
            data.nparray = data.nparray.astype(float)  # keep fractional edits
        data.nparray[index.row()] = number
        self.dataChanged.emit(index, index)
        self.data_edited.emit(data)
        return True

    def paste_values(self, row: int, column: int, block: list[list[str]]) -> int:
        """Write *block* (rows of cell texts) from cell (*row*, *column*).
        Empty cells, cells that can't be edited (the x column, a locked
        series, transformed values) and cells past an array's end are left
        as they are. Returns how many values changed."""
        changed: dict[int, NMData] = {}
        count = 0
        for r, cells in enumerate(block):
            for c, text in enumerate(cells):
                index = self.index(row + r, column + c)
                if not text.strip() or not self._editable(index):
                    continue
                try:
                    number = float(text)
                except ValueError:
                    continue
                data = self._columns[index.column() - 1]
                if data.nparray.dtype.kind != "f":
                    data.nparray = data.nparray.astype(float)  # keep fractional values
                data.nparray[index.row()] = number
                changed[id(data)] = data
                count += 1
        if count:
            self.refresh()
            for data in changed.values():
                self.data_edited.emit(data)
        return count

    def raw_value(self, row: int, column: int):
        """A cell's value (x for column 0), or None past an array's end."""
        if column == 0:
            return self._x_value(row)
        values = self._values(column)
        return values[row] if row < values.size else None

    @staticmethod
    def format_value(value) -> str:
        """A cell's text (NaN as the Settings say)."""
        return table_format.cell(value)[0]

    def refresh(self) -> None:
        """Redraw every cell (e.g. after the NaN setting changes); arrays
        made longer or shorter (e.g. Main's Delete Points, #559): their rows
        again; values changed: transformed again; the series guarding each
        column found again."""
        self._transformed.clear()
        self._guards.clear()
        rows = max((d.nparray.size for d in self._columns
                    if d.nparray is not None), default=0)
        if rows != self._rows:
            self.set_arrays(self._columns)
            return
        if self._rows and self._columns:
            self.dataChanged.emit(self.index(0, 0),
                                  self.index(self._rows - 1, len(self._columns)))

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if role != QtCore.Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == QtCore.Qt.Orientation.Vertical:
            return str(section)
        if section == 0:
            first = self._columns[0] if self._columns else None
            units = first.xscale.units if first is not None else ""
            return f"x ({units})" if units else "x"
        return self._columns[section - 1].name


class ChannelTable(QtWidgets.QWidget):
    """The data arrays of one channel, one column per epoch in scope."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title_label = QtWidgets.QLabel("", self)
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        self.model = ChannelTableModel(self)
        self.view = QtWidgets.QTableView(self)
        self.view.setModel(self.model)
        # One cell is highlighted, not its whole column; the current cell's
        # column is the current array (its header is bold)
        self.view.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectItems
        )
        # Cells, a header's column, or several (Shift / ⌘); ⌘C copies them
        self.view.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.view.verticalHeader().setDefaultSectionSize(22)
        self.view.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
            | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
            | QtWidgets.QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        layout.addWidget(self.view, stretch=1)

    def show_arrays(
        self, arrays: list[NMData], title: str, current: NMData | None = None
    ) -> None:
        if [id(d) for d in arrays] != [id(d) for d in self.model.arrays]:
            self.model.set_arrays(arrays)
        self.title_label.setText(title)
        self.select_array(current)

    def select_array(self, data: NMData | None) -> None:
        """Make *data*'s column current, keeping the row (one cell shown)."""
        for column, item in enumerate(self.model.arrays, start=1):
            if item is data:
                row = max(self.view.currentIndex().row(), 0)
                index = self.model.index(min(row, max(self.model.rowCount() - 1, 0)), column)
                self.view.setCurrentIndex(index)
                self.view.scrollTo(index)
                return
        self.view.clearSelection()
        self.view.setCurrentIndex(QtCore.QModelIndex())

    def copy_text(self, names: bool = True, x_values: bool = True) -> str:
        """The selection as tab-separated text: whole columns with their
        names first (*names*) and the x column (*x_values*); full precision."""
        model = self.model

        def value(row, column):
            return table_format.copy_value(model.raw_value(row, column))

        def header(column):
            return str(model.headerData(column, QtCore.Qt.Orientation.Horizontal))

        selection = self.view.selectionModel()
        columns = {i.column() for i in selection.selectedIndexes()}
        whole = bool(columns) and all(
            selection.isColumnSelected(c, QtCore.QModelIndex()) for c in columns
        )
        # The x column with whole columns (a block of cells copies just itself)
        with_x = x_values and whole and 0 not in columns and model.columnCount() > 0
        return table_format.selection_text(
            self.view, value, header,
            row_label=(lambda row: value(row, 0)) if with_x else None,
            row_label_header=header(0) if with_x else "", names=names,
        )

    def paste_text(self, text: str) -> int:
        """Paste tab-separated values (e.g. copied from this table or a
        spreadsheet) from the selection's top-left cell, or the current cell.
        A first line of column names is skipped, and with it a copied x
        column. Returns how many values changed."""
        lines = text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n")
        block = [line.split("\t") for line in lines]
        indexes = self.view.selectionModel().selectedIndexes()
        if indexes:
            row = min(i.row() for i in indexes)
            column = min(i.column() for i in indexes)
        elif self.view.currentIndex().isValid():
            row, column = self.view.currentIndex().row(), self.view.currentIndex().column()
        else:
            return 0
        if block and any(cell.strip() and not _is_number(cell) for cell in block[0]):
            names = block.pop(0)  # column names
            x_header = str(self.model.headerData(0, QtCore.Qt.Orientation.Horizontal))
            if names and names[0] == x_header:  # copied with its x values: not pasted
                block = [cells[1:] for cells in block]
                column = max(column, 1)
        return self.model.paste_values(row, column, block)

    def selected_array(self) -> NMData | None:
        """The array of the current cell's column."""
        index = self.view.currentIndex()
        if not index.isValid() or index.column() == 0:
            return None
        return self.model.arrays[index.column() - 1]


class TablePanel(QtWidgets.QWidget):
    """Table context panel: channel tables and the tables of tools with results."""

    data_edited = QtCore.pyqtSignal(object)  # an NMData value was edited
    # Show in Browser: the current array, or the tool's results folder
    show_in_browser_requested = QtCore.pyqtSignal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None,
                 view_tabs: ChannelToolBar | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        # Channel tabs, then tabs of tools with results: the window's, shared
        # with the Plot panel (#460), or its own
        self.view_tabs = view_tabs if view_tabs is not None else ChannelToolBar(self)
        self.view_tabs.view_changed.connect(self._on_view_changed)
        if view_tabs is None:
            layout.addWidget(self.view_tabs)

        # Table functions, in a ⋯ menu at the upper-left corner (as the Plot's)
        self.table_menu = QtWidgets.QMenu("Table", self)
        self.copy_action = self.table_menu.addAction("Copy")
        self.copy_action.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Copy))
        self.copy_action.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.copy_action.setToolTip("Copy the selected cells or columns (tab-separated)")
        self.copy_action.triggered.connect(self.copy_selection)
        self.copy_all_action = self.table_menu.addAction("Copy All")
        self.copy_all_action.triggered.connect(self.copy_all)
        self.export_action = self.table_menu.addAction("Export…")
        self.export_action.setToolTip(
            "Save the whole table shown to a file: CSV, or tab-separated text "
            "(the results, not the summary)")
        self.export_action.triggered.connect(lambda _checked=False: self.export())
        self.paste_action = self.table_menu.addAction("Paste")
        self.paste_action.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Paste))
        self.paste_action.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.paste_action.setToolTip(
            "Paste tab-separated values into the Data table, from the selected cell")
        self.paste_action.triggered.connect(self.paste)
        # ⌘C and ⌘V are Edit › Copy and Paste, which call copy_selection and
        # paste while the table has focus (the shortcuts are shown here too)
        self.table_menu.addSeparator()
        self.browser_action = self.table_menu.addAction("Show in Browser")
        self.browser_action.setToolTip("Show the current array (or results folder) in the browser")
        self.browser_action.triggered.connect(self.show_in_browser)
        self.table_menu.addSeparator()
        self.transformed_action = self.table_menu.addAction("Show Transformed")
        self.transformed_action.setCheckable(True)
        self.transformed_action.setToolTip(
            "Show the channel's values with its filters and transforms (as plotted "
            "and analysed); they can't be edited"
        )
        self.transformed_action.toggled.connect(self._refresh_channel_table)
        self.names_action = self.table_menu.addAction("Include Column Names")
        self.x_action = self.table_menu.addAction("Include x Values / Row Names")
        for option in (self.names_action, self.x_action):
            option.setCheckable(True)
            option.setChecked(True)
        self.menu_button = QtWidgets.QToolButton(self)
        self.menu_button.setText("⋯")
        self.menu_button.setToolTip("Table functions")
        self.menu_button.setMenu(self.table_menu)
        self.menu_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu_button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")
        menu_row = QtWidgets.QHBoxLayout()
        menu_row.addWidget(self.menu_button)
        # What Export… did, e.g. "Exported 3 columns x 200 rows to x.csv"
        self.status_label = QtWidgets.QLabel("", self)
        self.status_label.setStyleSheet("color: gray;")
        menu_row.addWidget(self.status_label)
        menu_row.addStretch(1)
        layout.addLayout(menu_row)
        self._export_dir = ""  # the folder last exported to

        self.stack = QtWidgets.QStackedWidget(self)
        layout.addWidget(self.stack, stretch=1)
        self.channel_table = ChannelTable(self.stack)
        self.stack.addWidget(self.channel_table)
        self.channel_table.model.data_edited.connect(self.data_edited)
        self._add_context_menu(self.channel_table)
        self.no_view_label = no_view_label("table", self.stack)
        self.stack.addWidget(self.no_view_label)

        self._selection_model: Any = None
        self._last_selection: dict = {}
        self._channel_name: str | None = None
        self._tool_pages: dict[str, QtWidgets.QWidget] = {}
        self._tools: list[str] = []
        self._updating = False

    # --- copying -----------------------------------------------------------

    def selection_text(self) -> str:
        """The current table's selection as tab-separated text."""
        page = self.stack.currentWidget()
        names, extra = self.names_action.isChecked(), self.x_action.isChecked()
        if page is self.channel_table:
            return self.channel_table.copy_text(names=names, x_values=extra)
        if hasattr(page, "copy_text"):  # e.g. the Stats tables
            return page.copy_text(names=names, row_names=extra)
        return ""

    def copy_selection(self) -> None:
        text = self.selection_text()
        if text:
            QtWidgets.QApplication.clipboard().setText(text)

    def can_paste(self) -> bool:
        """Whether the table shown takes pasted values (a Data table, not
        showing transformed values)."""
        return (self.stack.currentWidget() is self.channel_table
                and self.channel_table.model.transform_channel is None
                and bool(self.channel_table.model.arrays))

    def paste(self) -> int:
        """Paste the clipboard's tab-separated values into the Data table,
        from the selected cell; returns how many values changed."""
        text = QtWidgets.QApplication.clipboard().text()
        if not text.strip():
            return 0
        count = self.channel_table.paste_text(text) if self.can_paste() else 0
        if count == 0:
            self._show_message(
                "Paste", "Nothing was pasted. Values can be pasted into a Data table's "
                "arrays (not the x column, a locked data series, past an array's end, "
                "or with Show Transformed on).")
        return count

    def _show_message(self, title: str, text: str) -> None:
        """A note (replaced in tests)."""
        QtWidgets.QMessageBox.information(self, title, text)

    def shown_object(self):
        """What the table shows: the current array (Data table), or the
        results folder (a tool's tables)."""
        page = self.stack.currentWidget()
        if page is self.channel_table:
            arrays = self.channel_table.model.arrays
            return self.channel_table.selected_array() or (arrays[0] if arrays else None)
        return getattr(page, "toolfolder", None)

    def show_in_browser(self) -> None:
        shown = self.shown_object()
        if shown is not None:
            self.show_in_browser_requested.emit(shown)

    def copy_all(self) -> None:
        """Copy the whole table (the Stats tables: results and summary)."""
        page = self.stack.currentWidget()
        if page is self.channel_table:
            self.channel_table.view.selectAll()
            self.copy_selection()
        elif hasattr(page, "table_text"):
            QtWidgets.QApplication.clipboard().setText(page.table_text())

    # --- Export… (#610) -----------------------------------------------------

    def export_spec(self) -> tuple[Any, list[str], dict, str] | None:
        """What Export… writes from the table shown: (the folder or tool
        subfolder whose export_table writes it, the arrays, its options, the
        title for the file's name); None if nothing is shown."""
        page = self.stack.currentWidget()
        if page is self.channel_table:
            arrays = self.channel_table.model.arrays
            folder = getattr(arrays[0], "_parent", None) if arrays else None
            if folder is None or not hasattr(folder, "export_table"):
                return None
            options: dict = {}
            channel = self.channel_table.model.transform_channel
            if channel is not None:  # Show Transformed: as shown
                for series in folder.dataseries.values():
                    for name, ch in series.channels.items():
                        if ch is channel:
                            options["transform"] = (series.name, name)
            return (folder, [d.name for d in arrays], options,
                    self.channel_table.title_label.text())
        toolfolder = getattr(page, "toolfolder", None)
        if toolfolder is None or not getattr(page, "columns", None):
            return None
        return (toolfolder, page.columns, {"rows": page.export_rows()},
                page.title_label.text())

    @staticmethod
    def export_file_name(title: str) -> str:
        """A file name from a table's title, e.g. "Fit_Exp_0  FT_Tau":
        Fit_Exp_0_FT_Tau (what's after ":" or in parentheses left out)."""
        title = re.sub(r"\(.*?\)", "", title.split(":", 1)[0])
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", title).strip("_.")
        return name or "table"

    def export(self) -> str | None:
        """Export…: the whole table shown, to a file chosen (CSV or
        tab-separated); a command (export_table). Returns the file, or None
        (cancelled, or nothing to export)."""
        spec = self.export_spec()
        if spec is None:
            self._show_message("Export", "There's no table to export.")
            return None
        owner, names, options, title = spec
        suggested = os.path.join(self._export_dir, self.export_file_name(title) + ".csv")
        path = self._ask_export_path(suggested)
        if not path:
            return None
        self._export_dir = os.path.dirname(path)
        try:
            columns, rows = owner.export_table(path, names, **options)
        except Exception as error:  # e.g. a file that can't be written
            self._show_message("Export", f"Not exported: {error}")
            return None
        self.status_label.setText(
            f"Exported {columns} column{'s' if columns != 1 else ''} \u00d7 {rows} "
            f"row{'s' if rows != 1 else ''} to {os.path.basename(path)}")
        self.status_label.setToolTip(path)
        return path

    def _ask_export_path(self, suggested: str) -> str:
        """The file to export to ("" if cancelled; replaced in tests): CSV,
        or tab-separated (.tsv, else .txt), as the name's suffix says."""
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Table", suggested,
            "CSV (*.csv);;Tab-separated text (*.tsv *.txt)")
        if path and not os.path.splitext(path)[1]:
            path += ".tsv" if chosen.startswith("Tab") else ".csv"
        return path

    # --- right-click: the ⋯ menu ------------------------------------------

    def _add_context_menu(self, page: QtWidgets.QWidget) -> None:
        """Right-click a cell or column header of *page*'s tables for the
        Table menu."""
        custom = QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        for view in page.findChildren(QtWidgets.QTableView):
            view.setContextMenuPolicy(custom)
            view.customContextMenuRequested.connect(
                lambda pos, v=view: self._show_cell_menu(v, pos)
            )
            header = view.horizontalHeader()
            header.setContextMenuPolicy(custom)
            header.customContextMenuRequested.connect(
                lambda pos, v=view: self._show_header_menu(v, pos)
            )

    def _show_cell_menu(self, view: QtWidgets.QTableView, pos: QtCore.QPoint) -> None:
        # A cell outside the selection becomes the selection (as in a
        # spreadsheet); inside it, the selection is kept for Copy
        index = view.indexAt(pos)
        selection = view.selectionModel()
        if index.isValid() and not selection.isSelected(index):
            selection.setCurrentIndex(
                index, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
            )
        self.table_menu.exec(view.viewport().mapToGlobal(pos))

    def _show_header_menu(self, view: QtWidgets.QTableView, pos: QtCore.QPoint) -> None:
        header = view.horizontalHeader()
        column = header.logicalIndexAt(pos)
        selection = view.selectionModel()
        if column >= 0 and not selection.isColumnSelected(column, QtCore.QModelIndex()):
            view.selectColumn(column)
        self.table_menu.exec(header.mapToGlobal(pos))

    # --- tools ------------------------------------------------------------

    def register_tool(self, name: str, page: QtWidgets.QWidget) -> None:
        self._tool_pages[name] = page
        self.stack.addWidget(page)
        self._add_context_menu(page)

    def tool_page(self, name: str) -> QtWidgets.QWidget | None:
        return self._tool_pages.get(name)

    def set_tools(self, names: list[str]) -> None:
        """Show tabs for the tools in *names*, in that order (one without
        tables shows a note)."""
        self._tools = list(names)
        self.update_selection(self._last_selection)

    def show_tool(self, name: str) -> None:
        self.view_tabs.select_tool(name)

    def show_channel_table(self) -> None:
        """Show the channel (or Data) table rather than a tool's tables."""
        channels = self.view_tabs.channel_names
        if channels:
            self.view_tabs.select_channel(self._channel_name or channels[0])

    # --- selection --------------------------------------------------------

    def bind_selection_model(self, model) -> None:
        self._selection_model = model
        model.selection_changed.connect(self.update_selection)
        self.update_selection(model.selection)

    def _channels(self, selection: dict) -> list[str]:
        dataseries = source_object(selection, "dataseries")
        if isinstance(dataseries, NMDataSeries):
            # Only the strip's channel (#523): the one analysed; channels
            # are chosen in the strip
            names = list(dataseries.channels.keys())
            channel = selection.get("channel")
            selected = channel.name if channel is not None else None
            self._channel_name = selected if selected in names else (names[0] if names else None)
            return [self._channel_name] if self._channel_name is not None else []
        self._channel_name = None
        if isinstance(source_object(selection, "data"), NMData):
            return [DATA_VIEW]
        return []

    def update_selection(self, selection: dict) -> None:
        self._last_selection = dict(selection)
        channels = self._channels(selection)
        self._updating = True
        self.view_tabs.set_views(
            channels, self._tools, current_channel=self._channel_name or DATA_VIEW
        )
        dataseries = source_object(selection, "dataseries")
        if isinstance(dataseries, NMDataSeries):
            self.view_tabs.mark_channels(dataseries.channels)
        self._updating = False
        self._show_current_page()
        self._refresh_channel_table()

    def _on_view_changed(self, kind: str, name: str) -> None:
        if self._updating:
            return
        if kind == "channel" and name != DATA_VIEW:
            self._channel_name = name
        self._show_current_page()
        self._refresh_channel_table()

    def _show_current_page(self) -> None:
        view = self.view_tabs.current_view()
        if view is not None and view[0] == "tool":
            show_tool_page(self.stack, self._tool_pages, self.no_view_label, view[1])
        else:
            self.stack.setCurrentWidget(self.channel_table)

    def _refresh_channel_table(self) -> None:
        selection = self._last_selection
        dataseries = source_object(selection, "dataseries")
        data = source_object(selection, "data")
        if isinstance(dataseries, NMDataSeries) and self._channel_name is not None:
            try:
                # Excluded epochs (SetX) are still shown, as in the Plot
                names = scoped_epoch_names(dataseries, selection, exclude=False)
            except RuntimeError as error:
                self.channel_table.show_arrays([], str(error))
                return
            scope = epoch_scope_label(selection)
            if names is None:  # no Epoch Set or Group: every epoch
                names = list(dataseries.epochs.keys())
            found = dataseries.epoch_data_map(self._channel_name)
            arrays = [found[name] for name in names if name in found]
            epoch = selection.get("epoch")
            current = found.get(epoch.name) if epoch is not None else None
            noun = "epoch" if len(arrays) == 1 else "epochs"
            title = f"{dataseries.name}  channel {self._channel_name}: {len(arrays)} {noun}"
            if scope:
                title += f" ({scope})"
            title += self._set_transform(dataseries.channels.get(self._channel_name),
                                         current or (arrays[0] if arrays else None))
            self.channel_table.show_arrays(arrays, title, current)
        elif isinstance(data, NMData):
            context = selection.get("toolfolder") or selection.get("folder")
            data_set = selection.get("data_set")
            members = (  # All: every array (#644)
                set(context.data.set_names(data_set))
                if data_set is not None and context is not None else set()
            )
            self._set_transform(None, None)
            if data.name not in members:  # e.g. a new array, in no set yet
                self.channel_table.show_arrays([data], data.name, data)
                return
            # In the Data list's order (List order, #650), as < > step
            arrays = list_order.ordered(
                [item for name, item in context.data.items() if name in members],
                lambda item: item.name)
            noun = "data array" if len(arrays) == 1 else "data arrays"
            title = f"{len(arrays)} {noun} (Data Set: {data_set})"
            self.channel_table.show_arrays(arrays, title, data)
        else:
            self._set_transform(None, None)
            self.channel_table.show_arrays([], "No selection")

    def _set_transform(self, channel, sample: NMData | None) -> str:
        """Show the table with *channel*'s filters and transforms if Show
        Transformed is on; text for the title (e.g. "  ƒ transformed")."""
        on = channel is not None and channel.transform_on
        self.transformed_action.setEnabled(on)
        shown = None
        note = ""
        if on and self.transformed_action.isChecked():
            try:
                if sample is not None:
                    channel.transformed(sample)  # a step may not apply
                shown, note = channel, f"  {MARK} transformed"
            except Exception as e:
                note = f"  ({MARK} not applied: {e})"
        elif on:
            note = f"  ({MARK} not shown)"
        self.channel_table.model.set_transform(shown)
        self.channel_table.title_label.setToolTip(steps_tooltip(channel) if on else "")
        return note


__all__ = [
    "ChannelTable",
    "ChannelTableModel",
    "ChannelToolBar",
    "DATA_VIEW",
    "no_view_label",
    "show_tool_page",
    "TablePanel",
    "ValuesPlot",
]
