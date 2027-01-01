"""The Main tool's tab (#550, #553): Main1, to plot and table the strip's
selection (Display) and run functions on it (Functions); Main2, to view the
functions' outputs, data series of the folder (#616).

Main2's Plot draws every selected epoch: each channel in a plot of its own,
one above another, the epochs overlaid. Its Table lists their values, an x
column, then a column per array. Both are drawn in the Main2 tab of the Plot
and Table panels, as they were when Plot or Table was clicked: the title says
what they show, and clicking again draws the selection then.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from pyneuromatic.core.nm_channel import PLOT_STYLE_KEYS, NMChannel
from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_dataseries import NMDataSeries
from pyneuromatic.core.nm_manager import NMManager
import pyneuromatic.core.nm_utilities as nmu
from pyneuromatic.gui.context_views import (
    RAINBOW_COLORS, ChannelTableModel, ChannelTable, rainbow_color, spread_of)
from pyneuromatic.core.nm_params import BOOLEAN, CHOICE, COLOR, NUMBER, NMParam, keywords
from pyneuromatic.gui import list_order
from pyneuromatic.gui.param_form import ParamForm, XScale
from pyneuromatic.gui.plot_levels import PlotLevel
from pyneuromatic.gui.plot_menu import PlotMenu, RangeRow
from pyneuromatic.gui.plot_ranges import PlotRange
from pyneuromatic.gui.plot_style import line_pen, symbol_kwargs
from pyneuromatic.gui.notes_view import notes_owner
from pyneuromatic.gui.results_panel import ResultsPanel
from pyneuromatic.gui.selection_model import epoch_scope_label, scoped_epoch_names
from pyneuromatic.gui.tool_run import SelectionRunTab
from pyneuromatic.gui.tool_tab import fit_number_edit
from pyneuromatic.tools.nm_tool_main import COMPANIONS, NMToolMain, made_by_main, main_key
from pyneuromatic.tools.nm_main_op import (
    array_names, find_array, row_of, stats_rows)
from pyneuromatic.tools.nm_main_op import (
    NMMainOpAlign, NMMainOpInterpolate, NMMainOpResample, NMMainOpRescaleX,
    NMMainOpSetXStart, NMMainOpArithmeticByArray, NMMainOpHistogram,
    NMMainOpCopy, NMMainOpInequality,
    NMMainOpArithmetic, NMMainOpAverage, NMMainOpBaseline, NMMainOpConcatenate,
    NMMainOpCrop, NMMainOpDeleteNaNs, NMMainOpDeletePoints, NMMainOpDFOF, NMMainOpDifferentiate,
    NMMainOpFilter, NMMainOpInsertPoints, NMMainOpIntegrate, NMMainOpMax, NMMainOpMin,
    NMMainOpNormalize, NMMainOpRedimension, NMMainOpReplaceValues, NMMainOpRescale,
    NMMainOpReverse, NMMainOpRotate, NMMainOpSmooth, NMMainOpSum, NMMainOpSumSqr)

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover - optional GUI dependency
    pg = None


@dataclass
class ChannelArrays:
    """One plot's arrays: a channel's selected epochs (or the data arrays)."""

    label: str  # e.g. "A", or "Data"
    arrays: list[NMData]
    channel: NMChannel | None = None  # its filters and transforms, if any
    background: list[NMData] = field(default_factory=list)  # drawn behind, light
    # Each array's error (e.g. an average's Stdv or SEM), drawn as a band
    # from array - error to array + error; None: none
    errors: list = field(default_factory=list)
    # Each array its own line, colour and name in a legend (e.g. Set1's and
    # Set2's averages compared); else the arrays as few lines (fast)
    legend: bool = False


@dataclass
class Selected:
    """What Main2 shows: the arrays per channel, and a title saying what."""

    title: str
    groups: list[ChannelArrays] = field(default_factory=list)

    @property
    def arrays(self) -> list[NMData]:
        return [d for group in self.groups for d in group.arrays]


def selected_arrays(selection: dict[str, Any]) -> Selected:
    """The arrays of the strip's selection, as Main2 shows them.

    A data series: its channel (or every channel, with All Channels), the
    epochs in the Epoch Set/Group (excluded ones too, as the Plot shows
    them), or the current epoch when neither is chosen. A data array: the
    Data Set's arrays, or the array. Raises RuntimeError if there's nothing.
    """
    source = selection.get("source")
    series = selection.get("dataseries")
    if source == "dataseries" and isinstance(series, NMDataSeries):
        if selection.get("all_channels"):
            channels = list(series.channels.values())
        elif isinstance(selection.get("channel"), NMChannel):
            channels = [selection["channel"]]
        else:
            raise RuntimeError("Choose a channel")
        names = scoped_epoch_names(series, selection, exclude=False)
        scope = epoch_scope_label(selection)
        if names is None:  # no Epoch Set or Group: the current epoch
            epoch = selection.get("epoch")
            if epoch is None:
                raise RuntimeError("Choose an epoch, or an Epoch Set")
            names = [epoch.name]
            scope = epoch.name
        elif not scope:
            scope = "All Epochs"
        groups = []
        for channel in channels:
            found = series.epoch_data_map(channel.name)
            arrays = [found[name] for name in names if isinstance(found.get(name), NMData)]
            groups.append(ChannelArrays(channel.name, arrays, channel))
        count = max((len(g.arrays) for g in groups), default=0)
        noun = "epoch" if count == 1 else "epochs"
        title = (f"{series.name} · {', '.join(g.label for g in groups)} · {scope}"
                 f" · {count} {noun}")
        if not any(g.arrays for g in groups):
            raise RuntimeError(f"{series.name}: no arrays in {scope}")
        return Selected(title, groups)
    data = selection.get("data")
    if source == "data" and isinstance(data, NMData):
        context = selection.get("toolfolder") or selection.get("folder")
        data_set = selection.get("data_set")
        names = (context.data.set_names(data_set)  # All: every array (#644)
                 if data_set is not None and context is not None else [])
        if names:
            arrays = [context.data[name] for name in names if name in context.data]
            noun = "array" if len(arrays) == 1 else "arrays"
            return Selected(f"Data Set {data_set} · {len(arrays)} {noun}",
                            [ChannelArrays("Data", arrays)])
        return Selected(data.name, [ChannelArrays("Data", [data])])
    raise RuntimeError("Choose a data array or a data series")


def shown_values(data: NMData, channel: NMChannel | None) -> np.ndarray:
    """*data*'s values as the Plot shows them: with its channel's filters and
    transforms, if on (as they are, if they can't be applied)."""
    if channel is not None and channel.transform_on:
        try:
            return channel.transformed(data).nparray
        except Exception:  # shown as they are
            pass
    return data.nparray


def x_values(data: NMData, n: int) -> np.ndarray:
    """*data*'s x values: its x array if it fits, else from start and delta."""
    xarray = data.xarray
    if xarray is not None and len(xarray) == n and not data.xarray_problem():
        return np.asarray(xarray, dtype=float)
    return data.xscale.start + data.xscale.delta * np.arange(n)


@dataclass
class PlotOptions:
    """How Main2 draws the epochs: a colour, or a rainbow; and each epoch's
    offset from the one before, in x and y (virtual: the data doesn't change)."""

    color: str = "#000000"
    rainbow: bool = True  # the epochs told apart, in order
    x_offset: float = 0.0
    y_offset: float = 0.0
    reverse: bool = False  # the last epoch first: no offset, the first color
    reverse_colors: bool = False  # the rainbow from violet to red


def _draw_as_segments(item) -> None:
    """Draw *item*'s line as separate segments (QPainter.drawLines), not one
    path: a path with many pieces, e.g. Inequality's NaN-where-false outputs
    of long arrays (thousands of runs between NaNs), crashes Qt's raster
    stroker (a segfault, not an error)."""
    curve = getattr(item, "curve", item)  # a PlotDataItem's PlotCurveItem
    curve.setSegmentedLineMode("on")


class SelectionPlot(QtWidgets.QWidget):
    """Main2's plot: a plot per channel, one above another, sharing x; each
    channel's epochs overlaid (or offset), in one colour or a rainbow, drawn
    as few lines (fast for many epochs).

    Its ⋯ menu (beside the title, and on right-click), as the tool plots'
    (:class:`PlotMenu`, #467). A channel's row uses the channel's kept range
    (its plot settings, shared with the main Plot); a row without one (an
    output, or Data) keeps its own, by its label, for the session. A
    channel's own trace style draws its epochs: its line, width and symbol,
    and its colour unless they're in a rainbow."""

    EMPTY_TITLE = "Use Plot in Main2 to plot the selection"

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title_label = QtWidgets.QLabel(self.EMPTY_TITLE, self)
        self.title_label.setWordWrap(True)
        self.plots: list = []  # pg.PlotItem, a channel each
        self._groups: list[ChannelArrays] = []  # each plot's
        self._session_kept: dict[str, tuple] = {}  # a row without a channel's
        self.plot_menu = PlotMenu(
            self, self._rows,
            export_item=lambda: self.graphics.ci if self.graphics is not None else None,
            scene=lambda: self.graphics.scene(), plot_items=lambda: list(self.plots),
            edit_settings=lambda: self.edit_plot_settings())
        self.graph_menu = self.plot_menu.menu
        self.plot_settings_action = self.plot_menu.settings_action
        self.settings = None  # the app's (Settings › Plot: a channel's defaults)
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self.graph_button = self.plot_menu.button(self)
        header.addWidget(self.graph_button)
        header.addWidget(self.title_label, stretch=1)
        layout.addLayout(header)
        self.options = PlotOptions()
        self.background_color = "#c3ced3"  # Settings › Plot's overlay color, lighter
        if pg is not None:
            self.graphics = pg.GraphicsLayoutWidget(self)
            self.graphics.setBackground("w")
            layout.addWidget(self.graphics, stretch=1)
        else:  # pragma: no cover - optional GUI dependency
            self.graphics = None
            layout.addWidget(QtWidgets.QLabel("Install pyqtgraph to enable plots.", self))
        self.shown: Selected | None = None

    def _lines(self, group: ChannelArrays) -> list[tuple[np.ndarray, np.ndarray, str]]:
        """(x, y, colour) of the lines drawing *group*'s epochs: each epoch
        offset by its number in the group times the offsets; one line per
        colour, the epochs separated by NaN."""
        options = getattr(self, "_drawn_options", None) or self.options
        traces = []
        for data in group.arrays:
            y = shown_values(data, group.channel)
            if y is not None and y.size:
                traces.append((x_values(data, y.size), np.asarray(y, dtype=float)))
        if options.reverse:  # the last epoch first: drawn first, not offset, red
            traces.reverse()
        n = len(traces)
        colors = min(n, RAINBOW_COLORS) if options.rainbow else 1
        lines = []
        for c in range(colors):
            xs, ys = [], []
            for i in range(n):
                if colors > 1 and i * colors // n != c:
                    continue
                x, y = traces[i]
                xs += [x + i * options.x_offset, [np.nan]]
                ys += [y + i * options.y_offset, [np.nan]]
            if not xs:
                continue
            fraction = (c + 0.5) / colors if colors > 1 else 0.0
            if options.reverse_colors:  # violet first, red last
                fraction = 1.0 - fraction if colors > 1 else 1.0
            color = (rainbow_color(fraction).name() if options.rainbow
                     else self._channel_style(group).get("plot_trace_color", options.color))
            lines.append((np.concatenate(xs), np.concatenate(ys), color))
        return lines

    def show_selected(self, selected: Selected, options: PlotOptions | None = None) -> None:
        """Draw *selected* with *options* (default: :attr:`options`, Plot…'s
        answer; e.g. one color for Main2's outputs)."""
        self.shown = selected
        self._drawn_options = options or self.options
        self.title_label.setText(selected.title)
        if self.graphics is None:
            return
        self.graphics.clear()
        self.plots = []
        self._groups = []
        groups = [g for g in selected.groups if g.arrays]
        for row, group in enumerate(groups):
            plot = self.graphics.addPlot(row=row, col=0)
            for axis in ("left", "bottom"):  # units as they are: ms, not "kms"
                plot.getAxis(axis).enableAutoSIPrefix(False)
            if self.plots:
                plot.setXLink(self.plots[0])
            self.plot_menu.attach(plot, row)  # its ⋯ menu, for this row
            style = self._channel_style(group)  # its channel's own (#467)
            if group.background:  # e.g. an average's epochs, behind it
                xs, ys = [], []
                for data in group.background:
                    y = shown_values(data, None)
                    if y is not None and y.size:
                        xs += [x_values(data, y.size), [np.nan]]
                        ys += [np.asarray(y, dtype=float), [np.nan]]
                if xs:
                    behind = (light(style["plot_overlay_color"])
                              if "plot_overlay_color" in style else self.background_color)
                    back = plot.plot(np.concatenate(xs), np.concatenate(ys),
                                     pen=pg.mkPen(behind,
                                                  width=style.get("plot_overlay_width", 1.0)),
                                     connect="finite")
                    back.setClipToView(True)
                    _draw_as_segments(back)
            colors = self._array_colors(group)
            self._draw_bands(plot, group, colors)  # e.g. ± SEM, behind the average
            if group.legend:  # each array named: e.g. Set1's and Set2's averages
                if row == 0:
                    plot.addLegend(offset=(-10, 10))
                for data, color in zip(group.arrays, colors):
                    y = shown_values(data, group.channel)
                    if y is None or not y.size:
                        continue
                    curve = plot.plot(x_values(data, y.size), np.asarray(y, dtype=float),
                                      connect="finite", name=data.name if row == 0 else None,
                                      **self._trace_kwargs(style, color))
                    curve.setClipToView(True)
                    _draw_as_segments(curve)
            else:
                for x, y, color in self._lines(group):
                    curve = plot.plot(x, y, connect="finite", **self._trace_kwargs(style, color))
                    curve.setClipToView(True)
                    _draw_as_segments(curve)
            first = group.arrays[0]
            units = first.yscale.units or None
            plot.setLabel("left", f"{group.label}  {first.yscale.label or ''}".strip(),
                          units=units)
            if row == len(groups) - 1:
                plot.setLabel("bottom", first.xscale.label or "",
                              units=first.xscale.units or None)
            else:
                plot.getAxis("bottom").setStyle(showValues=False)
            self.plots.append(plot)
            self._groups.append(group)
        self.plot_menu.apply_ranges()  # each row's kept range, or fitted

    # --- the ⋯ menu (#467) ----------------------------------------------------

    def _rows(self) -> list:
        """A row per plot: its channel's kept range, or (an output, Data)
        its own for the session, by its label."""
        rows = []
        for plot, group in zip(self.plots, self._groups):
            channel = group.channel
            if isinstance(channel, NMChannel):
                rows.append(RangeRow(
                    f"Channel {channel.title}", plot.getViewBox(),
                    lambda c=channel: (c.plot_style.get("plot_xrange"),
                                       c.plot_style.get("plot_yrange")),
                    lambda x, y, c=channel: c.set_plot_style(plot_xrange=x, plot_yrange=y),
                    plot))
            else:
                rows.append(RangeRow(
                    group.label, plot.getViewBox(),
                    lambda k=group.label: self._session_kept.get(k, (None, None)),
                    lambda x, y, k=group.label: self._keep_session(k, x, y),
                    plot))
        return rows

    # --- a channel's trace style (#467) ----------------------------------------

    @staticmethod
    def _channel_style(group: ChannelArrays) -> dict:
        """*group*'s channel's own trace style (its plot settings; none: {}).
        Main2 draws the channel's epochs with it; where it sets none, as
        Plot... says (one colour or a rainbow), 1 wide."""
        channel = group.channel
        if not isinstance(channel, NMChannel):
            return {}
        return {k: v for k, v in channel.plot_style.items() if k in PLOT_STYLE_KEYS}

    @staticmethod
    def _trace_kwargs(style: dict, color: str) -> dict:
        """pyqtgraph plot() arguments for a line in *color*, as *style* says."""
        line = style.get("plot_trace_line", "solid")
        symbol = style.get("plot_trace_symbol", "none")
        if line == "none" and symbol == "none":
            symbol = "circle"  # neither: the trace would not be seen
        return {"pen": line_pen(color, style.get("plot_trace_width", 1.0), line),
                **symbol_kwargs(color, symbol, style.get("plot_trace_symbol_size", 6.0))}

    # --- Plot Settings... (#467) ---------------------------------------------------

    def trace_defaults(self) -> dict:
        """Settings › Plot's trace style: a channel's defaults, as on the Plot."""
        from pyneuromatic.core.nm_settings import NMSettings

        settings = self.settings if self.settings is not None else NMSettings()
        return {key: getattr(settings, key) for key in PLOT_STYLE_KEYS}

    def edit_plot_settings(self) -> None:
        """Plot Settings...: a channel's settings (its trace style and
        ranges, as the Plot's dialog: one command); a row without a channel
        (an output, Data), its ranges for the session. The row right-clicked,
        or (from ⋯) each row, a dialog each; Cancel stops."""
        indices = self.plot_menu.acting_indices(len(self.plots))
        changed = False
        for i in indices:
            plot, group = self.plots[i], self._groups[i]
            shown = plot.getViewBox().viewRange()
            channel = group.channel
            if isinstance(channel, NMChannel):
                overrides = channel.plot_style
                values = self._ask_plot_settings(f"Channel {channel.title}",
                                                 self.trace_defaults(), overrides, shown, True)
                if values is None:
                    break
                changes = {k: v for k, v in values.items() if v != overrides.get(k)}
                if changes:
                    channel.set_plot_style(**changes)
                    changed = True
            else:
                x_kept, y_kept = self._session_kept.get(group.label, (None, None))
                kept = {k: v for k, v in (("plot_xrange", x_kept), ("plot_yrange", y_kept))
                        if v is not None}
                values = self._ask_plot_settings(group.label, {}, kept, shown, False)
                if values is None:
                    break
                self._keep_session(group.label, values.get("plot_xrange"),
                                   values.get("plot_yrange"))
                changed = True
        if changed and self.shown is not None:
            self.show_selected(self.shown, self._drawn_options)  # its style, its ranges

    def _ask_plot_settings(self, owner, defaults, overrides, shown,
                           style_shown: bool) -> dict | None:
        """The Plot Settings dialog (replaced in tests): every setting, None
        for a default; None if cancelled."""
        from pyneuromatic.gui.plot_settings_dialog import PlotSettingsDialog

        dialog = PlotSettingsDialog(owner, defaults, overrides, shown, parent=self,
                                    style_shown=style_shown)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        return dialog.values()

    def _keep_session(self, label: str, x_range, y_range) -> None:
        if x_range is None and y_range is None:
            self._session_kept.pop(label, None)
        else:
            self._session_kept[label] = (x_range, y_range)

    def _array_colors(self, group: ChannelArrays) -> list[str]:
        """Each of *group*'s arrays' colour, when each is its own line (a
        legend): in a rainbow, else the Plot's colour."""
        options = getattr(self, "_drawn_options", None) or self.options
        n = len(group.arrays)
        if not group.legend or n < 2 or not options.rainbow:
            return [self._channel_style(group).get("plot_trace_color", options.color)] * n
        fractions = [(i + 0.5) / n for i in range(n)]
        if options.reverse_colors:
            fractions = [1.0 - f for f in fractions]
        return [rainbow_color(f).name() for f in fractions]

    def _draw_bands(self, plot, group: ChannelArrays, colors: list[str] | None = None) -> None:
        """A shaded band from each array - its error to + its error (an
        average's ± Stdv or ± SEM), in the trace color, see-through."""
        options = getattr(self, "_drawn_options", None) or self.options
        colors = colors or [options.color] * len(group.arrays)
        for data, error, trace_color in zip(group.arrays, group.errors, colors):
            y = shown_values(data, group.channel)
            if error is None or y is None or not y.size:
                continue
            n = min(len(y), len(error))
            x = x_values(data, len(y))[:n]
            y = np.asarray(y[:n], dtype=float)
            error = np.asarray(error[:n], dtype=float)
            # The band's edges, in the plot (see-through: with no pen, there's
            # no outline for the band), then the band between
            clear = pg.mkPen((0, 0, 0, 0))
            upper = pg.PlotCurveItem(x, y + error, pen=clear)
            lower = pg.PlotCurveItem(x, y - error, pen=clear)
            plot.addItem(upper)
            plot.addItem(lower)
            color = QtGui.QColor(trace_color)
            color.setAlpha(70)
            plot.addItem(pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(color)))

    def clear(self) -> None:
        self.shown = None
        self.title_label.setText(self.EMPTY_TITLE)
        if self.graphics is not None:
            self.graphics.clear()
        self.plots = []
        self._groups = []
        self.plot_menu.update_actions()


class _SelectionTableModel(ChannelTableModel):
    """Read-only (a view of the selection); each array with its own
    channel's filters and transforms."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._channel_of: dict[int, NMChannel | None] = {}

    def set_selected(self, selected: Selected) -> None:
        self._channel_of = {id(d): g.channel for g in selected.groups for d in g.arrays}
        self.set_arrays(selected.arrays)

    def _values(self, column: int):
        data = self._columns[column - 1]
        return shown_values(data, self._channel_of.get(id(data)))

    def flags(self, index: QtCore.QModelIndex) -> QtCore.Qt.ItemFlag:
        return super().flags(index) & ~QtCore.Qt.ItemFlag.ItemIsEditable


class SelectionTable(ChannelTable):
    """Main2's table: an x column, then a column per array (channel by
    channel). Read-only: values are edited in the channel's Table."""

    EMPTY_TITLE = "Use Table in Main2 to list the selection's values"

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = _SelectionTableModel(self)
        self.view.setModel(self.model)
        self.view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.title_label.setText(self.EMPTY_TITLE)
        self.shown: Selected | None = None

    def show_selected(self, selected: Selected) -> None:
        self.shown = selected
        self.model.set_selected(selected)
        self.title_label.setText(selected.title)

    def clear(self) -> None:
        self.shown = None
        self.model.set_selected(Selected(""))
        self.title_label.setText(self.EMPTY_TITLE)


# --- Functions (#553) -----------------------------------------------------

# Plot's options, as a form (#555): how the selected epochs are drawn
PLOT_PARAMS = (
    NMParam("colors", CHOICE, "Color", default="rainbow",
            choices=(("rainbow", "Rainbow"), ("one", "One color")),
            tip="Plot epochs from red to violet"),
    NMParam("color", COLOR, "One color", default="#000000", when=("colors", "one"),
            tip="Plot epochs in one color"),
    NMParam("reverse_colors", BOOLEAN, "Reverse colors", default=False,
            when=("colors", "rainbow"),
            tip="Rainbow from violet to red (the first epoch violet)"),
    NMParam("x_offset", NUMBER, "X offset", default=0.0, finite=True,
            tip="Apply a virtual offset to each epoch's x-value (0: overlaid)"),
    NMParam("y_offset", NUMBER, "Y offset", default=0.0, finite=True,
            tip="Apply a virtual offset to each epoch's y-value (0: overlaid)"),
    NMParam("reverse", BOOLEAN, "Reverse order", default=False,
            tip="Plot the last epoch first, the first epoch last"),
)


def plot_options(values: dict[str, Any]) -> PlotOptions:
    """Plot's form values as :class:`PlotOptions`."""
    return PlotOptions(color=values["color"], rainbow=values["colors"] == "rainbow",
                       x_offset=values["x_offset"], y_offset=values["y_offset"],
                       reverse=values["reverse"],
                       reverse_colors=values.get("reverse_colors", False))


# Main1's entries, in one list as Stats' measures, groups divided: (what it
# does, its NMMainOp or None, its form's parameters)
DISPLAY = {
    "Plot": ("Plot selected arrays", PLOT_PARAMS),
    "Table": ("Create a table of selected arrays", ()),
}

# Main1's functions: (what it makes, its NMMainOp, whose PARAMS its form shows).
# They work point by point across the selected arrays (a channel's epochs,
# or a Data Set's arrays), not along one array: e.g. Sum's first point is the
# sum of the arrays' first points
POINTWISE = "Compute the {} along each data point of the selected arrays"
FUNCTIONS = {
    "Average": (POINTWISE.format("average"), NMMainOpAverage),
    "Sum": (POINTWISE.format("sum"), NMMainOpSum),
    "SumSqr": (POINTWISE.format("sum of squares"), NMMainOpSumSqr),
    "Min": (POINTWISE.format("minimum"), NMMainOpMin),
    "Max": (POINTWISE.format("maximum"), NMMainOpMax),
    # A copy of each selected array, a data series of the folder (#631)
    "Copy": ("Copy the selected arrays, a new array for each (e.g. to keep "
             "them before an operation changes them)", NMMainOpCopy),
    "Concatenate": ("Compute one long array of the selected arrays joined end to end",
                    NMMainOpConcatenate),
    # One output per selected array (or, Histogram, of them all), data series
    # of the folder (#563, #616)
    "Inequality": ("Test each point of the selected arrays (e.g. y > a), making "
                   "an array of the results for each", NMMainOpInequality),
    "Histogram": ("Compute the distribution of the values of each selected "
                  "array, or of them all together", NMMainOpHistogram),
}

# Main1's operations (#557): they change the selected arrays themselves
# (what each does, its NMMainOp)
OPERATIONS = {
    "Arithmetic": ("apply an arithmetic operation to the selected arrays, e.g. + 1 or * 2",
                   NMMainOpArithmetic),
    "Arithmetic by Array": ("apply a reference array to the selected arrays, "
                            "point by point (e.g. subtract an average) or a "
                            "value per array (e.g. subtract each array's Stats "
                            "baseline mean)", NMMainOpArithmeticByArray),
    "Replace Values": ("replace a value in the selected arrays with another, "
                       "e.g. NaN with 0", NMMainOpReplaceValues),
    "Baseline": ("subtract a baseline window's mean", NMMainOpBaseline),
    "Normalize": ("scale selected arrays so they span from Low to High "
                  "(0 to 1 by default)", NMMainOpNormalize),
    "dF/F": ("ΔF over F0, (F - F0) / F0, where F0 is a baseline mean", NMMainOpDFOF),
    "Rescale Y": ("convert the y units of the selected arrays (e.g. pA to nA)",
                  NMMainOpRescale),
    "Smooth": ("smooth selected arrays (boxcar, binomial, Savitzky-Golay)", NMMainOpSmooth),
    "Filter": ("filter selected arrays (Butterworth, Bessel, notch)", NMMainOpFilter),
    "Differentiate": ("compute each array's derivative", NMMainOpDifferentiate),
    "Integrate": ("compute each array's running integral", NMMainOpIntegrate),
    # The Points operations (#559), listed apart (POINTS)
    "Insert Points": ("insert points into the selected arrays",
                      NMMainOpInsertPoints),
    "Delete Points": ("delete points from the selected arrays",
                      NMMainOpDeletePoints),
    "Crop": ("keep the points of the selected arrays from X begin to X end, "
             "deleting the rest (their x start becomes X begin's point)", NMMainOpCrop),
    "Delete NaNs": ("delete NaN (or ±inf) points from the selected arrays "
                    "(they get shorter)", NMMainOpDeleteNaNs),
    "Redimension": ("set the number of points of the selected arrays "
                    "(cut or padded at the end)", NMMainOpRedimension),
    "Reverse": ("reverse the order of the points of the selected arrays",
                NMMainOpReverse),
    "Rotate": ("rotate points of the selected arrays, wrapping round: "
               "rotated by 1, each point moves one later and the last becomes "
               "the first; by -1, each moves one earlier and the first becomes "
               "the last", NMMainOpRotate),
    # The X scale operations (#561), listed apart (XSCALE)
    "Rescale X": ("convert the x-scale units of the selected arrays (e.g. s to ms)",
                  NMMainOpRescaleX),
    "Set X Start": ("set the x-scale start of the selected arrays, or shift it by a "
                    "value (e.g. by -10 to move x = 10 to 0)", NMMainOpSetXStart),
    "Resample": ("resample the selected arrays to a new sample interval "
                 "(anti-aliased)", NMMainOpResample),
    "Interpolate": ("interpolate the selected arrays onto a common x axis "
                    "(each channel's), or onto a template array's x values",
                    NMMainOpInterpolate),
    "Align": ("shift the x-start of the selected arrays so their reference x values "
              "line up (e.g. a Stats2 onset time per epoch, at x = 0)", NMMainOpAlign),
}
# Operations a channel's Filter & Transform also has, applied virtually
# (pyneuromatic.core.nm_transform): Main1 points to it
ALSO_VIRTUAL = ("Baseline", "Normalize", "dF/F", "Smooth", "Filter",
                "Differentiate", "Integrate")
POINTS = ("Insert Points", "Delete Points", "Delete NaNs", "Crop", "Redimension",
          "Reverse", "Rotate")
XSCALE = ("Rescale X", "Set X Start", "Resample", "Interpolate", "Align")
# Operations that change only the x scale (start, delta, units), not the
# values: undone by running them again (e.g. s back to ms), so not
# "permanent", nor asked about
SCALE_ONLY = ("Rescale X", "Set X Start", "Align")
# Points operations drawn on the Plot (#559): Delete Points' points, a range
# (first point, number of points); Insert Points' place, a line (its point)
POINT_RANGES = {
    "Delete Points": ("index", "n_points", "#dc2626"),
    "Insert Points": ("index", None, "#16a34a"),
}
# Outputs that can be plotted with the arrays they were made from behind them
BACKGROUND_PREFIXES = ("Avg_", "Min_", "Max_")


def main_output_series(folder) -> list[str]:
    """*folder*'s data series of Main outputs (#616), e.g. Avg_Record_All_,
    IQ_Record: each array made by Main; not an average's Stdv_, Var_ or
    SEM_ (shown as its bands)."""
    names = []
    for name, series in folder.dataseries.items():
        arrays = [d for c in series.channels.values() for d in c.data]
        if not arrays or not all(made_by_main(d) for d in arrays):
            continue
        if name.startswith(COMPANIONS) and any(
                name[len(c):] in folder.dataseries for c in COMPANIONS if name.startswith(c)):
            continue
        names.append(name)
    return names


# A Series list entry of every selection's outputs of one function and source
# (e.g. Avg_Record_All_, Avg_Record_S1_, Avg_Record_S2_), to compare them
ALL_SELECTIONS = " (all selections)"
_COMBINED_KEY = re.compile(r"^NMMain: (\w+)\(.*\); from (.+), selection (\S+)$")


def combined_groups(folder, names: list[str]) -> dict[str, list[str]]:
    """Main output data series *names* of one function and source but other
    selections, two or more, by their Series list entry, e.g. {"Avg_Record
    (all selections)": ["Avg_Record_All_", "Avg_Record_S1_", ...]}."""
    groups: dict[tuple, list[str]] = {}
    for name in names:
        series = folder.dataseries.get(name)
        first = next((d for c in series.channels.values() for d in c.data), None)
        found = _COMBINED_KEY.match(main_key(first) or "")
        if found:  # an Average's (Sum's...); not an output per array
            groups.setdefault((found.group(1), found.group(2)), []).append(name)
    entries = {}
    for (function, source), members in groups.items():
        if len(members) < 2:
            continue
        common = os.path.commonprefix(members)  # whole parts: Avg_Record, not Avg_Record_S
        stem = common[:common.rfind("_")].rstrip("_") or f"{function} of {source}"
        entries[stem + ALL_SELECTIONS] = members
    return entries


def light(color: str, amount: float = 0.55) -> str:
    """*color* mixed with white (*amount* of white): the data behind an
    average, so it stands out on top."""
    c = QtGui.QColor(color)
    mix = [round(v + (255 - v) * amount) for v in (c.red(), c.green(), c.blue())]
    return QtGui.QColor(*mix).name()


POINTWISE_FUNCTIONS = ("Average", "Sum", "SumSqr", "Min", "Max")
# Main1's list: its groups, in order, divided: Display; the functions, which
# make arrays shown in Main2; the Points operations, which change an
# array's points (#559); the other operations
LIST_GROUPS = (
    tuple(DISPLAY),
    POINTWISE_FUNCTIONS,  # Average... point by point across the arrays
    tuple(name for name in FUNCTIONS if name not in POINTWISE_FUNCTIONS),
    POINTS,
    XSCALE,
    tuple(name for name in OPERATIONS if name not in POINTS + XSCALE),
)

def entry_params(name: str) -> tuple:
    """An entry's parameters (Plot's options, an NMMainOp's PARAMS)."""
    if name in DISPLAY:
        return DISPLAY[name][1]
    return (FUNCTIONS.get(name) or OPERATIONS[name])[1].PARAMS


def make_function(name: str, values: dict[str, Any], ignore_nans: bool = True):
    """Function or operation *name*'s NMMainOp from its form's *values*, and
    Ignore NaNs (Settings › Main) if it has a use for it."""
    import inspect
    op_class = (FUNCTIONS.get(name) or OPERATIONS[name])[1]
    kwargs = op_class.form_keywords(keywords(op_class.PARAMS, values))
    if (op_class is not NMMainOpConcatenate
            and "ignore_nans" in inspect.signature(op_class.__init__).parameters):
        kwargs["ignore_nans"] = ignore_nans
    return op_class(**kwargs)


# In x units but not one x position per array, so no use to Align: the
# Spike tool's mean ISI (a duration), all spike times (raster), first spike
NOT_X_POSITIONS = ("SP_isi", "SP_RX", "SP_first")


def is_same_length(data: NMData | None, size: int) -> bool:
    """*data* can be applied point by point to arrays of *size* points:
    numbers, 1-D, as many points (Arithmetic by Array, #563)."""
    values = getattr(data, "nparray", None)
    return (isinstance(values, np.ndarray) and values.ndim == 1
            and values.dtype.kind in "biuf" and values.size == size)


# Stats results in y units, to apply a value per array (#566): a value
# (_y, e.g. ST_w0_mean_y, ST_w0_bsln_y), minus the baseline's (_dy), a
# std or sem, a slope's intercept (_b); not x (_x, _dx), point numbers
# (_i, _i0, _i1), counts (_n, _nans, _infs) or a variance (y units²)
Y_MEASURES = ("_y", "_dy", "_std", "_sem", "_b")


def is_row_per_array(folder, name: str, arrays: list) -> bool:
    """Array *name* can be applied a value per array to *arrays* (#566): a
    Stats y measure (:data:`Y_MEASURES`; numbers, 1-D, a value per row of
    its subfolder's ST_data_names) with a row for each of them."""
    if not name.endswith(Y_MEASURES) or not arrays:
        return False
    rows = stats_rows(folder, name)
    if rows is None or not is_same_length(find_array(folder, name), len(rows)):
        return False
    return all(row_of(rows, d) is not None for d in arrays)


def is_x_values(data: NMData | None, xunits: str) -> bool:
    """*data* looks like x values for Align (#561): numbers in the selected
    arrays' x units (e.g. ms), e.g. Stats2's ST_w0_..._x; not a duration
    (..._dx, e.g. a rise time). Without x units: any numbers but a duration.
    A Stats ..._x array without units (saved before #561) is listed too; a
    Stats array only if it's an x measure (..._x): not its y values,
    point numbers (_i, _i0, _i1) or counts (_n, _nans, _infs), whatever
    the units."""
    values = getattr(data, "nparray", None)
    if (not isinstance(values, np.ndarray) or values.ndim != 1 or values.size == 0
            or values.dtype.kind not in "biuf" or data.name.endswith("_dx")
            or data.name in NOT_X_POSITIONS):
        return False
    if data.name.startswith("ST_") and not data.name.endswith("_x"):
        return False  # a Stats y value, point number (_i...) or count (_n...)
    units = data.yscale.units
    return not xunits or units == xunits or (not units and data.name.endswith("_x"))


class Main2Panel(ResultsPanel):
    """Main2: a data series of Main outputs (e.g. Avg_Record_S1_) and an
    array of it, to Plot or Table (#553, #616)."""

    TOOL_NAME = "Main"
    PANEL_NAME = "Main2"
    OBJECT_PREFIX = "main2"
    EXAMPLE_ARRAY = "Avg_Record_All_A0"
    # First in the Array list of a data series of several epochs (e.g.
    # IQ_Record, an array each; or a run each): its arrays overlaid
    ALL_EPOCHS = "All (overlaid)"

    # The output chosen, to plot: its data series' arrays (a Selected)
    outputs_plot_requested = QtCore.pyqtSignal(object)

    def __init__(self, manager: NMManager, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(manager, parent)
        self.form_layout.itemAt(0, QtWidgets.QFormLayout.ItemRole.LabelRole).widget() \
            .setText("Series")
        self.folder_combo.setToolTip("The folder's data series of Main outputs")
        self.plot_action.setToolTip("Plot selected array")
        self.table_action.setToolTip("List the data series' arrays in the Table panel")
        # A data series of the folder: its arrays, renamed or copied as any
        # data series' (the strip's Data Series ⋯)
        self.rename_folder_action.setVisible(False)
        self.copy_folder_action.setVisible(False)
        self.notes_folder_action.setToolTip("Show the notes of the data series' first array")
        self.delete_folder_action.setToolTip("Delete the data series and its arrays")
        self.browse_folder_action.setToolTip("Show the data series in the browser")
        self.folder_menu_button.setToolTip("Data series actions")
        self.refresh()

    # --- the Series list (the panel's Folder list) -------------------------------

    def _listed_names(self) -> list[str]:
        if self._folder is None:
            return []
        names = main_output_series(self._folder)
        self._combined = combined_groups(self._folder, names)
        return list(self._combined) + names  # comparisons first

    def _list_order(self, names: list[str]) -> list[str]:
        combined = [n for n in names if n in self._combined]  # still first
        return (list_order.ordered(combined)
                + list_order.ordered([n for n in names if n not in self._combined]))

    def members(self) -> list[NMDataSeries]:
        """The data series chosen: one, or (… (all selections)) several."""
        name = self.folder_combo.currentData()
        if self._folder is None or name is None:
            return []
        names = getattr(self, "_combined", {}).get(name, [name])
        return [s for s in (self._folder.dataseries.get(n) for n in names) if s is not None]

    def combined(self) -> bool:
        """An "… (all selections)" entry is chosen."""
        return self.folder_combo.currentData() in getattr(self, "_combined", {})

    def series(self) -> NMDataSeries | None:
        """The data series chosen in the Series list (None for an "…
        (all selections)" entry: see :meth:`members`)."""
        members = self.members()
        return members[0] if len(members) == 1 and not self.combined() else None

    def toolfolder(self):
        return None  # no subfolder: the folder's data series

    def show_series(self, name: str | None) -> None:
        """Show data series *name*, e.g. the one a run just made."""
        self.refresh(select=name)

    def _message(self) -> str:
        if self._folder is None:
            return "Select a folder to see its Main outputs."
        if not self.members():
            return self.no_results_message()
        return ""

    def _array_key(self) -> tuple | None:
        name = self.folder_combo.currentData()
        if self._folder is None or name is None:
            return None
        return (self._folder.name, name)

    def _update_folder_actions(self) -> None:
        usable = self.series() is not None  # one data series (not a comparison)
        self.notes_folder_action.setEnabled(usable)
        for action in (self.delete_folder_action, self.browse_folder_action):
            action.setEnabled(usable and self._folder_actions is not None)

    def show_folder_notes(self) -> None:
        data = self.chosen_data() or next(iter(self._arrays()), None)
        if data is not None:
            self._open_notes(data.notes, notes_owner(data))

    def delete_folder(self) -> None:
        """Delete… the data series and its arrays (asked first)."""
        series = self.series()
        if series is None or self._folder is None:
            return
        n = len(self._arrays())
        if not self._confirm_delete(
                f"Delete {series.name} and its {n} array{'s' * (n != 1)}?"):
            return
        names = [d.name for d in self._arrays()]
        self._folder.remove_dataseries(series.name, delete_data=True)
        for companion in COMPANIONS:  # an average's Stdv_, Var_, SEM_
            if companion + series.name in self._folder.dataseries:
                self._folder.remove_dataseries(companion + series.name, delete_data=True)
        for name in names:
            self._folder.sources.pop(name, None)
        self.refresh()
        self._notes_changed()

    def _confirm_delete(self, text: str) -> bool:
        """Asked before deleting (replaced in tests)."""
        answer = QtWidgets.QMessageBox.question(self, "Delete", text)
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    def show_folder_in_browser(self) -> None:
        series = self.series()
        if series is not None and self._folder_actions is not None:
            data = next(iter(self._arrays()), None)
            if data is not None:
                self._folder_actions.browse_requested.emit(data)

    def show_array_in_browser(self) -> None:
        data = self.chosen_data()
        if data is not None and self._folder_actions is not None:
            self._folder_actions.browse_requested.emit(data)

    # --- the Array list ------------------------------------------------------

    def _arrays(self) -> list[NMData]:
        """The chosen data series' arrays, epoch by epoch, each its channels
        (… (all selections): each data series' in turn)."""
        arrays = []
        for series in self.members():
            for epoch in series.epochs.keys():
                for channel in series.channels.keys():
                    data = series.get_data(channel, epoch)
                    if isinstance(data, NMData) and data not in arrays:
                        arrays.append(data)
        return arrays

    def _array_names(self) -> list[str]:
        names = [d.name for d in self._arrays()]
        several = sum(
            any(isinstance(series.get_data(c, e), NMData) for c in series.channels.keys())
            for series in self.members() for e in series.epochs.keys()) > 1
        return ([self.ALL_EPOCHS] if several else []) + names

    def listed_name(self, name: str) -> str:
        return name

    def _array_label(self, name: str) -> str:
        """An Average's (Sum's...) output with its run, its epoch's number,
        e.g. "Avg_Record_All_A1 (run 1)"; an output per array (e.g.
        IQ_RecordA3: from epoch 3) as it is."""
        data = self._folder.data.get(name) if self._folder is not None else None
        parsed = nmu.parse_data_name(name)
        if data is None or parsed is None or ", selection " not in (main_key(data) or ""):
            return name
        return f"{name} (run {parsed[2]})"

    def _plotted_arrays(self) -> list[NMData]:
        """The array chosen, or the data series' all (All (overlaid))."""
        if self.selected_array() == self.ALL_EPOCHS:
            return self._arrays()
        data = self.chosen_data()
        return [data] if data is not None else []

    def chosen_data(self) -> NMData | None:
        name = self.selected_array()
        if self._folder is None or not name:
            return None
        if name == self.ALL_EPOCHS:
            return next(iter(self._arrays()), None)
        return self._folder.data.get(name)

    def no_results_message(self) -> str:
        return (f"No Main outputs in {self._folder.name}: run a function in Main1 "
                "(e.g. Average).")

    # --- Plot ----------------------------------------------------------------

    def _add_plot_options(self, menu: QtWidgets.QMenu) -> None:
        # An average (or Min, Max) over the arrays it was made from
        self.background_action = menu.addAction("Plot with its data")
        self.background_action.setCheckable(True)
        self.background_action.setChecked(True)
        self.background_action.setToolTip(
            "Plot Average, Min or Max overlaid with their input data")
        self.background_action.toggled.connect(lambda _on: self.array_changed.emit())
        # An average with a band of its spread: ± Stdv (or from Var) or ± SEM;
        # one or neither
        self.error_actions: dict[str, QtGui.QAction] = {}
        for kind, label in (("stdv", "Plot ± Stdv"), ("sem", "Plot ± SEM")):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setToolTip(
                f"Plot Average ± {label[7:]} with a shaded band")
            action.toggled.connect(lambda on, k=kind: self._on_error_toggled(k, on))
            self.error_actions[kind] = action

    def _on_error_toggled(self, kind: str, on: bool) -> None:
        if on:  # one band at a time
            for other, action in self.error_actions.items():
                if other != kind and action.isChecked():
                    action.blockSignals(True)
                    action.setChecked(False)
                    action.blockSignals(False)
        self.array_changed.emit()

    def _update_array_tools(self, name: str | None) -> None:
        arrays = self._plotted_arrays()
        self.background_action.setEnabled(any(self._background_of(d.name) for d in arrays))
        for kind, action in self.error_actions.items():
            action.setEnabled(any(self._error_of(d.name, kind) is not None for d in arrays))

    def _error_of(self, name: str | None, kind: str) -> np.ndarray | None:
        """Average *name*'s Stdv (or the root of its Var) or SEM, if saved."""
        if self._folder is None or not name or not name.startswith("Avg_"):
            return None
        return spread_of(self._folder, name, kind)  # e.g. SEM_Avg_Record_All_A0 (#571)

    def _errors(self, outputs) -> list:
        """The band of each of *outputs*, as chosen (± Stdv or ± SEM)."""
        kind = next((k for k, a in self.error_actions.items() if a.isChecked()), None)
        return [self._error_of(d.name, kind) if kind else None for d in outputs]

    def error_label(self) -> str:
        """e.g. " ± SEM", for the plot's title (when one is drawn)."""
        kind = next((k for k, a in self.error_actions.items() if a.isChecked()), None)
        return {"stdv": " ± Stdv", "sem": " ± SEM"}.get(kind, "")

    def _background_of(self, name: str | None) -> list[NMData]:
        """The arrays output *name* was made from, if it's an average (or
        Min, Max) and they're still there."""
        if self._folder is None or not name or not name.startswith(BACKGROUND_PREFIXES):
            return []
        return [d for d in self._folder.sources.get(name, [])
                if getattr(d, "_container", None) is not None
                and d._container.get(d.name) is d]

    def _behind(self, outputs) -> list[NMData]:
        """What's plotted behind *outputs*: the arrays they were made from,
        with Plot with its data on (not when comparing selections' outputs
        overlaid: their data would hide them)."""
        if not self.background_action.isChecked() or (
                self.combined() and self.selected_array() == self.ALL_EPOCHS):
            return []
        return [d for output in outputs for d in self._background_of(output.name)]

    def selected_outputs(self) -> Selected | None:
        """The chosen output with its epoch's other channels (e.g.
        Avg_Record_All_A0 and Avg_Record_All_B0), or all overlaid (All
        (overlaid); comparing selections: each named in a legend); each over
        its data, if on."""
        data = self.chosen_data()
        members = self.members()
        if data is None or not members:
            return None
        if self.selected_array() == self.ALL_EPOCHS:
            channels = list(dict.fromkeys(c for s in members for c in s.channels.keys()))
            groups = []  # each channel's arrays overlaid
            for channel in channels:
                arrays = [d for d in self._arrays() if any(
                    s.get_data(channel, e) is d for s in members if channel in s.channels
                    for e in s.epochs.keys())]
                if arrays:
                    groups.append(ChannelArrays(channel, arrays, background=self._behind(arrays),
                                                errors=self._errors(arrays),
                                                legend=self.combined()))
            banded = any(e is not None for g in groups for e in g.errors)
            return Selected(self.folder_combo.currentData()
                            + (self.error_label() if banded else ""), groups)
        series = next((s for s in members if any(
            s.get_data(c, e) is data for c in s.channels.keys() for e in s.epochs.keys())),
            None)
        if series is not None:
            epoch = next((e for e in series.epochs.keys()
                          if any(series.get_data(c, e) is data for c in series.channels.keys())),
                         None)
            if epoch is not None:
                groups = []
                for channel in series.channels.keys():
                    found = series.get_data(channel, epoch)
                    if isinstance(found, NMData):
                        groups.append(ChannelArrays(channel, [found],
                                                    background=self._behind([found]),
                                                    errors=self._errors([found])))
                banded = any(e is not None for g in groups for e in g.errors)
                return Selected(f"{series.name}: {epoch}"
                                + (self.error_label() if banded else ""), groups)
        return Selected(data.name, [ChannelArrays(data.name, [data],
                                                  background=self._behind([data]),
                                                  errors=self._errors([data]))])

    def all_outputs(self) -> Selected | None:
        """Every array of the data series (or series compared), for its table."""
        arrays = self._arrays()
        if not arrays:
            return None
        return Selected(self.folder_combo.currentData(), [ChannelArrays("Outputs", arrays)])

    def plot_selected(self) -> None:
        selected = self.selected_outputs()
        if selected is not None:
            self.outputs_plot_requested.emit(selected)


class MainToolTab(SelectionRunTab):
    """Main1: Display (plot or table the strip's selection) and Functions
    (Average, Sum…, run on it). Main2: their outputs, data series of the
    folder (#616)."""

    RUN_TIP = ("Run the function on the selected arrays: some change them "
               "(e.g. Baseline, Filter), others save new arrays in the folder, "
               "as data series (e.g. Average, Histogram). Esc or Progress Cancel "
               "stops the run")

    # Its tab in the Plot and Table panels shows Main's plots and tables
    view_label = "Main2"

    _CONFIG_LABELS = {"ignore_nans": "Ignore NaNs", "overwrite": "Overwrite results",
                      "ask_before_changing": "Ask before changing arrays"}
    _CONFIG_TIPS = {
        "ignore_nans": "Functions ignore NaNs (otherwise a NaN input results "
                       "in a NaN output)",
        "ask_before_changing": "Ask before executing permanent operations on selected data (Baseline, Smooth...) ",
        "overwrite": "Functions replace their last outputs of the same name, e.g. "
                     "Set1's average (on), or add new ones: the next epoch, e.g. "
                     "Avg_Record_S1_A1, or run number, e.g. IQ1_RecordA3 (off)",
    }
    RANGE_COLOR = "#2563eb"  # as Stats' and Spike's

    def __init__(self, manager: NMManager, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Main", manager, parent)
        self._tool = manager.main  # nm.main

        self.mode_tabs = QtWidgets.QTabWidget(self)
        self.mode_tabs.setObjectName("mainModeTabs")
        self.use_tabs_for_parameters(self.mode_tabs)

        # Main1: Display, then Functions
        self.main1_page = QtWidgets.QWidget(self.mode_tabs)
        main1 = QtWidgets.QVBoxLayout(self.main1_page)
        main1.setContentsMargins(6, 8, 6, 8)
        # One list, as Stats' measures: Display, then Functions (then
        # Operations...), divided
        function_row = QtWidgets.QHBoxLayout()
        self.function_combo = QtWidgets.QComboBox(self.main1_page)
        self.function_combo.setObjectName("mainFunction")
        self.function_combo.addItem("Choose…", None)  # nothing yet, as Stats1's
        for group in LIST_GROUPS:
            self.function_combo.insertSeparator(self.function_combo.count())
            for name in group:
                what = (DISPLAY.get(name) or FUNCTIONS.get(name) or OPERATIONS[name])[0]
                self.function_combo.addItem(name, name)
                self.function_combo.setItemData(
                    self.function_combo.count() - 1,
                    what[:1].upper() + what[1:],  # beside its name: not repeated
                    QtCore.Qt.ItemDataRole.ToolTipRole)
        self.function_combo.setToolTip(
            "1) Choose function, 2) Set function parameters, 3) Run function on selected arrays")
        function_row.addWidget(self.function_combo)
        self.reset_button = QtWidgets.QPushButton("Reset", self.main1_page)
        self.reset_button.setToolTip("Reset function parameters to default values")
        self.reset_button.clicked.connect(lambda: self.form() and self.form().reset())
        function_row.addWidget(self.reset_button)
        function_row.addStretch(1)
        main1.addLayout(function_row)
        # What it makes, then its parameters: a form each, from their
        # descriptions (#555), kept as set
        self.function_info = QtWidgets.QLabel("", self.main1_page)
        self.function_info.setWordWrap(True)
        main1.addWidget(self.function_info)
        self.forms: dict[str, ParamForm] = {}
        self.form_stack = QtWidgets.QStackedWidget(self.main1_page)
        self.no_form = QtWidgets.QWidget(self.form_stack)  # "Choose…": nothing
        self.form_stack.addWidget(self.no_form)
        for name in list(DISPLAY) + list(FUNCTIONS) + list(OPERATIONS):
            form = ParamForm(entry_params(name), self.form_stack)
            form.ranges_changed.connect(self.ranges_changed)
            if name in POINT_RANGES:  # typed point numbers: the Plot's lines follow
                form.changed.connect(self.ranges_changed)
            if name == "Inequality":  # its a and b on the Plot follow
                form.changed.connect(self.levels_changed)
            if name == "Resample":  # the number of points after, as typed
                form.changed.connect(self._show_resample_note)
            if name == "Arithmetic by Array":  # its Array list follows Apply (#566)
                form.changed.connect(self._show_by_array_form)
            if name in FUNCTIONS:  # e.g. Inequality's condition: its outputs' names
                form.changed.connect(self._update_output_prefix)
            self.forms[name] = form
            self.form_stack.addWidget(form)
        main1.addWidget(self.form_stack)
        # A function's outputs' prefix (#616): suggested (shown greyed), or
        # typed; what it saves, or why it can't
        self.output_row = QtWidgets.QWidget(self.main1_page)
        output_layout = QtWidgets.QFormLayout(self.output_row)
        output_layout.setContentsMargins(0, 0, 0, 0)
        self.output_prefix_edit = QtWidgets.QLineEdit(self.output_row)
        self.output_prefix_edit.setObjectName("mainOutputPrefix")
        self.output_prefix_edit.setClearButtonEnabled(True)
        self.output_prefix_edit.setToolTip(
            "The outputs' names start with this (the data series they're in): "
            "empty, the one suggested; or type your own")
        self.output_prefix_edit.textChanged.connect(self._update_output_prefix)
        output_layout.addRow("Output prefix", self.output_prefix_edit)
        self.output_note = QtWidgets.QLabel("", self.output_row)
        self.output_note.setWordWrap(True)
        output_layout.addRow(self.output_note)
        main1.addWidget(self.output_row)
        main1.addStretch(1)
        self.mode_tabs.addTab(self.main1_page, "Main1")

        # Main2: the functions' outputs
        self.main2 = Main2Panel(manager, self.mode_tabs)
        self.main2_page = self.main2
        self.mode_tabs.addTab(self.main2, "Main2")

        # In the app window: the plot and table (Display's, or Main2's)
        self.plot_view = SelectionPlot()
        self.table_view = SelectionTable()
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        self.main2.results_changed.connect(self.results_changed)
        self.main2.outputs_plot_requested.connect(self._plot_outputs)
        self.main2.table_requested.connect(self._table_outputs)
        self.main2.array_changed.connect(self._on_output_chosen)
        self.run_finished.connect(self._on_run_finished)
        self.function_combo.currentIndexChanged.connect(self._on_function_changed)
        self.results_group.hide()
        self._on_function_changed()

    def _heading(self, text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text, self.main1_page)
        label.setStyleSheet("font-weight: bold;")
        return label

    # --- the app window -------------------------------------------------------

    def preferred_view(self) -> str:
        return "tool" if self.mode_tabs.currentWidget() is self.main2 else "channel"

    def lists_view(self) -> bool:
        return True  # Main2's tab, to switch to

    def has_results(self) -> bool:
        return (self.plot_view.shown is not None or self.table_view.shown is not None
                or self.main2.has_results())

    def bind_selection_model(self, model: Any) -> None:
        super().bind_selection_model(model)
        self.main2.bind_selection_model(model)

    def set_folder_actions(self, actions) -> None:
        self.main2.set_folder_actions(actions)  # its Folder ⋯ menu

    def set_settings(self, settings) -> None:
        super().set_settings(settings)
        self.plot_view.settings = settings  # Plot Settings...: a channel's defaults
        # One color starts as the Plot's trace color (Settings › Plot); an
        # average's data behind it, in the overlay color
        self.plot_view.options.color = getattr(settings, "plot_trace_color", "#000000")
        self.forms["Plot"].set_values({"color": self.plot_view.options.color})
        self.plot_view.background_color = light(
            getattr(settings, "plot_overlay_color", "#78909c"))
        self._on_mode_tab_changed(self.mode_tabs.currentIndex())

    def config_options(self) -> list[tuple]:
        """(key, label, value, tip) of each option in Settings › Main."""
        return [(key, label, bool(getattr(self._tool, key)), self._CONFIG_TIPS[key])
                for key, label in self._CONFIG_LABELS.items()]

    def set_config_option(self, key: str, value: Any) -> None:
        if key not in self._CONFIG_LABELS:
            raise KeyError(f"Main has no option {key!r}")
        setattr(self._tool, key, value)
        config = self._tool.config
        if config is not None and key in config._schema:
            setattr(config, key, value)
        self._update_output_prefix()  # e.g. Overwrite: the next epoch, or the last

    def _on_selection_changed(self, selection: dict[str, Any]) -> None:
        super()._on_selection_changed(selection)
        self._show_x_scale()
        self._update_output_prefix()

    # --- a function's outputs' prefix (#616) -----------------------------------

    def _output_function(self):
        """The chosen function's NMMainOp, if it saves outputs, else None."""
        name = self.entry()
        if name not in FUNCTIONS or not FUNCTIONS[name][1].WRITES_OUTPUTS:
            return None
        try:
            return make_function(name, self.form().values(), ignore_nans=self._tool.ignore_nans)
        except ValueError:  # e.g. an x range's begin after its end
            return None

    def _run_refused(self) -> str | None:
        return getattr(self, "_refused", None)

    def refresh_run_info(self) -> None:
        super().refresh_run_info()
        self._update_output_prefix()  # e.g. a set now of one epoch (#630)

    def _run_keys(self, targets: list[dict], selection: dict) -> dict:
        """The run keys :meth:`run_selection` would make of *selection*
        (its Data Set, Epoch Set or Group), or {}."""
        source, args = self._run_selection_args(targets, selection)
        try:
            return self._tool._run_selection_targets(
                source, args.get("channel"), args.get("epochs"), args.get("group"),
                args.get("group_operator"), args.get("data"))[1]
        except (KeyError, ValueError, TypeError, RuntimeError):
            return {}

    def typed_output_prefix(self) -> str | None:
        """The output prefix typed in Main1, or None (the one suggested)."""
        return self.output_prefix_edit.text().strip() or None

    def _update_output_prefix(self, *_args) -> None:
        """The Output prefix row, for a function that saves outputs: the
        suggested prefix (greyed), and what the run would save, or why it
        can't (e.g. a data series of other outputs)."""
        if not hasattr(self, "output_row"):
            return
        name = self.entry()
        shown = name in FUNCTIONS and FUNCTIONS[name][1].WRITES_OUTPUTS
        self.output_row.setVisible(bool(shown))
        self._refused = None  # e.g. an Average of one array (#630): Run greyed
        if not shown:
            self._lock_run()
            return
        note, warn, suggested, enabled = "", False, "", True
        op = self._output_function()
        try:
            planned = self._run_batches()
            targets = self._selected_targets() if planned is None else []
        except RuntimeError:
            planned, targets = None, []
        if planned is not None:  # All Sets / All Groups: each its own
            enabled, suggested = False, "one per set or group, suggested"
            for label, batch, selection in (planned[0] if op is not None else []):
                refused = self._tool.too_few(batch, op, self._run_keys(batch, selection))
                if refused is not None:
                    self._refused = f"{label}: {refused}"
                    break
        elif op is not None and targets:
            keys = self._run_keys(targets, self.selection)
            suggested = self._tool.suggested_prefix(targets, keys, op) or ""
            try:
                plan = self._tool.output_plan(targets, keys, self.typed_output_prefix(), op)
            except ValueError as error:
                note, warn = str(error), True
            else:
                names = plan["names"]
                note = "Saves " + ", ".join(names[:2]) + (" …" if len(names) > 2 else "")
            self._refused = self._tool.too_few(targets, op, keys)
        if self._refused is not None:  # said instead of what it'd save
            note, warn = self._refused, True
        self._lock_run()
        self.output_prefix_edit.setEnabled(enabled)
        self.output_prefix_edit.setPlaceholderText(suggested)
        self.output_note.setText(("⚠ " if warn else "") + note)
        self.output_note.setStyleSheet("color: #b45309;" if warn else "")

    def _show_x_scale(self) -> None:
        """The forms' points in x (e.g. Rotate by 10 points "(= 5 ms)"), by
        the first selected array's x scale (#559)."""
        try:
            targets = self._selected_targets()
        except RuntimeError:
            targets = []
        arrays = [t["data"] for t in targets if t.get("data") is not None]
        self._selected_arrays = arrays
        data = arrays[0] if arrays else None
        scale = XScale.of(data) if data is not None else None
        # Redimension: the arrays' number of points now
        sizes = sorted({int(d.nparray.size) for d in arrays
                        if hasattr(d.nparray, "size")})
        if "Redimension" in getattr(self, "forms", {}):
            self.forms["Redimension"].set_note("n_points", (
                "" if not sizes else f"currently {sizes[0]} points" if len(sizes) == 1
                else f"currently {sizes[0]} to {sizes[-1]} points"))
        self._x_scale = scale
        for form in getattr(self, "forms", {}).values():
            form.set_x_scale(scale)
        if hasattr(self, "forms"):
            self._show_xscale_forms()
            self.ranges_changed.emit()  # Delete / Insert Points' x follow

    def _show_xscale_forms(self) -> None:
        """The X scale operations' forms (#561): the arrays Align and
        Interpolate can pick (the folder's and its subfolders', e.g. Stats2
        outputs), and what the selected arrays have now."""
        folder = self.selection.get("folder")
        names = array_names(folder)
        arrays = getattr(self, "_selected_arrays", [])
        xunits = arrays[0].xscale.units if arrays else ""
        # Align: x values, one per selected array, in order: as many
        align = [n for n in names if is_x_values(find_array(folder, n), xunits)
                 and (not arrays or is_same_length(find_array(folder, n), len(arrays)))]
        self.forms["Align"].set_array_names("values_array", align)
        n = len(arrays)
        self.forms["Align"].set_note("values_array", (
            "" if not arrays else f"arrays of {n} x value{'s' * (n != 1)}, one per selected array"
            if align else f"no array of {n} x value{'s' * (n != 1)} (one per selected array)"))
        self.forms["Interpolate"].set_array_names("template_name", names)
        self._show_by_array_form()
        xunits = sorted({d.xscale.units or "" for d in arrays})  # Set X Start's
        self.forms["Set X Start"].set_note(
            "value", xunits[0] if len(xunits) == 1 else "(mixed units)" if xunits else "")
        for name, scale in (("Rescale X", "xscale"), ("Rescale Y", "yscale")):
            units = sorted({getattr(d, scale).units or "" for d in arrays})
            self.forms[name].set_note("from_units", (
                "" if not units
                else "currently " + ", ".join(u or "(none)" for u in units)))
        self._show_resample_note()

    def _show_by_array_form(self) -> None:
        """Arithmetic by Array's Array: point by point, only arrays as long
        as the selected ones (#563); a value per array, only Stats results
        with a row for each selected array (#566)."""
        folder = self.selection.get("folder")
        names = array_names(folder)
        arrays = getattr(self, "_selected_arrays", [])
        form = self.forms["Arithmetic by Array"]
        if form.control("apply").currentData() == "arrays":
            fits = [n for n in names if is_row_per_array(folder, n, arrays)]
            form.set_array_names("ref", fits)
            form.set_note("ref", (
                "" if not arrays else "Stats results with a row per selected array"
                if fits else "no Stats results with a row per selected array"))
            return
        sizes = sorted({int(d.nparray.size) for d in arrays
                        if hasattr(d.nparray, "size")})
        same = ([n for n in names if is_same_length(find_array(folder, n), sizes[0])]
                if len(sizes) == 1 else [])
        form.set_array_names("ref", same)
        form.set_note("ref", (
            "" if not sizes else f"arrays of {sizes[0]} points" if len(sizes) == 1
            else "the selected arrays differ in length: none can be used"))

    def _show_resample_note(self) -> None:
        """Resample: the arrays' interval and number of points now, and
        after (as typed)."""
        arrays = [d for d in getattr(self, "_selected_arrays", [])
                  if hasattr(d.nparray, "size")]
        form, text = self.forms["Resample"], ""
        if arrays:
            first = arrays[0]
            deltas = sorted({d.xscale.delta for d in arrays})
            sizes = sorted({int(d.nparray.size) for d in arrays})
            units = f" {first.xscale.units}" if first.xscale.units else ""
            text = "currently " + (f"{deltas[0]:g}{units}" if len(deltas) == 1
                                   else "mixed intervals")
            text += (f", {sizes[0]} points" if len(sizes) == 1
                     else f", {sizes[0]} to {sizes[-1]} points")
            try:
                new = float(form.control("delta").text())
            except ValueError:
                new = 0.0
            if new > 0 and len(deltas) == 1 and len(sizes) == 1:
                text += f"; then about {round(sizes[0] * deltas[0] / new)}"
        form.set_note("delta", text)

    def refresh(self) -> None:
        """The data changed (e.g. arrays deleted or edited): drawn again."""
        super().refresh()
        self._show_x_scale()
        self._update_output_prefix()  # e.g. a data series of outputs deleted
        self.main2.refresh()
        for view in (self.plot_view, self.table_view):
            if view.shown is not None:
                kept = self._still_there(view.shown)
                if kept.arrays:
                    view.show_selected(kept)
                else:  # all gone (e.g. their folder deleted): cleared, as Stats2's
                    view.clear()

    def showEvent(self, event) -> None:
        """Back on the Main tab: its array pickers list the folder's arrays
        now, e.g. a Stats run's new ST_ arrays (Align, Interpolate,
        Arithmetic by Array, #566); another tool's run doesn't refresh it."""
        super().showEvent(event)
        if hasattr(self, "forms"):
            self._show_xscale_forms()

    @staticmethod
    def _still_there(selected: Selected) -> Selected:
        """*selected* without arrays since deleted, or in a subfolder or
        folder since deleted (e.g. the only folder)."""
        def kept(data):
            item = data
            while not isinstance(item, NMManager):  # up to the manager: each in place
                container = getattr(item, "_container", None)
                if container is None or container.get(item.name) is not item:
                    return False
                item = getattr(item, "_parent", None)
                if item is None:
                    return False
            return True
        groups = []
        for g in selected.groups:
            pairs = [(d, e) for d, e in zip(g.arrays, g.errors or [None] * len(g.arrays))
                     if kept(d)]
            groups.append(ChannelArrays(g.label, [d for d, _e in pairs], g.channel,
                                        [d for d in g.background if kept(d)],
                                        [e for _d, e in pairs], legend=g.legend))
        return Selected(selected.title, groups)

    def _on_mode_tab_changed(self, _index: int) -> None:
        # Run (and its Progress) belong to Main1; the status stays, as on
        # Stats2's and Spike2's tabs; the view follows
        main1 = self.mode_tabs.currentWidget() is self.main1_page
        self.run_row.setVisible(main1)
        self.display_row.setVisible(main1 and self._settings is not None
                                    and (self.entry() in FUNCTIONS
                                         or self.entry() in OPERATIONS))
        self.view_requested.emit(self.preferred_view())

    # --- Display: the selection -----------------------------------------------

    def plot_selection(self) -> None:
        """Plot the selection in the Main2 tab, as Plot's form says, and show it."""
        try:
            selected = selected_arrays(self.selection)
        except RuntimeError as error:
            self.show_warning(str(error))
            return
        try:
            options = plot_options(self.forms["Plot"].values())
        except ValueError as error:  # e.g. an offset that isn't a number
            self.show_warning(str(error))
            return
        self.plot_view.options = options
        self.plot_view.show_selected(selected)
        self.results_changed.emit()  # its tab
        self.view_requested.emit("plot")

    def table_selection(self) -> None:
        """List the selection's values in the Main2 tab's table, and show it."""
        try:
            selected = selected_arrays(self.selection)
        except RuntimeError as error:
            self.show_warning(str(error))
            return
        self.table_view.show_selected(selected)
        self.results_changed.emit()
        self.view_requested.emit("table")

    # --- the function chosen: its form, and its x ranges on the Plot -----------

    def entry(self) -> str | None:
        """The entry chosen in Main1's list (e.g. "Plot", "Average"); None
        for "Choose…"."""
        return self.function_combo.currentData()

    def form(self) -> ParamForm | None:
        """The chosen entry's form (None: nothing chosen)."""
        name = self.entry()
        return self.forms[name] if name is not None else None

    def _on_function_changed(self, *_args) -> None:
        name = self.entry()
        if name in XSCALE + ("Arithmetic by Array",):  # its pickers: the arrays now
            self._show_xscale_forms()
        self.form_stack.setCurrentWidget(self.forms[name] if name else self.no_form)
        self.reset_button.setEnabled(name is not None)
        if name is None:
            self.function_info.setText(
                "Choose function: Plot, Average, Baseline, Filter…")
        elif name in DISPLAY:
            self.function_info.setText(DISPLAY[name][0])
        elif name in FUNCTIONS:
            self.function_info.setText(f"{FUNCTIONS[name][0]}.")
        else:
            info = (f"X scale only: {OPERATIONS[name][0]}. The y-values aren't changed."
                    if name in SCALE_ONLY
                    else f"Permanent operation: {OPERATIONS[name][0]}.")
            if name in ALSO_VIRTUAL:
                info += " See channel Filter & Transform to apply virtual operations."
            self.function_info.setText(info)
        self._on_mode_tab_changed(self.mode_tabs.currentIndex())  # Progress: functions'
        self.ranges_changed.emit()  # its x ranges on the Plot
        self.levels_changed.emit()  # Inequality's levels
        self._update_output_prefix()

    def plot_ranges(self) -> list[PlotRange]:
        # The chosen function's x ranges (draggable, locked or hidden: the
        # Plot's ⋯ › Tool Ranges & Levels)
        name, form = self.entry(), self.form()
        if form is None:
            return []
        ranges = [PlotRange(param.name,
                            param.label if param.label.startswith(name)
                            else f"{name} {param.label}",  # e.g. "Average X range"
                            begin, end, param.color)
                  for param, (begin, end) in form.x_ranges()]
        points = self._points_range(name, form)
        return ranges + ([points] if points is not None else [])

    def _points_range(self, name: str, form: ParamForm) -> PlotRange | None:
        """Delete Points' points as a range, or Insert Points' place as a
        line, by the first selected array's x scale (#559)."""
        scale = getattr(self, "_x_scale", None)
        if name not in POINT_RANGES or scale is None:
            return None
        at, count, color = POINT_RANGES[name]
        index = form.int_value(at)
        if index is None or index < 0:
            return None
        if count is None:  # a line: where the points go
            x = scale.x(min(index, scale.points or index), "position")
            return None if x is None else PlotRange(
                "points", f"{name} at point {index}", x, x, color, line=True)
        n = form.int_value(count)
        last = index + n - 1 if n is not None and n >= 1 else None
        if last is None or (scale.points is not None and index >= scale.points):
            return None
        if scale.points is not None:
            last = min(last, scale.points - 1)
        bgn, end = scale.x(index, "position"), scale.x(last, "position")
        if bgn is None or end is None:
            return None
        return PlotRange("points", f"{name} {index} to {last}", bgn, end, color)

    INEQUALITY_COLOR = "#7c3aed"

    def plot_levels(self, data) -> list[PlotLevel]:
        """Inequality's a (and b, for a range) as levels on the Plot (#563)."""
        if self.entry() != "Inequality":
            return []
        form = self.form()
        try:
            values = form.values()
        except ValueError:
            return []
        levels = [PlotLevel("a", "Inequality a", values["a"], self.INEQUALITY_COLOR)]
        if form._rows["b"][1].isEnabled():  # a range
            levels.append(PlotLevel("b", "Inequality b", values["b"],
                                    self.INEQUALITY_COLOR))
        return levels

    def set_plot_level(self, key: str, y: float, final: bool) -> None:
        """A dragged level: its box follows."""
        if self.entry() == "Inequality" and key in ("a", "b"):
            self.form().set_values({key: y})

    def set_plot_range(self, key: str, xbgn: float, xend: float, final: bool) -> None:
        """A dragged range: its boxes follow (Delete / Insert Points': its
        point numbers)."""
        form, name = self.form(), self.entry()
        if form is None:
            return
        scale = getattr(self, "_x_scale", None)
        if key == "points" and name in POINT_RANGES and scale is not None:
            at, count, _color = POINT_RANGES[name]
            first = scale.index(xbgn)
            values = {at: first}
            if count is not None:
                values[count] = max(scale.index(xend) - first + 1, 1)
            form.set_values(values)
            return
        form.set_x_range(key, xbgn, xend)

    # --- Functions: run on the selection, all channels at once -----------------

    def _on_run_clicked(self) -> None:
        name = self.entry()
        if not self._running and name is None:
            self.show_warning("Choose function: Plot, Average, Baseline, Filter…")
            return
        if not self._running and name in DISPLAY:  # Plot, Table: drawn, no run
            self.plot_selection() if name == "Plot" else self.table_selection()
            return
        if not self._running:  # first, the function, with its form's values
            try:
                values = self.form().values()
                op = make_function(name, values, ignore_nans=self._tool.ignore_nans)
            except ValueError as error:  # e.g. an x range's begin after its end
                self.show_warning(str(error))
                return
            if op.CHANGES_DATA and not self._may_change(name):
                return
            self._changing = self._run_targets() if op.CHANGES_DATA else []
            self._tool.op = op  # nm.main.op = ...
            typed = self.typed_output_prefix() if op.WRITES_OUTPUTS else None
            if typed is not None and self._run_batches() is None:
                try:
                    self._tool.output_prefix = typed  # nm.main.output_prefix = ... (#616)
                except ValueError as error:
                    self.show_warning(str(error))
                    return
        super()._on_run_clicked()

    def _all_targets(self) -> list[dict]:
        """Every array the run would use (all of All Sets' runs too)."""
        planned = self._run_batches()
        if planned is not None:
            return [t for _label, targets, _sel in planned[0] for t in targets]
        return self._selected_targets()

    def _run_targets(self) -> list[dict]:
        """The arrays an operation is about to change (none: the run says why)."""
        try:
            return self._all_targets()
        except RuntimeError:
            return []

    def _may_change(self, name: str) -> bool:
        """Before an operation: not a locked series' arrays (refused, as nm.main
        would); then, with Settings › Main's "Ask before changing arrays",
        asked first."""
        try:
            targets = self._all_targets()
        except RuntimeError:
            return True  # the run says why
        series = self._tool.locked_series(targets)
        if series is not None:
            self.show_warning(
                f"{series.name} is locked: unlock it, or copy it and run on the copy")
            return False
        if name in ("Rescale X", "Set X Start", "Crop"):  # an x array: refused (#561, #611)
            with_x = next((t["data"] for t in targets if t.get("data") is not None
                           and t["data"].xarray is not None), None)
            if with_x is not None:
                does = ("finds X begin and X end by the x scale's start and delta, "
                        "not the x array's values" if name == "Crop"
                        else "changes start and delta, not its values")
                self.show_warning(
                    f"{with_x.name} has an x array ({with_x.xarray_name or 'its own'}): "
                    f"{name} {does}; change the x array itself")
                return False
        x_warning = self._xarray_warning(name, targets) + self._channels_warning(name)
        ask = self._tool.ask_before_changing and name not in SCALE_ONLY
        if not targets or (not ask and not x_warning):
            return True
        what = self.selection.get("dataseries")
        source = what.name if what is not None and self.selection.get(
            "source") == "dataseries" else "the selection"
        n = len(targets)
        return self._confirm(
            name, f"{name} changes {n} array{'s' * (n != 1)} of {source}.{x_warning} "
            "Continue?")

    def _channels_warning(self, name: str) -> str:
        """Rescale X or Align on some of a data series' channels: the others
        keep their x, so the channels no longer share a time base (#561);
        asked first, whatever Settings. (Resample and Interpolate keep each
        value at its x: no need.)"""
        selection = self.selection
        series, channel = selection.get("dataseries"), selection.get("channel")
        if (name not in SCALE_ONLY or selection.get("source") != "dataseries"
                or series is None or channel is None or selection.get("all_channels")):
            return ""
        others = [c for c in series.channels.keys() if c != channel.name]
        if not others:
            return ""
        them = (f"Channel {others[0]} isn't" if len(others) == 1
                else f"Channels {', '.join(others)} aren't")
        change = ("its x units will differ from" if name == "Rescale X"
                  else "its epochs will no longer line up in time with")
        if len(others) > 1:
            change = change.replace("its", "their")
        return (f" {them} changed, so {change} {channel.name}'s "
                "(choose All channels to change them together).")

    @staticmethod
    def _xarray_warning(name: str, targets: list[dict]) -> str:
        """A Points operation on arrays with an x array: their x values aren't
        changed with their points (#559); asked first, whatever Settings."""
        if name not in POINTS and name != "Resample":
            return ""
        names = {d.xarray_name or "its own x values"
                 for d in (t.get("data") for t in targets)
                 if d is not None and d.xarray is not None}
        if not names:
            return ""
        what = (f"Their x array ({names.pop()}) isn't" if len(names) == 1
                else "Their x arrays aren't")
        if name in ("Reverse", "Rotate"):
            return f" {what} changed: each point will be at a different x."
        return (f" {what} changed: it won't fit their new number of points, so "
                "x values will come from the x scale's start and delta.")

    def _scope_runs(self) -> list[tuple[str, dict]] | None:
        """All Sets / All Groups: a run each; All Channels doesn't split a
        run (a function's outputs: a channel each, in one data series)."""
        selection = self.selection
        series = selection.get("dataseries")
        if selection.get("source") != "dataseries" or series is None:
            return None
        from pyneuromatic.gui.selection_model import scope_runs
        return scope_runs(series, selection)

    def _selected_targets(self, selection: dict | None = None) -> list[dict]:
        selection = self.selection if selection is None else selection
        series = selection.get("dataseries")
        if (selection.get("source") == "dataseries" and selection.get("all_channels")
                and series is not None):
            targets = []
            for channel in series.channels.values():
                targets += super()._selected_targets(
                    {**selection, "channel": channel, "all_channels": None})
            return targets
        return super()._selected_targets(selection)

    def _run_selection_args(self, targets: list[dict], selection: dict) -> tuple[Any, dict]:
        if selection.get("source") == "dataseries" and selection.get("all_channels"):
            source, args = super()._run_selection_args(
                targets, {**selection, "channel": targets[0]["channel"]})
            args["channel"] = "all"  # one run, every channel
            return source, args
        return super()._run_selection_args(targets, selection)

    def show_run_results(self) -> None:
        """The run's data series in Main2, its first output chosen (shown
        once the run has finished)."""
        series = self._tool.output_series
        if series:
            self.main2.show_series(series[0])
            outputs = self._tool.outputs
            if outputs and self._tool.combines(self._tool.op):
                self.main2.select_array(outputs[0])
            elif outputs:  # an output per array (e.g. IQ_Record): all overlaid
                names = self.main2._array_names()
                self.main2.select_array(names[0] if names else outputs[0])

    def run_summary(self) -> str:
        """e.g. "Complete → Avg_Record_S1_" (the run's data series)."""
        status = self.status_label.text()
        series = self._tool.output_series
        return f"{status} → {series[0]}" if series else status

    def _on_run_finished(self, succeeded: bool) -> None:
        self._show_x_scale()  # e.g. Delete Points: the arrays' new lengths
        # An operation that changed the arrays' points (e.g. Delete Points,
        # #559): an x array that no longer fits is said (start and delta
        # are used until it's fixed)
        skipped = getattr(self._tool.op, "skipped", None) if succeeded else None
        if skipped:  # Align: no reference value (NaN)
            more = f" (and {len(skipped) - 1} more)" if len(skipped) > 1 else ""
            self.show_warning(f"{skipped[0]}{more} not aligned: its reference "
                              "value is NaN")
        changed, self._changing = getattr(self, "_changing", []), []
        unfit = self._tool.unfit_xarrays(changed) if succeeded else []
        if unfit:
            more = f" (and {len(unfit) - 1} more)" if len(unfit) > 1 else ""
            self.show_warning(
                f"The x array of {unfit[0].name}{more} no longer fits its points; "
                "x values come from the x scale's start and delta")
        # After the Plot is back as it was before the run: Main2, the run's
        # first output plotted, as Stats2 and Spike2 show theirs
        self._tool.output_prefix = None  # one run's (if it didn't start)
        self._update_output_prefix()  # e.g. the next epoch
        if succeeded and self._tool.outputs:
            self.mode_tabs.setCurrentWidget(self.main2)
            self.main2.plot_selected()

    # --- Main2: the outputs ---------------------------------------------------

    def _output_options(self, selected: Selected) -> PlotOptions:
        """Outputs aren't offset; overlaid (e.g. IQ_Record's arrays), in a
        rainbow (as Plot's, reversed if it is), else in the Plot's color."""
        overlaid = any(len(g.arrays) > 1 for g in selected.groups)
        return PlotOptions(color=self.plot_view.options.color, rainbow=overlaid,
                           reverse_colors=self.plot_view.options.reverse_colors)

    def _show_outputs(self) -> bool:
        """The chosen output plotted, and its data series' outputs in the
        table (the chosen one's column selected): the Plot | Table toggle
        and Main2's Plot and Table show the same. False: none chosen."""
        selected = self.main2.selected_outputs()
        if selected is None:
            return False
        self.plot_view.show_selected(selected, self._output_options(selected))
        outputs = self.main2.all_outputs()
        if outputs is not None:
            self.table_view.show_selected(outputs)
            self.table_view.select_array(self.main2.chosen_data())
        self.results_changed.emit()
        return True

    def _plot_outputs(self, _selected: Selected | None = None) -> None:
        if self._show_outputs():
            self.view_requested.emit("plot")

    def _on_output_chosen(self) -> None:
        """The plot and table follow the output chosen in Main2 (while it's shown)."""
        if self.mode_tabs.currentWidget() is self.main2:
            self._show_outputs()

    def _table_outputs(self) -> None:
        if self._show_outputs():
            self.view_requested.emit("table")
