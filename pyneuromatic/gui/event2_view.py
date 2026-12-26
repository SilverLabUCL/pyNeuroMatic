"""Event2: the Event tool's saved results (#666), on the shared results panel.

Choose an Event subfolder (Folder) and an array in it (Array): an event
table column (EV_x, EV_peak...: a row per event), a rejection table column
(EVR_...), or a row array (EV_count, EV_reject_count, EV_rate: a row per
epoch). Array ⋯ › Plot plots the chosen array: an event or rejection
column against the event number, a row array against its epochs (Plot x:
epoch or row index); Raster plots each event's time against its epoch (the
default after a run). Table shows the subfolder's tables in the Table
panel: Events, Rejected or Epochs, as the chosen array's, with a summary
below. Folder ⋯ › Edit in Event1 edits the subfolder in Event1 (#662).

Array ⋯ › Waveforms... (#670) saves each event's waveform as a data series
(EVT_; the rejected events' xEVT_), listed as one entry in the Array list,
plotted on top of each other, and a table of a column each; measure them in
Stats (amplitudes, #668). Histogram... a histogram of the chosen EV_ or EVR_
array (e.g. EV_peak_y), H_<array>, as Stats2's; Interval histogram... a
histogram of the intervals between events (within each epoch),
H_EV_intervals; Time histogram... a histogram of the event times, pooled over
the epochs (as Spike2's PST), H_EV_time; each listed, plotted as bars and
tabled a row per bin.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core import nm_utilities as nmu
from pyneuromatic.gui.histogram_dialog import HistogramDialog
from pyneuromatic.gui.event2_dialogs import (EventIntervalsDialog,
                                             EventTimeHistogramDialog, EventWaveformsDialog)
from pyneuromatic.gui.results_panel import ResultsPanel
from pyneuromatic.gui.results_tables import ResultsTables
from pyneuromatic.tools.nm_tool_event import (
    NMToolEvent, waveforms_home, waveforms_in_subfolder, waveforms_of,
    waveforms_prefix_of)
from pyneuromatic.tools.nm_tool_folder import NMToolFolder

# The tables (#666): a row per event, per rejected event, or per epoch
TABLE_EVENTS, TABLE_REJECTED, TABLE_EPOCHS = "events", "rejected", "epochs"
# ... and the waveforms (#670): the events', or the rejected events'
TABLE_WAVEFORMS, TABLE_REJECTED_WAVEFORMS = "waveforms", "rejected waveforms"


# ... and a histogram's (#670): "histogram:H_EV_intervals", a row per bin
TABLE_HISTOGRAM = "histogram:"
# ... and a template matching run's template (#673), a row per point
TABLE_TEMPLATE = "template"
TEMPLATE_ARRAY = "EV_template"


def _is_waveforms_key(key) -> bool:
    return key in (TABLE_WAVEFORMS, TABLE_REJECTED_WAVEFORMS)


def _histogram_of_key(key) -> str | None:
    """The histogram a table *key* shows (e.g. "H_EV_intervals"), or None."""
    if isinstance(key, str) and key.startswith(TABLE_HISTOGRAM):
        return key[len(TABLE_HISTOGRAM):]
    return None

# Each table's columns: the shorter set (the decision in #666), or all
# (Settings › Event › "Event2: all event table columns", with each time's y)
# No amplitude (#668); the intervals (#670)
SHORT_EVENT_COLUMNS = ("x", "onset", "peak", "epoch", "intervals")
SHORT_REJECT_COLUMNS = ("x", "onset", "peak", "epoch")
EVENT_ROW_ARRAYS = ("EV_count", "EV_reject_count", "EV_rate")

# Column headers (the array names less their prefix, but clearer)
_HEADERS = {"x": "time", "y": "time y", "onset": "onset", "onset_y": "onset y",
            "peak": "peak", "peak_y": "peak y", "base": "baseline",
            "epoch": "epoch", "intervals": "interval", "count": "count",
            "reject_count": "rejected", "rate": "rate"}


def _columns(toolfolder: NMToolFolder, prefix: str, columns) -> list[str]:
    return [prefix + c for c in columns if prefix + c in toolfolder.data]


class EventTables(ResultsTables):
    """An Event subfolder's tables, as *key* says (#666):

    - ``"events"``: the event table, a row per event (numbered 0, 1...);
    - ``"rejected"``: the rejection table, a row per rejected event;
    - ``"epochs"`` (default): count, rejected count and rate, a row per
      epoch (its data name, or its epoch number if not analysed);
    - ``"waveforms"``, ``"rejected waveforms"``: a column per waveform;
    - ``"histogram:H_EV_intervals"``: a histogram, a row per bin (named by
      its left edge);
    - ``"template"``: a template matching run's template (EV_template, #673),
      a row per point (named by its time).

    *all_columns*: the event and rejection tables' every column (each time's
    y and the baseline too), else the shorter set.
    """

    all_columns = False

    def event_columns(self, toolfolder: NMToolFolder) -> list[str]:
        return _columns(toolfolder, "EV_", NMToolEvent.EVENT_COLUMNS if self.all_columns
                        else SHORT_EVENT_COLUMNS)

    def reject_columns(self, toolfolder: NMToolFolder) -> list[str]:
        return _columns(toolfolder, "EVR_", NMToolEvent.REJECT_COLUMNS if self.all_columns
                        else SHORT_REJECT_COLUMNS)

    def _column_names(self, toolfolder: NMToolFolder, key, **_options) -> list[str]:
        histogram = _histogram_of_key(key)
        if histogram is not None:
            return [histogram] if histogram in toolfolder.data else []
        if key == TABLE_TEMPLATE:
            return [TEMPLATE_ARRAY] if TEMPLATE_ARRAY in toolfolder.data else []
        if _is_waveforms_key(key):  # a column each (#670)
            return [d.name for d in waveforms_of(toolfolder, key == TABLE_REJECTED_WAVEFORMS)
                    if d is not None]
        if key == TABLE_EVENTS:
            return self.event_columns(toolfolder)
        if key == TABLE_REJECTED:
            return self.reject_columns(toolfolder)
        return [name for name in EVENT_ROW_ARRAYS if name in toolfolder.data]

    def _title(self, toolfolder: NMToolFolder, key) -> str:
        histogram = _histogram_of_key(key)
        if histogram is not None:
            return f"{toolfolder.name}  {histogram} (a row per bin)"
        if key == TABLE_TEMPLATE:
            return f"{toolfolder.name}  {TEMPLATE_ARRAY} (the template matched)"
        if _is_waveforms_key(key):
            rejected = key == TABLE_REJECTED_WAVEFORMS
            what = "rejected event" if rejected else "accepted event"
            return (f"{toolfolder.name}  {waveforms_prefix_of(toolfolder, rejected)} "
                    f"{what} waveforms (a column each)")
        if key == TABLE_EVENTS:
            return f"{toolfolder.name}  accepted events (a row each)"
        if key == TABLE_REJECTED:
            return f"{toolfolder.name}  rejected events (a row each)"
        return f"{toolfolder.name}  epochs (a row per epoch)"

    def _column_data(self, toolfolder: NMToolFolder, name: str):
        data = toolfolder.data.get(name)
        if data is not None:
            return data
        for rejected in (False, True):  # a waveform, in the folder (#670)
            home = waveforms_home(toolfolder, rejected)
            if home is not None and home.data.get(name) is not None:
                return home.data.get(name)
        return None

    def _rows(self, toolfolder: NMToolFolder, key) -> list[str]:
        histogram = _histogram_of_key(key)
        if histogram is not None:  # each bin's left edge
            data = toolfolder.data.get(histogram)
            if data is None or data.nparray is None:
                return []
            edges = toolfolder.data.get(f"{histogram}_edges")  # unequal bins only
            if edges is not None and edges.nparray is not None:
                lefts = edges.nparray[:len(data.nparray)]
            else:
                lefts = data.xscale.start + data.xscale.delta * np.arange(len(data.nparray))
            return [self._value_text(x) for x in lefts]
        if key == TABLE_TEMPLATE:  # each point's time
            data = toolfolder.data.get(TEMPLATE_ARRAY)
            if data is None or data.nparray is None:
                return []
            return [self._value_text(data.xscale.start + i * data.xscale.delta)
                    for i in range(len(data.nparray))]
        if _is_waveforms_key(key):  # named by their times, if they share them
            waves = [d for d in waveforms_of(toolfolder, key == TABLE_REJECTED_WAVEFORMS)
                     if d is not None]
            if not waves or any(d.xarray is not None for d in waves):
                return []
            first = waves[0]
            n, start, delta = len(first.nparray), first.xscale.start, first.xscale.delta
            if any(len(d.nparray) != n or d.xscale.start != start
                   or d.xscale.delta != delta for d in waves):
                return []
            return [self._value_text(start + i * delta) for i in range(n)]
        if key in (TABLE_EVENTS, TABLE_REJECTED):
            return []  # numbered
        names = toolfolder.data.get("EV_data_names")
        numbers = toolfolder.data.get("EV_epoch_num")
        names = list(names.nparray) if names is not None and names.nparray is not None else []
        numbers = (list(numbers.nparray)
                   if numbers is not None and numbers.nparray is not None else [])
        rows = []
        for index, name in enumerate(names):
            if not name and index < len(numbers):  # not analysed (one row per epoch)
                name = f"E{int(numbers[index])}"
            rows.append(str(name))
        return rows

    def _header(self, name: str, key) -> str:
        if _histogram_of_key(key) is not None:  # count, or probability
            data = self.toolfolder.data.get(name) if self.toolfolder is not None else None
            return (data.yscale.label if data is not None else "") or "count"
        if key == TABLE_TEMPLATE:
            return "template"
        if _is_waveforms_key(key):  # EVT_A0: A0
            parsed = nmu.parse_data_name(name)
            return f"{parsed[1]}{parsed[2]}" if parsed is not None else name
        short = name.split("_", 1)[1] if "_" in name else name
        return _HEADERS.get(short, short)

    def _cell_value(self, name: str, value):
        # Counts and epochs are whole numbers (their arrays are float, for
        # NaN), as are a count histogram's (not its rate, probability)
        whole = name.endswith(("_count", "_epoch"))
        if name.startswith("H_EV") and self.toolfolder is not None:
            data = self.toolfolder.data.get(name)
            whole = data is not None and str(data.yscale.label).lower() == "count"
        if whole and np.isfinite(value) and float(value).is_integer():
            return int(value)
        return value


class Event2Panel(ResultsPanel):
    """Event2: an Event subfolder's tables and their plots."""

    TOOLFOLDER_PREFIX = NMToolEvent.TOOLFOLDER_PREFIX
    TOOL_NAME = "Event"
    PANEL_NAME = "Event2"
    OBJECT_PREFIX = "event2"
    EXAMPLE_ARRAY = "EV_reject_count"
    EPOCH_ARRAY = "EV_epoch_num"  # a row array's Plot x: epoch

    # Folder ⋯ › Edit in Event1: the subfolder's name, as Spike2's
    review_requested = QtCore.pyqtSignal(str)

    def __init__(self, manager: NMManager, tool: Any,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(manager, parent)
        self._tool = tool  # NMToolEvent
        self.review_action = QtGui.QAction("Edit in Event1", self.folder_menu)
        self.review_action.setToolTip(
            "Edit the subfolder in Event1, from its first event: step through its "
            "events with < >, to accept, reject or delete them")
        self.folder_menu.insertAction(self.rename_folder_action, self.review_action)
        self.folder_menu.insertSeparator(self.rename_folder_action)
        self.review_action.triggered.connect(self._request_review)
        self.tables.column_selected.connect(self._on_table_column_selected)
        self.raster_action.triggered.connect(lambda _checked=False: self.plot_raster())
        self.waveforms_action.triggered.connect(lambda _checked=False: self.waveforms_dialog())
        self.histogram_action.triggered.connect(lambda _checked=False: self.histogram_dialog())
        self.intervals_action.triggered.connect(lambda _checked=False: self.intervals_dialog())
        self.time_histogram_action.triggered.connect(
            lambda _checked=False: self.time_histogram_dialog())
        self._waveform_settings: dict = {}  # the dialogs' last, shown again
        self._interval_settings: dict = {}
        self._histogram_settings: dict = {}
        self._time_settings: dict = {}
        self.refresh()

    def _request_review(self, _checked: bool = False) -> None:
        toolfolder = self.toolfolder()
        if toolfolder is not None:
            self.review_requested.emit(toolfolder.name)

    def _update_folder_actions(self) -> None:
        super()._update_folder_actions()
        if hasattr(self, "review_action"):  # not while being built
            self.review_action.setEnabled(self.toolfolder() is not None)

    # --- Event's parts of the panel ----------------------------------------

    def _add_rows(self, form: QtWidgets.QFormLayout) -> None:
        # Owned here until the Table panel takes it; hidden, never drawn here
        self.tables = EventTables(self)
        self.tables.hide()

    def _add_array_tools(self, menu: QtWidgets.QMenu) -> None:
        self.raster_action = menu.addAction("Raster")
        self.raster_action.setToolTip(
            "Plot every event's time against its epoch (a raster), whichever "
            "array is chosen")
        # Event2's analyses (#670)
        self.waveforms_action = menu.addAction("Waveforms...")
        self.waveforms_action.setToolTip(
            "Each event's waveform, aligned on its crossing (or onset, peak), saved "
            "as a data series (EVT_) and plotted on top of each other: measure them "
            "in Stats (amplitudes, rise times...)")
        self.histogram_action = menu.addAction("Histogram...")
        self.histogram_action.setToolTip(
            "A histogram of the chosen EV_ or EVR_ array (e.g. EV_peak_y), as "
            "Stats2's; saved as H_<array>")
        self.intervals_action = menu.addAction("Interval histogram...")
        self.intervals_action.setToolTip(
            "A histogram of the intervals between events, within each epoch (not "
            "across), pooled; saved as H_EV_intervals")
        self.time_histogram_action = menu.addAction("Time histogram...")
        self.time_histogram_action.setToolTip(
            "A histogram of the event times, pooled over the epochs (as a PST "
            "histogram): count, rate or probability; saved as H_EV_time")

    def _add_details(self, layout: QtWidgets.QVBoxLayout) -> None:
        group = QtWidgets.QGroupBox(self)  # untitled, as Spike2's
        group_layout = QtWidgets.QVBoxLayout(group)
        self.details = QtWidgets.QPlainTextEdit(group)
        self.details.setReadOnly(True)  # selectable, to copy
        self.details.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.details.setToolTip(
            "The subfolder's summary, the chosen array's units, the run's note and "
            "the array's summary")
        group_layout.addWidget(self.details)
        layout.addWidget(group, stretch=1)

    def no_results_message(self) -> str:
        return (f"No saved Event results in {self._folder.name}. "
                "Run Event1, or Edit › New Subfolder… to detect events by hand.")

    def set_all_columns(self, on: bool) -> None:
        """Settings › Event: the event and rejection tables' every column."""
        if self.tables.all_columns == on:
            return
        self.tables.all_columns = on
        self._table_shown = None
        self._refresh_array_combo()

    def reload(self) -> None:
        """The subfolder's arrays changed (e.g. Event1's Save): its tables
        filled again, the same array chosen."""
        self._table_shown = None
        self.refresh()

    def _on_toolfolder_changed(self) -> None:
        self._table_shown = None  # filled again for the array chosen
        message = self._show_message()
        if self.toolfolder() is None:
            self.tables.show_results(None, message=message)
        self._refresh_array_combo()

    def table_key(self, name: str | None) -> str:
        """The table for array *name*: events, rejected, or epochs."""
        toolfolder = self.toolfolder()
        if name is None or toolfolder is None:
            return TABLE_EPOCHS
        rejected = self.is_waveforms(name)
        if rejected is not None:
            return TABLE_REJECTED_WAVEFORMS if rejected else TABLE_WAVEFORMS
        if self.is_histogram(name):  # its own table, a row per bin
            return TABLE_HISTOGRAM + name
        if name == TEMPLATE_ARRAY:
            return TABLE_TEMPLATE
        if name.startswith("EVR_"):
            return TABLE_REJECTED
        if name.startswith("EV_") and name not in EVENT_ROW_ARRAYS:
            return TABLE_EVENTS
        return TABLE_EPOCHS

    def _show_table(self, name: str | None) -> None:
        toolfolder = self.toolfolder()
        if toolfolder is None:
            return
        key = self.table_key(name)
        if getattr(self, "_table_shown", None) != (toolfolder.name, key):
            self._filling_table = True
            try:
                self.tables.show_results(toolfolder, key, message=self._message())
            finally:
                self._filling_table = False
            self._table_shown = (toolfolder.name, key)

    # --- the Array list --------------------------------------------------------

    def _array_groups(self) -> list[list[str]]:
        """The Array list's groups, divided by a line: the EV_ arrays (the
        event table's columns, then the row arrays, then the template:
        EV_template, #673), the EVR_ arrays (the rejection table's), the
        histograms (H_EV_intervals..., not their bin edges), then the
        waveforms (EVT_, xEVT_)."""
        toolfolder = self.toolfolder()
        if toolfolder is None:
            return []
        tables = self.tables
        return [tables.event_columns(toolfolder)
                + [name for name in EVENT_ROW_ARRAYS if name in toolfolder.data]
                + ([TEMPLATE_ARRAY] if TEMPLATE_ARRAY in toolfolder.data else []),
                tables.reject_columns(toolfolder),
                [name for name in toolfolder.data.keys()
                 if name.startswith(("H_EV_", "H_EVR_")) and not name.endswith("_edges")],
                [entry for entry, _rejected in self.waveform_entries(toolfolder)]]

    def _array_names(self) -> list[str]:
        """The Array list's arrays, in order (:meth:`_array_groups`)."""
        return [name for group in self._array_groups() for name in group]

    @staticmethod
    def waveform_entries(toolfolder: NMToolFolder | None) -> list[tuple[str, bool]]:
        """The subfolder's waveforms as the Array list shows them, by their
        prefix: [("EVT_", False), ("xEVT_", True)], as it has them (#670)."""
        if toolfolder is None:
            return []
        return [(waveforms_prefix_of(toolfolder, rejected), rejected)
                for rejected in (False, True)
                if [d for d in waveforms_of(toolfolder, rejected) if d is not None]]

    def is_waveforms(self, name: str | None) -> bool | None:
        """*name* is a waveforms entry: True for the rejected events', False
        for the events'; None if it isn't one."""
        for entry, rejected in self.waveform_entries(self.toolfolder()):
            if name == entry:
                return rejected
        return None

    def default_array(self) -> str | None:
        names = self._array_names()
        for name in ("EV_x", "EV_count"):
            if name in names:
                return name
        return names[0] if names else None

    def _on_array_chosen(self, name: str | None) -> None:
        self._show_table(name)
        if name in self.tables.columns and self.tables.selected_array() != name:
            self.tables.select_array(name)
        self.refresh_details()

    def _on_table_column_selected(self) -> None:
        if getattr(self, "_filling_table", False):
            return
        name = self.tables.selected_array()
        # A waveform's column (EVT_A3) isn't in the Array list: EVT_ stays
        if name is not None and name != self.selected_array() and name in self._array_names():
            self.select_array(name)

    def _update_array_tools(self, name: str | None) -> None:
        self.raster_action.setEnabled(self.raster_plot() is not None)
        self.waveforms_action.setEnabled(sum(self._event_counts()) > 0)
        self.histogram_action.setEnabled(self._histogram_source(name) is not None)
        self.intervals_action.setEnabled(self._event_counts()[0] > 1)
        self.time_histogram_action.setEnabled(self._event_counts()[0] > 0)

    def _event_counts(self) -> tuple[int, int]:
        """(events, rejected events) in the subfolder chosen."""
        toolfolder = self.toolfolder()
        if toolfolder is None:
            return 0, 0
        counts = []
        for name in ("EV_x", "EVR_x"):
            data = toolfolder.data.get(name)
            counts.append(len(data.nparray) if data is not None and data.nparray is not None
                          else 0)
        return counts[0], counts[1]

    # --- Plot and Raster ----------------------------------------------------------

    def selected_plot(self) -> tuple | None:
        """The chosen array as :attr:`plot_requested` values: an event or
        rejection column against the event number (#666), a row array
        against its epochs (EV_epoch_num; the row index with Plot x: row
        index)."""
        name, toolfolder = self.selected_array(), self.toolfolder()
        if name is None or toolfolder is None:
            return None
        rejected = self.is_waveforms(name)
        if rejected is not None:  # on top of each other (#670)
            self._enable_plot_x(False)
            return self.waveforms_plot(toolfolder, rejected)
        if self.is_histogram(name):  # bars over its bins (#670)
            self._enable_plot_x(False)
            title, counts, x, xlabel, ylabel, style = self.histogram_plot(toolfolder, name)
            scale = toolfolder.data.get(name).xscale
            if scale.label:  # e.g. "Interval (ms)", not "EV_intervals (ms)"
                xlabel = f"{scale.label} ({scale.units})" if scale.units else scale.label
            return title, counts, x, xlabel, ylabel, style
        if name == TEMPLATE_ARRAY:  # a line over its times (#673)
            self._enable_plot_x(False)
            data = toolfolder.data.get(name)
            y = np.asarray(data.nparray, dtype=float)
            x = data.xscale.start + data.xscale.delta * np.arange(len(y))
            units = data.xscale.units
            return (f"{toolfolder.name}: {name}", y, x,
                    f"Time ({units})" if units else "Time", "Normalized template", "line")
        values = toolfolder.data.get(name).nparray
        if self.table_key(name) != TABLE_EPOCHS:  # a row per event
            self._enable_plot_x(False)
            noun = "rejected event" if name.startswith("EVR_") else "event"
            return (f"{toolfolder.name}: {name}", values, None, noun,
                    self._axis_label(name), "points")
        y, x, xlabel, vs = self.x_values(toolfolder, values)
        return (f"{toolfolder.name}: {name}{vs}", y, x, xlabel, self._axis_label(name),
                "points")

    def raster_plot(self) -> tuple | None:
        """The subfolder's raster as :attr:`plot_requested` values: a tick
        at each event, x its time (EV_x), y its epoch (EV_epoch); None
        without events."""
        toolfolder = self.toolfolder()
        if toolfolder is None:
            return None
        times, epochs = toolfolder.data.get("EV_x"), toolfolder.data.get("EV_epoch")
        if (times is None or epochs is None or times.nparray is None
                or len(times.nparray) == 0):
            return None
        units = times.yscale.units
        xlabel = f"Time ({units})" if units else "Time"
        return (f"{toolfolder.name}: raster", epochs.nparray, times.nparray, xlabel,
                "Epoch", "raster")

    def waveforms_plot(self, toolfolder: NMToolFolder, rejected: bool = False) -> tuple | None:
        """The waveforms (#670) as :attr:`plot_requested` values: y and x
        lists, a waveform each, plotted on top of each other."""
        waves = [d for d in waveforms_of(toolfolder, rejected) if d is not None]
        if not waves:
            return None
        ys, xs = [], []
        for data in waves:
            y = np.asarray(data.nparray, dtype=float)
            if data.xarray is not None:
                x = np.asarray(data.xarray, dtype=float)
            else:
                x = data.xscale.start + data.xscale.delta * np.arange(len(y))
            ys.append(y)
            xs.append(x)
        first = waves[0]
        xunits, yunits = first.xscale.units, first.yscale.units
        xlabel = f"Time ({xunits})" if xunits else "Time"
        ylabel = first.yscale.label or ""
        if yunits:
            ylabel = f"{ylabel} ({yunits})".strip()
        what = "rejected event" if rejected else "event"
        prefix = waveforms_prefix_of(toolfolder, rejected)
        return (f"{toolfolder.name}: {prefix} ({len(ys)} {what} waveforms)",
                ys, xs, xlabel, ylabel, "waveforms")

    def _event_units(self, toolfolder: NMToolFolder) -> str:
        data = toolfolder.data.get("EV_x")
        return (data.yscale.units or "") if data is not None else ""

    @staticmethod
    def _aligned_counts(toolfolder: NMToolFolder) -> dict[str, tuple[int, int]]:
        """How many events (and rejected events) have each time Waveforms...
        aligns on: {"x": ..., "onset": ..., "peak": ...}."""
        counts = {}
        for key in ("x", "onset", "peak"):
            found = []
            for prefix in ("EV_", "EVR_"):
                data = toolfolder.data.get(prefix + key)
                values = (np.asarray(data.nparray, dtype=float)
                          if data is not None and data.nparray is not None else np.array([]))
                found.append(int(np.isfinite(values).sum()))
            counts[key] = (found[0], found[1])
        return counts

    def _ask_waveforms(self, toolfolder: NMToolFolder) -> dict | None:
        """The dialog's arguments, or None if cancelled (replaced in tests)."""
        n_events, n_rejected = self._event_counts()
        dialog = EventWaveformsDialog(
            toolfolder.name, self._event_units(toolfolder), self._waveform_settings, self,
            destination=lambda rejected, to, prefix=None: self._tool.waveforms_destination(
                toolfolder, rejected, to, prefix),
            save_to=self._tool.waveforms_to, n_events=n_events, n_rejected=n_rejected,
            found=self._aligned_counts(toolfolder))
        if not dialog.exec():
            return None
        self._waveform_settings = dialog.settings()
        return dialog.kwargs()

    def waveforms_dialog(self) -> None:
        """Waveforms... (Array ⋯, #670): each event's waveform, saved (one
        command, nm.event.waveforms), then chosen, so it's plotted."""
        toolfolder = self.toolfolder()
        if toolfolder is None or self._tool is None:
            return
        kwargs = self._ask_waveforms(toolfolder)
        if kwargs is None:
            return
        to = kwargs.pop("to")
        if to == self._tool.waveforms_to:
            to = None  # as the setting: not in the command
        prefix = kwargs.pop("prefix", None)
        try:
            made = self._tool.waveforms(toolfolder, **kwargs, to=to, prefix=prefix)
        except (ValueError, TypeError) as error:
            self._say(f"No waveforms: {error}")
            return
        self._show_message()  # an earlier "No ..." gone
        self._table_shown = None
        if self._folder_actions is not None:  # e.g. the strip's Data Series
            self._folder_actions.content_changed.emit()
        self._refresh_array_combo()
        self.select_array(waveforms_prefix_of(toolfolder))  # e.g. PSC_, if typed
        self.plot_selected()
        where = "subfolder" if waveforms_in_subfolder(toolfolder) else "folder"
        self._say(f"Saved {len(made)} waveforms in the {where} "
                  f"({made[0].name}...): measure them in Stats")

    def _ask_intervals(self, toolfolder: NMToolFolder) -> dict | None:
        """The dialog's arguments, or None if cancelled (replaced in tests)."""
        valid = [iv for iv in self._tool.intervals(toolfolder) if len(iv)]
        intervals = np.concatenate(valid) if valid else np.array([])
        times = toolfolder.data.get("EV_x")
        dialog = EventIntervalsDialog(
            toolfolder.name, times.nparray if times is not None else np.array([]),
            intervals, self._event_units(toolfolder), self._interval_settings, self)
        if not dialog.exec():
            return None
        self._interval_settings = dialog.settings()
        return dialog.kwargs()

    def intervals_dialog(self) -> None:
        """Interval histogram... (Array ⋯, #670): the histogram of the
        intervals between events, saved (one command, nm.event.intervals_histogram), then
        chosen, so it's plotted."""
        toolfolder = self.toolfolder()
        if toolfolder is None or self._tool is None:
            return
        kwargs = self._ask_intervals(toolfolder)
        if kwargs is None:
            return
        try:
            result = self._tool.intervals_histogram(toolfolder, **kwargs)
        except (ValueError, TypeError) as error:
            self._say(f"No intervals: {error}")
            return
        if result is None:
            self._say(f"No intervals of {toolfolder.name}: no epoch has two events.")
            return
        self._show_message()
        self._refresh_array_combo()
        self.select_array(result.name)
        self.plot_selected()

    def _histogram_source(self, name: str | None):
        """Array *name*, if Histogram... can make its histogram: an EV_ or
        EVR_ array with a finite value; else None."""
        toolfolder = self.toolfolder()
        if (toolfolder is None or not name or not name.startswith(("EV_", "EVR_"))
                or name in ("EV_data_names", TEMPLATE_ARRAY)):  # a trace, not values
            return None
        data = toolfolder.data.get(name)
        if data is None or data.nparray is None:
            return None
        try:
            values = np.asarray(data.nparray, dtype=float)
        except (TypeError, ValueError):
            return None
        return data if np.isfinite(values).any() else None

    def _ask_histogram(self, name: str, values: np.ndarray, units: str) -> dict | None:
        """Stats2's Histogram dialog's arguments, or None if cancelled
        (replaced in tests)."""
        dialog = HistogramDialog(name, values, units, self._histogram_settings, self)
        if not dialog.exec():
            return None
        self._histogram_settings = dialog.settings()
        return dialog.kwargs()

    def histogram_dialog(self) -> None:
        """Histogram... (Array ⋯, #670): the chosen EV_ or EVR_ array's
        histogram, saved in the subfolder as H_<array> (one command,
        nm.event.histogram), then chosen, so it's plotted."""
        toolfolder, name = self.toolfolder(), self.selected_array()
        data = self._histogram_source(name)
        if data is None or self._tool is None:
            return
        kwargs = self._ask_histogram(name, np.asarray(data.nparray, dtype=float),
                                     data.yscale.units or "")
        if kwargs is None:
            return
        try:
            self._tool.histogram(toolfolder, name, **kwargs)
        except (ValueError, KeyError, TypeError) as error:
            self._say(f"No histogram of {name}: {error}")
            return
        self._show_message()
        self._refresh_array_combo()
        self.select_array(f"H_{name}")
        self.plot_selected()

    def _ask_time_histogram(self, toolfolder: NMToolFolder) -> dict | None:
        """The dialog's arguments, or None if cancelled (replaced in tests)."""
        times = toolfolder.data.get("EV_x")
        xrange = self._tool.time_range(toolfolder) or (0.0, 1.0)
        dialog = EventTimeHistogramDialog(
            toolfolder.name, times.nparray if times is not None else np.array([]),
            xrange, self._tool.epochs_analysed(toolfolder), self._event_units(toolfolder),
            self._time_settings, self)
        if not dialog.exec():
            return None
        self._time_settings = dialog.settings()
        return dialog.kwargs()

    def time_histogram_dialog(self) -> None:
        """Time histogram... (Array ⋯, #670): the histogram of the event
        times, pooled over the epochs, saved (one command,
        nm.event.time_histogram), then chosen, so it's plotted."""
        toolfolder = self.toolfolder()
        if toolfolder is None or self._tool is None:
            return
        kwargs = self._ask_time_histogram(toolfolder)
        if kwargs is None:
            return
        try:
            result = self._tool.time_histogram(toolfolder, **kwargs)
        except (ValueError, TypeError) as error:
            self._say(f"No time histogram: {error}")
            return
        if result is None:
            self._say(f"No time histogram of {toolfolder.name}: it has no events.")
            return
        self._show_message()
        self._refresh_array_combo()
        self.select_array(result.name)
        self.plot_selected()

    def _say(self, text: str) -> None:
        self.message_label.setText(text)
        self.message_label.show()

    def plot_raster(self) -> None:
        """Raster (Array ⋯): the subfolder's raster, in the Plot panel."""
        values = self.raster_plot()
        if values is not None:
            self.plot_requested.emit(*values)

    # --- the Results box ----------------------------------------------------------

    def refresh_details(self) -> None:
        """Show the chosen array's details again (e.g. with other decimals)."""
        toolfolder, name = self.toolfolder(), self.selected_array()
        text = self.array_details(toolfolder, name) if toolfolder and name else ""
        if text != self.details.toPlainText():
            self.details.setPlainText(text)

    def summary_text(self, toolfolder: NMToolFolder) -> str:
        """The subfolder in a line, e.g. "3 epochs (2 with events), 42 events
        (5 rejected), mean rate 21.0 Hz"; no amplitude (#668)."""
        def values(name):
            data = toolfolder.data.get(name)
            if data is None or data.nparray is None:
                return np.array([]), ""
            return np.asarray(data.nparray, dtype=float), data.yscale.units or ""

        counts, _ = values("EV_count")
        rejects, _ = values("EV_reject_count")
        rates, rate_units = values("EV_rate")
        n_epochs = int(np.isfinite(counts).sum())
        with_events = int((np.nan_to_num(counts) > 0).sum())
        n = int(np.nansum(counts)) if counts.size else 0
        n_rejected = int(np.nansum(rejects)) if rejects.size else 0
        parts = [f"{n_epochs} epoch{'s' * (n_epochs != 1)} ({with_events} with events)",
                 f"{n} event{'s' * (n != 1)} ({n_rejected} rejected)"]
        text = self.tables._value_text
        for label, array, units in (("mean rate", rates, rate_units),):
            finite = array[np.isfinite(array)]
            if finite.size:
                parts.append(f"{label} {text(float(finite.mean()))}"
                             + (f" {units}" if units else ""))
        return ", ".join(parts)

    def array_details(self, toolfolder: NMToolFolder, name: str) -> str:
        """The subfolder's summary line; array *name*'s units, the
        subfolder's notes and the array's summary (mean, std, N..., NaNs
        left out)."""
        rejected = self.is_waveforms(name)
        if rejected is not None:  # a data series, not an array (#670)
            waves = [d for d in waveforms_of(toolfolder, rejected) if d is not None]
            names = [d.name for d in waves]
            span = f", {names[0]} to {names[-1]}" if len(names) > 1 else ""
            where = "subfolder's" if waveforms_in_subfolder(toolfolder, rejected) else "folder's"
            what = "rejected event" if rejected else "event"
            lines = [self.summary_text(toolfolder), "",
                     f"{name}  {len(names)} {what} waveforms{span} (the {where} {name} "
                     "data series): measure them in Stats"]
            return "\n".join(lines + [str(note["note"]) for note in toolfolder.notes])
        data = toolfolder.data.get(name)
        if data is None:
            return ""
        if self.is_histogram(name):  # its note: how it was made
            return "\n".join([self.summary_text(toolfolder), "", name]
                             + [str(note["note"]) for note in data.notes])
        lines = [self.summary_text(toolfolder), ""]
        label, units = data.yscale.label, data.yscale.units
        given = ", ".join(part for part in (label, units or "") if part)
        lines.append(f"{name}  ({given})" if given else name)
        lines += [str(note["note"]) for note in toolfolder.notes]
        lines += [str(note["note"]) for note in data.notes]
        lines.append("")
        summary = self.tables._summary(toolfolder, name)
        for key, row_label in EventTables.SUMMARY_ROWS:
            value = summary.get(key, math.nan)
            lines.append(f"{row_label:<6}{self.tables._value_text(value)}")
        return "\n".join(lines)


__all__ = ["EVENT_ROW_ARRAYS", "Event2Panel", "EventTables"]
