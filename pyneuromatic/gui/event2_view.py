"""Event2: the Event tool's saved results (#666), on the shared results panel.

Choose an Event subfolder (Folder) and an array in it (Array): an event
table column (EV_x, EV_amp...: a row per event), a rejection table column
(EVR_...), or a row array (EV_count, EV_reject_count, EV_rate: a row per
epoch). Array ⋯ › Plot plots the chosen array: an event or rejection
column against the event number, a row array against its epochs (Plot x:
epoch or row index); Raster plots each event's time against its epoch (the
default after a run). Table shows the subfolder's tables in the Table
panel: Events, Rejected or Epochs, as the chosen array's, with a summary
below. Folder ⋯ › Edit in Event1… edits the subfolder in Event1 (#662).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.results_panel import ResultsPanel
from pyneuromatic.gui.results_tables import ResultsTables
from pyneuromatic.tools.nm_tool_event import NMToolEvent
from pyneuromatic.tools.nm_tool_folder import NMToolFolder

# The tables (#666): a row per event, per rejected event, or per epoch
TABLE_EVENTS, TABLE_REJECTED, TABLE_EPOCHS = "events", "rejected", "epochs"

# Each table's columns: the shorter set (the decision in #666), or all
# (Settings › Event › "Event2: all event table columns", with each time's y)
SHORT_EVENT_COLUMNS = ("x", "onset", "peak", "amp", "epoch")
SHORT_REJECT_COLUMNS = ("x", "onset", "peak", "epoch")
EVENT_ROW_ARRAYS = ("EV_count", "EV_reject_count", "EV_rate")

# Column headers (the array names less their prefix, but clearer)
_HEADERS = {"x": "time", "y": "time y", "onset": "onset", "onset_y": "onset y",
            "peak": "peak", "peak_y": "peak y", "base": "baseline", "amp": "amp",
            "epoch": "epoch", "count": "count", "reject_count": "rejected",
            "rate": "rate"}


def _columns(toolfolder: NMToolFolder, prefix: str, columns) -> list[str]:
    return [prefix + c for c in columns if prefix + c in toolfolder.data]


class EventTables(ResultsTables):
    """An Event subfolder's tables, as *key* says (#666):

    - ``"events"``: the event table, a row per event (numbered 0, 1...);
    - ``"rejected"``: the rejection table, a row per rejected event;
    - ``"epochs"`` (default): count, rejected count and rate, a row per
      epoch (its data name, or its epoch number if not analysed).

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
        if key == TABLE_EVENTS:
            return self.event_columns(toolfolder)
        if key == TABLE_REJECTED:
            return self.reject_columns(toolfolder)
        return [name for name in EVENT_ROW_ARRAYS if name in toolfolder.data]

    def _title(self, toolfolder: NMToolFolder, key) -> str:
        if key == TABLE_EVENTS:
            return f"{toolfolder.name}  events (a row per event)"
        if key == TABLE_REJECTED:
            return f"{toolfolder.name}  rejected events (a row each)"
        return f"{toolfolder.name}  epochs (a row per epoch)"

    def _rows(self, toolfolder: NMToolFolder, key) -> list[str]:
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
        short = name.split("_", 1)[1] if "_" in name else name
        return _HEADERS.get(short, short)

    def _cell_value(self, name: str, value):
        # Counts and epochs are whole numbers (their arrays are float, for NaN)
        if (name.endswith(("_count", "_epoch")) and np.isfinite(value)
                and float(value).is_integer()):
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

    # Folder ⋯ › Edit in Event1…: the subfolder's name, as Spike2's
    review_requested = QtCore.pyqtSignal(str)

    def __init__(self, manager: NMManager, tool: Any,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(manager, parent)
        self._tool = tool  # NMToolEvent
        self.review_action = QtGui.QAction("Edit in Event1…", self.folder_menu)
        self.review_action.setToolTip(
            "Edit the subfolder in Event1: step through its events with < >, to "
            "save, reject or delete them")
        self.folder_menu.insertAction(self.rename_folder_action, self.review_action)
        self.folder_menu.insertSeparator(self.rename_folder_action)
        self.review_action.triggered.connect(self._request_review)
        self.tables.column_selected.connect(self._on_table_column_selected)
        self.raster_action.triggered.connect(lambda _checked=False: self.plot_raster())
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

    def _array_names(self) -> list[str]:
        """The tables' columns: the event table's, the rejection table's,
        then the row arrays."""
        toolfolder = self.toolfolder()
        if toolfolder is None:
            return []
        tables = self.tables
        return (tables.event_columns(toolfolder) + tables.reject_columns(toolfolder)
                + [name for name in EVENT_ROW_ARRAYS if name in toolfolder.data])

    def default_array(self) -> str | None:
        names = self._array_names()
        for name in ("EV_amp", "EV_count"):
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
        if name is not None and name != self.selected_array() and name in self._array_names():
            self.select_array(name)

    def _update_array_tools(self, name: str | None) -> None:
        self.raster_action.setEnabled(self.raster_plot() is not None)

    # --- Plot and Raster ----------------------------------------------------------

    def selected_plot(self) -> tuple | None:
        """The chosen array as :attr:`plot_requested` values: an event or
        rejection column against the event number (#666), a row array
        against its epochs (EV_epoch_num; the row index with Plot x: row
        index)."""
        name, toolfolder = self.selected_array(), self.toolfolder()
        if name is None or toolfolder is None:
            return None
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
        """The subfolder in a line, e.g. "3 epochs, 42 events (5 rejected),
        mean amp -11.6 pA, mean rate 21.0 Hz"."""
        def values(name):
            data = toolfolder.data.get(name)
            if data is None or data.nparray is None:
                return np.array([]), ""
            return np.asarray(data.nparray, dtype=float), data.yscale.units or ""

        counts, _ = values("EV_count")
        rejects, _ = values("EV_reject_count")
        amps, amp_units = values("EV_amp")
        rates, rate_units = values("EV_rate")
        n_epochs = int(np.isfinite(counts).sum())
        n = int(np.nansum(counts)) if counts.size else 0
        n_rejected = int(np.nansum(rejects)) if rejects.size else 0
        parts = [f"{n_epochs} epoch{'s' * (n_epochs != 1)}",
                 f"{n} event{'s' * (n != 1)} ({n_rejected} rejected)"]
        text = self.tables._value_text
        for label, array, units in (("mean amp", amps, amp_units),
                                    ("mean rate", rates, rate_units)):
            finite = array[np.isfinite(array)]
            if finite.size:
                parts.append(f"{label} {text(float(finite.mean()))}"
                             + (f" {units}" if units else ""))
        return ", ".join(parts)

    def array_details(self, toolfolder: NMToolFolder, name: str) -> str:
        """The subfolder's summary line; array *name*'s units, the
        subfolder's notes and the array's summary (mean, std, N..., NaNs
        left out)."""
        data = toolfolder.data.get(name)
        if data is None:
            return ""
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
