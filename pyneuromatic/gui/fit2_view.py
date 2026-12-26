"""Fit2: the Fit tool's saved results (#572), on the shared results panel.

Choose a Fit subfolder (Folder) and an array in it (Array): an FT_ array
(a parameter, its error, R², χ², Converged: a row per trace fitted), the
fit curves (Fit_, listed as one) or the residuals (Res_, as one): the
subfolder's, saved in the folder (#622). Array ⋯ ›
Plot plots an FT_ array against its epochs (Plot x: epoch) and the fit
curves over the data they fit; Table shows the chosen array's table: the
FT_ arrays side by side (a row per trace), or the fit curves or residuals
(a column each), with a summary below. The Results box shows the chosen
array's summary, or every trace's fit (All epochs), as Stats2's.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.context_views import ValuesPlot
from pyneuromatic.gui.main_tab import ChannelArrays, PlotOptions, Selected, SelectionPlot
from pyneuromatic.gui.plot_marks import SAVED_COLOR
from pyneuromatic.gui.results_panel import (
    FIT_WINDOW_ARRAYS, ResultsPanel, note_fields, runs_text)
from pyneuromatic.gui.results_tables import ResultsTables
from pyneuromatic.tools.nm_tool_fit import curve_arrays, curve_prefixes, curve_source
from pyneuromatic.tools.nm_tool_folder import NMToolFolder

# The fit curves and residuals, an array per trace, listed as one each
CURVES, RESIDUALS = "Fit_", "Res_"
# The rows' data and epochs, not results to list
ROW_ARRAYS = ("FT_data_names", "FT_epoch_num")

FIT_COLOR = SAVED_COLOR  # saved fits: green, as Fit1's with Edit on (#604)
RESIDUAL_COLOR = "#000000"


# Each row's window and points (#585): listed only if asked
WINDOW_ARRAYS = FIT_WINDOW_ARRAYS


def ft_arrays(toolfolder: NMToolFolder, window: bool = False) -> list[str]:
    """The subfolder's FT_ arrays, a row per trace (parameters, errors,
    R², χ², Converged), in the order saved; with *window*, also each row's
    window and points (FT_xbgn, FT_xend, FT_n, FT_nans)."""
    return [name for name in toolfolder.data.keys()
            if name.startswith("FT_") and name not in ROW_ARRAYS
            and (window or name not in WINDOW_ARRAYS)]


def per_trace(toolfolder: NMToolFolder, prefix: str) -> list[NMData]:
    """The subfolder's fit curves (*prefix* "Fit_") or residuals ("Res_"),
    an array per trace in the folder (#622; e.g. Fit_RecordA0, or Fit1_
    with a run number), in the order of the rows."""
    return curve_arrays(toolfolder, prefix)


def data_paths(toolfolder: NMToolFolder) -> list[str]:
    """The paths of the arrays fitted, a row each (FT_data_names)."""
    names = toolfolder.data.get("FT_data_names")
    if names is None or names.nparray is None:
        return []
    return [str(path) if path is not None else "" for path in names.nparray]


def row_labels(toolfolder: NMToolFolder) -> list[str]:
    """Each row's label: its trace's name (RecordA0), or for a row not
    fitted (one point per epoch, #580: a blank name) its epoch's (E2)."""
    numbers = toolfolder.data.get("FT_epoch_num")
    numbers = list(numbers.nparray) if numbers is not None and numbers.nparray is not None else []
    labels = []
    for row, path in enumerate(data_paths(toolfolder)):
        label = path.rsplit(".", 1)[-1]
        if not label and row < len(numbers):
            label = f"E{int(numbers[row])}"
        labels.append(label)
    return labels


def unfitted_rows(toolfolder: NMToolFolder) -> list[int]:
    """The rows not fitted: an epoch not in the run (one point per epoch,
    #580: a blank name) or a row not fitted (Converged NaN, e.g. a
    subfolder fitted by hand, #581)."""
    converged = toolfolder.data.get("FT_Converged")
    values = (np.asarray(converged.nparray, dtype=float)
              if converged is not None and converged.nparray is not None else np.array([]))
    return [row for row, path in enumerate(data_paths(toolfolder))
            if not path or (row < len(values) and np.isnan(values[row]))]


def is_manual(toolfolder: NMToolFolder) -> bool:
    """True if *toolfolder* is fitted by hand (nm.fit.new_results, #581)."""
    return any(str(note["note"]).startswith("NMFit:") and str(note["note"]).endswith("; manual")
               for note in toolfolder.notes)


def not_fitted_text(toolfolder: NMToolFolder) -> str:
    return "not fitted" if is_manual(toolfolder) else "not fitted in this run"


def not_fitted(toolfolder: NMToolFolder) -> list[str]:
    """The labels (RecordA1, or E2 for a blank name) of the rows not fitted."""
    labels = row_labels(toolfolder)
    return [labels[row] for row in unfitted_rows(toolfolder)]


class FitTables(ResultsTables):
    """A Fit subfolder's arrays, as *key* says:

    - ``None`` (default): the FT_ arrays side by side, a row per trace
      fitted (its data name);
    - ``"Fit_"`` or ``"Res_"``: the fit curves or residuals, a column each
      (its trace's name), a row per point (named by its x, when they share
      them).

    Values to 6 significant digits, not fixed decimals: one fit's parameters
    can be 1e-11 and 1250 (copying keeps them all).
    """

    DEFAULT_DECIMALS = None
    window_arrays = False  # FT_xbgn, FT_xend, FT_n, FT_nans too (#585; Fit1 sets it)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.title_label.setStyleSheet("")  # plain, as the Plot's title (Fit2Panel.title)

    def _column_data(self, toolfolder: NMToolFolder, name: str):
        """Column *name*'s array: an FT_ array, or a fit curve or residuals,
        in the subfolder's folder (#622)."""
        data = toolfolder.data.get(name)
        if data is not None:
            return data
        folder = getattr(toolfolder, "_parent", None)
        return folder.data.get(name) if isinstance(folder, NMFolder) else None

    def _column_names(self, toolfolder: NMToolFolder, key, **_options) -> list[str]:
        if key in (CURVES, RESIDUALS):
            return [d.name for d in per_trace(toolfolder, key)]
        return ft_arrays(toolfolder, window=self.window_arrays)

    def _rows(self, toolfolder: NMToolFolder, key) -> list[str]:
        if key in (CURVES, RESIDUALS):
            return self._shared_x(toolfolder, key)
        # Paths look like "nm.Demo.RecordA0": the data name (a row not
        # fitted: its epoch's, E2)
        return row_labels(toolfolder)

    def _shared_x(self, toolfolder: NMToolFolder, key: str) -> list[str]:
        """The curves' rows, named by their points' x if they all share them
        (e.g. "0.25"), else [] (numbered)."""
        curves = per_trace(toolfolder, key)
        xs = [d.xarray if d.xarray is not None else
              (d.xscale.start + d.xscale.delta * np.arange(len(d.nparray))
               if d.nparray is not None else None) for d in curves]
        if not xs or any(x is None for x in xs):
            return []
        first = np.asarray(xs[0], dtype=float)
        if any(len(x) != len(first) or not np.allclose(x, first, equal_nan=True)
               for x in xs[1:]):
            return []
        return [self._value_text(v) for v in first]

    def _export_rows(self, toolfolder: NMToolFolder, key) -> str | None:
        """The curves' and residuals' x; the parameters': the data names."""
        if key in (CURVES, RESIDUALS):
            return "x"
        return "FT_data_names" if "FT_data_names" in toolfolder.data else None

    def _header(self, name: str, key) -> str:
        if key in (CURVES, RESIDUALS):
            return re.sub(r"^(Fit|Res)\d*_", "", name)  # Fit1_RecordA0: RecordA0
        return name[len("FT_"):]  # FT_Tau: Tau

    def _title(self, toolfolder: NMToolFolder, key) -> str:
        prefix = curve_prefixes(toolfolder).get(key, key)  # e.g. Fit1_ (#622)
        if key == CURVES:
            return f"{toolfolder.name}  {prefix} fit curves (a column each)"
        if key == RESIDUALS:
            return f"{toolfolder.name}  {prefix} residuals (a column each)"
        return toolfolder.name


class FitPlotView(QtWidgets.QWidget):
    """Fit2's plot in the Plot panel: an FT_ array's values (against its
    epochs), or curves over their data (Fit_, Res_). Its title above, as
    the Table's (e.g. "Fit_Exp_Record_A_All_0: Fit_ (5 fit curves)")."""

    EMPTY_TITLE = "Use Plot in Fit2"

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 0)  # as the Table's title
        self.title_label = QtWidgets.QLabel(self.EMPTY_TITLE, self)
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        self.stack = QtWidgets.QStackedWidget(self)
        self.values_plot = ValuesPlot(self.stack, empty_title="")
        self.curves_plot = SelectionPlot(self.stack)
        self.curves_plot.title_label.hide()  # the title is above, for both
        self.stack.addWidget(self.values_plot)
        self.stack.addWidget(self.curves_plot)
        layout.addWidget(self.stack, stretch=1)

    def currentWidget(self) -> QtWidgets.QWidget:
        return self.stack.currentWidget()

    def show_values(self, title, *values) -> None:
        self.title_label.setText(title)
        self.values_plot.show_values("", *values)
        self.stack.setCurrentWidget(self.values_plot)

    def show_curves(self, selected: Selected, options: PlotOptions) -> None:
        self.title_label.setText(selected.title)
        self.curves_plot.show_selected(selected, options)
        self.stack.setCurrentWidget(self.curves_plot)

    def clear(self, title: str | None = None) -> None:
        self.title_label.setText(self.EMPTY_TITLE if title is None else title)
        self.values_plot.clear("")
        self.curves_plot.clear()
        self.stack.setCurrentWidget(self.values_plot)


class Fit2Panel(ResultsPanel):
    """Fit2: a Fit subfolder's FT_ arrays, fit curves and residuals."""

    TOOLFOLDER_PREFIX = "Fit_"
    TOOL_NAME = "Fit"
    PANEL_NAME = "Fit2"
    OBJECT_PREFIX = "fit2"
    EXAMPLE_ARRAY = "FT_err_Tau"
    EPOCH_ARRAY = "FT_epoch_num"  # Plot x: epoch, as Stats2's and Spike2's

    # Plot with Fit_ or Res_ chosen: the curves (selected_curves)
    curves_requested = QtCore.pyqtSignal()
    # Folder ⋯ › Edit in Fit1: the subfolder's name (#578)
    review_requested = QtCore.pyqtSignal(str)
    # Array ⋯ › Show window and count arrays: the Fit preference (#585)
    window_arrays_requested = QtCore.pyqtSignal(bool)

    def __init__(self, manager: NMManager, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(manager, parent)
        self.plot_action.setToolTip(
            "Plot the chosen array: an FT_ array against its epochs, the fit "
            "curves (Fit_) over the data they fit, or the residuals (Res_)")
        self.tables.column_selected.connect(self._on_table_column_selected)
        # Edit its fits trace by trace, in Fit1 (#578, #583)
        self.review_action = QtGui.QAction("Edit in Fit1", self.folder_menu)
        self.review_action.setToolTip(
            "Edit the subfolder in Fit1: step through its traces with < >, to "
            "fit, save or clear them")
        self.folder_menu.insertAction(self.rename_folder_action, self.review_action)
        self.folder_menu.insertSeparator(self.rename_folder_action)
        self.review_action.triggered.connect(self._request_review)
        self.refresh()

    def _request_review(self, _checked: bool = False) -> None:
        toolfolder = self.toolfolder()
        if toolfolder is not None:
            self.review_requested.emit(toolfolder.name)

    def _update_folder_actions(self) -> None:
        super()._update_folder_actions()
        if hasattr(self, "review_action"):
            self.review_action.setEnabled(self.toolfolder() is not None)
        self._show_folder_kind()

    def _add_folder_info(self, row: QtWidgets.QHBoxLayout) -> None:
        # How the subfolder was made, as Fit1's: Run, or Manual
        self.folder_kind_label = QtWidgets.QLabel("", self)
        self.folder_kind_label.setEnabled(False)  # grey: a note, not a control
        row.addWidget(self.folder_kind_label)

    def _show_folder_kind(self) -> None:
        if not hasattr(self, "folder_kind_label"):
            return
        toolfolder = self.toolfolder()
        manual = toolfolder is not None and is_manual(toolfolder)
        self.folder_kind_label.setText(
            "" if toolfolder is None else "Manual" if manual else "Run")
        self.folder_kind_label.setToolTip(
            "" if toolfolder is None else "Made by New Subfolder…, to fit by hand"
            if manual else "Made by Run")
        combo = self.folder_combo  # each subfolder's tooltip, as Fit1's list
        folder = self._folder
        for i in range(combo.count()):
            item = folder.toolfolders.get(combo.itemData(i)) if folder is not None else None
            tip = "" if item is None else ("Made by New Subfolder…, to fit by hand"
                                           if is_manual(item) else "Made by Run")
            combo.setItemData(i, tip, QtCore.Qt.ItemDataRole.ToolTipRole)

    # --- Fit's parts of the panel --------------------------------------------

    def _add_rows(self, form: QtWidgets.QFormLayout) -> None:
        # Owned here until the Table panel takes it; hidden, never drawn here
        self.tables = FitTables(self)
        self.tables.hide()

    def _add_plot_options(self, menu: QtWidgets.QMenu) -> None:
        # The fit curves over the arrays they fit, as Main2's averages
        self.data_action = menu.addAction("Plot with its data")
        self.data_action.setCheckable(True)
        self.data_action.setChecked(True)
        self.data_action.setToolTip("Plot the fit curves (Fit_) over the data they fit")
        self.data_action.toggled.connect(lambda _on: self.array_changed.emit())

    def _add_array_tools(self, menu: QtWidgets.QMenu) -> None:
        # Settings › Fit's "Show window and count FT_ arrays", here too (#585)
        self.window_arrays_action = menu.addAction("Show window and count arrays")
        self.window_arrays_action.setCheckable(True)
        self.window_arrays_action.setToolTip(
            "Also list each fit's window and points: FT_xbgn and FT_xend (the x "
            "range fitted), FT_n (points fitted) and FT_nans (NaNs skipped). "
            "As Settings › Fit")
        self.window_arrays_action.toggled.connect(self.window_arrays_requested)

    def _add_details(self, layout: QtWidgets.QVBoxLayout) -> None:
        group = QtWidgets.QGroupBox(self)  # untitled, as Stats2's and Spike2's
        group_layout = QtWidgets.QVBoxLayout(group)
        # The chosen array's summary, or every trace's fit, a line each (as
        # Stats2's Results)
        show_row = QtWidgets.QHBoxLayout()
        show_row.addWidget(QtWidgets.QLabel("Results", group))
        self.results_combo = QtWidgets.QComboBox(group)
        self.results_combo.addItem("Summary", "summary")
        self.results_combo.addItem("All epochs", "epochs")
        self.results_combo.setToolTip(
            "Summary: the chosen array (units, notes, mean, std...). All epochs: "
            "the fit of every epoch.")
        self.results_combo.currentIndexChanged.connect(lambda _i: self.refresh_details())
        show_row.addWidget(self.results_combo)
        show_row.addStretch(1)
        group_layout.addLayout(show_row)
        self.details = QtWidgets.QPlainTextEdit(group)
        self.details.setReadOnly(True)  # selectable, to copy
        self.details.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        group_layout.addWidget(self.details)
        layout.addWidget(group, stretch=1)

    def no_results_message(self) -> str:
        return f"No saved Fit results in {self._folder.name}. Run a fit in Fit1."

    def set_window_arrays(self, on: bool) -> None:
        """Settings › Fit: "Show window and count FT_ arrays" (#585): list
        FT_xbgn, FT_xend, FT_n and FT_nans, and show them in the table."""
        self.window_arrays_action.blockSignals(True)  # shows it, asks nothing
        self.window_arrays_action.setChecked(bool(on))
        self.window_arrays_action.blockSignals(False)
        if bool(on) == self.tables.window_arrays:
            return
        self.tables.window_arrays = bool(on)
        self._table_shown = None  # its columns change
        if self.toolfolder() is not None:
            self._refresh_array_combo()
            self._show_table(self.selected_array())

    def _on_toolfolder_changed(self) -> None:
        self._table_shown = None  # filled again for the array chosen
        message = self._show_message()
        if self.toolfolder() is None:
            self.tables.show_results(None, message=message)
        self._refresh_array_combo()

    @staticmethod
    def table_key(name: str | None) -> str | None:
        """The table for array *name*: the fit curves', the residuals', or
        the FT_ arrays' (None)."""
        return name if name in (CURVES, RESIDUALS) else None

    def _show_table(self, name: str | None) -> None:
        """The table for array *name*, filled only if it shows another."""
        toolfolder = self.toolfolder()
        if toolfolder is None:
            return
        key = self.table_key(name)
        if getattr(self, "_table_shown", None) != (toolfolder.name, key):
            self._filling_table = True  # its column as filled isn't a choice
            try:
                self.tables.show_results(toolfolder, key, message=self._message())
            finally:
                self._filling_table = False
            self._table_shown = (toolfolder.name, key)

    # --- the Array list --------------------------------------------------------

    def _array_names(self) -> list[str]:
        toolfolder = self.toolfolder()
        if toolfolder is None:
            return []
        names = ft_arrays(toolfolder, window=self.tables.window_arrays)
        for prefix in (CURVES, RESIDUALS):  # an array per trace, listed as one
            if per_trace(toolfolder, prefix):
                names.append(prefix)
        return names

    def _array_label(self, name: str) -> str:
        """The fit curves and residuals by the subfolder's own prefix (#622),
        e.g. "Fit1_" for a second run's; an FT_ array by its name."""
        toolfolder = self.toolfolder()
        if name in (CURVES, RESIDUALS) and toolfolder is not None:
            return curve_prefixes(toolfolder).get(name, name)
        return name

    def default_array(self) -> str | None:
        """The fit curves, if saved (e.g. after a run), else the first FT_ array."""
        names = self._array_names()
        if CURVES in names:
            return CURVES
        return names[0] if names else None

    def _on_array_chosen(self, name: str | None) -> None:
        self._show_table(name)
        if self.toolfolder() is not None:
            self.tables.title_label.setText(self.title(name))  # the Plot's too
        if name in self.tables.columns and self.tables.selected_array() != name:
            self.tables.select_array(name)
        self.refresh_details()

    def _on_table_column_selected(self) -> None:
        # A column clicked in the tables picks that array here too
        if getattr(self, "_filling_table", False):
            return
        name = self.tables.selected_array()
        if name is not None and name != self.selected_array() and name in self._array_names():
            self.select_array(name)

    def _update_array_tools(self, name: str | None) -> None:
        self.data_action.setEnabled(name == CURVES)

    # --- Plot ------------------------------------------------------------------

    def title(self, name: str | None = None) -> str:
        """The Plot's and the Table's title for array *name* (the chosen
        one): the subfolder, the array and how many, e.g.
        "Fit_Exp_Record_A_All_0: FT_Tau (5 traces)" or "...: Fit_ (5 fit
        curves)"."""
        toolfolder = self.toolfolder()
        name = self.selected_array() if name is None else name
        if toolfolder is None or not name:
            return ""
        if name in (CURVES, RESIDUALS):
            n = len(per_trace(toolfolder, name))
            noun = "fit curves" if name == CURVES else "residuals"
            prefix = curve_prefixes(toolfolder).get(name, name)  # e.g. Fit1_ (#622)
            return f"{toolfolder.name}: {prefix} ({n} {noun})"
        data = toolfolder.data.get(name)
        n = len(data.nparray) if data is not None and data.nparray is not None else 0
        return f"{toolfolder.name}: {name} ({n} {'trace' if n == 1 else 'traces'})"

    def selected_plot(self) -> tuple | None:
        """An FT_ array as :attr:`plot_requested` values: against its epochs
        (FT_epoch_num; the row index with Plot x: epoch off). None for the
        curves (:meth:`selected_curves`)."""
        name, toolfolder = self.selected_array(), self.toolfolder()
        if name is None or toolfolder is None or name in (CURVES, RESIDUALS):
            return None
        y, x, xlabel, vs = self.x_values(toolfolder, toolfolder.data.get(name).nparray)
        return (self.title(name) + vs, y, x, xlabel, self._axis_label(name), "points")

    def selected_curves(self) -> tuple[Selected, PlotOptions] | None:
        """The fit curves (over their data, with Plot with its data) or the
        residuals, to draw: all the subfolder's, on top of each other."""
        name, toolfolder = self.selected_array(), self.toolfolder()
        if name not in (CURVES, RESIDUALS) or toolfolder is None:
            return None
        self._enable_plot_x(False)  # x: the data's
        curves = per_trace(toolfolder, name)
        if not curves:
            return None
        background = []
        if name == CURVES and self.data_action.isChecked():
            background = [d for d in (self.fitted_data(curve_source(c))
                                      for c in curves) if d is not None]
        selected = Selected(self.title(name),
                            [ChannelArrays(name, curves, background=background)])
        color = FIT_COLOR if name == CURVES else RESIDUAL_COLOR
        return selected, PlotOptions(color=color, rainbow=False)

    def plot_selected(self) -> None:
        if self.selected_array() in (CURVES, RESIDUALS):
            self.curves_requested.emit()
        else:
            super().plot_selected()

    def fitted_data(self, name: str) -> NMData | None:
        """The array that trace *name* (e.g. RecordA0) was, as it was fitted:
        found by its path in FT_data_names, with its channel's filters and
        transforms (a run fits the data as the Plot shows it); None if it's
        gone."""
        toolfolder, folder = self.toolfolder(), self._folder
        if toolfolder is None or folder is None:
            return None
        path = next((p for p in data_paths(toolfolder) if p.rsplit(".", 1)[-1] == name), "")
        parts = path.split(".")
        if parts and parts[0] == "nm":
            parts = parts[1:]
        if len(parts) == 3:  # in a subfolder, e.g. Main's average
            sub = folder.toolfolders.get(parts[1])
            return sub.data.get(parts[2]) if sub is not None else None
        data = folder.data.get(name)
        if data is None:
            return None
        for series in folder.dataseries.values():
            for channel in series.channels.values():
                if any(d is data for d in channel.data):
                    try:
                        return channel.transformed(data)
                    except Exception:  # shown as it is
                        return data
        return data

    # --- the Results box ----------------------------------------------------------

    def refresh_details(self) -> None:
        """Show the Results again: the chosen array's summary, or every
        trace's fit (All epochs)."""
        toolfolder, name = self.toolfolder(), self.selected_array()
        if self.results_combo.currentData() == "epochs":
            self.details.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
            text = self.epochs_text(toolfolder) if toolfolder is not None else ""
        else:
            self.details.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
            text = self.array_details(toolfolder, name) if toolfolder and name else ""
        if text != self.details.toPlainText():
            self.details.setPlainText(text)

    @staticmethod
    def _func_name(toolfolder: NMToolFolder) -> str:
        """The function fitted (e.g. "exp", "poly3"), from an FT_ array's note."""
        for name in ft_arrays(toolfolder):
            func = note_fields(toolfolder.data.get(name), "NMFit").get("func_name", "")
            if func:
                return func.strip("'\"")
        return ""

    @staticmethod
    def _units_text(yunits: str, xunits: str) -> str:
        """e.g. "(y in mV, x in ms)", as Stats2's; "" without units."""
        given = [f"{axis} in {u}" for axis, u in (("y", yunits), ("x", xunits)) if u]
        return f"({', '.join(given)})" if given else ""

    def _data_units(self, toolfolder: NMToolFolder) -> tuple[str, str]:
        """The fitted data's (y units, x units), from the fit curves, else
        the parameters (a Y0 or A in y units, a Tau in x units)."""
        for prefix in (CURVES, RESIDUALS):
            curves = per_trace(toolfolder, prefix)
            if curves:
                return curves[0].yscale.units or "", curves[0].xscale.units or ""
        from pyneuromatic.tools.nm_tool_fit import _X_PARAMS
        yunits = xunits = ""
        for name in ft_arrays(toolfolder):
            units = toolfolder.data.get(name).yscale.units or ""
            param = name[len("FT_"):]
            if param in _X_PARAMS and not xunits:
                xunits = units
            elif param in ("A", "Y0", "B", "C0", "A1") and not yunits:
                yunits = units
        return yunits, xunits

    def _params(self, toolfolder: NMToolFolder) -> list[str]:
        """The fit's parameters, as saved (X0, set not fitted, before Y0)."""
        from pyneuromatic.tools.nm_tool_fit import fit_params
        try:
            params = list(fit_params(self._func_name(toolfolder)))
        except (KeyError, ValueError):
            params = [n[len("FT_"):] for n in ft_arrays(toolfolder)
                      if not n.startswith("FT_err_")
                      and n not in ("FT_R2", "FT_ChiSqr", "FT_Converged")]
        if "FT_X0" in toolfolder.data and "X0" not in params:
            params.insert(len(params) - 1, "X0")
        return params

    # The parameters table's columns (array_stats keys), as the tables' summary
    PARAM_STATS = ("mean", "std", "N", "min", "max")  # NaNs: "NaN for" below

    def parameters_text(self, toolfolder: NMToolFolder) -> list[str]:
        """Each fit parameter's summary over the traces (and R²), a row
        each, e.g. "Tau (ms)   5.06812  0.830163  ...", NaNs left out."""
        rows = [p for p in self._params(toolfolder) if f"FT_{p}" in toolfolder.data]
        if "FT_R2" in toolfolder.data:
            rows.append("R2")
        if not rows:
            return []
        table = [["", *self.PARAM_STATS]]
        for param in rows:
            name = f"FT_{param}"
            units = toolfolder.data.get(name).yscale.units
            label = "R²" if param == "R2" else param
            summary = self.tables._summary(toolfolder, name)
            table.append([f"{label} ({units})" if units else label]
                         + [self.tables._value_text(summary.get(k, np.nan))
                            for k in self.PARAM_STATS])
        widths = [max(len(row[c]) for row in table) for c in range(len(table[0]))]
        return ["  ".join(text.ljust(widths[c]) if c == 0 else text.rjust(widths[c])
                          for c, text in enumerate(row)).rstrip()
                for row in table]

    def epochs_text(self, toolfolder: NMToolFolder) -> str:
        """Results (All epochs): the fit of every trace, a line each, e.g.
        "RecordA0: A = 9.94553 ± 0.136; Tau = 4.0172 ± 0.0893; ...; R² =
        0.977112", the units once in the header (as Stats2's)."""
        from pyneuromatic.gui.fit_tab import equation  # (fit_tab imports this module)

        func = self._func_name(toolfolder)
        yunits, xunits = self._data_units(toolfolder)
        header = toolfolder.name
        try:
            header += f"  {equation(func)}"
        except (KeyError, ValueError, IndexError):
            pass
        units = self._units_text(yunits, xunits)
        if units:
            header += f"  {units}"
        lines = [header]
        params = self._params(toolfolder)
        known = {u for u in (yunits, xunits) if u}

        def at(name: str, row: int) -> float:
            data = toolfolder.data.get(name)
            values = data.nparray if data is not None else None
            return float(values[row]) if values is not None and row < len(values) else math.nan

        labels = row_labels(toolfolder)
        unfitted = set(unfitted_rows(toolfolder))
        for row, path in enumerate(data_paths(toolfolder)):
            label = labels[row]
            if row in unfitted:  # one point per epoch's (#580), or by hand (#581)
                lines.append(f"{label}: {not_fitted_text(toolfolder)}")
                continue
            if all(not math.isfinite(at(f"FT_{p}", row)) for p in params if p != "X0"):
                lines.append(f"{label}: the fit failed (NaN)")
                continue
            steps = []
            for param in params:
                name = f"FT_{param}"
                if name not in toolfolder.data:
                    continue
                text = f"{param} = {at(name, row):.6g}"
                error = at(f"FT_err_{param}", row)
                if math.isfinite(error):
                    text += f" ± {error:.3g}"
                units = toolfolder.data.get(name).yscale.units or ""
                if units and units not in known:  # e.g. a slope's mV/ms
                    text += f" {units}"
                steps.append(text)
            if "FT_R2" in toolfolder.data:
                steps.append(f"R² = {at('FT_R2', row):.6g}")
            window = self._window_text(toolfolder, row, at)
            if window:
                steps.append(window)
            lines.append(f"{label}: " + "; ".join(steps))
        return "\n".join(lines)

    @staticmethod
    def _window_text(toolfolder: NMToolFolder, row: int, at) -> str:
        """Row *row*'s window and points (#585), e.g. "x = 2 to 40 ms, 153
        points" (", 5 NaNs" if it skipped any); "" if not saved."""
        xbgn, xend, n = at("FT_xbgn", row), at("FT_xend", row), at("FT_n", row)
        if not all(math.isfinite(v) for v in (xbgn, xend, n)):
            return ""
        units = toolfolder.data.get("FT_xbgn").yscale.units or ""
        text = f"x = {xbgn:.6g} to {xend:.6g}" + (f" {units}" if units else "")
        text += f", {int(n)} point{'s' * (int(n) != 1)}"
        nans = at("FT_nans", row)
        if math.isfinite(nans) and nans > 0:
            text += f", {int(nans)} NaN{'s' * (int(nans) != 1)}"
        return text

    def array_details(self, toolfolder: NMToolFolder, name: str) -> str:
        """Results (Summary), as Stats2's: array *name*'s units and the run's
        note; each fit parameter's summary (mean, std, N..., NaNs left out);
        the chosen array's own, if it isn't a parameter (an error, χ²...);
        and the traces whose fit failed (NaN). For Fit_ or Res_, which
        arrays they are first."""
        notes = [str(note["note"]) for note in toolfolder.notes]
        if name in (CURVES, RESIDUALS):
            arrays = [d.name for d in per_trace(toolfolder, name)]
            what = "fit curves" if name == CURVES else "residuals (data − fit)"
            span = f", {arrays[0]} to {arrays[-1]}" if len(arrays) > 1 else ""
            yunits, xunits = self._data_units(toolfolder)
            units = self._units_text(yunits, xunits)
            lines = [f"{name}  {len(arrays)} {what}{span}" + (f"  {units}" if units else "")]
            data = None
        else:
            data = toolfolder.data.get(name)
            if data is None:
                return ""
            units = data.yscale.units
            lines = [f"{name}  (values in {units})" if units else name]
        lines += notes
        parameters = self.parameters_text(toolfolder)
        if parameters:
            lines += ["", "Fit parameters"] + parameters
        shown = {f"FT_{p}" for p in self._params(toolfolder)} | {"FT_R2"}
        if data is not None and name not in shown:  # e.g. FT_err_Tau, FT_ChiSqr
            lines += ["", name]
            summary = self.tables._summary(toolfolder, name)
            for key, row_label in FitTables.SUMMARY_ROWS:
                lines.append(f"{row_label:<6}"
                             f"{self.tables._value_text(summary.get(key, np.nan))}")
        # The traces whose fit failed: NaN in the chosen array (else R²'s)
        failed = data if data is not None else toolfolder.data.get("FT_R2")
        if failed is not None and failed.nparray is not None:
            rows = [path.rsplit(".", 1)[-1] for path in data_paths(toolfolder)]
            values = np.asarray(failed.nparray, dtype=float)
            # Not the rows not fitted (#580, #581): below
            unfitted = set(unfitted_rows(toolfolder))
            missing = [rows[i] if i < len(rows) else str(i)
                       for i in np.flatnonzero(np.isnan(values)) if i not in unfitted]
            if missing:
                lines += ["", "NaN for: " + runs_text(missing)]  # e.g. RecordA0-3
        skipped = not_fitted(toolfolder)
        if skipped:
            text = not_fitted_text(toolfolder)
            lines += ["", f"{text[0].upper()}{text[1:]}: " + runs_text(skipped)]
        return "\n".join(lines)


__all__ = ["CURVES", "RESIDUALS", "WINDOW_ARRAYS", "Fit2Panel", "FitPlotView", "FitTables"]
