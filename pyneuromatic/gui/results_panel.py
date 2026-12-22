"""The results panel a tool's "2" tab shows (Stats2, Spike2...), #525.

Choose a results subfolder (``Stats_...``, ``Spike_...``) of the current
folder and an array in it, and act on them: the Folder ⋯ menu (Rename,
Copy, Notes, Delete, Show in Browser) and the Array ⋯ menu (Plot, Table,
Show in Browser). A tool's panel subclasses :class:`ResultsPanel` and adds
its own parts through the hooks below (e.g. Stats2: a Window list,
Histogram..., Inequality..., its tables).
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtWidgets

from pyneuromatic.core.nm_data import (  # noqa: F401 (Stats2 and Fit2 use them)
    FIT_WINDOW_ARRAYS, STATS_DETAIL_SUFFIXES, window_or_count_array)
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core.nm_relation import (  # noqa: F401 (Plot x's, here before)
    epoch_array, pair_by_epoch, pairing_text, repeated_epoch)
import pyneuromatic.core.nm_utilities as nmu
from pyneuromatic.gui import list_order
from pyneuromatic.gui.relation_dialog import RelationDialog
from pyneuromatic.gui.notes_view import NotesChoices, NotesDialog, notes_owner
from pyneuromatic.tools.nm_tool_folder import NMToolFolder

MENU_BUTTON_STYLE = "QToolButton::menu-indicator { image: none; width: 0px; }"

_NOTE_PAIR = re.compile(r"(\w+)=([^,()]+)")

# Plot x: an array of these tools' subfolders, its rows paired by epoch
# (#613), e.g. an IV or FI relation
X_TOOLFOLDERS = ("Stats_", "Spike_", "Fit_")
# Row arrays that aren't values to plot against
_NOT_X = ("SP_RX", "SP_RY")
# Window and count arrays, listed only with their tool's preference (Settings
# › Stats' and › Fit's "Show window and count ... arrays"), as Stats2 and
# Fit2 list them: the rule is the core's, shared with Data Set All (#644)


def x_arrays(toolfolder: NMToolFolder, window_arrays: bool = True) -> list[str]:
    """*toolfolder*'s arrays with a value per epoch row (#613): numbers, as
    many as its epoch numbers; not those numbers, nor the rows' names; nor,
    unless *window_arrays*, its window and count arrays."""
    epochs = epoch_array(toolfolder)
    if epochs is None:
        return []
    n = len(epochs.nparray)
    names = []
    for name in toolfolder.data.keys():
        data = toolfolder.data.get(name)
        values = data.nparray if data is not None else None
        if (name == epochs.name or name.endswith("_data_names") or name in _NOT_X
                or name.startswith("H_") or not isinstance(values, np.ndarray)
                or values.ndim != 1 or len(values) != n
                or not np.issubdtype(values.dtype, np.number)
                or (not window_arrays and window_or_count_array(name))):
            continue
        names.append(name)
    return names


def note_fields(data, kind: str) -> dict[str, str]:
    """The fields of *data*'s note written by tool *kind*, e.g. "NMStats(win=w0,
    func=max, id=main, xbgn=60.0, n=2)" -> {"win": "w0", "func": "max", ...}
    for kind "NMStats" (or "NMSpike"...); {} if it has none."""
    for note in data.notes:
        if str(note["note"]).startswith(kind + "("):
            return {k: v.strip() for k, v in _NOTE_PAIR.findall(note["note"])}
    return {}


def runs_text(names: list[str]) -> str:
    """Data names with consecutive numbers shortened, e.g. "RecordA0,
    RecordA1, RecordA2, RecordA3, RecordA5" -> "RecordA0-3, RecordA5"; a name
    that isn't prefix + channel + number is shown as it is."""
    runs: list[list] = []  # [prefix + channel, first, last] or [name]
    for name in names:
        parsed = nmu.parse_data_name(name)
        if parsed is None:
            runs.append([name])
            continue
        stem, number = parsed[0] + parsed[1], parsed[2]
        last = runs[-1] if runs else None
        if last is not None and len(last) == 3 and last[0] == stem and last[2] == number - 1:
            last[2] = number
        else:
            runs.append([stem, number, number])
    return ", ".join(
        run[0] if len(run) == 1
        else f"{run[0]}{run[1]}" if run[1] == run[2]
        else f"{run[0]}{run[1]}-{run[2]}" for run in runs)




def menu_button(menu: QtWidgets.QMenu, tip: str,
                parent: QtWidgets.QWidget) -> QtWidgets.QToolButton:
    """A ⋯ button showing *menu*, as the strip's (no menu arrow)."""
    button = QtWidgets.QToolButton(parent)
    button.setText("⋯")
    button.setToolTip(tip)
    button.setMenu(menu)
    button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
    button.setStyleSheet(MENU_BUTTON_STYLE)
    return button


def fit_names_width(combo: QtWidgets.QComboBox, names: list[str], prefix: str) -> None:
    """*combo* as wide as its longest subfolder name (none: an example, e.g.
    Fit_Record_A_All_0), so the panels' subfolder lists match (Fit1's and
    Fit2's, #583)."""
    metrics = combo.fontMetrics()
    example = f"{prefix}Record_A_All_0"
    longest = max(names, key=metrics.horizontalAdvance) if names else example
    combo.setFixedWidth(metrics.horizontalAdvance(longest) + 44)


class ResultsPanel(QtWidgets.QWidget):
    """A tool's results: a subfolder (Folder) and an array in it (Array).

    Subclasses set the names below and may override the hooks:

    - :meth:`_add_rows`: rows between Folder and Array (e.g. Stats2's Window)
    - :meth:`_add_plot_options`: Array ⋯ items after Plot (and Plot x: epoch,
      if :attr:`EPOCH_ARRAY` is set)
    - :meth:`_add_array_tools`: Array ⋯ items after Table (Histogram...)
    - :meth:`_add_details`: below the message (e.g. Stats2's Results box)
    - :meth:`_on_toolfolder_changed`: the subfolder chosen changed
    - :meth:`_array_names`, :meth:`default_array`: the arrays listed, and the
      one chosen first
    - :meth:`_on_array_chosen`, :meth:`_update_array_tools`: an array chosen
    - :meth:`selected_plot`: the chosen array as :attr:`plot_requested` values

    A subclass calls :meth:`refresh` at the end of its ``__init__``.
    """

    TOOLFOLDER_PREFIX = ""  # e.g. "Stats_": the subfolders listed
    TOOL_NAME = ""  # e.g. "Stats", in messages
    PANEL_NAME = ""  # e.g. "Stats2", in tooltips
    OBJECT_PREFIX = "results"  # the lists' object names, e.g. "stats2Folder"
    EXAMPLE_ARRAY = ""  # the Array list's width while it's empty
    EPOCH_ARRAY = ""  # e.g. "ST_epoch_num": the rows' epochs, Plot x: epoch's x

    # title, y values, x values (or None), x label, y label, style
    plot_requested = QtCore.pyqtSignal(str, object, object, str, str, str)
    # The list of the tool's subfolders in the current folder was reloaded
    results_changed = QtCore.pyqtSignal()
    # The array chosen in the Array list (or its folder) changed
    array_changed = QtCore.pyqtSignal()
    # ⋯ › Table: show the tables, the chosen array's column selected (#523)
    table_requested = QtCore.pyqtSignal()

    def __init__(
        self,
        manager: NMManager,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._selection_model: Any = None
        self._folder: NMFolder | None = None
        self._folder_actions: Any = None
        self._folder_names: list[str] = []
        # The array last chosen in each subfolder (_array_key): chosen again
        # on going back to it
        self._chosen_arrays: dict[tuple, str] = {}
        # Each folder's chosen subfolder (by folder name), for when it's
        # chosen again
        self._chosen_toolfolders: dict[str, str] = {}

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QtWidgets.QFormLayout()
        # Rows span the panel, so the Array list has its row's width (macOS
        # keeps a form's fields at their size hint, cutting off array names)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Folder", self._folder_row())
        self.form_layout = form
        self._add_rows(form)
        form.addRow("Array", self._array_row())
        layout.addLayout(form)

        self.message_label = QtWidgets.QLabel("", self)
        self.message_label.setWordWrap(True)
        layout.addWidget(self.message_label)
        self._add_details(layout)

        self.folder_combo.currentIndexChanged.connect(self._on_folder_changed)
        self.array_combo.currentIndexChanged.connect(self._on_array_changed)
        self.rename_folder_action.triggered.connect(self.rename_folder)
        self.copy_folder_action.triggered.connect(self.copy_folder)
        self.delete_folder_action.triggered.connect(self.delete_folder)
        self.browse_folder_action.triggered.connect(self.show_folder_in_browser)
        self.notes_folder_action.triggered.connect(self.show_folder_notes)
        self.browse_array_action.triggered.connect(self.show_array_in_browser)

    # --- the rows ----------------------------------------------------------

    def _folder_row(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        self.folder_combo = QtWidgets.QComboBox(self)
        self.folder_combo.setObjectName(f"{self.OBJECT_PREFIX}Folder")
        # As wide as its subfolder names (refresh)
        row.addWidget(self.folder_combo)
        # The subfolder's actions, as the strip's Subfolder ⋯ (#494): the
        # app's folder actions (set_folder_actions), starting on the one shown
        self.folder_menu = QtWidgets.QMenu("Folder", self)
        self.folder_menu.setToolTipsVisible(True)
        self.rename_folder_action = self.folder_menu.addAction("Rename…")
        self.rename_folder_action.setToolTip(
            f"Rename the subfolder (its name keeps {self.TOOLFOLDER_PREFIX})")
        self.copy_folder_action = self.folder_menu.addAction("Copy…")
        self.copy_folder_action.setToolTip("Copy the subfolder")
        # The subfolder's notes, in the Notes window every object's use (#501, #505)
        self.notes_folder_action = self.folder_menu.addAction("Notes…")
        self.notes_folder_action.setToolTip(
            "Show, add, edit and delete the subfolder's notes")
        self.delete_folder_action = self.folder_menu.addAction("Delete…")
        self.delete_folder_action.setToolTip("Delete the subfolder and its data")
        self.folder_menu.addSeparator()
        self.browse_folder_action = self.folder_menu.addAction("Show in Browser")
        self.browse_folder_action.setToolTip("Show the subfolder in the browser")
        self.folder_menu_button = menu_button(self.folder_menu, "Subfolder actions", self)
        row.addWidget(self.folder_menu_button)
        self._add_folder_info(row)
        row.addStretch(1)
        return row

    def _array_row(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        self.array_combo = QtWidgets.QComboBox(self)
        self.array_combo.setObjectName(f"{self.OBJECT_PREFIX}Array")
        # As wide as its array names (_refresh_array_combo), as the Folder list
        row.addWidget(self.array_combo)
        # The chosen array's actions, in a ⋯ menu beside it (#485): Plot and
        # its options; Table and the tool's tools; the Browser (#523)
        self.plot_menu = QtWidgets.QMenu("Array", self)
        self.plot_menu.setToolTipsVisible(True)
        self.plot_action = self.plot_menu.addAction("Plot")
        self.plot_action.setToolTip("Show the chosen array in the Plot panel")
        self.plot_action.triggered.connect(lambda _checked=False: self.plot_selected())
        self.epoch_x_action = self.index_x_action = self.plot_x_menu = None
        self.relation_action = None
        self._plot_x: Any = "epoch"  # "epoch", "index" or (subfolder, array)
        self._x_actions: list = []  # Plot x's subfolders and their arrays
        if self.EPOCH_ARRAY:
            # Plot x (#613): the rows' epoch numbers (#476), the row index, or
            # an array of a Stats, Spike or Fit subfolder, paired by epoch
            self.plot_x_menu = self.plot_menu.addMenu("Plot x")
            self.plot_x_menu.setToolTipsVisible(True)
            self.epoch_x_action = self.plot_x_menu.addAction("epoch")
            self.epoch_x_action.setCheckable(True)
            self.epoch_x_action.setChecked(True)
            self.epoch_x_action.setToolTip(f"Plot against the epoch numbers ({self.EPOCH_ARRAY})")
            self.epoch_x_action.toggled.connect(self._on_epoch_x_toggled)
            self.index_x_action = self.plot_x_menu.addAction("row index")
            self.index_x_action.setCheckable(True)
            self.index_x_action.setToolTip("Plot against the row index (0, 1, 2...)")
            self.index_x_action.toggled.connect(self._on_index_x_toggled)
            self.plot_x_menu.addSeparator()
            self.plot_x_menu.aboutToShow.connect(self.fill_plot_x_menu)
            # Make Relation... (#614): the plot against Plot x's array, saved
            self.relation_action = self.plot_menu.addAction("Make Relation...")
            self.relation_action.triggered.connect(
                lambda _checked=False: self.make_relation_dialog())
            self.plot_menu.aboutToShow.connect(self.update_relation_action)
        self._add_plot_options(self.plot_menu)
        self.plot_menu.addSeparator()
        self.table_action = self.plot_menu.addAction("Table")
        self.table_action.setToolTip(
            f"Show the {self.PANEL_NAME} tables in the Table panel, the chosen "
            "array's column selected")
        self.table_action.triggered.connect(lambda _checked=False: self.table_requested.emit())
        self._add_array_tools(self.plot_menu)
        self.plot_menu.addSeparator()
        self.browse_array_action = self.plot_menu.addAction("Show in Browser")
        self.browse_array_action.setToolTip("Show the chosen array in the browser")
        self.plot_menu_button = menu_button(
            self.plot_menu, "Plot, Table and more, for the chosen array", self)
        row.addWidget(self.plot_menu_button)
        row.addStretch(1)
        return row

    # --- hooks ---------------------------------------------------------------

    def _add_rows(self, form: QtWidgets.QFormLayout) -> None:
        """Rows between Folder and Array (none)."""

    def _add_folder_info(self, row: QtWidgets.QHBoxLayout) -> None:
        """After the Folder ⋯ (nothing; Fit2: Run or Manual)."""

    def _add_plot_options(self, menu: QtWidgets.QMenu) -> None:
        """Array ⋯ items after Plot (none)."""

    def _add_array_tools(self, menu: QtWidgets.QMenu) -> None:
        """Array ⋯ items after Table (none)."""

    def _add_details(self, layout: QtWidgets.QVBoxLayout) -> None:
        """Below the message (nothing)."""

    def _array_names(self) -> list[str]:
        """The arrays listed for the subfolder chosen (none)."""
        return []

    def _array_groups(self) -> list[list[str]]:
        """The Array list's groups, divided by a line (one: all of
        :meth:`_array_names`)."""
        return [self._array_names()]

    def _array_label(self, name: str) -> str:
        """How array *name* is shown in the Array list (itself; Main2: with
        its run, e.g. "Avg_Record_All_A1 (run 1)")."""
        return name

    def default_array(self) -> str | None:
        """The array chosen first, e.g. after a run (the first listed)."""
        names = self._array_names()
        return names[0] if names else None

    def _on_toolfolder_changed(self) -> None:
        """The subfolder chosen changed: its message and arrays."""
        self._show_message()
        self._refresh_array_combo()

    def _on_array_chosen(self, name: str | None) -> None:
        """An array was chosen (e.g. select it in the tables)."""

    def _update_array_tools(self, name: str | None) -> None:
        """Enable the tool's Array ⋯ items for array *name*."""

    def selected_plot(self) -> tuple | None:
        """The chosen array as :attr:`plot_requested` values (title, y, x,
        x label, y label, style); None if there's nothing to plot."""
        return None

    def no_results_message(self) -> str:
        """Said when the folder has none of the tool's subfolders."""
        return f"No saved {self.TOOL_NAME} results in {self._folder.name}."

    # --- selection -------------------------------------------------------

    def bind_selection_model(self, selection_model) -> None:
        self._selection_model = selection_model
        selection_model.selection_changed.connect(self._on_selection_changed)
        self.refresh()

    def _current_folder(self) -> NMFolder | None:
        if self._selection_model is not None:
            folder = self._selection_model.selection.get("folder")
        else:
            folder = self._manager.select_values.get("folder")
        return folder if isinstance(folder, NMFolder) else None

    def _on_selection_changed(self, *_args) -> None:
        # Trace navigation changes the selection often; only a new folder
        # changes what is shown
        if self._current_folder() is not self._folder:
            self.refresh()

    # --- the Folder list -----------------------------------------------------

    def toolfolder(self) -> NMToolFolder | None:
        """The subfolder chosen in the Folder list."""
        if self._folder is None:
            return None
        name = self.folder_combo.currentData()
        if name is None:
            return None
        return self._folder.toolfolders.get(name)

    def refresh(self, select: str | None = None) -> None:
        """Reload the tool's subfolder list, choosing *select* if given.

        Otherwise the current choice is kept (another folder: the one chosen
        when it was last shown), or the newest folder is chosen.
        """
        folder = self._current_folder()
        previous = self.folder_combo.currentData()
        if folder is not self._folder and folder is not None:
            previous = self._chosen_toolfolders.get(folder.name, previous)
        previous = select or previous
        self._folder = folder
        names = self._listed_names()
        newest = names[-1] if names else None  # (listed in the order added)
        names = self._list_order(names)  # as the setting says (#619)
        self.folder_combo.blockSignals(True)
        self.folder_combo.clear()
        for name in names:
            self.folder_combo.addItem(name, name)
        self._folder_names = names
        fit_names_width(self.folder_combo, names, self.TOOLFOLDER_PREFIX)

        # The one before, else the newest
        index = names.index(previous if previous in names else newest) if names else -1
        self.folder_combo.setCurrentIndex(index)
        self.folder_combo.blockSignals(False)
        self._on_folder_changed()
        self.results_changed.emit()

    def _listed_names(self) -> list[str]:
        """The Folder list: the folder's subfolders of the tool (Main2: its
        output data series)."""
        if self._folder is None:
            return []
        return [name for name in self._folder.toolfolders.keys()
                if name.startswith(self.TOOLFOLDER_PREFIX)]

    def _list_order(self, names: list[str]) -> list[str]:
        """The Folder list's *names* (as :meth:`_listed_names`, in the order
        added) in the list order: as added, by name, or newest first."""
        return list_order.ordered(names)

    def has_results(self) -> bool:
        """True if the current folder has saved results of the tool."""
        return bool(self._folder_names)

    def show_toolfolder(self, toolfolder: NMToolFolder | None) -> None:
        """Show *toolfolder*, e.g. the one a run just wrote, with its default
        array chosen (e.g. Stats: the measurement, not its baseline)."""
        self.refresh(select=toolfolder.name if toolfolder is not None else None)
        name = self.default_array()
        if name is not None:
            self.select_array(name)

    def _on_folder_changed(self, *_args) -> None:
        name = self.folder_combo.currentData()
        if self._folder is not None and name is not None:
            self._chosen_toolfolders[self._folder.name] = name
        self._update_folder_actions()
        self._on_toolfolder_changed()

    def _message(self) -> str:
        """What the panel says instead of results ("" if there are some)."""
        if self._folder is None:
            return f"Select a folder to see its {self.TOOL_NAME} results."
        if self.toolfolder() is None:
            return self.no_results_message()
        return ""

    def _show_message(self) -> str:
        message = self._message()
        self.message_label.setText(message)
        self.message_label.setVisible(bool(message))
        return message

    # --- the Array list --------------------------------------------------

    def selected_array(self) -> str | None:
        """The array name chosen in the Array list."""
        return self.array_combo.currentData()

    def select_array(self, name: str) -> None:
        index = self.array_combo.findData(name)
        if index >= 0:
            self.array_combo.setCurrentIndex(index)

    def _toolfolder_key(self) -> tuple[str, str] | None:
        toolfolder = self.toolfolder()
        if self._folder is None or toolfolder is None:
            return None
        return (self._folder.name, toolfolder.name)

    def _array_key(self) -> tuple | None:
        """Where the chosen array is remembered: the subfolder (Stats2: and
        its window)."""
        return self._toolfolder_key()

    def _refresh_array_combo(self) -> None:
        previous = self.array_combo.currentData()
        key = self._array_key()
        remembered = self._chosen_arrays.get(key) if key else None
        self.array_combo.blockSignals(True)
        self.array_combo.clear()
        groups = [group for group in self._array_groups() if group]
        names = [name for group in groups for name in group]
        labels = [self._array_label(name) for name in names]
        for number, group in enumerate(groups):
            if number:  # a line between groups (not selectable)
                self.array_combo.insertSeparator(self.array_combo.count())
            for name in group:
                self.array_combo.addItem(self._array_label(name), name)
        metrics = self.array_combo.fontMetrics()
        longest = max(labels, key=metrics.horizontalAdvance) if labels else self.EXAMPLE_ARRAY
        self.array_combo.setFixedWidth(metrics.horizontalAdvance(longest) + 44)
        # The subfolder's own choice, else the one before (e.g. the same
        # measure in another run's subfolder), else the default
        index = self.array_combo.findData(remembered) if remembered else -1
        if index < 0:
            index = self.array_combo.findData(previous)
        if index < 0:  # not in these results: their default
            index = self.array_combo.findData(self.default_array())
        self.array_combo.setCurrentIndex(max(index, 0) if self.array_combo.count() else -1)
        self.array_combo.blockSignals(False)
        self._on_array_changed()

    @staticmethod
    def is_histogram(name: str | None) -> bool:
        """True if *name* is a saved histogram (H_<array>, #492)."""
        return bool(name) and name.startswith("H_")

    def _on_array_changed(self, *_args) -> None:
        key, name = self._array_key(), self.selected_array()
        if key is not None and name is not None:
            self._chosen_arrays[key] = name
        self._on_array_chosen(self.selected_array())
        self._update_buttons()
        self.array_changed.emit()

    def _update_buttons(self) -> None:
        name = self.selected_array()
        self.plot_action.setEnabled(name is not None)
        self.table_action.setEnabled(name is not None)
        self._update_array_tools(name)
        self.browse_array_action.setEnabled(name is not None and self._folder_actions is not None)

    def _axis_label(self, name: str) -> str:
        units = self.toolfolder().data.get(name).yscale.units
        return f"{name} ({units})" if units else name

    @staticmethod
    def histogram_plot(toolfolder: NMToolFolder, name: str) -> tuple:
        """Histogram *name* (H_<array>, #492) as :attr:`plot_requested`
        values: its bars, x its bin edges."""
        data = toolfolder.data.get(name)
        counts = data.nparray
        edges = toolfolder.data.get(f"{name}_edges")  # unequal bins only
        if edges is not None:
            x = edges.nparray
        else:
            x = data.xscale.start + data.xscale.delta * np.arange(len(counts) + 1)
        source = name[len("H_"):]
        xlabel = f"{source} ({data.xscale.units})" if data.xscale.units else source
        ylabel = data.yscale.label or "count"
        if data.yscale.units:
            ylabel += f" ({data.yscale.units})"
        return (f"{toolfolder.name}: {name}", counts, x, xlabel, ylabel, "histogram")

    def epoch_x(self, toolfolder: NMToolFolder, n: int, epoch: bool | None = None) -> tuple:
        """The Plot's x for *n* rows: their epoch numbers (:attr:`EPOCH_ARRAY`,
        #476) if there are and "Plot x: epoch" is on (or *epoch*), else the
        row index (None); with the x axis label."""
        epochs = toolfolder.data.get(self.EPOCH_ARRAY) if self.EPOCH_ARRAY else None
        usable = epochs is not None and epochs.nparray is not None and len(epochs.nparray) == n
        if self.epoch_x_action is not None:
            self.epoch_x_action.setEnabled(usable)
            if epoch is None:
                epoch = self._plot_x == "epoch"
            if usable and epoch:
                return epochs.nparray, "epoch"
        return None, "data index"

    # --- Plot x: epoch, row index, or another results array (#613) -----------

    def plot_x(self) -> Any:
        """Plot x: "epoch", "index", or (subfolder, array)."""
        return self._plot_x

    def set_plot_x(self, choice: Any) -> None:
        """Plot against "epoch", "index" or (subfolder, array) of a Stats,
        Spike or Fit subfolder of the current folder, kept until changed."""
        if isinstance(choice, list):
            choice = tuple(choice)
        self._plot_x = choice
        for action, on in ((self.epoch_x_action, choice == "epoch"),
                           (self.index_x_action, choice == "index")):
            if action is not None:
                action.blockSignals(True)
                action.setChecked(on)
                action.blockSignals(False)
        for action in self._x_actions:
            if action.isCheckable():
                action.setChecked(action.data() == choice)
        self.array_changed.emit()

    def _on_epoch_x_toggled(self, on: bool) -> None:
        if on:
            self.set_plot_x("epoch")
        elif self._plot_x == "epoch":  # unchecked: the row index, as before
            self.set_plot_x("index")

    def _on_index_x_toggled(self, on: bool) -> None:
        if on:
            self.set_plot_x("index")
        elif self._plot_x == "index":
            self.set_plot_x("epoch")

    def _enable_plot_x(self, enabled: bool) -> None:
        """Plot x off for an array with its own x (e.g. a histogram's bins)."""
        if self.plot_x_menu is not None:
            self.plot_x_menu.menuAction().setEnabled(enabled)
            self.epoch_x_action.setEnabled(enabled)

    def window_arrays_shown(self, toolfolder: NMToolFolder) -> bool:
        """Plot x lists *toolfolder*'s window and count arrays: Settings ›
        Stats' "Show window and count ST_ arrays", or › Fit's FT_ one."""
        if toolfolder.name.startswith("Stats_"):
            return bool(getattr(self._manager.settings, "stats_detail_arrays", False))
        if toolfolder.name.startswith("Fit_"):
            fit = getattr(self._manager, "fit", None)
            return bool(getattr(fit, "show_window_arrays", True))
        return True

    def listed_x_arrays(self, toolfolder: NMToolFolder) -> list[str]:
        """Plot x's list of *toolfolder*'s arrays (#613)."""
        return x_arrays(toolfolder, self.window_arrays_shown(toolfolder))

    def x_toolfolders(self) -> list[NMToolFolder]:
        """The current folder's Stats, Spike and Fit subfolders with arrays
        to plot against (#613)."""
        if self._folder is None:
            return []
        return [self._folder.toolfolders.get(name)
                for name in self._folder.toolfolders.keys()
                if name.startswith(X_TOOLFOLDERS)
                and self.listed_x_arrays(self._folder.toolfolders.get(name))]

    def plotted_y(self) -> tuple | None:
        """(subfolder, array) of the array chosen to plot, or None."""
        toolfolder, name = self.toolfolder(), self.selected_array()
        if toolfolder is None or name is None:
            return None
        return toolfolder.name, name

    def fill_plot_x_menu(self) -> None:
        """Plot x's lists: a subfolder each, its arrays (as it's shown); the
        plotted array greyed (y against itself)."""
        menu = self.plot_x_menu
        for action in self._x_actions:
            menu.removeAction(action)
        self._x_actions = []
        self._x_array()  # a choice gone (deleted): epoch again
        toolfolders = self.x_toolfolders()
        if not toolfolders:
            action = menu.addAction("(no Stats, Spike or Fit results)")
            action.setEnabled(False)
            self._x_actions.append(action)
            return
        plotted = self.plotted_y()
        for toolfolder in toolfolders:
            submenu = QtWidgets.QMenu(toolfolder.name, menu)
            submenu.setToolTipsVisible(True)
            for name in self.listed_x_arrays(toolfolder):
                action = submenu.addAction(name)
                action.setCheckable(True)
                action.setData((toolfolder.name, name))
                if (toolfolder.name, name) == plotted:
                    action.setEnabled(False)
                    action.setToolTip("The plotted array")
                action.setChecked(self._plot_x == (toolfolder.name, name))
                action.triggered.connect(
                    lambda _on, c=(toolfolder.name, name): self.set_plot_x(c))
                self._x_actions.append(action)
            self._x_actions.append(menu.addMenu(submenu))

    def _x_array(self):
        """The array chosen as Plot x and its subfolder, or None (a choice
        whose array is gone: epoch again)."""
        if not isinstance(self._plot_x, tuple):
            return None
        name, array = self._plot_x
        toolfolder = self._folder.toolfolders.get(name) if self._folder is not None else None
        if toolfolder is None or array not in self.listed_x_arrays(toolfolder):
            self.set_plot_x("epoch")
            return None
        return toolfolder, toolfolder.data.get(array)

    def x_values(self, toolfolder: NMToolFolder, y) -> tuple:
        """The Plot's (y, x, x label, title's end) for the chosen array's
        values *y*: against epoch or the row index (:meth:`epoch_x`), or
        Plot x's array, rows paired by epoch, in x order (#613)."""
        self._enable_plot_x(True)
        chosen = self._x_array()
        if chosen is None:
            self._show_message()
            x, xlabel = self.epoch_x(toolfolder, len(y))
            return y, x, xlabel, ""
        x_folder, x_data = chosen
        if (x_folder.name, x_data.name) == self.plotted_y():  # kept for other arrays
            x, xlabel = self.epoch_x(toolfolder, len(y), epoch=True)
            self._show_note(f"Plot x is the plotted array: plotted against {xlabel}")
            return y, x, xlabel, ""
        vs = f" vs {x_folder.name}/{x_data.name}"
        epochs = toolfolder.data.get(self.EPOCH_ARRAY)
        if epochs is None or epochs.nparray is None or len(epochs.nparray) != len(y):
            self._show_note(f"Can't pair by epoch: {toolfolder.name} has no epoch "
                            f"numbers ({self.EPOCH_ARRAY})")
            return np.array([]), np.array([]), self._x_label(x_data), vs
        x_epochs = epoch_array(x_folder).nparray
        for where, numbers in ((toolfolder, epochs.nparray), (x_folder, x_epochs)):
            repeated = repeated_epoch(numbers)
            if repeated is not None:  # which row is it?
                self._show_note(f"Can't pair by epoch: {where.name} has epoch "
                                f"{repeated} more than once")
                return np.array([]), np.array([]), self._x_label(x_data), vs
        ys, xs, only_y, only_x, nans = pair_by_epoch(y, epochs.nparray, x_data.nparray, x_epochs)
        self._show_note(pairing_text(len(ys) + nans, only_y, only_x, nans,
                                     toolfolder.name, x_folder.name))
        return ys, xs, self._x_label(x_data), vs

    # --- Make Relation... (#614) -------------------------------------------------

    def relation_paths(self) -> tuple[str, str] | None:
        """Make Relation's y and x ("subfolder/array"): the chosen array (a
        value per epoch row) and Plot x's array; None if there aren't both."""
        toolfolder, name = self.toolfolder(), self.selected_array()
        chosen = self._x_array() if isinstance(self._plot_x, tuple) else None
        if toolfolder is None or name is None or chosen is None:
            return None
        if name not in x_arrays(toolfolder) or (toolfolder.name, name) == self._plot_x:
            return None  # e.g. a histogram; y against itself
        x_folder, x_data = chosen
        return f"{toolfolder.name}/{name}", f"{x_folder.name}/{x_data.name}"

    def update_relation_action(self) -> None:
        """Make Relation... is on when Plot x is another array."""
        if self.relation_action is None:
            return
        on = self.relation_paths() is not None
        self.relation_action.setEnabled(on)
        self.relation_action.setToolTip(
            "Save the chosen array against Plot x's array, paired by epoch, as a "
            "data series of this folder (e.g. an IV or FI relation, to fit)" if on
            else "Choose an array in Plot x first (not the chosen array)")

    def _ask_relation(self, y: str, x: str, pairing: str) -> str | None:
        """The prefix the Make Relation dialog gives, or None (cancelled)."""
        folder = self._folder  # the prefix suggested from the units, e.g. IV_
        dialog = RelationDialog(y, x, pairing, folder.relation_prefix(y, x),
                                lambda prefix: folder.relation_names(y, x, prefix)[:2], self)
        return dialog.prefix() if dialog.exec() else None

    def make_relation_dialog(self) -> None:
        """Make Relation... (Array ⋯, #614): ask for the prefix, then save
        the relation (``folder.make_relation``, one command)."""
        paths = self.relation_paths()
        if paths is None or self._folder is None:
            return
        y, x = paths
        try:
            y_folder, _y, x_folder, _x, paired = self._folder.relation_pairs(y, x)
        except ValueError as error:
            self._show_note(f"No relation: {error}")
            return
        pairing = pairing_text(len(paired["epochs"]) + paired["nans"], paired["only_y"],
                               paired["only_x"], paired["nans"], y_folder.name, x_folder.name)
        prefix = self._ask_relation(y, x, pairing)
        if prefix is None:
            return
        try:
            made = self._folder.make_relation(y, x, prefix=prefix)
        except (ValueError, RuntimeError) as error:
            self._show_note(f"No relation: {error}")
            return
        if self._folder_actions is not None:
            self._folder_actions.content_changed.emit()  # e.g. the strip's Data Series
        series = nmu.parse_data_name(made.name)[0]  # e.g. IV_ (as it's spelled)
        self._show_note(f"Made {made.name} ({pairing}); fit it in Fit1: data series {series}")

    @staticmethod
    def _x_label(data) -> str:
        units = data.yscale.units
        return f"{data.name} ({units})" if units else data.name

    def _show_note(self, note: str) -> None:
        self.message_label.setText(note)
        self.message_label.setVisible(bool(note))

    def plot_selected(self) -> None:
        values = self.selected_plot()
        if values is not None:
            self.plot_requested.emit(*values)

    def show_array_in_browser(self) -> None:
        """Show in Browser (Array ⋯): the chosen array, in its subfolder."""
        name = self.selected_array()
        toolfolder = self.toolfolder()
        if name is None or toolfolder is None or self._folder_actions is None:
            return
        data = toolfolder.data.get(name)
        if data is not None:
            self._folder_actions.browse_requested.emit(data)

    # --- Notes (#501) -------------------------------------------------------------

    def _notes_changed(self) -> None:
        if self._folder_actions is not None:  # e.g. the browser's info panel
            self._folder_actions.content_changed.emit()

    def show_folder_notes(self) -> None:
        """Notes… (Folder ⋯): the subfolder's notes, in the Notes window
        (#501, #505); the run's own note is first, read-only."""
        self.show_subfolder_notes(self.toolfolder())

    def show_subfolder_notes(self, toolfolder: NMToolFolder | None) -> None:
        """*toolfolder*'s notes, in the Notes window (also Fit1's ⋯, #583)."""
        if toolfolder is not None and self._folder is not None:
            folders = self._folder.toolfolders
            # The tool's other subfolders listed here, to switch to (#509)
            choices = NotesChoices(
                "Folder", list(self._folder_names), toolfolder.name,
                lambda name: (folders[name].notes, notes_owner(folders[name])))
            self._open_notes(toolfolder.notes, notes_owner(toolfolder), choices=choices)

    def _open_notes(self, notes, owner: str, choices=None) -> None:
        """The Notes window (replaced in tests)."""
        dialog = NotesDialog(notes, owner, self, choices)
        dialog.editor.notes_changed.connect(self._notes_changed)
        dialog.exec()

    # --- the Folder ⋯ menu (#494) -------------------------------------------

    def set_folder_actions(self, actions) -> None:
        """The app's folder actions (:class:`FolderActions`), whose subfolder
        actions the Folder ⋯ menu uses."""
        self._folder_actions = actions
        self._update_folder_actions()
        self._update_buttons()

    def _update_folder_actions(self) -> None:
        self.notes_folder_action.setEnabled(self.toolfolder() is not None)
        usable = self._folder_actions is not None and self.toolfolder() is not None
        for action in (self.rename_folder_action, self.copy_folder_action,
                       self.delete_folder_action, self.browse_folder_action):
            action.setEnabled(usable)

    def rename_folder(self) -> None:
        """Rename… (the strip's prompt, starting on the subfolder shown); then
        show its new name."""
        self.rename_subfolder(self.toolfolder())

    def copy_folder(self) -> None:
        """Copy… (the strip's prompt, starting on the subfolder shown); then
        show the copy."""
        name = self.copy_subfolder(self.toolfolder())
        if name is not None:
            self.refresh(select=name)

    def delete_folder(self) -> None:
        """Delete… (the strip's prompt, starting on the subfolder shown); then
        the one shown, or else the newest."""
        self.delete_subfolder(self.toolfolder())

    def show_folder_in_browser(self) -> None:
        self.show_subfolder_in_browser(self.toolfolder())

    # The Folder ⋯ actions, for any of the tool's subfolders (also Fit1's ⋯,
    # #583): the one shown here stays shown (renamed: its new name)

    def rename_subfolder(self, toolfolder: NMToolFolder | None) -> str | None:
        """Rename *toolfolder* (the strip's prompt); its new name, or None."""
        if toolfolder is None or self._folder_actions is None:
            return None
        shown = self.toolfolder()  # the prompt can rename another
        name = self._folder_actions.rename_subfolder(toolfolder)
        self.refresh(select=shown.name if shown is not None else None)
        return name

    def copy_subfolder(self, toolfolder: NMToolFolder | None) -> str | None:
        """Copy *toolfolder* (the strip's prompt); the copy's name, or None."""
        if toolfolder is None or self._folder_actions is None:
            return None
        name = self._folder_actions.duplicate_subfolder(toolfolder)
        self.refresh()
        return name

    def delete_subfolder(self, toolfolder: NMToolFolder | None) -> bool:
        """Delete *toolfolder* (the strip's prompt); True if it was."""
        if toolfolder is None or self._folder_actions is None:
            return False
        folder, name = self._folder, toolfolder.name
        self._folder_actions.delete_subfolder(toolfolder)  # or another
        self.refresh()
        return folder is None or name not in folder.toolfolders

    def show_subfolder_in_browser(self, toolfolder: NMToolFolder | None) -> None:
        if toolfolder is not None and self._folder_actions is not None:
            self._folder_actions.subfolder_in_browser(toolfolder)

    def has_folder_actions(self) -> bool:
        """True once the app's folder actions are set (Rename, Copy...)."""
        return self._folder_actions is not None


__all__ = ["ResultsPanel", "fit_names_width", "menu_button", "note_fields", "runs_text"]
