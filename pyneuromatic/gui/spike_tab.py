"""Spike1: the Spike tool's detection tab (#528), backed by NMToolSpike.

Spikes are threshold crossings: the Threshold (a Y level), the Crossing
(rising, falling or any) and the X range searched. While Spike is the tool
chosen, the Plot shows the X range (draggable edges) and the threshold (a
draggable line), and marks each crossing of the trace shown, as Run would
find it. The Results box lists them. Run analyses the strip's selection as
Stats1 does (epochs, Epoch Sets, Groups, All Channels; Display, Omit),
saving SP_ arrays in a Spike subfolder (#526).

Spike2 (#529) shows the saved results: a Spike subfolder's raster and row
arrays (count, rate, first spike, mean ISI), in the Plot and Table panels'
Spike2 tab; after a run, its raster.

Edit (#602), as Fit1's: a Spike subfolder's spikes, trace by trace, to review
a run or mark spikes by hand (⋯ › New Subfolder…). Saved spikes are drawn
filled green, those not saved (crossings, Detect this trace) hollow red. On
the Plot: click a saved spike or drag a box around several, then Delete (or
right-click › Delete); right-click › Add Spike Here. Each change is a command.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui import table_format
from pyneuromatic.gui.context_views import ValuesPlot
from pyneuromatic.gui.plot_levels import PlotLevel
from pyneuromatic.gui.plot_marks import SAVED_COLOR, UNSAVED_COLOR, PlotMark
from pyneuromatic.gui.plot_ranges import PlotRange
from pyneuromatic.gui.results_panel import fit_names_width, menu_button
from pyneuromatic.gui.spike2_view import Spike2Panel
from pyneuromatic.gui.tool_run import SelectionRunTab
from pyneuromatic.gui.tool_tab import fit_number_edit
from pyneuromatic.tools.nm_tool_spike import NMToolSpike
from pyneuromatic.tools.nm_tool_utilities import find_level_crossings_nmdata

# The crossing direction: (shown, the tool's func_name)
SPIKE_CROSSINGS = (("rising", "level+"), ("falling", "level-"), ("any", "level"))


class SpikeToolTab(SelectionRunTab):
    """Spike1: set up spike detection and run it."""

    RUN_TIP = ("Find spikes in each selected trace and save their times in "
               "a Spike subfolder: SP_ arrays (e.g. SP_RX, SP_count). Esc or "
               "Progress Cancel stops the run")

    # Its tab in the Plot and Table panels shows Spike2's plots and tables
    view_label = "Spike2"
    NO_RESULTS_TITLE = "No Spike2 results yet: Run in Spike1"

    # As Stats1's: its X range and level in blue, what it finds in red
    RANGE_COLOR = "#2563eb"
    LEVEL_COLOR = "#2563eb"
    MARK_COLOR = UNSAVED_COLOR  # spikes not saved: hollow (#602)
    SAVED_COLOR = SAVED_COLOR  # spikes saved in the subfolder edited: filled
    SELECTED_OUTLINE = "#000000"  # saved spikes selected (to delete): larger, outlined

    def __init__(self, manager: NMManager, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Spike", manager, parent)
        tool = manager.spike
        if tool is None:
            manager.tool_add("spike")
            tool = manager.spike
        if not isinstance(tool, NMToolSpike):
            raise TypeError("manager Spike tool must be an NMToolSpike instance")
        self._tool = tool
        self._trace = None  # the trace the Plot shows (set_trace)

        # Spike1 sets up and runs detection; Spike2 shows its saved results
        self.mode_tabs = QtWidgets.QTabWidget(self)
        self.mode_tabs.setObjectName("spikeModeTabs")
        self.use_tabs_for_parameters(self.mode_tabs)  # no box around them (#539)
        self.spike1_page = QtWidgets.QWidget(self.mode_tabs)
        self.mode_tabs.addTab(self.spike1_page, "Spike1")
        self.spike2 = Spike2Panel(manager, tool, self.mode_tabs)
        self.mode_tabs.addTab(self.spike2, "Spike2")
        layout = QtWidgets.QVBoxLayout(self.spike1_page)
        layout.setContentsMargins(6, 8, 6, 8)  # as Stats1's (#537)

        level_row = QtWidgets.QHBoxLayout()
        level_row.addWidget(QtWidgets.QLabel("Threshold", self))
        self.ylevel_edit = QtWidgets.QLineEdit(self)
        self.ylevel_edit.setObjectName("spikeThreshold")
        self.ylevel_edit.setToolTip("The Y level a spike crosses (or drag its line on the Plot)")
        fit_number_edit(self.ylevel_edit)  # a value, not the row (#539)
        level_row.addWidget(self.ylevel_edit)
        # A threshold from the trace shown (#623), as Spike1 starts with
        self.suggest_button = QtWidgets.QPushButton("Suggest", self)
        self.suggest_button.setObjectName("spikeSuggestThreshold")
        self.suggest_button.setToolTip(
            "A threshold from the trace shown: halfway from its baseline (the "
            "median) to its peak (trough, falling), or further out to clear "
            "its noise (5 × noise)")
        self.suggest_button.setAutoDefault(False)
        level_row.addWidget(self.suggest_button)
        level_row.addWidget(QtWidgets.QLabel("Crossing", self))
        self.crossing_combo = QtWidgets.QComboBox(self)
        for shown, func_name in SPIKE_CROSSINGS:
            self.crossing_combo.addItem(shown, func_name)
        self.crossing_combo.setToolTip(
            "The direction of the crossing: rising, falling or either")
        level_row.addWidget(self.crossing_combo)
        level_row.addStretch(1)
        layout.addLayout(level_row)

        x_row = QtWidgets.QHBoxLayout()
        self.xbgn_edit = QtWidgets.QLineEdit(self)
        self.xbgn_edit.setPlaceholderText("-inf")
        fit_number_edit(self.xbgn_edit)
        x_row.addWidget(QtWidgets.QLabel("X begin", self))
        x_row.addWidget(self.xbgn_edit)
        self.xend_edit = QtWidgets.QLineEdit(self)
        self.xend_edit.setPlaceholderText("inf")
        fit_number_edit(self.xend_edit)
        x_row.addWidget(QtWidgets.QLabel("X end", self))
        x_row.addWidget(self.xend_edit)
        x_row.addStretch(1)
        layout.addLayout(x_row)
        self._build_edit_rows(layout)

        # Results: detected spikes of the current epoch, as Run would find them
        details_group = QtWidgets.QGroupBox(self.spike1_page)  # its text says what it is
        details_layout = QtWidgets.QVBoxLayout(details_group)
        self.details = QtWidgets.QPlainTextEdit(details_group)
        self.details.setReadOnly(True)  # selectable, to copy
        self.details.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.details.setToolTip(
            "Detected spikes of the current epoch")
        # The rest of the tab's height: a spike a line, so the more the better
        self.details.setMinimumHeight(110)
        details_layout.addWidget(self.details)
        layout.addWidget(details_group, stretch=1)

        # Results are listed in the Results box (and saved by Run)
        self.results_group.hide()

        self.ylevel_edit.editingFinished.connect(self._save_controls)
        self.suggest_button.clicked.connect(lambda _checked=False: self.suggest_threshold())
        self.crossing_combo.currentIndexChanged.connect(self._save_controls)
        self.xbgn_edit.editingFinished.connect(self._save_controls)
        self.xend_edit.editingFinished.connect(self._save_controls)
        self.marks_changed.connect(self._show_details)
        self.run_finished.connect(self._on_run_finished)
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)

        # In the app window: Spike2's plots and its tables
        self.plot_view = ValuesPlot(empty_title="Use Plot or Raster in Spike2")
        self.plot_view.set_style_owner(self._tool, "Spike2")  # its trace style (#467)
        self.table_view = self.spike2.tables
        self.spike2.results_changed.connect(self.results_changed)
        self.spike2.plot_requested.connect(self._show_plot_values)
        self.spike2.table_requested.connect(lambda: self.view_requested.emit("table"))
        self.spike2.review_requested.connect(self.review)  # Folder ⋯ › Edit in Spike1
        # The plot follows the array chosen in Spike2
        self.spike2.array_changed.connect(self._plot_selected_array)
        self._plot_selected_array()
        self._load_controls()
        self._refresh_review_combo()

    @property
    def spike_tool(self) -> NMToolSpike:
        return self._tool

    # --- the controls and the tool ------------------------------------------

    def _controls(self) -> list[QtWidgets.QWidget]:
        return [self.ylevel_edit, self.crossing_combo, self.xbgn_edit, self.xend_edit]

    @staticmethod
    def _format_bound(value: float) -> str:
        if value == -math.inf:
            return "-inf"
        if value == math.inf:
            return "inf"
        return f"{value:.10g}"

    def _load_controls(self) -> None:
        """The controls show the tool's settings (without saving them)."""
        for control in self._controls():
            control.blockSignals(True)
        self.ylevel_edit.setText(f"{self._tool.ylevel:.10g}")
        self.crossing_combo.setCurrentIndex(
            self.crossing_combo.findData(self._tool.func_name))
        self.xbgn_edit.setText(self._format_bound(self._tool.xbgn))
        self.xend_edit.setText(self._format_bound(self._tool.xend))
        for control in self._controls():
            control.blockSignals(False)
        self._emit_changed()

    def _emit_changed(self) -> None:
        self.ranges_changed.emit()
        self.levels_changed.emit()
        self.marks_changed.emit()

    def _read_controls(self) -> tuple[float, str, float, float]:
        """(ylevel, func_name, xbgn, xend) as typed; raises ValueError."""
        try:
            ylevel = float(self.ylevel_edit.text().strip())
        except ValueError:
            raise ValueError("Threshold must be a number") from None
        if not math.isfinite(ylevel):
            raise ValueError("Threshold must be a number")
        try:
            xbgn = float(self.xbgn_edit.text().strip() or "-inf")
            xend = float(self.xend_edit.text().strip() or "inf")
        except ValueError as error:
            raise ValueError(f"X bounds must be numbers: {error}") from None
        if xbgn >= xend:
            raise ValueError("X begin must be less than X end")
        return ylevel, self.crossing_combo.currentData(), xbgn, xend

    def _save_controls(self, *_args) -> bool:
        """Save what's typed in the tool: one command for each value changed.
        False (with a warning) if a value isn't valid."""
        try:
            values = self._read_controls()
        except ValueError as error:
            self.show_warning(str(error))
            return False
        tool = self._tool
        for key, value in zip(("ylevel", "func_name", "xbgn", "xend"), values):
            # A threshold typed is kept, even the default's 0 (#623)
            if getattr(tool, key) != value or (key == "ylevel" and not tool.ylevel_given):
                setattr(tool, key, value)
        self._emit_changed()
        return True

    def refresh(self) -> None:
        self._load_controls()  # e.g. set by a command
        self.spike2.refresh()
        self._refresh_review_combo()

    # --- Spike2: the saved results (#529) ------------------------------------

    def _on_mode_tab_changed(self, _index: int) -> None:
        # Run (and its Display) belong to Spike1
        spike1 = self.mode_tabs.currentWidget() is not self.spike2
        self.run_row.setVisible(spike1)
        self.display_row.setVisible(spike1 and self._settings is not None)
        # The view follows: Spike1, the channel (its spikes marked); Spike2, its tab
        self.view_requested.emit(self.preferred_view())

    def preferred_view(self) -> str:
        return "tool" if self.mode_tabs.currentWidget() is self.spike2 else "channel"

    def lists_view(self) -> bool:
        return True  # Spike2's tab, to switch to (saying so, without results)

    def has_results(self) -> bool:
        return self.spike2.has_results()

    def _on_run_finished(self, succeeded: bool) -> None:
        self._refresh_review_combo()  # its new subfolder, to edit
        self._show_details()  # Results: a preview again
        # Saved results are viewed in Spike2: its raster
        if succeeded and self._tool.toolfolder is not None:
            self.mode_tabs.setCurrentWidget(self.spike2)
            self.view_requested.emit("plot")

    def _plot_selected_array(self) -> None:
        """Draw the array chosen in Spike2 (the panel shown doesn't change)."""
        values = self.spike2.selected_plot()
        if values is None:
            self.plot_view.clear(None if self.has_results() else self.NO_RESULTS_TITLE)
        else:
            self.plot_view.show_values(*values)

    def _show_plot_values(self, title, y, x, xlabel, ylabel, style) -> None:
        """A Spike2 plot (Plot, Raster), in the Plot panel."""
        self.plot_view.show_values(title, y, x, xlabel, ylabel, style)
        self.view_requested.emit("plot")

    def set_folder_actions(self, actions) -> None:
        self.spike2.set_folder_actions(actions)  # its Folder ⋯ menu

    def bind_selection_model(self, model: Any) -> None:
        super().bind_selection_model(model)
        self.spike2.bind_selection_model(model)
        model.selection_changed.connect(lambda *_a: self._refresh_review_combo())
        self._refresh_review_combo()

    # --- the Plot: X range, threshold and crossings ----------------------------

    def plot_ranges(self) -> list[PlotRange]:
        return [PlotRange("range", "Spike X range", self._tool.xbgn, self._tool.xend,
                          self.RANGE_COLOR)]

    def set_plot_range(self, key: str, xbgn: float, xend: float, final: bool) -> None:
        """A dragged range: X begin / X end follow, saved when released."""
        self.xbgn_edit.setText(self._format_bound(xbgn))
        self.xend_edit.setText(self._format_bound(xend))
        if final:
            self._save_controls()

    def plot_levels(self, data) -> list[PlotLevel]:
        return [PlotLevel("threshold", "Spike threshold", self._tool.ylevel, self.LEVEL_COLOR)]

    def set_plot_level(self, key: str, y: float, final: bool) -> None:
        """A dragged threshold: its field follows, saved when released."""
        self.ylevel_edit.setText(f"{y:.10g}")
        if final:
            self._save_controls()

    def crossings(self, data) -> list[float]:
        """The x of each spike in *data* (the trace shown, as plotted), as
        Run would find them; during a run, as it's found them."""
        if data is None or data.nparray is None or data.nparray.size == 0:
            return []
        tool = self._tool
        _indexes, times = find_level_crossings_nmdata(
            data, tool.ylevel, func_name=tool.func_name, xbgn=tool.xbgn,
            xend=tool.xend, ignore_nans=tool.ignore_nans)
        return [float(t) for t in times]

    def plot_marks(self, data) -> list[PlotMark]:
        """A mark at each crossing of the threshold; with Edit on (#602), the
        subfolder's saved spikes (filled green; selected, larger and
        outlined) and those not saved (Detect this trace's, hollow red)."""
        if self.reviewed() is None:
            times = self.crossings(data)
            if not times:
                return []
            return [PlotMark("points", times, [self._tool.ylevel] * len(times),
                             self.MARK_COLOR, label="spikes")]
        marks: list[PlotMark] = []
        saved = self.saved_spikes(data)
        if saved is not None and len(saved):
            chosen = [t for t in saved if self._is_selected(t)]
            rest = [t for t in saved if not self._is_selected(t)]
            if rest:
                marks.append(PlotMark("points", rest, self._y_at(data, rest), self.SAVED_COLOR,
                                      label="spikes saved", filled=True, key="saved"))
            if chosen:
                marks.append(PlotMark("points", chosen, self._y_at(data, chosen),
                                      self.SAVED_COLOR, label="spikes selected",
                                      filled=True, size=13, outline=self.SELECTED_OUTLINE,
                                      key="saved"))
        preview = self.unsaved_spikes(data)
        if preview is not None and len(preview):
            marks.append(PlotMark("points", list(preview), self._y_at(data, preview),
                                  self.MARK_COLOR, label="spikes not saved"))
        return marks

    # --- the Results box ---------------------------------------------------

    def set_trace(self, data) -> None:
        if data is None or self._trace is None or data.name != self._trace.name:
            self._selected = set()  # another trace: nothing selected
        self._trace = data
        self._suggest_first_threshold()
        self._show_details()
        self._update_edit_buttons()
        self.suggest_button.setEnabled(self._has_trace())

    def _has_trace(self) -> bool:
        data = self._trace
        return data is not None and data.nparray is not None and data.nparray.size > 0

    def tool_shown(self) -> None:
        self._suggest_first_threshold()

    def _suggest_first_threshold(self) -> None:
        """No threshold yet (none set, typed or dragged): the one suggested
        from the trace shown (#623), once Spike is the tool shown; then kept,
        not suggested per trace."""
        if self._tool.ylevel_given or not self._has_trace():
            return
        if not self.isVisibleTo(self.window()):  # another tool's (no command)
            return
        self.suggest_threshold(quiet=True)

    def suggest_threshold(self, quiet: bool = False) -> float | None:
        """Suggest: a threshold from the trace shown (#623), set (one command,
        nm.spike.ylevel = ...); None (with a warning, unless *quiet*) if the
        trace is flat or there's none."""
        if not self._has_trace():
            return None
        try:
            _ylevel, func_name, xbgn, xend = self._read_controls()
        except ValueError:  # e.g. a bound being typed: the tool's
            func_name, xbgn, xend = self._tool.func_name, self._tool.xbgn, self._tool.xend
        level = self._tool.suggest_ylevel(self._trace, func_name, xbgn, xend)
        if level is None:
            if not quiet:
                self.show_warning(f"No threshold to suggest: {self._trace.name} is flat")
            return None
        self._tool.ylevel = level
        self._load_controls()
        return level

    def details_text(self) -> str:
        """The spikes of the trace shown, e.g. "RecordA0  rising 0 (x in ms)",
        then "3 spikes: 12.400, 55.100, 98.700" (to the decimals in Settings);
        with Edit on, those saved in the subfolder (and any not saved)."""
        data = self._trace
        if data is None or data.nparray is None or data.nparray.size == 0:
            return ""
        reviewed = self.reviewed()
        if reviewed is not None:
            return self._edit_details(data, reviewed)
        crossing = self.crossing_combo.currentText()
        header = f"{data.name}  {crossing} {self._tool.ylevel:g}"
        if data.xscale.units:
            header += f"  (x in {data.xscale.units})"
        try:
            times = self.crossings(data)
        except Exception as error:  # e.g. the range outside the trace
            return f"{header}\nno spikes: {error}"
        if not times:
            return f"{header}\nNo spikes"
        noun = "spike" if len(times) == 1 else "spikes"
        decimals = self.decimals()
        return f"{header}\n{len(times)} {noun}: " + ", ".join(
            table_format.fixed(t, decimals) for t in times)

    def decimals(self) -> int:
        """Decimal places of the spike times shown (Settings: spike_decimals)."""
        return getattr(self._settings, "spike_decimals", 3)

    def apply_settings(self) -> None:
        super().apply_settings()  # the Display control
        self.spike2.tables.decimals = self.decimals()  # Spike2's own tables (#626)
        self.spike2.tables.refresh()
        self.spike2.refresh_details()
        self._show_details()  # e.g. other decimals

    def _show_details(self) -> None:
        text = self.details_text()
        if text != self.details.toPlainText():
            self.details.setPlainText(text)

    # --- Edit a Spike subfolder (#602), as Fit1's ------------------------------

    _review_folder = None  # the folder whose Spike subfolders are listed
    _edited = None  # the subfolder chosen: followed when renamed
    _auto = None  # Auto detect's (name, times), once per trace

    def _build_edit_rows(self, layout: QtWidgets.QVBoxLayout) -> None:
        """Edit, the subfolder and its ⋯; < Detect this trace, Save, Clear >."""
        self._preview: dict[str, np.ndarray] = {}  # detected, not saved (by name)
        self._cleared: set[str] = set()  # Clear: Auto detect leaves them
        self._selected: set[float] = set()  # saved spikes selected, to delete
        review_row = QtWidgets.QHBoxLayout()
        self.review_box = QtWidgets.QCheckBox("Edit", self)
        self.review_box.setToolTip(
            "Edit a Spike subfolder trace by trace via < >: Detect this trace, Save, "
            "Clear; on the Plot, click or drag a box around saved spikes (green) and "
            "press Delete (click a spike again, click off the spikes or press Esc to "
            "deselect), or right-click › Add Spike Here")
        review_row.addWidget(self.review_box)
        self.review_combo = QtWidgets.QComboBox(self)
        self.review_combo.setPlaceholderText("Subfolder")  # none chosen yet
        self.review_combo.setObjectName("spikeReviewFolder")
        self.review_combo.setToolTip(
            "Edit a Spike subfolder made by Run or ⋯ New Subfolder (empty, to mark "
            "spikes by hand)")
        review_row.addWidget(self.review_combo)
        # The Subfolder ⋯ menu, as Fit1's (#583): New Subfolder…, and
        # Spike2's subfolder actions, for the subfolder edited
        menu = QtWidgets.QMenu("Subfolder", self)
        menu.setToolTipsVisible(True)
        self.new_subfolder_action = menu.addAction("New Subfolder…")
        self.new_subfolder_action.setToolTip(
            "A new empty Spike subfolder, to mark spikes by hand")
        menu.addSeparator()
        self.rename_subfolder_action = menu.addAction("Rename…")
        self.rename_subfolder_action.setToolTip(
            "Rename the subfolder (its name keeps Spike_)")
        self.copy_subfolder_action = menu.addAction("Copy…")
        self.copy_subfolder_action.setToolTip("Copy the subfolder")
        self.notes_subfolder_action = menu.addAction("Notes…")
        self.notes_subfolder_action.setToolTip(
            "Show, add, edit, delete the subfolder's notes")
        self.delete_subfolder_action = menu.addAction("Delete…")
        self.delete_subfolder_action.setToolTip("Delete the subfolder and its data")
        menu.addSeparator()
        self.spike2_subfolder_action = menu.addAction("Show in Spike2")
        self.spike2_subfolder_action.setToolTip("Show the subfolder in Spike2")
        self.browse_subfolder_action = menu.addAction("Show in Browser")
        self.browse_subfolder_action.setToolTip("Show the subfolder in the browser")
        menu.aboutToShow.connect(self._update_subfolder_actions)
        self.new_subfolder_action.triggered.connect(lambda: self.new_subfolder(ask=True))
        self.rename_subfolder_action.triggered.connect(lambda: self.rename_subfolder())
        self.copy_subfolder_action.triggered.connect(lambda: self.copy_subfolder())
        self.notes_subfolder_action.triggered.connect(lambda: self.subfolder_notes())
        self.delete_subfolder_action.triggered.connect(lambda: self.delete_subfolder())
        self.spike2_subfolder_action.triggered.connect(lambda: self.show_in_spike2())
        self.browse_subfolder_action.triggered.connect(lambda: self.subfolder_in_browser())
        self.subfolder_menu = menu
        self.subfolder_menu_button = menu_button(menu, "Subfolder actions", self)
        review_row.addWidget(self.subfolder_menu_button)
        self.subfolder_kind_label = QtWidgets.QLabel("", self)  # Run or Manual
        self.subfolder_kind_label.setEnabled(False)  # grey: a note
        review_row.addWidget(self.subfolder_kind_label)
        review_row.addStretch(1)
        layout.addLayout(review_row)

        edit_row = QtWidgets.QHBoxLayout()
        self.previous_trace_button = self._step_button("previous", "Previous trace")
        edit_row.addWidget(self.previous_trace_button)
        self.detect_button = QtWidgets.QPushButton("Detect this trace", self)
        self.detect_button.setToolTip(
            "Find this trace's spikes with the threshold and X range above: hollow red "
            "on the Plot, saved only by Save")
        edit_row.addWidget(self.detect_button)
        self.save_spikes_button = QtWidgets.QPushButton("Save", self)
        self.save_spikes_button.setToolTip(
            "Save the spikes detected (red) as this trace's spikes in the subfolder, "
            "replacing those saved (green)")
        edit_row.addWidget(self.save_spikes_button)
        self.clear_spikes_button = QtWidgets.QPushButton("Clear", self)
        self.clear_spikes_button.setToolTip("Delete all of this trace's saved spikes")
        edit_row.addWidget(self.clear_spikes_button)
        self.next_trace_button = self._step_button("next", "Next trace")
        edit_row.addWidget(self.next_trace_button)
        edit_row.addStretch(1)
        layout.addLayout(edit_row)
        self.edit_info_label = QtWidgets.QLabel("", self)  # e.g. "RecordA3: 5 spikes saved"
        self.edit_info_label.setWordWrap(True)
        self.edit_info_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.edit_info_label)

        self.review_box.toggled.connect(self._on_review_toggled)
        self.review_combo.currentIndexChanged.connect(self._on_review_folder_changed)
        self.detect_button.clicked.connect(lambda _checked=False: self.detect_this_trace())
        self.save_spikes_button.clicked.connect(lambda _checked=False: self.save_this_trace())
        self.clear_spikes_button.clicked.connect(lambda _checked=False: self.clear_this_trace())

    def _step_button(self, where: str, tip: str) -> QtWidgets.QToolButton:
        """< or >: steps the Plot's trace, as its < > do (the app gives it
        the Plot's icon), as Fit1's."""
        button = QtWidgets.QToolButton(self)
        button.setText("<" if where == "previous" else ">")
        button.setToolTip(tip)
        button.setFixedSize(28, 28)
        button.setEnabled(False)  # until the Plot says there's somewhere to go
        button.clicked.connect(lambda _checked=False: self.trace_step_requested.emit(where))
        return button

    def set_step_icons(self, previous: QtGui.QIcon, next_: QtGui.QIcon) -> None:
        for button, icon in ((self.previous_trace_button, previous),
                             (self.next_trace_button, next_)):
            button.setIcon(icon)
            button.setIconSize(QtCore.QSize(22, 22))

    def set_step_enabled(self, previous: bool, next_: bool) -> None:
        self.previous_trace_button.setEnabled(previous)
        self.next_trace_button.setEnabled(next_)

    def _folder(self):
        folder = self.selection.get("folder") if self.selection else None
        return folder if folder is not None and hasattr(folder, "toolfolders") else None

    def reviewed(self):
        """The Spike subfolder edited, or None (Edit off)."""
        if not self.review_box.isChecked():
            return None
        folder, name = self._folder(), self.review_combo.currentData()
        if folder is None or name is None:
            return None
        return folder.toolfolders.get(name)

    def _refresh_review_combo(self, select: str | None = None) -> None:
        """List the folder's Spike subfolders, keeping the one chosen (else
        *select*, else the newest)."""
        if not hasattr(self, "review_combo"):
            return  # still being built
        folder = self._folder()
        names = ([n for n in folder.toolfolders.keys() if n.startswith("Spike_")]
                 if folder is not None else [])
        previous = self.review_combo.currentData()
        gone = False
        if folder is not self._review_folder:
            previous = None  # another folder's
        elif previous is not None and previous not in names:
            previous = next((n for n in names
                             if folder.toolfolders.get(n) is self._edited), None)
            gone = previous is None  # deleted
        self._review_folder = folder
        chosen = select if select in names else previous if previous in names else (
            None if gone else names[-1] if names else None)
        self.review_combo.blockSignals(True)
        self.review_combo.clear()
        for name in names:
            self.review_combo.addItem(name, name)
        fit_names_width(self.review_combo, names, "Spike_")
        self.review_combo.setCurrentIndex(names.index(chosen) if chosen else -1)
        self._edited = folder.toolfolders.get(chosen) if chosen else None
        self.review_combo.blockSignals(False)
        self.review_box.setEnabled(folder is not None)
        if (folder is None or (gone and chosen is None)) and self.review_box.isChecked():
            self.review_box.setChecked(False)
        if chosen != previous and self.review_box.isChecked():
            self._apply_run_settings()
        self._enable_picker()
        self._after_edit_change()

    def review(self, name: str) -> None:
        """Edit Spike subfolder *name* in Spike1 (Spike2's Edit in Spike1)."""
        self._refresh_review_combo(select=name)
        index = self.review_combo.findData(name)
        if index < 0:
            return
        self.review_combo.setCurrentIndex(index)
        self.review_box.setChecked(True)
        self.mode_tabs.setCurrentWidget(self.spike1_page)

    def _enable_picker(self) -> None:
        on = self.review_box.isChecked() and self.review_box.isEnabled()
        self.review_combo.setEnabled(on)
        self.subfolder_menu_button.setEnabled(on)
        self._update_subfolder_actions()
        name = self.review_combo.currentData()
        self.subfolder_kind_label.setText(self._subfolder_kind(name))
        for widget in (self.detect_button, self.save_spikes_button, self.clear_spikes_button):
            widget.setVisible(on)
        for widget in (self.previous_trace_button, self.next_trace_button,
                       self.edit_info_label):
            widget.setVisible(on)
        self._lock_run()

    def _subfolder_kind(self, name: str | None) -> str:
        """"Manual" (made by New Subfolder…), "Run", or "" (none)."""
        folder = self._folder()
        toolfolder = folder.toolfolders.get(name) if folder is not None and name else None
        if toolfolder is None:
            return ""
        try:
            return "Manual" if self._tool.run_settings(toolfolder)["manual"] else "Run"
        except ValueError:
            return ""

    def _on_review_toggled(self, on: bool) -> None:
        if on:
            self._apply_run_settings()
        self._selected = set()
        self._enable_picker()
        self._after_edit_change()
        if on and self.review_combo.count() == 0 and self._folder() is not None:
            self._offer_new_subfolder()

    def _on_review_folder_changed(self, _index: int) -> None:
        name = self.review_combo.currentData()
        folder = self._folder()
        self._edited = folder.toolfolders.get(name) if folder and name else None
        self._preview.clear()  # another subfolder's spikes
        self._cleared.clear()
        self._selected = set()
        if name is not None and not self.review_box.isChecked():
            self.review_box.setChecked(True)  # chosen: edited
            return
        if self.review_box.isChecked():
            self._apply_run_settings()
        self._enable_picker()
        self._after_edit_change()

    def _apply_run_settings(self) -> None:
        """The subfolder's threshold, crossing and X range, in the tool and
        here (a command each that changes), so Detect this trace finds
        spikes as its run did."""
        reviewed = self.reviewed()
        if reviewed is None:
            return
        try:
            settings = self._tool.run_settings(reviewed)
        except ValueError as error:
            self.show_warning(str(error))
            return
        for key in ("ylevel", "func_name", "xbgn", "xend"):
            if settings[key] != getattr(self._tool, key):
                setattr(self._tool, key, settings[key])
        self._auto = None
        self._load_controls()

    def _offer_new_subfolder(self) -> None:
        """Edit on, no Spike subfolders yet: offer to make one (Cancel: Edit off)."""
        if self._scope_runs() is not None:
            self.set_status("No Spike subfolders: choose one channel, Epoch Set or "
                            "Group, then ⋯ › New Subfolder…")
            return
        if self.new_subfolder(ask=True) is None:
            self.review_box.setChecked(False)

    def new_subfolder(self, ask: bool = False) -> str | None:
        """⋯ › New Subfolder…: an empty Spike subfolder for the strip's
        selection (nm.spike.new_results), edited (Edit on). With *ask*, what
        it makes is shown first, to OK. Its name, or None."""
        try:
            if not self._save_controls():
                raise RuntimeError(self.warnings[-1] if self.warnings else "Check the settings")
            if self._scope_runs() is not None:
                raise RuntimeError("New Subfolder… makes one subfolder: choose one channel, "
                                   "Epoch Set or Group")
            targets = self._selected_targets()
            if not targets:
                raise RuntimeError("Nothing selected")
            source, args = self._run_selection_args(targets, self.selection)
            n = len(targets)
            if ask and not self._confirm(
                    "New Subfolder", "Make a new empty Spike subfolder to mark spikes by "
                    f"hand?\n\n{getattr(source, 'name', source)} ({n} trace{'s' * (n != 1)})"):
                return None
            toolfolder = self._tool.new_results(source, **args)
        except (RuntimeError, ValueError) as error:
            self.show_warning(str(error))
            return None
        if toolfolder is None:
            return None
        self.results_changed.emit()
        self.spike2.refresh()
        self._refresh_review_combo(select=toolfolder.name)
        self.review_box.setChecked(True)
        self._refresh_review_combo(select=toolfolder.name)
        self.set_status(f"{toolfolder.name}: empty, to mark spikes by hand")
        return toolfolder.name

    def _update_subfolder_actions(self) -> None:
        """⋯: New Subfolder…, always; the rest, for a subfolder chosen (as Fit1's)."""
        chosen = self.reviewed() is not None
        shared = chosen and self.spike2.has_folder_actions()
        self.new_subfolder_action.setEnabled(True)
        for action in (self.rename_subfolder_action, self.copy_subfolder_action,
                       self.delete_subfolder_action, self.browse_subfolder_action):
            action.setEnabled(shared)
        self.notes_subfolder_action.setEnabled(chosen)
        self.spike2_subfolder_action.setEnabled(chosen)

    # The Subfolder ⋯ menu's actions: Spike2's, for the one edited (as Fit1's)

    def rename_subfolder(self) -> str | None:
        """Rename… (the strip's prompt, starting on the subfolder edited);
        still edited, by its new name."""
        name = self.spike2.rename_subfolder(self.reviewed())
        self._refresh_review_combo()  # followed (_edited)
        return name

    def copy_subfolder(self) -> str | None:
        """Copy… (the strip's prompt, starting on the subfolder edited); the
        original still edited."""
        name = self.spike2.copy_subfolder(self.reviewed())
        self._refresh_review_combo()
        return name

    def delete_subfolder(self) -> bool:
        """Delete… (the strip's prompt, starting on the subfolder edited);
        if it's deleted, Edit is turned off."""
        deleted = self.spike2.delete_subfolder(self.reviewed())
        self._refresh_review_combo()
        return deleted

    def subfolder_notes(self) -> None:
        self.spike2.show_subfolder_notes(self.reviewed())

    def subfolder_in_browser(self) -> None:
        self.spike2.show_subfolder_in_browser(self.reviewed())

    def show_in_spike2(self) -> None:
        reviewed = self.reviewed()
        if reviewed is not None:
            self.spike2.show_toolfolder(reviewed)
            self.mode_tabs.setCurrentWidget(self.spike2)

    def _confirm(self, title: str, text: str) -> bool:
        """Ask first (replaced in tests); OK is the default."""
        answer = QtWidgets.QMessageBox.question(
            self, title, text,
            QtWidgets.QMessageBox.StandardButton.Ok | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Ok)
        return answer == QtWidgets.QMessageBox.StandardButton.Ok

    # The spikes of the trace shown

    def saved_spikes(self, data) -> np.ndarray | None:
        """*data*'s spikes saved in the subfolder edited; None if it isn't in it."""
        reviewed = self.reviewed()
        if reviewed is None or data is None:
            return None
        try:
            return self._tool.saved_spikes(reviewed, data)
        except (ValueError, KeyError):
            return None

    def unsaved_spikes(self, data) -> np.ndarray | None:
        """*data*'s spikes detected but not saved: Detect this trace's, or
        Auto detect's for a trace with none saved (not one Cleared)."""
        if data is None:
            return None
        if data.name in self._preview:
            return self._preview[data.name]
        saved = self.saved_spikes(data)
        if (not self._tool.auto_detect or saved is None or len(saved)
                or data.name in self._cleared):
            return None
        if self._auto is None or self._auto[0] != data.name:
            try:
                self._auto = (data.name, self._tool.detect(data))
            except Exception:  # e.g. the range outside the trace: none
                self._auto = (data.name, np.array([], dtype=float))
        return self._auto[1]

    @staticmethod
    def _y_at(data, times) -> list[float]:
        """The trace's y at each of *times* (where the marks sit)."""
        y = np.asarray(data.nparray, dtype=float)
        if data.xarray is not None:
            x = np.asarray(data.xarray, dtype=float)
        else:
            x = float(data.xscale.start) + np.arange(y.size) * float(data.xscale.delta)
        return [float(v) for v in np.interp(np.asarray(times, dtype=float), x, y)]

    def _is_selected(self, time: float) -> bool:
        return any(abs(time - t) <= 1e-9 * max(1.0, abs(t)) for t in self._selected)

    def _edit_details(self, data, reviewed) -> str:
        decimals = self.decimals()
        saved = self.saved_spikes(data)
        if saved is None:
            return f"{data.name}  isn't in {reviewed.name}"
        lines = [f"{data.name}  saved in {reviewed.name}"
                 + (f"  (x in {data.xscale.units})" if data.xscale.units else "")]
        noun = "spike" if len(saved) == 1 else "spikes"
        lines.append(f"{len(saved)} {noun} saved" + (": " + ", ".join(
            table_format.fixed(t, decimals) for t in saved) if len(saved) else ""))
        preview = self.unsaved_spikes(data)
        if preview is not None:
            lines.append(f"{len(preview)} detected, not saved" + (": " + ", ".join(
                table_format.fixed(t, decimals) for t in preview) if len(preview) else ""))
        return "\n".join(lines)

    def _edit_info(self) -> str:
        """The info line, e.g. "RecordA3: 5 spikes saved (edited); 2 selected"."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None:
            return ""
        saved = self.saved_spikes(data)
        if saved is None:
            return f"{data.name} isn't in {reviewed.name}"
        edited = any(str(n["note"]).startswith((f"{data.name} edited", f"{data.name} saved",
                                                f"{data.name} cleared"))
                     for n in reviewed.notes)
        manual = self._subfolder_kind(reviewed.name) == "Manual"
        if len(saved) == 0 and manual and not edited:
            text = f"{data.name}: not marked yet"
        else:
            n = len(saved)
            text = f"{data.name}: {n} spike{'s' * (n != 1)} saved" + (
                " (edited)" if edited else "")
        preview = self.unsaved_spikes(data)
        if preview is not None:
            text += f"; {len(preview)} detected (not saved)"
        if self._selected:
            text += f"; {len(self._selected)} selected"
        return text

    def _update_edit_buttons(self) -> None:
        """Save: spikes detected and not saved; Clear: spikes saved."""
        if not hasattr(self, "save_spikes_button"):
            return
        data = self._trace
        saved = self.saved_spikes(data)
        preview = self.unsaved_spikes(data) if saved is not None else None
        self.detect_button.setEnabled(saved is not None)
        self.save_spikes_button.setEnabled(preview is not None)
        self.clear_spikes_button.setEnabled(saved is not None and len(saved) > 0)
        self.edit_info_label.setText(self._edit_info())

    def _after_edit_change(self) -> None:
        """The subfolder or what's shown changed: the Plot, Results, Spike2."""
        self.ranges_changed.emit()  # locked, or draggable again
        self.levels_changed.emit()
        self.marks_changed.emit()  # also the Results box
        self._update_edit_buttons()

    def plot_lines_locked(self) -> bool:
        """With Edit on, the X range and threshold can't be dragged on the
        Plot (their fields still change them): a box dragged over the trace
        selects spikes, and a click on a spike isn't taken by a line."""
        return self.reviewed() is not None

    def _after_save(self) -> None:
        self.results_changed.emit()
        self.spike2.refresh()
        self._after_edit_change()

    # The buttons

    def detect_this_trace(self) -> np.ndarray | None:
        """Detect this trace's spikes (nothing saved): hollow red, for Save."""
        data = self._trace
        if data is None or data.nparray is None:
            self.show_warning("No trace to detect spikes in")
            return None
        if not self._save_controls():
            return None
        times = self._tool.detect(data)
        self._preview[data.name] = times
        self._cleared.discard(data.name)
        self._after_edit_change()
        return times

    def save_this_trace(self) -> np.ndarray | None:
        """Save: this trace's spikes detected (as Detect this trace, with the
        settings above) in the subfolder, as nm.spike.save_spikes."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None or not self._save_controls():
            return None
        try:
            times = self._tool.save_spikes(reviewed, data)
        except ValueError as error:
            self.show_warning(f"{data.name} not saved: {error}")
            return None
        self._preview.pop(data.name, None)
        self._cleared.discard(data.name)
        self._selected = set()
        self._after_save()
        if self._tool.auto_advance:
            self.trace_step_requested.emit("next")
        return times

    def clear_this_trace(self) -> bool:
        """Clear: this trace's saved spikes deleted, asked first."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None:
            return False
        if self._tool.confirm_clear and not self._confirm(
                "Clear Spikes", f"Delete all of {data.name}'s spikes saved in "
                f"{reviewed.name}? (Detect this trace and Save can find them again.)"):
            return False
        try:
            self._tool.clear_spikes(reviewed, data)
        except ValueError as error:
            self.show_warning(str(error))
            return False
        self._preview.pop(data.name, None)
        self._cleared.add(data.name)
        self._selected = set()
        self._after_save()
        return True

    # On the Plot: select, delete, add

    def box_select_enabled(self) -> bool:
        """A box dragged on the Plot selects saved spikes (with Edit on)."""
        return self.reviewed() is not None and self._trace is not None

    def mark_clicked(self, key: str, xs: list[float], add: bool) -> None:
        """Saved spikes clicked: one not selected, selected (the only one;
        Shift/Cmd: added); one selected, deselected (the rest stay)."""
        if key != "saved":
            return
        if all(self._is_selected(x) for x in xs):  # clicked again: deselected
            self._selected = {t for t in self._selected
                              if not any(abs(t - x) <= 1e-9 * max(1.0, abs(x)) for x in xs)}
        elif add:
            self._selected |= set(xs)
        else:
            self._selected = set(xs)
        self._after_edit_change()

    def clear_selection(self) -> bool:
        """Deselect all (Esc; a click off the spikes; right-click › Deselect
        All). False if none was selected."""
        if not self._selected:
            return False
        self._selected = set()
        self._after_edit_change()
        return True

    def select_box(self, x0: float, x1: float, y0: float, y1: float, add: bool = False) -> None:
        """Select the saved spikes in the box (x0..x1, y0..y1)."""
        data = self._trace
        saved = self.saved_spikes(data)
        found: set[float] = set()
        if saved is not None and len(saved):
            for t, y in zip(saved, self._y_at(data, saved)):
                if x0 <= t <= x1 and y0 <= y <= y1:
                    found.add(float(t))
        self._selected = (self._selected | found) if add else found
        self._after_edit_change()

    def delete_selected(self) -> bool:
        """Delete the saved spikes selected (Delete key; right-click)."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None or not self._selected:
            return False
        return self.delete_spikes(sorted(self._selected))

    def delete_spikes(self, times: list[float]) -> bool:
        reviewed, data = self.reviewed(), self._trace
        try:
            self._tool.delete_spikes(reviewed, data, list(times))
        except ValueError as error:
            self.show_warning(str(error))
            return False
        self._selected = set()
        self._after_save()
        return True

    def add_spike_at(self, x: float) -> float | None:
        """Add Spike Here: the crossing nearest *x*, saved."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None or not self._save_controls():
            return None
        try:
            time = self._tool.add_spike(reviewed, data, x)
        except ValueError as error:
            self.show_warning(f"No spike added: {error}")
            return None
        self._cleared.discard(data.name)
        self._after_save()
        return time

    def plot_menu_actions(self, x: float, y: float, px: float, py: float) -> list:
        """Right-click on the Plot, with Edit on: Delete Spike (the saved spike
        under the mouse), Delete Selected Spikes, Add Spike Here."""
        data = self._trace
        saved = self.saved_spikes(data)
        if saved is None:
            return []
        actions = []
        near = None
        if len(saved):
            ys = self._y_at(data, saved)
            distance = [math.hypot((t - x) / px, (v - y) / py) if px and py else math.inf
                        for t, v in zip(saved, ys)]
            index = int(np.argmin(distance))
            if distance[index] <= 8:  # pixels: on its mark
                near = float(saved[index])
        if near is not None:
            action = QtGui.QAction(f"Delete Spike at {near:g}", self)
            action.triggered.connect(lambda _checked=False, t=near: self.delete_spikes([t]))
            actions.append(action)
        if self._selected:
            n = len(self._selected)
            action = QtGui.QAction(f"Delete {n} Selected Spike{'s' * (n != 1)}", self)
            action.triggered.connect(lambda _checked=False: self.delete_selected())
            actions.append(action)
            action = QtGui.QAction("Deselect All", self)
            action.setToolTip("Deselect the spikes selected (or press Esc, or click "
                              "off the spikes)")
            action.triggered.connect(lambda _checked=False: self.clear_selection())
            actions.append(action)
        action = QtGui.QAction("Add Spike Here", self)
        action.setToolTip("The threshold crossing nearest the click, saved")
        action.triggered.connect(lambda _checked=False, at=x: self.add_spike_at(at))
        actions.append(action)
        self._menu_actions = actions  # kept while the menu shows
        return actions

    # --- Run -------------------------------------------------------------------

    def check_run(self) -> None:
        if not self._save_controls():
            raise RuntimeError(self.warnings[-1] if self.warnings else "Check the settings")

    def check_results(self) -> None:
        if not any(len(times) for times in self._tool._spike_times):
            self.show_warning("No spikes found")

    def show_run_results(self) -> None:
        """The run's subfolder in Spike2, and its raster in the Plot (in
        either results format)."""
        self.spike2.show_toolfolder(self._tool.toolfolder)
        values = self.spike2.raster_plot()
        if values is not None:
            self.plot_view.show_values(*values)

    # --- Settings › Spike ----------------------------------------------------

    _CONFIG_LABELS = {
        "ignore_nans": "Ignore NaNs",
        "overwrite": "Overwrite results",
        "results_to_numpy": "Save SP_ arrays",
        "results_all_epochs": "SP_ arrays: one point per epoch",
        "auto_detect": "Edit: detect spikes when changing traces",
        "auto_advance": "Edit: advance to the next trace after Save",
        "confirm_clear": "Edit: ask before Clear",
    }
    _CONFIG_TIPS = {
        "ignore_nans": "Find crossings across NaN gaps (between the values either side)",
        "overwrite": "Clear and reuse the run's first Spike subfolder (…_0), "
                     "instead of making a new one each run",
        "results_to_numpy": "Save each run's results as SP_ arrays in a Spike subfolder "
                            "(what Spike2, its tables and plots show)",
        "results_all_epochs": "For a data series, one row per epoch of the series in "
                              "SP_count, SP_rate, SP_first and SP_isi (NaN where an "
                              "epoch wasn't analysed), so they line up with the series "
                              "and its ST_ arrays",
        "auto_detect": "With Edit on, a trace with no spikes saved shows its "
                       "crossings (hollow red, not saved) as it's plotted, for Save",
        "auto_advance": "With Edit on: after Save, step to the next trace (as >)",
        "confirm_clear": "With Edit on: ask before Clear deletes a trace's saved spikes",
    }
    _FORMATS = {
        "raster": "Raster (SP_RX, SP_RY)",
        "epochs": "An array per epoch (SP_<data>)",
    }

    def config_options(self) -> list[tuple]:
        """(key, label, value, tip[, choices]) of each option in Settings › Spike."""
        options: list[tuple] = [
            (key, label, bool(getattr(self._tool, key)), self._CONFIG_TIPS[key])
            for key, label in self._CONFIG_LABELS.items()]
        options.append((
            "results_format", "Spike times saved as", self._tool.results_format,
            "Raster: all the spike times in SP_RX and their epochs in SP_RY (for a "
            "raster plot); or an SP_ array of times per epoch. Both save a row per "
            "epoch of counts, rates, first spikes and intervals",
            dict(self._FORMATS)))
        # Where Waveforms… saves a run's waveforms (#654)
        options.append((
            "waveforms_to", "Save waveforms to", self._tool.waveforms_to,
            "Where a run saves its SPK_ arrays: its subfolder "
            "(copied, deleted, replaced by Overwrite), or the folder, as "
            "a data series to analyse further (SPK1_, SPK2_...)",
            {"subfolder": "Subfolder", "folder": "Folder"}))
        if self._settings is not None:  # how times show: the app's settings
            spec = self._settings._schema["spike_decimals"]
            options.append((
                "decimals", "Decimals displayed", self.decimals(),
                "Decimal places of the spike times in Spike1's Results, and of "
                "the values in Spike2's tables and Results (copying keeps them all)",
                (spec["min"], spec["max"])))
        return options

    def set_config_option(self, key: str, value: Any) -> None:
        """Set an option from Settings › Spike (used from the next run)."""
        if key == "decimals":  # how times show (settings, not the tool's)
            self._settings.spike_decimals = int(value)
            self._settings.save_user()  # only if loaded from the user's file
            self.apply_settings()
            return
        if key not in ("results_format", "waveforms_to") and key not in self._CONFIG_LABELS:
            raise KeyError(f"Spike has no option {key!r}")
        setattr(self._tool, key, value)
        config = self._tool.config
        if config is not None and key in config._schema:
            setattr(config, key, value)
        if key in ("ignore_nans", "auto_detect"):
            self._auto = None
            self.marks_changed.emit()


__all__ = ["SPIKE_CROSSINGS", "SpikeToolTab"]
