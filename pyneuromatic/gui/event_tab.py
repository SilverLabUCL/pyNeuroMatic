"""Event1: the Event tool's detection tab (#659), backed by NMToolEvent.

As iNM Event tab: set up detection (polarity, algorithm and
its value, baseline, onset and peak searches, X range), then
step through the events of the trace shown, one at a time: Find next
searches from the search time (X =, also a draggable line on the Plot) for
the next event, accepted or rejected, and shows it; < > step back and
forward through the events found, |< >| go to the first and last (all,
accepted or rejected: the drop-down beside Edit, #683). At the
end of a trace, Find next goes on to the next one (and < > past a trace's
first or last event), as iNM SearchWaveAdvance and ReviewWaveAdvance.

The Plot shows the event a View width wide (at a fraction across it), its
crossing, onset and peak marked (red: not saved; green: a run's), and the
detection guides: the baseline window and its average; Threshold's
threshold (dashed), from the baseline window's middle up (or down) by the
threshold, then across to the crossing (the event's own: each event has its
baseline); Level's level, a line across the trace (draggable);
the onset and peak search limits.

Run detects every event of the strip's selection into an Event subfolder
(nm.event.run_selection); then < > step through its events, in green.
Editing a subfolder's events is step 3; Event2 (its results) step 4.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

import pyneuromatic.core.nm_command_history as nmch
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.context_views import ValuesPlot
from pyneuromatic.gui.event2_view import Event2Panel
from pyneuromatic.gui.event_template_dialogs import (
    TemplateDataDialog, TemplateFunctionDialog)
from pyneuromatic.gui.notes_view import NotesChoices, NotesDialog, notes_owner
from pyneuromatic.gui.plot_levels import PlotLevel
from pyneuromatic.gui.plot_marks import SAVED_COLOR, UNSAVED_COLOR, PlotMark
from pyneuromatic.gui.plot_ranges import PlotRange
from pyneuromatic.gui.results_panel import fit_names_width, menu_button
from pyneuromatic.gui.tool_run import SelectionRunTab
from pyneuromatic.gui.tool_tab import fit_number_edit
from pyneuromatic.tools.nm_tool_event import (
    NMToolEvent, NMToolEventConfig, contiguous, event_baseline)

# The algorithms shown. Nstdv (the core's, as iNM) isn't, for now (#659):
# its SD, each baseline window's, rises on an earlier event's decay, so it
# misses events close together; and a fixed SD makes it Threshold by another
# name. Template matching (#673): its value the criterion threshold.
EVENT_ALGORITHMS = (("threshold", "Threshold"), ("level", "Level"),
                    ("template", "Template"))
EVENT_POLARITIES = (("negative", "Negative"), ("positive", "Positive"))
# The events Edit's < > |< >| step through (#683)
REVIEW_EVENTS = {"all": "All", "accepted": "Accepted", "rejected": "Rejected"}
_VALUE_TIPS = {
    "threshold": "The event's amplitude from the baseline that it must cross "
                 "(on the Plot, dashed: from the event's baseline to its crossing)",
    "nstdv": "The number of standard deviations from the baseline an event must "
             "cross (set by a script: Nstdv isn't one of Event1's algorithms)",
    "level": "The y level an event crosses (or drag it on the Plot); suits a "
             "steady baseline",
    "criterion_threshold": "The detection criterion an event must cross (the "
                           "template's fitted scale ÷ its standard error; 4 as "
                           "Clements & Bekkers; negative events: −this)",
}
# The value's name in a warning
_VALUE_NAMES = {"threshold": "Threshold", "nstdv": "Nstdv", "level": "Level",
                "criterion_threshold": "Criterion threshold"}

# The settings kept between sessions (#659): beside the user's settings file
CONFIG_FILE = "event.toml"
# The tool's settings saved there (its config's, as the tool has them)
_SAVED_KEYS = ("algorithm", "polarity", "threshold", "nstdv", "level", "baseline_avg",
               "baseline_dt", "onset_search", "onset_avg", "onset_nstdv", "onset_limit",
               "peak_search", "peak_avg", "peak_nstdv", "peak_limit", "refractory",
               "xbgn", "xend", "overwrite", "results_all_epochs", "search_slope",
               "uniqueness_window", "search_skip", "save_rejected", "waveforms_to",
               "criterion_threshold")  # #673; the template: keep_template


class EventToolTab(SelectionRunTab):
    """Event1: set up event detection, step through the events, and run it."""

    RUN_TIP = ("Find the events of each selected trace and save them in an "
               "Event subfolder: an event table (EV_x, EV_peak...) and a "
               "rejection table (EVR_). Esc or Progress Cancel stops the run")

    # The baseline orange (and Threshold's dashed step from it), deeper than
    # iNM's yellow-orange, which was hard to see over the trace; the
    # search time green; Level's line blue; the onset and peak (marks, limits) cyan
    BASELINE_COLOR = "#ea580c"
    SEARCH_COLOR = "#059669"
    LEVEL_COLOR = "#2563eb"  # Level's line (draggable), as other tools' levels
    # The onset and peak: their marks and search limits (thin), cyan
    LIMIT_COLOR = "#06b6d4"
    MARK_COLOR = UNSAVED_COLOR  # events found, not saved: hollow red
    SAVED_COLOR = SAVED_COLOR  # a subfolder's events: filled green
    # Rejected events (#662): magenta (#683; grey was too faint), filled if in
    # the subfolder, hollow if found; the event shown's onset and peak too
    REJECTED_COLOR = "#c026d3"
    CRITERION_COLOR = "#000000"  # Template's criterion, in the pane above (#673): as the trace

    def __init__(self, manager: NMManager, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Event", manager, parent)
        tool = manager.event
        if not isinstance(tool, NMToolEvent):
            raise TypeError("manager Event tool must be an NMToolEvent instance")
        self._tool = tool
        self._trace = None  # the trace the Plot shows (as plotted)
        self._search_x: float | None = None  # where Find next starts (None: X begin)
        self._found: dict[str, list[dict]] = {}  # events found, by trace name
        self._shown: dict | None = None  # the event shown
        self._run_folder = None  # the last run's subfolder: its events, green
        self._stepping = False  # stepping traces itself (Find next, < >)
        self._can_step = {"previous": False, "next": False}
        self._review_folder = None  # the folder whose Event subfolders are listed
        self._edited = None  # the subfolder chosen: followed when renamed

        # Event1 (Event2, its results, from step 4)
        self.mode_tabs = QtWidgets.QTabWidget(self)
        self.mode_tabs.setObjectName("eventModeTabs")
        self.use_tabs_for_parameters(self.mode_tabs)
        self.event1_page = QtWidgets.QWidget(self.mode_tabs)
        self.mode_tabs.addTab(self.event1_page, "Event1")
        # Event2: an Event subfolder's results (#666)
        self.event2 = Event2Panel(manager, tool, self.mode_tabs)
        self.event2.tables.all_columns = bool(tool.config.table_all_columns)
        self.mode_tabs.addTab(self.event2, "Event2")
        layout = QtWidgets.QVBoxLayout(self.event1_page)
        layout.setContentsMargins(6, 8, 6, 8)
        layout.setSpacing(4)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Polarity", self))
        self.polarity_combo = QtWidgets.QComboBox(self)
        for key, shown in EVENT_POLARITIES:
            self.polarity_combo.addItem(shown, key)
        self.polarity_combo.setToolTip("Events go down (negative) or up (positive)")
        row.addWidget(self.polarity_combo)
        row.addSpacing(8)
        # Then the algorithm and its value, on the same row
        row.addWidget(QtWidgets.QLabel("Algorithm", self))
        self.algorithm_combo = QtWidgets.QComboBox(self)
        for key, shown in EVENT_ALGORITHMS:
            self.algorithm_combo.addItem(shown, key)
        self.algorithm_combo.setToolTip(
            "Threshold: an amplitude from a sliding baseline; Level: a y level; "
            "Template: matching an event template (Clements & Bekkers), its value "
            "the criterion threshold")
        row.addWidget(self.algorithm_combo)
        self.value_edit = self._number_edit("eventValue", "")
        row.addWidget(self.value_edit)
        row.addStretch(1)
        layout.addLayout(row)
        self._build_template_row(layout)  # Template: shown with Template (#673)

        row = QtWidgets.QHBoxLayout()
        self.baseline_label = QtWidgets.QLabel("Baseline avg", self)
        row.addWidget(self.baseline_label)
        self.baseline_avg_edit = self._number_edit(
            "eventBaselineAvg", "The baseline's averaging window (x units)")
        row.addWidget(self.baseline_avg_edit)
        self.baseline_dt_label = QtWidgets.QLabel("dt", self)
        row.addWidget(self.baseline_dt_label)
        self.baseline_dt_edit = self._number_edit(
            "eventBaselineDt", "How far before the crossing the baseline window is centred "
            "(x units)")
        row.addWidget(self.baseline_dt_edit)
        row.addStretch(1)
        layout.addLayout(row)

        self.onset_box, self.onset_avg_edit, self.onset_nstdv_edit, self.onset_limit_edit = (
            self._search_row(layout, "Onset", "onset", "back from the crossing"))
        self.peak_box, self.peak_avg_edit, self.peak_nstdv_edit, self.peak_limit_edit = (
            self._search_row(layout, "Peak", "peak", "on from the crossing"))

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("X begin", self))
        self.xbgn_edit = self._number_edit("eventXbgn", "Where the search starts")
        self.xbgn_edit.setPlaceholderText("-inf")
        row.addWidget(self.xbgn_edit)
        row.addWidget(QtWidgets.QLabel("X end", self))
        self.xend_edit = self._number_edit("eventXend", "Where the search ends")
        self.xend_edit.setPlaceholderText("inf")
        row.addWidget(self.xend_edit)
        # Reset (#666): the detection settings above back to their defaults
        self.reset_button = QtWidgets.QPushButton("Reset", self)
        self.reset_button.setAutoDefault(False)
        self.reset_button.setToolTip(
            "Reset the settings above to their defaults (asks first); the "
            "Settings › Event preferences are kept")
        self.reset_button.clicked.connect(lambda _checked=False: self.reset_settings())
        row.addSpacing(8)
        row.addWidget(self.reset_button)
        row.addStretch(1)
        layout.addLayout(row)
        self._build_edit_row(layout)  # Edit, the subfolder and its ⋯ (#662)

        # Stepping through the events: |< < [Find next] > >|, and X =
        layout.addSpacing(4)
        row = QtWidgets.QHBoxLayout()
        self.first_button = self._step_button(
            "|<", "The trace's first event found (a continuous recording: its first)")
        self.previous_button = self._step_button(
            "<", "The event before (past the first: the previous trace's last)")
        self.find_button = QtWidgets.QPushButton("Find next", self)
        self.find_button.setObjectName("eventFindNext")
        self.find_button.setAutoDefault(False)
        self.find_button.setToolTip(
            "Find the next event from the search time (X =), accepted or rejected; "
            "at the end of the trace, go on to the next")
        self.next_button = self._step_button(
            ">", "The event after (past the last: the next trace's first)")
        self.last_button = self._step_button(
            ">|", "The trace's last event found (a continuous recording: its last)")
        for widget in (self.first_button, self.previous_button, self.find_button,
                       self.next_button, self.last_button):
            row.addWidget(widget)
        row.addSpacing(8)
        row.addWidget(QtWidgets.QLabel("X =", self))
        self.search_edit = self._number_edit(
            "eventSearchX", "The search time: where Find next starts (or drag its "
            "green line on the Plot); X begin when the trace changes")
        row.addWidget(self.search_edit)
        row.addStretch(1)
        layout.addLayout(row)
        self._build_edit_buttons(layout)  # Accept, Reject, Delete: with Edit on (#662, #683)
        self.info_label = QtWidgets.QLabel("", self)  # e.g. "RecordA3: event 4 at ..."
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.info_label)

        # The event shown: its values
        details_group = QtWidgets.QGroupBox(self.event1_page)
        details_layout = QtWidgets.QVBoxLayout(details_group)
        self.details = QtWidgets.QPlainTextEdit(details_group)
        self.details.setReadOnly(True)
        self.details.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.details.setToolTip("The event shown")
        self.details.setMinimumHeight(90)
        details_layout.addWidget(self.details)
        layout.addWidget(details_group, stretch=1)
        self.results_group.hide()

        self.polarity_combo.currentIndexChanged.connect(self._save_controls)
        self.algorithm_combo.currentIndexChanged.connect(self._on_algorithm_changed)
        for edit in self._value_edits():
            edit.editingFinished.connect(self._save_controls)
        for box in (self.onset_box, self.peak_box):
            box.toggled.connect(self._save_controls)
        self.search_edit.editingFinished.connect(self._on_search_typed)
        self.find_button.clicked.connect(lambda _checked=False: self.find_next())
        self.first_button.clicked.connect(lambda _checked=False: self.step_event("first"))
        self.previous_button.clicked.connect(lambda _checked=False: self.step_event("previous"))
        self.next_button.clicked.connect(lambda _checked=False: self.step_event("next"))
        self.last_button.clicked.connect(lambda _checked=False: self.step_event("last"))
        self._load_controls()
        self._refresh_review_combo()

        # In the app window: Event2's plots and its tables (#666), as Spike2's
        self.plot_view = ValuesPlot(empty_title="Use Plot or Raster in Event2")
        self.plot_view.set_style_owner(self._tool, "Event2")  # its trace style (#467)
        self.table_view = self.event2.tables
        self.event2.results_changed.connect(self.results_changed)
        # A subfolder renamed, copied or deleted in Event2: Event1's list too
        self.event2.results_changed.connect(lambda: self._refresh_review_combo())
        self.event2.plot_requested.connect(self._show_plot_values)
        self.event2.table_requested.connect(lambda: self.view_requested.emit("table"))
        self.event2.review_requested.connect(self.edit_in_event1)
        self.event2.array_changed.connect(self._plot_selected_array)
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        self.run_finished.connect(self._on_run_finished)
        self._plot_selected_array()

    @property
    def event_tool(self) -> NMToolEvent:
        return self._tool

    # --- building ------------------------------------------------------------

    def _number_edit(self, name: str, tip: str) -> QtWidgets.QLineEdit:
        edit = QtWidgets.QLineEdit(self)
        edit.setObjectName(name)
        edit.setToolTip(tip)
        fit_number_edit(edit, "-000.0005")
        return edit

    def _search_row(self, layout, title: str, key: str, where: str):
        row = QtWidgets.QHBoxLayout()
        # "Onset avg": the box names the first value, so the row reads as one
        box = QtWidgets.QCheckBox(f"{title} avg", self)
        box.setToolTip(f"Search for the event's {key} ({where})")
        row.addWidget(box)
        edits = []
        for label, name, tip in (
                ("avg", "avg", f"The {key} search's averaging window (x units)"),
                ("Nstdv", "nstdv", f"The {key}: where the data is within this many "
                                   "standard deviations of the baseline"),
                ("limit", "limit", f"How far the {key} is searched for, {where} "
                                   "(x units)")):
            if label != "avg":  # (in the box's text)
                row.addWidget(QtWidgets.QLabel(label, self))
            edit = self._number_edit(f"event{title}{name.title()}", tip)
            row.addWidget(edit)
            edits.append(edit)
        row.addStretch(1)
        layout.addLayout(row)
        return (box, *edits)

    def _build_template_row(self, layout: QtWidgets.QVBoxLayout) -> None:
        """Template (#673): what's chosen (a function and its values, or a
        data array and its baseline) and its ⋯; shown with Template."""
        self.template_row = QtWidgets.QWidget(self)
        row = QtWidgets.QHBoxLayout(self.template_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QtWidgets.QLabel("Template", self.template_row))
        self.template_label = QtWidgets.QLabel("", self.template_row)
        self.template_label.setObjectName("eventTemplate")
        self.template_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.template_label)
        menu = QtWidgets.QMenu("Template", self)
        menu.setToolTipsVisible(True)
        self.template_function_action = menu.addAction("Make from function…")
        self.template_function_action.setToolTip(
            "A 2-exp or alpha function as the template, after a baseline of zeros "
            "(as iNM's)")
        self.template_data_action = menu.addAction("Use data array…")
        self.template_data_action.setToolTip(
            "A data array of the folder as the template, e.g. the average of a "
            "Threshold run's event waveforms (Event2 › Waveforms..., then Main › "
            "Average), with its baseline")
        menu.addSeparator()
        self.template_show_action = menu.addAction("Show template")
        self.template_show_action.setToolTip(
            "Plot the template as it's matched to the trace: normalized, from its "
            "baseline's 0 to +1")
        self.template_function_action.triggered.connect(
            lambda: self.make_template_function())
        self.template_data_action.triggered.connect(lambda: self.use_template_data())
        self.template_show_action.triggered.connect(lambda: self.show_template())
        self.template_menu = menu
        self.template_menu_button = menu_button(menu, "Template actions", self.template_row)
        row.addWidget(self.template_menu_button)
        row.addStretch(1)
        layout.addWidget(self.template_row)

    def template_text(self) -> str:
        """The Template row's text, e.g. "2-exp: τ1 2, τ2 3, duration 8;
        baseline 4" or "Avg_EVT_B; baseline 1"."""
        tool = self._tool
        base = f"baseline {tool.template_baseline:g}"
        source = tool.template_source
        if source == "function":
            f = tool.template_function
            taus = (f"τ1 {f['tau1']:g}, τ2 {f['tau2']:g}" if f["function"] == "2-exp"
                    else f"τ1 {f['tau1']:g}")
            return f"{f['function']}: {taus}, duration {f['duration']:g}; {base}"
        if source == "data":
            data = tool.template_data
            return f"{data.name if data is not None else '(none)'}; {base}"
        template = tool.template
        n = len(template) if template is not None else 0
        return f"a script's array (n={n}); {base}"

    def _load_template_row(self) -> None:
        self.template_row.setVisible(self._tool.algorithm == "template")
        self.template_label.setText(self.template_text())
        tip = {"function": "The template: a function (⋯ › Make from function…)",
               "data": "The template: a data array (⋯ › Use data array…)",
               "array": "The template: a numpy array set by a script"}
        self.template_label.setToolTip(tip.get(self._tool.template_source, ""))

    def _template_changed(self) -> None:
        """A new template: kept, the events found with the old one forgotten."""
        self._keep_config()
        self._found.clear()
        if self._shown is not None and not self._shown.get("saved"):
            self._shown = None
        self._load_controls()

    def _xunits(self) -> str:
        data = self._trace
        return (data.xscale.units or "") if data is not None else ""

    def _ask_template_function(self) -> dict | None:
        """The dialog's values, or None if cancelled (replaced in tests)."""
        dialog = TemplateFunctionDialog(self._tool.template_function, self._xunits(), self)
        return dialog.kwargs() if dialog.exec() else None

    def make_template_function(self) -> bool:
        """⋯ › Make from function…: a function as the template (one
        command, nm.event.set_template_function). True if set."""
        values = self._ask_template_function()
        if values is None:
            return False
        try:
            self._tool.set_template_function(**values)
        except (TypeError, ValueError) as error:
            self.show_warning(str(error))
            return False
        self._template_changed()
        return True

    def template_arrays(self) -> list:
        """The folder's arrays Use data array… lists: numeric, 1-D, 2 or
        more points, at the trace's sample interval (as iNM's)."""
        folder = self._folder()
        if folder is None:
            return []
        delta = None
        if self._trace is not None and self._trace.xscale.delta:
            delta = abs(float(self._trace.xscale.delta))
        arrays = []
        for data in folder.data.values():
            array = getattr(data, "nparray", None)
            if (not isinstance(array, np.ndarray) or array.ndim != 1 or array.size < 2
                    or not np.issubdtype(array.dtype, np.number)
                    or data.xarray is not None or not data.xscale.delta):
                continue
            if delta is not None and not math.isclose(abs(float(data.xscale.delta)), delta,
                                                      rel_tol=1e-3):
                continue
            arrays.append(data)
        return arrays

    def _ask_template_data(self) -> dict | None:
        """The dialog's values, or None if cancelled (replaced in tests)."""
        tool = self._tool
        dialog = TemplateDataDialog(self.template_arrays(), tool.template_data,
                                    tool.template_baseline, self._xunits(), self)
        return dialog.kwargs() if dialog.exec() else None

    def use_template_data(self) -> bool:
        """⋯ › Use data array…: a data array as the template, and its
        baseline (two commands: nm.event.template_data, template_baseline).
        True if set."""
        if not self.template_arrays():
            self.show_warning("The folder has no array at the trace's sample interval "
                              "to use as a template (e.g. the average of a run's event "
                              "waveforms: Event2 › Waveforms..., then Main › Average)")
            return False
        values = self._ask_template_data()
        if values is None:
            return False
        try:
            self._tool.template_data = values["data"]
            self._tool.template_baseline = values["baseline"]
        except (TypeError, ValueError) as error:
            self.show_warning(str(error))
            return False
        self._template_changed()
        return True

    def show_template(self) -> bool:
        """⋯ › Show template: the template as it's matched to the trace
        (normalized), in the Plot panel. True if shown."""
        data = self._trace
        if data is None:
            self.show_warning("No trace: the template is made at its sample interval")
            return False
        try:
            template = self._tool.template_for(data)
        except ValueError as error:
            self.show_warning(str(error))
            return False
        delta = abs(float(data.xscale.delta))
        x = np.arange(len(template)) * delta - self._tool.template_baseline
        units = self._xunits()
        self._show_plot_values(f"Event template: {self.template_text()}", template, x,
                               f"Time ({units})" if units else "Time",
                               "Normalized template", "line")
        return True

    def _step_button(self, text: str, tip: str) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton(self)
        button.setText(text)
        button.setToolTip(tip)
        button.setFixedSize(28, 28)
        return button

    def _value_edits(self) -> list[QtWidgets.QLineEdit]:
        return [self.value_edit, self.baseline_avg_edit, self.baseline_dt_edit,
                self.onset_avg_edit, self.onset_nstdv_edit, self.onset_limit_edit,
                self.peak_avg_edit, self.peak_nstdv_edit, self.peak_limit_edit,
                self.xbgn_edit, self.xend_edit]

    def _controls(self) -> list[QtWidgets.QWidget]:
        return [self.polarity_combo, self.algorithm_combo, self.onset_box, self.peak_box,
                *self._value_edits()]

    # --- the controls and the tool --------------------------------------------

    @staticmethod
    def _format(value: float) -> str:
        if value == -math.inf:
            return "-inf"
        if value == math.inf:
            return "inf"
        return f"{value:.10g}"

    def _value_key(self, algorithm: str | None = None) -> str:
        algorithm = algorithm or self._tool.algorithm
        return {"nstdv": "nstdv", "level": "level",
                "template": "criterion_threshold"}.get(algorithm, "threshold")

    def _load_controls(self) -> None:
        """The controls show the tool's settings (without saving them)."""
        tool = self._tool
        for control in self._controls():
            control.blockSignals(True)
        self.polarity_combo.setCurrentIndex(self.polarity_combo.findData(tool.polarity))
        self.algorithm_combo.setCurrentIndex(self.algorithm_combo.findData(tool.algorithm))
        key = self._value_key()
        self.value_edit.setText(self._format(getattr(tool, key)))
        self.value_edit.setToolTip(_VALUE_TIPS[key])
        for edit, name in ((self.baseline_avg_edit, "baseline_avg"),
                           (self.baseline_dt_edit, "baseline_dt"),
                           (self.onset_avg_edit, "onset_avg"),
                           (self.onset_nstdv_edit, "onset_nstdv"),
                           (self.onset_limit_edit, "onset_limit"),
                           (self.peak_avg_edit, "peak_avg"),
                           (self.peak_nstdv_edit, "peak_nstdv"),
                           (self.peak_limit_edit, "peak_limit"),
                           (self.xbgn_edit, "xbgn"), (self.xend_edit, "xend")):
            edit.setText(self._format(getattr(tool, name)))
        self.onset_box.setChecked(tool.onset_search)
        self.peak_box.setChecked(tool.peak_search)
        self._load_template_row()
        self._load_review_events()
        for control in self._controls():
            control.blockSignals(False)
        self._enable_controls()
        self._after_change()

    def _enable_controls(self) -> None:
        """The baseline isn't used by Level or Template; the onset search by
        Template (its onset is the criterion's peak + the template's
        baseline, as iNM, #673); the searches' values by theirs."""
        algorithm = self._tool.algorithm
        baseline = algorithm not in ("level", "template")
        for widget in (self.baseline_label, self.baseline_avg_edit, self.baseline_dt_label,
                       self.baseline_dt_edit):
            widget.setEnabled(baseline)
        onset = algorithm != "template"
        self.onset_box.setEnabled(onset)
        self.onset_box.setToolTip(
            "Search for the event's onset (back from the crossing)" if onset else
            "Template: the onset is where the criterion peaks, + the template's "
            "baseline (as iNM); the onset limit is how far the criterion's peak is "
            "searched for if it doesn't cross back")
        for box, edits in ((self.onset_box, (self.onset_avg_edit, self.onset_nstdv_edit)),
                           (self.peak_box, (self.peak_avg_edit, self.peak_nstdv_edit,
                                            self.peak_limit_edit))):
            for edit in edits:
                edit.setEnabled(box.isChecked() and box.isEnabled())
        # Template uses the onset limit (the criterion's peak search), not the box
        self.onset_limit_edit.setEnabled(self.onset_box.isChecked() or not onset)

    @staticmethod
    def _number(edit: QtWidgets.QLineEdit, name: str, empty: float | None = None,
                minimum: float | None = 0.0) -> float:
        text = edit.text().strip()
        if not text and empty is not None:
            return empty
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{name} must be a number") from None
        if math.isnan(value) or (empty is None and not math.isfinite(value)):
            raise ValueError(f"{name} must be a number")
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be at least {minimum:g}")
        return value

    def _read_controls(self) -> dict[str, Any]:
        """The values typed and chosen, by the tool's names; raises ValueError."""
        algorithm = self.algorithm_combo.currentData()
        values: dict[str, Any] = {}
        polarity = self.polarity_combo.currentData()
        if polarity is not None:
            values["polarity"] = polarity
        if algorithm is not None:  # (Template, set by a script: kept)
            values["algorithm"] = algorithm
        key = self._value_key(algorithm)
        values[key] = self._number(self.value_edit, _VALUE_NAMES[key],
                                   minimum=None if key == "level" else 0.0)
        if key == "criterion_threshold" and values[key] <= 0:
            raise ValueError("Criterion threshold must be more than 0")
        for edit, name, label in (
                (self.baseline_avg_edit, "baseline_avg", "Baseline avg"),
                (self.baseline_dt_edit, "baseline_dt", "Baseline dt"),
                (self.onset_avg_edit, "onset_avg", "Onset avg"),
                (self.onset_nstdv_edit, "onset_nstdv", "Onset Nstdv"),
                (self.onset_limit_edit, "onset_limit", "Onset limit"),
                (self.peak_avg_edit, "peak_avg", "Peak avg"),
                (self.peak_nstdv_edit, "peak_nstdv", "Peak Nstdv"),
                (self.peak_limit_edit, "peak_limit", "Peak limit")):
            values[name] = self._number(edit, label)
        values["onset_search"] = self.onset_box.isChecked()
        values["peak_search"] = self.peak_box.isChecked()
        try:
            xbgn = float(self.xbgn_edit.text().strip() or "-inf")
            xend = float(self.xend_edit.text().strip() or "inf")
        except ValueError as error:
            raise ValueError(f"X bounds must be numbers: {error}") from None
        if xbgn >= xend:
            raise ValueError("X begin must be less than X end")
        values["xbgn"], values["xend"] = xbgn, xend
        return values

    def _save_controls(self, *_args) -> bool:
        """Save what's typed in the tool: one command for each value changed.
        False (with a warning) if a value isn't valid."""
        try:
            values = self._read_controls()
        except ValueError as error:
            self.show_warning(str(error))
            return False
        tool = self._tool
        changed = False
        for key, value in values.items():
            # A level typed is kept, even the default's 0 (as Spike's, #623)
            if getattr(tool, key) != value or (key == "level" and not tool.level_given):
                setattr(tool, key, value)
                changed = True
        if changed:
            self._keep_config()
            self._found.clear()  # found with other settings
            if self._shown is not None and not self._shown.get("saved"):
                self._shown = None
        self._load_controls()  # e.g. the value of another algorithm
        return True

    def _on_algorithm_changed(self, _index: int) -> None:
        """Another algorithm (one command): its value shown, not the last one's."""
        algorithm = self.algorithm_combo.currentData()
        if algorithm is not None and algorithm != self._tool.algorithm:
            self._tool.algorithm = algorithm
            self._found.clear()
            if self._shown is not None and not self._shown.get("saved"):
                self._shown = None
            self._suggest_first_level()
            self._keep_config()
        self._load_controls()

    def reset_settings(self, ask: bool = True) -> bool:
        """Reset (#666): the detection settings back to their defaults
        (nm.event.reset(), one command), asked first. True if reset."""
        if ask and not self._confirm(
                "Reset", "Reset Event1's settings to their defaults?\n\nPolarity, "
                "algorithm and its value, baseline, onset, peak, and X begin / X "
                "end. The Settings › Event preferences are kept."):
            return False
        self._tool.reset()
        self._keep_config()
        self._found.clear()  # found with other settings
        if self._shown is not None and not self._shown.get("saved"):
            self._shown = None
        self._suggest_first_level()
        self._load_controls()
        self.set_status("Event1's settings reset to their defaults")
        return True

    def tool_shown(self) -> None:
        if self._suggest_first_level():
            self._load_controls()

    def _suggest_first_level(self) -> bool:
        """Level chosen and no level given yet (the default 0 suits few
        traces): one suggested from the trace shown (#659), set (one
        command), once Event is the tool shown; then kept, not suggested
        per trace. True if one was set."""
        tool = self._tool
        if tool.algorithm != "level" or tool.level_given or not self._has_trace():
            return False
        if not self.isVisibleTo(self.window()):  # another tool's (no command)
            return False
        level = tool.suggest_level(self._trace)
        if level is None:
            return False
        tool.level = level
        self._keep_config()
        return True

    def refresh(self) -> None:
        self._load_controls()  # e.g. set by a command
        self.event2.refresh()
        folder = self._folder()
        if self._run_folder is not None and (
                folder is None or self._run_folder not in list(folder.toolfolders.values())):
            self._run_folder = None  # deleted, or another folder's
        self._refresh_review_combo()

    def _folder(self):
        folder = self.selection.get("folder") if self.selection else None
        return folder if folder is not None and hasattr(folder, "toolfolders") else None

    # --- kept between sessions (#659) -------------------------------------------

    def _config_path(self) -> Path | None:
        """event.toml beside the user's settings file (None: settings not
        loaded from a file, e.g. scripts and tests)."""
        path = getattr(self._settings, "path", None)
        return Path(path).parent / CONFIG_FILE if path is not None else None

    def set_settings(self, settings: Any) -> None:
        super().set_settings(settings)
        self._load_config()
        self.event2.tables.decimals = self.decimals()  # Settings › Event (#666)
        self.event2.set_all_columns(bool(self._tool.config.table_all_columns))

    def _load_config(self) -> None:
        """The settings saved last session, set in the tool (not commands)."""
        path = self._config_path()
        if path is None or not path.exists():
            return
        try:
            saved = NMToolEventConfig.load(path)
        except Exception:  # an old or broken file: the defaults
            return
        history = nmch.get_command_history()
        enabled, history.enabled = history.enabled, False
        try:
            for key in _SAVED_KEYS:
                if key == "level" and not saved.level_given:
                    continue  # the default: still suggested (#659)
                try:
                    setattr(self._tool, key, getattr(saved, key))
                except (TypeError, ValueError):
                    continue
            # The template (#673): a function's, or a data array if it's open
            self._tool.load_template(saved, self._manager)
            config = self._tool.config
            for key in NMToolEventConfig._schema:
                setattr(config, key, getattr(saved, key))
        finally:
            history.enabled = enabled
        self._load_controls()

    def _keep_config(self) -> None:
        """The tool's settings in its config, saved for the next session."""
        config = self._tool.config
        if config is None:
            return
        for key in _SAVED_KEYS:
            try:
                setattr(config, key, getattr(self._tool, key))
            except (TypeError, ValueError):
                continue
        config.level_given = self._tool.level_given
        self._tool.keep_template(config)  # #673
        path = self._config_path()
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                config.save(path)
            except Exception as error:  # e.g. no TOML writer
                self.show_warning(f"Event settings not saved: {error}")

    def _option(self, key: str):
        return getattr(self._tool.config, key)

    # --- the trace and the search time --------------------------------------------

    def set_step_icons(self, previous: QtGui.QIcon, next_: QtGui.QIcon) -> None:
        """(The Plot's < > icons: Event1's < > step events, so keep their text.)"""

    def set_step_enabled(self, previous: bool, next_: bool) -> None:
        """Whether the Plot can step to the previous or next trace."""
        self._can_step = {"previous": previous, "next": next_}

    def set_trace(self, data) -> None:
        if self._stepping:  # Find next, < >: they carry on
            self._trace = data
            return
        if data is None or self._trace is None or data.name != self._trace.name:
            self._search_x = None  # another trace: from X begin
            self._shown = None
        self._trace = data
        if self._suggest_first_level():
            self._load_controls()
            return
        self._after_change()

    def _has_trace(self) -> bool:
        data = self._trace
        return data is not None and data.nparray is not None and data.nparray.size > 0

    def search_start(self) -> float:
        """Where Find next starts: the search time, else X begin (the trace's
        start, if X begin is -inf)."""
        if self._search_x is not None:
            return self._search_x
        xbgn = self._tool.xbgn
        if math.isfinite(xbgn) or not self._has_trace():
            return xbgn
        first = self._trace.get_xvalue(0)
        return float(first) if first is not None else xbgn

    def set_search_x(self, x: float | None) -> None:
        """The search time (None: X begin)."""
        self._search_x = None if x is None else float(x)
        self._show_search()
        self.ranges_changed.emit()

    def _show_search(self) -> None:
        start = self.search_start()
        self.search_edit.setText(self._format(start) if math.isfinite(start) else "")

    def _on_search_typed(self) -> None:
        """X = typed: the search time, and the Plot's view from it (its left
        edge, View width wide), so its green line is in view; e.g. 0 shows
        the trace from 0."""
        text = self.search_edit.text().strip()
        if not text:
            self.set_search_x(None)
            return
        try:
            x = float(text)
        except ValueError:
            self.show_warning("X = must be a number")
            self._show_search()
            return
        changed = self._search_x is None or x != self._search_x
        self.set_search_x(x)
        width = float(self._option("view_width"))
        if changed and width > 0 and math.isfinite(x):
            self.x_view_requested.emit(x, x + width)

    # --- the events ------------------------------------------------------------

    def _saved_events(self, data) -> list[dict]:
        """*data*'s events in the subfolder edited, else the last run's: saved
        (green) and rejected (grey), in time order."""
        folder = self._saved_folder()
        if folder is None or data is None:
            return []
        tool = self._tool
        try:
            if tool.row_of(folder, data) is None:
                return []
            accepted = [dict(e, accepted=True, saved=True) for e in tool.events_of(folder, data)]
            rejected = [dict(e, accepted=False, saved=True, base=math.nan)
                        for e in tool.events_of(folder, data, rejected=True)]
        except (KeyError, ValueError):
            return []
        return sorted(accepted + rejected, key=lambda e: e["x"])

    def events(self, data=None) -> list[dict]:
        """The events of *data* (the trace shown) to step through: the
        subfolder's (edited, else the last run's: saved and rejected) and
        those Find next found (not saved), in time order."""
        data = self._trace if data is None else data
        if data is None:
            return []
        saved = self._saved_events(data)
        found = [e for e in self._found.get(data.name, [])
                 if self._tool._matching(saved, e["x"], data) is None]
        return sorted(saved + found, key=lambda e: e["x"])

    @staticmethod
    def _as_event(found: dict) -> dict:
        def value(v):
            return math.nan if v is None else float(v)
        return {"x": float(found["t_event"]), "y": value(found["y"]),
                "onset": value(found["t_onset"]), "onset_y": value(found["onset_y"]),
                "peak": value(found["t_peak"]), "peak_y": value(found["peak_y"]),
                "base": value(found["base"]),
                "accepted": bool(found["accepted"]), "saved": False}

    def _add_found(self, data, event: dict) -> None:
        events = self._found.setdefault(data.name, [])
        index = self._tool._matching(events, event["x"], data)
        if index is not None:
            events.pop(index)
        events.append(event)
        events.sort(key=lambda e: e["x"])

    def _step_trace(self, where: str) -> bool:
        """Step the Plot to the *where* trace ("next", "previous", "first",
        "last"); False if it can't (already there, or no Plot)."""
        if not self._can_step.get({"first": "previous", "last": "next"}.get(where, where)):
            return False
        before = self._trace
        self._stepping = True
        try:
            self.trace_step_requested.emit(where)
        finally:
            self._stepping = False
        if self._trace is before or self._trace is None:
            return False
        self._search_x = None
        self._shown = None
        return True

    def find_next(self) -> dict | None:
        """Find next: the next event from the search time, accepted or
        rejected, shown; the search time then moves past it (the search
        skip). At the end of a trace, on to the next (Search advance)."""
        if not self._save_controls():
            return None
        if not self._has_trace():
            self.show_warning("No trace to search")
            return None
        tool = self._tool
        while True:
            data = self._trace
            start = self.search_start()
            try:
                found = tool.find_next_event(data, start) if data.nparray is not None else None
            except Exception as error:  # e.g. the X range outside the trace
                self.show_warning(f"{data.name}: {error}")
                found = None
            if found is not None:
                event = self._as_event(found)
                self._search_x = tool.next_search_x(data, event["x"], event["peak"],
                                                     event.get("onset"))
                saved = self._saved_match(data, event["x"])
                if saved is not None:  # already in the subfolder: shown as it is there
                    event = saved
                else:
                    self._add_found(data, event)
                self._show_event(event)
                return event
            if not (self._option("search_advance") and self._step_trace("next")):
                break
            if math.isfinite(start) and contiguous(data, self._trace):
                # As one recording (#686): on from where the search got to
                # (e.g. past an event near the edge), not the trace's start
                self._search_x = start
        self._shown = None
        self._after_change(info=f"{self._trace.name}: no more events after "
                                f"{self._x_text(start)}")
        return None

    def step_event(self, where: str, after: float | None = None) -> dict | None:
        """|< < > >|: the first, previous, next or last event of the trace;
        past its first or last, the previous or next trace's (Review
        advance). A continuous recording (contiguous traces, #686): |< >|
        its first or last event, in whichever trace. *after*: from there,
        not the event shown (e.g. one just deleted)."""
        if not self._has_trace():
            return None
        if where in ("first", "last"):
            recording = self._recording()
            if recording is not None:
                return self._recording_end(where, *recording)
        events = self._review_filtered(self.events())
        current = after if after is not None else (
            self._shown["x"] if self._shown is not None else None)
        event = None
        if where == "first":
            event = events[0] if events else None
        elif where == "last":
            event = events[-1] if events else None
        elif where == "next":
            after = [e for e in events if current is None or e["x"] > current + 1e-12]
            event = after[0] if after else None
        else:
            before = [e for e in events if current is not None and e["x"] < current - 1e-12]
            if current is None:
                before = events
            event = before[-1] if before else None
        while event is None and where in ("next", "previous"):
            if not (self._option("review_advance") and self._step_trace(where)):
                break
            events = self._review_filtered(self.events())
            if events:
                event = events[0] if where == "next" else events[-1]
        if event is None:
            name = self._trace.name
            kind = {"accepted": "accepted ", "rejected": "rejected "}.get(
                self.review_events(), "")
            text = {"first": f"no {kind}events found", "last": f"no {kind}events found",
                    "next": f"no more {kind}events found",
                    "previous": f"no {kind}events found before"}
            self._after_change(info=f"{name}: {text[where]}")
            return None
        self._search_x = self._tool.next_search_x(self._trace, event["x"], event.get("peak"),
                                                  event.get("onset"))
        self._show_event(event)
        return event

    def _recording(self) -> tuple[Any, list[tuple[str, Any]]] | None:
        """The continuous recording the trace shown is in (#686): its data
        series and [(epoch name, array)] of the contiguous traces around
        it, in order; None if it isn't contiguous with either neighbour."""
        data = self._trace
        folder = getattr(data, "_parent", None)
        if self._selection_model is None or folder is None:
            return None
        for series in getattr(folder, "dataseries", {}).values():
            for channel in series.channels.keys():
                items = list(series.epoch_data_map(channel).items())
                index = next((i for i, (_e, d) in enumerate(items)
                              if d is not None and d.name == data.name), None)
                if index is None:
                    continue
                lo = hi = index
                while lo > 0 and items[lo - 1][1] is not None \
                        and contiguous(items[lo - 1][1], items[lo][1]):
                    lo -= 1
                while hi + 1 < len(items) and items[hi + 1][1] is not None \
                        and contiguous(items[hi][1], items[hi + 1][1]):
                    hi += 1
                return (series, items[lo:hi + 1]) if hi > lo else None
        return None

    def _recording_end(self, where: str, series, items) -> dict | None:
        """|< >| in a continuous recording: its first or last event (of the
        kind chosen, #683), its trace shown."""
        for epoch, data in (items if where == "first" else reversed(items)):
            events = self._review_filtered(self.events(data))
            if not events:
                continue
            return self._show_in(series, epoch, data,
                                 events[0] if where == "first" else events[-1])
        kind = {"accepted": "accepted ", "rejected": "rejected "}.get(self.review_events(), "")
        self._after_change(info=f"{self._trace.name}: no {kind}events found in the recording")
        return None

    def _review_filtered(self, events: list[dict]) -> list[dict]:
        """*events*, those of the kind < > |< >| step through (#683)."""
        chosen = self.review_events()
        if chosen == "accepted":
            return [e for e in events if e["accepted"]]
        if chosen == "rejected":
            return [e for e in events if not e["accepted"]]
        return events

    def shown_event(self) -> dict | None:
        return self._shown

    def _show_event(self, event: dict) -> None:
        self._shown = event
        self._after_change()
        width = float(self._option("view_width"))
        if width > 0:
            fraction = float(self._option("view_fraction"))
            xbgn = event["x"] - fraction * width
            self.x_view_requested.emit(xbgn, xbgn + width)

    def _x_text(self, x: float) -> str:
        units = self._trace.xscale.units if self._trace is not None else ""
        return f"{x:g}" + (f" {units}" if units else "")

    def info_text(self) -> str:
        """What's shown, e.g. "RecordA3: event 4 at 152.3 ms, peak -12.1 pA"
        (its peak's y; no amplitude, #668)."""
        data, event = self._trace, self._shown
        if data is None:
            return ""
        if event is None:
            return f"{data.name}: Find next searches from {self._x_text(self.search_start())}"
        x = self._x_text(self._mark_xy(event)[0])  # where its mark is (Template: onset)
        if not event["accepted"]:
            template = self._tool.algorithm == "template"  # its onset always found
            why = ("no onset" if self._tool.onset_search and not template
                   and not math.isfinite(event["onset"]) else "no peak")
            text = f"{data.name}: rejected ({why}) at {x}"
        else:
            accepted = [e["x"] for e in self.events() if e["accepted"]]
            number = accepted.index(event["x"]) + 1 if event["x"] in accepted else 1
            text = f"{data.name}: event {number} at {x}"
            if math.isfinite(event["peak_y"]):
                units = data.yscale.units or ""
                text += f", peak {event['peak_y']:.4g}" + (f" {units}" if units else "")
        folder = self._saved_folder()
        if event.get("saved") and folder is not None:
            text += f", {'accepted' if event['accepted'] else 'rejected'} in {folder.name}"
        elif self.reviewed() is not None:
            text += ", not saved"
        return text

    def details_text(self) -> str:
        event, data = self._shown, self._trace
        if event is None or data is None:
            return ""
        lines = []
        for key, label in (("x", "crossing"), ("onset", "onset"), ("peak", "peak")):
            t, y = event[key], event["y" if key == "x" else key + "_y"]
            if math.isfinite(t):
                lines.append(f"{label:<9} x {t:<12.6g} y {y:.6g}")
            else:
                lines.append(f"{label:<9} not found")
        lines.append(f"{'baseline':<9} {event['base']:.6g}")
        return "\n".join(lines)

    def _after_change(self, info: str | None = None) -> None:
        """What's shown changed: X =, the info line, the details, the Plot."""
        self._show_search()
        self.info_label.setText(self.info_text() if info is None else info)
        text = self.details_text()
        if text != self.details.toPlainText():
            self.details.setPlainText(text)
        has = self._has_trace()
        for button in (self.first_button, self.previous_button, self.find_button,
                       self.next_button, self.last_button):
            button.setEnabled(has)
        self._update_edit_buttons()
        self.ranges_changed.emit()
        self.levels_changed.emit()
        self.marks_changed.emit()

    # --- the Plot ------------------------------------------------------------

    def plot_ranges(self) -> list[PlotRange]:
        start = self.search_start()
        # Dashed and thin: a cursor, not part of the event (#659)
        return [PlotRange("search", "Event search time", start, start,
                          self.SEARCH_COLOR, line=True, dashed=True)]

    def set_plot_range(self, key: str, xbgn: float, xend: float, final: bool) -> None:
        """The search time's line dragged: X = follows, set when released."""
        if key != "search":
            return
        self.search_edit.setText(self._format(xbgn))
        if final:
            self._search_x = float(xbgn)
            self._after_change()

    def _guide_x(self) -> float:
        """Where the guides are drawn: the event shown, else the search time."""
        return self._shown["x"] if self._shown is not None else self.search_start()

    def _base(self, data) -> float:
        if self._shown is not None and math.isfinite(self._shown["base"]):
            return self._shown["base"]
        x = self._guide_x()
        if data is None or not math.isfinite(x):
            return math.nan
        centre, width = self._tool.baseline_window(x)
        return event_baseline(data, centre, width, 0.0)

    def plot_levels(self, data) -> list[PlotLevel]:
        """Level's level, a line across the trace (draggable): the level
        everywhere. Threshold's follows each event's own baseline, so it's
        not a line across the trace (see :meth:`plot_marks`). Template's
        criterion threshold (#673): across the criterion, in the pane above,
        draggable (blue, as Level's)."""
        tool = self._tool
        if tool.algorithm == "level":
            return [PlotLevel("detect", "Event level", tool.level, self.LEVEL_COLOR)]
        if tool.algorithm == "template":  # in the criterion's pane (#673)
            sign = -1.0 if tool.polarity == "negative" else 1.0
            return [PlotLevel("criterion", "Criterion threshold",
                              sign * tool.criterion_threshold, self.LEVEL_COLOR, pane=True)]
        return []

    def set_plot_level(self, key: str, y: float, final: bool) -> None:
        """Level's line dragged: the level follows, saved when released; or
        Template's criterion threshold, in the pane above (#673): its size
        (the polarity gives its sign), more than 0."""
        if key == "criterion" and self._tool.algorithm == "template":
            size = abs(y)
            if size <= 0:
                return
            self.value_edit.setText(f"{size:.10g}")
            if final:
                self._save_controls()
            return
        if key != "detect" or self._tool.algorithm != "level":
            return
        self.value_edit.setText(f"{y:.10g}")
        if final:
            self._save_controls()

    def _threshold_offset(self, data, x: float) -> float:
        """How far the detection level is from the baseline at *x*:
        Threshold, the threshold; NaN otherwise (Level; Nstdv, set by a
        script)."""
        if self._tool.algorithm == "threshold":
            return self._tool.threshold
        return math.nan

    def plot_lines_locked(self) -> bool:
        return False

    def residuals_pane(self) -> bool:
        """The Plot keeps a pane above the trace for Template's criterion
        (#673), like residuals above a fit."""
        return self._tool.algorithm == "template"

    def pane_label(self) -> str:
        return "Criterion"

    def pane_yrange(self) -> tuple[float, float] | None:
        """The criterion pane's y range (#673): the criterion's bulk (0.5th to
        99.5th percentile) with its threshold and 0, so the threshold can be
        read; a rare sharp match's peak runs off the top."""
        return getattr(self, "_pane_range", None)

    def criterion_marks(self, data, events: list[dict]) -> list[PlotMark]:
        """Template (#673), in the pane above the trace: the trace's
        criterion (the template's fitted scale ÷ its SE, each point the
        template's start there; none where the template runs past the
        trace's end) and each event's crossing of the criterion threshold
        (as its mark's kind; the event shown's larger). The threshold itself
        is a level (:meth:`plot_levels`)."""
        tool = self._tool
        try:
            criterion = np.asarray(tool._get_match_criterion(data), dtype=float).copy()
            n_template = len(tool.template_for(data))
        except (TypeError, ValueError):  # e.g. a template at another sample interval
            return []
        n = criterion.size
        if n_template > 1:
            criterion[max(n - n_template + 1, 0):] = np.nan  # not matched there
        if data.xarray is not None:
            x = np.asarray(data.xarray, dtype=float)
        else:
            x = float(data.xscale.start or 0.0) + float(data.xscale.delta) * np.arange(n)
        level = -tool.criterion_threshold if tool.polarity == "negative" \
            else tool.criterion_threshold
        finite = criterion[np.isfinite(criterion)]
        low, high = min(0.0, level), max(0.0, level)
        if finite.size:
            low = min(low, float(np.percentile(finite, 0.5)))
            high = max(high, float(np.percentile(finite, 99.5)))
        span = (high - low) or 1.0
        self._pane_range = (low - 0.1 * span, high + 0.1 * span)
        # (Its threshold: a level, blue and draggable, as Level's: plot_levels)
        marks = [PlotMark("line", x.tolist(), criterion.tolist(), self.CRITERION_COLOR,
                          label="criterion", width=1, pane=True)]
        shown_x = self._shown["x"] if self._shown is not None else None
        for key, label in self._KIND_LABELS:
            xs = [e["x"] for e in events if self._kind(e) == key and e["x"] != shown_x
                  and math.isfinite(e["x"])]
            if xs:
                marks.append(PlotMark("points", xs, [level] * len(xs), self._kind_color(key),
                                      label=f"crossings {label}",
                                      filled=self._kind_saved(key), size=7, pane=True))
        if self._shown is not None and math.isfinite(self._shown["x"]):
            marks.append(PlotMark("points", [self._shown["x"]], [level],
                                  self._kind_color(self._kind(self._shown)),
                                  label="event crossing", size=11, pane=True,
                                  filled=bool(self._shown.get("saved"))))
        return marks

    def _mark_xy(self, event: dict) -> tuple[float, float]:
        """Where an event's mark is drawn on the trace: its crossing; with
        Template (#673), its onset (the end of the template's baseline where
        it fits best), as its crossing is the criterion's, a baseline earlier."""
        if self._tool.algorithm == "template":
            onset, onset_y = event.get("onset", math.nan), event.get("onset_y", math.nan)
            if math.isfinite(onset) and math.isfinite(onset_y):
                return onset, onset_y
        return event["x"], event["y"]

    def plot_marks(self, data) -> list[PlotMark]:
        """The trace's events (a run's green, found red), the event shown's
        crossing, onset and peak, and the guides: the baseline window and
        its average, the onset and peak search limits. Template (#673): the
        criterion, its threshold and the crossings, in the pane above."""
        if data is None or data.nparray is None or data.nparray.size == 0:
            return []
        tool = self._tool
        marks: list[PlotMark] = []
        events = self.events(data)
        shown_x = self._shown["x"] if self._shown is not None else None
        # Saved (green), rejected (magenta, #662, #683), found and not saved
        # (red; a rejected one magenta), filled if saved; click one to show it
        for key, label in self._KIND_LABELS:
            chosen = [self._mark_xy(e) for e in events
                      if self._kind(e) == key and e["x"] != shown_x]
            chosen = [(x, y) for x, y in chosen if math.isfinite(y)]
            if chosen:
                marks.append(PlotMark(
                    "points", [x for x, _y in chosen], [y for _x, y in chosen],
                    self._kind_color(key), label=f"events {label}",
                    filled=self._kind_saved(key), size=7, key=key))
        template = tool.algorithm == "template"
        if template:  # the criterion, in the pane above the trace (#673)
            marks.extend(self.criterion_marks(data, events))
        x = self._guide_x()
        if not math.isfinite(x):
            return marks
        if template:
            # The event shown's baseline (#673): over the template's baseline,
            # just before its onset (its threshold is the criterion's, above)
            if self._shown is not None and math.isfinite(self._shown["base"]):
                centre, width = tool.baseline_window(x, self._shown["onset"])
                base = self._shown["base"]
                marks.append(PlotMark("line", [centre - width / 2, centre + width / 2],
                                      [base, base], self.BASELINE_COLOR,
                                      label="event baseline"))
        elif tool.algorithm != "level":
            base = self._base(data)
            if math.isfinite(base):
                centre, width = tool.baseline_window(x)
                half = width / 2
                marks.append(PlotMark("line", [centre - half, centre + half], [base, base],
                                      self.BASELINE_COLOR, label="event baseline"))
                # The event's threshold (dashed): up (or down) from the
                # baseline window's middle by the threshold, then across to
                # the crossing
                offset = self._threshold_offset(data, x)
                if math.isfinite(offset):
                    sign = -1.0 if tool.polarity == "negative" else 1.0
                    y = base + sign * offset
                    marks.append(PlotMark("line", [centre, centre, x], [base, y, y],
                                          self.BASELINE_COLOR, dashed=True,
                                          label="event threshold"))
        event = self._shown
        if event is not None:
            y = np.asarray(data.nparray, dtype=float)
            y = y[np.isfinite(y)]
            if y.size:
                low, high = float(y.min()), float(y.max())
                # Template: the peak searched from the onset; no onset search
                peak_from = event["onset"] if template else x
                for on, limit_x, label in (
                        (tool.onset_search and not template, x - tool.onset_limit,
                         "onset limit"),
                        (tool.peak_search and math.isfinite(peak_from),
                         peak_from + tool.peak_limit, "peak limit")):
                    if on:
                        marks.append(PlotMark("line", [limit_x, limit_x], [low, high],
                                              self.LIMIT_COLOR, dashed=True, label=label,
                                              width=1))
            # The crossing: red (found), green (saved) or magenta (rejected);
            # the onset and peak as their limits, cyan, or magenta if rejected
            # (#683); filled if saved
            # (Template: the event's mark at its onset, #673, so no onset's)
            crossing = self._kind_color(self._kind(event))
            times = self.LIMIT_COLOR if event["accepted"] else self.REJECTED_COLOR
            mark_x, mark_y = self._mark_xy(event)
            if math.isfinite(mark_x) and math.isfinite(mark_y):
                marks.append(PlotMark("points", [mark_x], [mark_y], crossing,
                                      label="event onset" if template else "event crossing",
                                      filled=bool(event.get("saved")), size=11))
            for key, y_key, label in (("onset", "onset_y", "event onset"),
                                      ("peak", "peak_y", "event peak")):
                if key == "onset" and template:
                    continue
                if math.isfinite(event[key]) and math.isfinite(event[y_key]):
                    marks.append(PlotMark("points", [event[key]], [event[y_key]],
                                          times, label=label,
                                          filled=bool(event.get("saved")), size=11))
        return marks

    # --- Edit an Event subfolder (#662), as Spike1's and Fit1's ------------------

    def _build_edit_row(self, layout: QtWidgets.QVBoxLayout) -> None:
        """Edit, the subfolder and its ⋯, and the subfolder's kind."""
        row = QtWidgets.QHBoxLayout()
        self.review_box = QtWidgets.QCheckBox("Edit", self)
        self.review_box.setToolTip(
            "Edit an Event subfolder: Accept, Reject or Delete the event shown (Find "
            "next, < >); click an event on the Plot to show it; right-click for more")
        row.addWidget(self.review_box)
        self.review_combo = QtWidgets.QComboBox(self)
        self.review_combo.setPlaceholderText("Subfolder")  # none chosen yet
        self.review_combo.setObjectName("eventReviewFolder")
        self.review_combo.setToolTip(
            "Edit an Event subfolder made by Run or ⋯ New Subfolder (empty, to "
            "detect events by hand); its run's settings are applied above")
        row.addWidget(self.review_combo)
        menu = QtWidgets.QMenu("Subfolder", self)
        menu.setToolTipsVisible(True)
        self.new_subfolder_action = menu.addAction("New Subfolder…")
        self.new_subfolder_action.setToolTip(
            "A new empty Event subfolder for the selection, to detect events by hand")
        menu.addSeparator()
        self.rename_subfolder_action = menu.addAction("Rename…")
        self.rename_subfolder_action.setToolTip("Rename the subfolder (its name keeps Event_)")
        self.copy_subfolder_action = menu.addAction("Copy…")
        self.copy_subfolder_action.setToolTip("Copy the subfolder")
        self.notes_subfolder_action = menu.addAction("Notes…")
        self.notes_subfolder_action.setToolTip(
            "Show, add, edit, delete the subfolder's notes")
        self.delete_subfolder_action = menu.addAction("Delete…")
        self.delete_subfolder_action.setToolTip("Delete the subfolder and its data")
        menu.addSeparator()
        self.event2_subfolder_action = menu.addAction("Show in Event2")
        self.event2_subfolder_action.setToolTip("Show the subfolder in Event2 (#666)")
        self.browse_subfolder_action = menu.addAction("Show in Browser")
        self.browse_subfolder_action.setToolTip("Show the subfolder in the browser")
        menu.aboutToShow.connect(self._update_subfolder_actions)
        self.new_subfolder_action.triggered.connect(lambda: self.new_subfolder(ask=True))
        self.rename_subfolder_action.triggered.connect(lambda: self.rename_subfolder())
        self.copy_subfolder_action.triggered.connect(lambda: self.copy_subfolder())
        self.notes_subfolder_action.triggered.connect(lambda: self.subfolder_notes())
        self.delete_subfolder_action.triggered.connect(lambda: self.delete_subfolder())
        self.browse_subfolder_action.triggered.connect(lambda: self.subfolder_in_browser())
        self.event2_subfolder_action.triggered.connect(lambda: self.show_in_event2())
        self.subfolder_menu = menu
        self.subfolder_menu_button = menu_button(menu, "Subfolder actions", self)
        row.addWidget(self.subfolder_menu_button)
        # The events < > |< >| step through (#683), as iNM's Review
        # successes or rejections
        self.review_events_combo = QtWidgets.QComboBox(self)
        self.review_events_combo.setObjectName("eventReviewEvents")
        for value, text in REVIEW_EVENTS.items():
            self.review_events_combo.addItem(text, value)
        self.review_events_combo.setToolTip(
            "The events < > |< >| step through: all, accepted only (e.g. to reject "
            "false positives) or rejected only (e.g. to save those rejected by "
            "mistake); Find next finds either")
        row.addWidget(self.review_events_combo)
        self.subfolder_kind_label = QtWidgets.QLabel("", self)  # Run or Manual
        self.subfolder_kind_label.setEnabled(False)  # grey: a note
        row.addWidget(self.subfolder_kind_label)
        row.addStretch(1)
        layout.addLayout(row)
        self.review_box.toggled.connect(self._on_review_toggled)
        self.review_combo.currentIndexChanged.connect(self._on_review_folder_changed)
        self.review_events_combo.currentIndexChanged.connect(self._on_review_events_changed)

    def review_events(self) -> str:
        """The events < > |< >| step through: "all", "accepted" or
        "rejected" (#683)."""
        return str(self._option("review_events"))

    def set_review_events(self, value: str) -> None:
        """All, Accepted or Rejected (#683): kept with Event1's settings."""
        if value not in REVIEW_EVENTS:
            raise ValueError(f"review events: {value!r}; one of {', '.join(REVIEW_EVENTS)}")
        self._tool.config.review_events = value
        self._keep_config()
        self._load_review_events()
        self.show_nearest()

    def show_nearest(self) -> dict | None:
        """The event (of the kind chosen, #683) nearest the time shown: the
        event shown's, else the search time; in a continuous recording,
        in whichever trace (#686), else the trace's; as near: the earlier.
        None found: as it is."""
        if not self._has_trace():
            return None
        if self._shown is not None:
            x = self._shown["x"]
        else:
            x = self.search_start()
            if not math.isfinite(x):
                x = float(self._trace.xscale.start or 0.0)
        recording = self._recording()
        series, items = recording if recording is not None else (None, [(None, self._trace)])
        best = None  # (distance, epoch, data, event)
        for epoch, data in items:
            for event in self._review_filtered(self.events(data)):
                distance = abs(event["x"] - x)
                if best is None or distance < best[0]:
                    best = (distance, epoch, data, event)
        if best is None:
            kind = {"accepted": "accepted ", "rejected": "rejected "}.get(self.review_events(), "")
            where = "the recording" if recording is not None else "this trace"
            self._after_change(info=f"{self._trace.name}: no {kind}events in {where}")
            return None
        _distance, epoch, data, event = best
        return self._show_in(series, epoch, data, event)

    def _show_in(self, series, epoch: str | None, data, event: dict) -> dict | None:
        """*event* of *data* shown, its trace (epoch *epoch* of *series*)
        selected if another; None if it can't be shown there."""
        if series is not None and data.name != self._trace.name:
            self._selection_model.update(epoch=series.epochs[epoch])
        if self._trace is None or self._trace.name != data.name:
            return None  # not shown (e.g. not among the Plot's traces)
        self._search_x = self._tool.next_search_x(
            self._trace, event["x"], event.get("peak"), event.get("onset"))
        self._show_event(event)
        return event

    def _on_review_events_changed(self, _index: int) -> None:
        value = self.review_events_combo.currentData()
        if value is not None and value != self.review_events():
            self.set_review_events(value)

    def _load_review_events(self) -> None:
        combo = self.review_events_combo
        combo.blockSignals(True)
        combo.setCurrentIndex(max(0, combo.findData(self.review_events())))
        combo.blockSignals(False)

    def _build_edit_buttons(self, layout: QtWidgets.QVBoxLayout) -> None:
        """Accept, Reject, Delete: a row of their own, shown with Edit on.
        (Accept was Save, as iNM's, #683: it pairs with Reject; its command
        is still nm.event.save_event.)"""
        self.edit_buttons_row = QtWidgets.QWidget(self)
        row = QtWidgets.QHBoxLayout(self.edit_buttons_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.save_button = QtWidgets.QPushButton("Accept", self.edit_buttons_row)
        self.save_button.setToolTip(
            "Accept the event shown: into the subfolder's event table (green); a "
            "rejected one is moved there from the rejection table")
        self.reject_button = QtWidgets.QPushButton("Reject", self.edit_buttons_row)
        self.reject_button.setToolTip(
            "Reject the event shown: into the subfolder's rejection table (magenta); an "
            "accepted one is moved there from the event table")
        self.delete_button = QtWidgets.QPushButton("Delete", self.edit_buttons_row)
        self.delete_button.setToolTip(
            "Delete the event shown from the subfolder (either table); or press "
            "Delete on the Plot")
        for button in (self.save_button, self.reject_button, self.delete_button):
            button.setAutoDefault(False)
            row.addWidget(button)
        row.addStretch(1)
        layout.addWidget(self.edit_buttons_row)
        self.save_button.clicked.connect(lambda _checked=False: self.save_shown())
        self.reject_button.clicked.connect(lambda _checked=False: self.reject_shown())
        self.delete_button.clicked.connect(lambda _checked=False: self.delete_shown())

    def reviewed(self):
        """The Event subfolder edited, or None (Edit off)."""
        if not self.review_box.isChecked():
            return None
        folder, name = self._folder(), self.review_combo.currentData()
        if folder is None or name is None:
            return None
        return folder.toolfolders.get(name)

    def _saved_folder(self):
        """The subfolder whose events are drawn as saved: the one edited,
        else the last run's."""
        reviewed = self.reviewed()
        return reviewed if reviewed is not None else self._run_folder

    def _refresh_review_combo(self, select: str | None = None) -> None:
        """List the folder's Event subfolders, keeping the one chosen (else
        *select*, else the newest)."""
        if not hasattr(self, "review_combo"):
            return  # still being built
        prefix = NMToolEvent.TOOLFOLDER_PREFIX
        folder = self._folder()
        names = ([n for n in folder.toolfolders.keys() if n.startswith(prefix)]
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
        fit_names_width(self.review_combo, names, prefix)
        self.review_combo.setCurrentIndex(names.index(chosen) if chosen else -1)
        self._edited = folder.toolfolders.get(chosen) if chosen else None
        self.review_combo.blockSignals(False)
        self.review_box.setEnabled(folder is not None)
        if (folder is None or (gone and chosen is None)) and self.review_box.isChecked():
            self.review_box.setChecked(False)
        if chosen != previous and self.review_box.isChecked():
            self._apply_run_settings()
        self._enable_edit()
        self._after_change()

    def review(self, name: str) -> None:
        """Edit Event subfolder *name* (e.g. Event2's, from step 4)."""
        self._refresh_review_combo(select=name)
        index = self.review_combo.findData(name)
        if index < 0:
            return
        self.review_combo.setCurrentIndex(index)
        self.review_box.setChecked(True)

    def _enable_edit(self) -> None:
        on = self.review_box.isChecked() and self.review_box.isEnabled()
        self.review_combo.setEnabled(on)
        self.subfolder_menu_button.setEnabled(on)
        self.subfolder_kind_label.setText(self._subfolder_kind(self.review_combo.currentData()))
        self.edit_buttons_row.setVisible(on)
        self._update_edit_buttons()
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
        self._shown = None
        self._enable_edit()
        self._after_change()
        if on and self.review_combo.count() == 0 and self._folder() is not None:
            self._offer_new_subfolder()

    def _on_review_folder_changed(self, _index: int) -> None:
        name = self.review_combo.currentData()
        folder = self._folder()
        self._edited = folder.toolfolders.get(name) if folder and name else None
        self._shown = None
        if name is not None and not self.review_box.isChecked():
            self.review_box.setChecked(True)  # chosen: edited
            return
        if self.review_box.isChecked():
            self._apply_run_settings()
        self._enable_edit()
        self._after_change()

    def _apply_run_settings(self) -> None:
        """The subfolder's run settings (its note), in the tool and here (a
        command each that changes), so Find next finds events as its run
        did (as Spike1's Edit)."""
        reviewed = self.reviewed()
        if reviewed is None:
            return
        try:
            settings = self._tool.run_settings(reviewed)
        except ValueError as error:
            self.show_warning(str(error))
            return
        if settings["algorithm"] not in dict(EVENT_ALGORITHMS):
            self.show_warning(f"{reviewed.name}: its run's algorithm "
                              f"({settings['algorithm']}) isn't one of Event1's")
            return
        tool, changed = self._tool, False
        for key, value in settings.items():
            if key == "manual" or getattr(tool, key) == value:
                continue
            setattr(tool, key, value)
            changed = True
        if changed:
            self._found.clear()
            self._keep_config()
        self._load_controls()

    def _offer_new_subfolder(self) -> None:
        """Edit on, no Event subfolders yet: offer to make one (Cancel: Edit off)."""
        if self._scope_runs() is not None:
            self.set_status("No Event subfolders: choose one channel, Epoch Set or "
                            "Group, then ⋯ › New Subfolder…")
            return
        if self.new_subfolder(ask=True) is None:
            self.review_box.setChecked(False)

    def new_subfolder(self, ask: bool = False) -> str | None:
        """⋯ › New Subfolder…: an empty Event subfolder for the strip's
        selection (nm.event.new_results), edited. With *ask*, what it makes
        is shown first, to OK. Its name, or None."""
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
                    "New Subfolder", "Make a new empty Event subfolder to detect events "
                    f"by hand?\n\n{getattr(source, 'name', source)} "
                    f"({n} trace{'s' * (n != 1)})"):
                return None
            toolfolder = self._tool.new_results(source, **args)
        except (RuntimeError, ValueError) as error:
            self.show_warning(str(error))
            return None
        if toolfolder is None:
            return None
        self._results_changed()
        self._refresh_review_combo(select=toolfolder.name)
        self.review_box.setChecked(True)
        self._refresh_review_combo(select=toolfolder.name)
        self.set_status(f"{toolfolder.name}: empty, to detect events by hand")
        return toolfolder.name

    def _confirm(self, title: str, text: str) -> bool:
        """Ask first (replaced in tests); OK is the default."""
        answer = QtWidgets.QMessageBox.question(
            self, title, text,
            QtWidgets.QMessageBox.StandardButton.Ok | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Ok)
        return answer == QtWidgets.QMessageBox.StandardButton.Ok

    # The Subfolder ⋯ menu: the app's folder actions, for the one edited

    _folder_actions = None

    def set_folder_actions(self, actions) -> None:
        self._folder_actions = actions
        self.event2.set_folder_actions(actions)  # its Folder ⋯

    def bind_selection_model(self, model: Any) -> None:
        super().bind_selection_model(model)
        self.event2.bind_selection_model(model)
        model.selection_changed.connect(lambda *_a: self._refresh_review_combo())
        self._refresh_review_combo()

    def _update_subfolder_actions(self) -> None:
        chosen = self.reviewed() is not None
        shared = chosen and self._folder_actions is not None
        self.new_subfolder_action.setEnabled(True)
        for action in (self.rename_subfolder_action, self.copy_subfolder_action,
                       self.delete_subfolder_action, self.browse_subfolder_action):
            action.setEnabled(shared)
        self.notes_subfolder_action.setEnabled(chosen)
        self.event2_subfolder_action.setEnabled(chosen)

    def _results_changed(self) -> None:
        """A subfolder's results changed (an edit, a run, a subfolder made,
        renamed or deleted): Event2 shows them again, and tells the window
        (its results_changed, relayed)."""
        self.event2.reload()

    def _after_subfolder_change(self) -> None:
        self._results_changed()
        self._refresh_review_combo()

    def rename_subfolder(self) -> str | None:
        """Rename… (the strip's prompt, on the subfolder edited); still edited."""
        reviewed = self.reviewed()
        if reviewed is None or self._folder_actions is None:
            return None
        name = self._folder_actions.rename_subfolder(reviewed)
        self._after_subfolder_change()  # followed (_edited)
        return name

    def copy_subfolder(self) -> str | None:
        """Copy… (the strip's prompt, on the subfolder edited); the original
        still edited."""
        reviewed = self.reviewed()
        if reviewed is None or self._folder_actions is None:
            return None
        name = self._folder_actions.duplicate_subfolder(reviewed)
        self._after_subfolder_change()
        return name

    def delete_subfolder(self) -> bool:
        """Delete… (the strip's prompt, on the subfolder edited); if it's
        deleted, Edit is turned off."""
        reviewed, folder = self.reviewed(), self._folder()
        if reviewed is None or self._folder_actions is None:
            return False
        name = reviewed.name
        self._folder_actions.delete_subfolder(reviewed)
        if self._run_folder is reviewed and name not in folder.toolfolders:
            self._run_folder = None
        self._after_subfolder_change()
        return name not in folder.toolfolders

    def subfolder_notes(self) -> None:
        reviewed, folder = self.reviewed(), self._folder()
        if reviewed is None or folder is None:
            return
        names = [n for n in folder.toolfolders.keys()
                 if n.startswith(NMToolEvent.TOOLFOLDER_PREFIX)]
        folders = folder.toolfolders
        choices = NotesChoices(
            "Folder", names, reviewed.name,
            lambda name: (folders[name].notes, notes_owner(folders[name])))
        self._open_notes(reviewed.notes, notes_owner(reviewed), choices)

    def _open_notes(self, notes, owner: str, choices=None) -> None:
        """The Notes window (replaced in tests)."""
        NotesDialog(notes, owner, self, choices).exec()

    def subfolder_in_browser(self) -> None:
        reviewed = self.reviewed()
        if reviewed is not None and self._folder_actions is not None:
            self._folder_actions.subfolder_in_browser(reviewed)

    # Accept, Reject, Delete: the event shown

    @staticmethod
    def _stored(data):
        """The data array itself, for *data* as plotted (a transformed copy,
        with its name and folder): the commands name it."""
        stored = getattr(getattr(data, "_parent", None), "data", {}).get(data.name)
        return stored if stored is not None else data

    def _edit_target(self):
        """(subfolder, data, event shown), or None (with a warning) if one's missing."""
        reviewed, data, event = self.reviewed(), self._trace, self._shown
        if reviewed is None:
            self.show_warning("Turn Edit on and choose a subfolder")
            return None
        if data is None or event is None:
            self.show_warning("No event shown: Find next, or < >")
            return None
        return reviewed, self._stored(data), event

    def _after_edit(self, x: float, find_next_option: str) -> None:
        """An event saved, rejected or deleted: the Plot and the tables; then
        Find next (as iNM, an option), else the event at *x* shown again.
        Editing only accepted or rejected events (#683): on to the next of
        that kind, as >, not the next found of any kind."""
        self._results_changed()
        if self._option(find_next_option):
            if self.review_events() in ("accepted", "rejected"):
                # On from *x* (the event edited, e.g. now accepted, no
                # longer among those stepped through); none left: it stays
                # shown (deleted: none)
                self._shown = self._saved_match(self._trace, x)
                self.step_event("next", after=x)
                return
            self._shown = None
            self.find_next()
            return
        match = self._saved_match(self._trace, x)
        self._shown = match
        self._after_change()

    def _saved_match(self, data, x: float) -> dict | None:
        """The subfolder's event at *x* (within the uniqueness window), or None."""
        saved = self._saved_events(data)
        index = self._tool._matching(saved, x, data) if saved else None
        return saved[index] if index is not None else None

    def save_shown(self) -> dict | None:
        """Accept: the event shown, in the subfolder's event table
        (nm.event.save_event)."""
        target = self._edit_target()
        if target is None:
            return None
        reviewed, data, event = target
        try:
            saved = self._tool.save_event(reviewed, data, event["x"])
        except ValueError as error:
            self.show_warning(f"Not accepted: {error}")
            return None
        self.set_status(f"{data.name}: event at {self._x_text(saved['x'])} accepted")
        self._after_edit(saved["x"], "find_next_after_saving")
        return saved

    def reject_shown(self) -> dict | None:
        """Reject: the event shown, into the rejection table (a rejected one
        shown: deleted from it), nm.event.reject_event."""
        target = self._edit_target()
        if target is None:
            return None
        reviewed, data, event = target
        try:
            rejected = self._tool.reject_event(reviewed, data, event["x"])
        except ValueError as error:
            self.show_warning(f"Not rejected: {error}")
            return None
        what = "rejected" if rejected is not None else "deleted (it was rejected)"
        self.set_status(f"{data.name}: event at {self._x_text(event['x'])} {what}")
        self._after_edit(event["x"], "find_next_after_deleting")
        return rejected

    def delete_shown(self) -> bool:
        """Delete: the event shown, from the subfolder (nm.event.delete_event)."""
        target = self._edit_target()
        if target is None:
            return False
        reviewed, data, event = target
        if not event.get("saved"):
            self.show_warning("The event shown isn't saved: nothing to delete")
            return False
        try:
            deleted = self._tool.delete_event(reviewed, data, event["x"])
        except ValueError as error:
            self.show_warning(str(error))
            return False
        if deleted:
            self.set_status(f"{data.name}: event at {self._x_text(event['x'])} deleted")
            self._after_edit(event["x"], "find_next_after_deleting")
        return deleted

    def _update_edit_buttons(self) -> None:
        if not hasattr(self, "save_button"):
            return
        ready = self.reviewed() is not None and self._shown is not None
        saved = ready and bool(self._shown.get("saved"))
        self.save_button.setEnabled(ready and not (saved and self._shown["accepted"]))
        # Not for one already accepted (Accept) or rejected (Reject): Delete
        # removes it (#683)
        self.reject_button.setEnabled(ready and not (saved and not self._shown["accepted"]))
        self.delete_button.setEnabled(saved)

    # On the Plot: click an event to show it; right-click; Delete

    def mark_clicked(self, key: str, xs: list[float], add: bool) -> None:
        """An event clicked (saved, rejected or found): shown."""
        if key not in self._KINDS or not xs or self._trace is None:
            return
        events = self.events()
        # By its mark (Template: at its onset, #673)
        near = [e for e in events
                if abs(self._mark_xy(e)[0] - xs[0]) <= 1e-9 * max(1.0, abs(xs[0]))]
        if near:
            self._search_x = self._tool.next_search_x(self._trace, near[0]["x"],
                                                      near[0].get("peak"),
                                                      near[0].get("onset"))
            self._show_event(near[0])

    def box_select_enabled(self) -> bool:
        return False  # a drag pans the Plot, as usual

    def delete_selected(self) -> bool:
        """The Delete key on the Plot: the event shown, deleted (Edit on)."""
        if self.reviewed() is None or self._shown is None or not self._shown.get("saved"):
            return False
        return self.delete_shown()

    def plot_menu_actions(self, x: float, y: float, px: float, py: float) -> list:
        """Right-click on the Plot, with Edit on: the event under the mouse,
        shown, accepted, rejected or deleted; or Accept Event Here (the event at
        or after the click)."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None:
            return []
        near = None
        events = [e for e in self.events() if math.isfinite(self._mark_xy(e)[1])]
        if events and px and py:  # by its mark (Template: at its onset, #673)
            distance = [math.hypot((self._mark_xy(e)[0] - x) / px,
                                   (self._mark_xy(e)[1] - y) / py) for e in events]
            index = int(np.argmin(distance))
            if distance[index] <= 8:  # pixels: on its mark
                near = events[index]
        actions = []

        def action(text: str, tip: str, slot) -> None:
            item = QtGui.QAction(text, self)
            item.setToolTip(tip)
            item.triggered.connect(lambda _checked=False: slot())
            actions.append(item)

        if near is not None:
            at = self._x_text(self._mark_xy(near)[0])  # where its mark is

            def show_then(method):
                def slot():
                    self._show_event(near)
                    if method is not None:
                        method()
                return slot

            if not (near.get("saved") and near["accepted"]):
                action(f"Accept Event at {at}", "Into the subfolder's event table",
                       show_then(self.save_shown))
            if not (near.get("saved") and not near["accepted"]):
                action(f"Reject Event at {at}", "Into the subfolder's rejection table",
                       show_then(self.reject_shown))
            if near.get("saved"):
                action(f"Delete Event at {at}", "Delete it from the subfolder",
                       show_then(self.delete_shown))
        else:
            action("Accept Event Here", "The event at or after here: into the "
                   "subfolder's event table",
                   lambda at=x: self.save_event_at(at))
        self._menu_actions = actions  # kept while the menu shows
        return actions

    def save_event_at(self, x: float) -> dict | None:
        """Accept Event Here: the event at or after *x*, accepted (Edit on)."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None:
            return None
        try:
            saved = self._tool.save_event(reviewed, self._stored(data), x)
        except ValueError as error:
            self.show_warning(f"Not accepted: {error}")
            return None
        self._search_x = self._tool.next_search_x(data, saved["x"], saved.get("peak"),
                                                  saved.get("onset"))
        self._results_changed()
        self._shown = self._saved_match(data, saved["x"])
        self._after_change()
        return saved

    # Each kind of event mark and its label: in the subfolder (saved,
    # rejected) or found by Find next, not saved (found, found rejected)
    _KIND_LABELS = (("saved", "saved"), ("rejected", "rejected"),
                    ("found", "found"), ("found_rejected", "found rejected"))
    _KINDS = tuple(key for key, _label in _KIND_LABELS)

    @staticmethod
    def _kind(event: dict) -> str:
        """"saved", "rejected" (both in the subfolder), "found" or
        "found_rejected" (not saved)."""
        if not event.get("saved"):
            return "found" if event["accepted"] else "found_rejected"
        return "saved" if event["accepted"] else "rejected"

    @staticmethod
    def _kind_saved(kind: str) -> bool:
        """Its marks filled: in the subfolder (else hollow)."""
        return kind in ("saved", "rejected")

    def _kind_color(self, kind: str) -> str:
        return {"saved": self.SAVED_COLOR, "rejected": self.REJECTED_COLOR,
                "found_rejected": self.REJECTED_COLOR}.get(kind, self.MARK_COLOR)

    # --- Run -------------------------------------------------------------------

    def check_run(self) -> None:
        if not self._save_controls():
            raise RuntimeError(self.warnings[-1] if self.warnings else "Check the settings")

    def check_results(self) -> None:
        if not any(getattr(self._tool, "_events", [])):
            self.show_warning("No events found")

    def show_run_results(self) -> None:
        """The run's subfolder in Event2, and its raster in the Plot (#666);
        in Event1, < > step through its events (green)."""
        self._run_folder = self._tool.toolfolder
        self._shown = None
        self.event2.show_toolfolder(self._run_folder)  # results_changed, relayed
        values = self.event2.raster_plot()
        if values is not None:
            self.plot_view.show_values(*values)
        if self._run_folder is not None:  # the newest, to edit
            self._refresh_review_combo(select=self._run_folder.name)
        self._after_change()

    # --- Event2 (#666) -------------------------------------------------------

    view_label = "Event2"
    NO_RESULTS_TITLE = "No Event2 results yet: Run in Event1"

    def _on_run_finished(self, succeeded: bool) -> None:
        # Saved results are viewed in Event2: its raster (the decision in #666)
        if succeeded and self._tool.toolfolder is not None:
            self.mode_tabs.setCurrentWidget(self.event2)
            self.view_requested.emit("plot")

    def _on_mode_tab_changed(self, _index: int) -> None:
        # Run (and its Progress) belong to Event1
        event1 = self.mode_tabs.currentWidget() is not self.event2
        self.run_row.setVisible(event1)
        self.display_row.setVisible(event1 and self._settings is not None)
        self.view_requested.emit(self.preferred_view())

    def preferred_view(self) -> str:
        return "tool" if self.mode_tabs.currentWidget() is self.event2 else "channel"

    def lists_view(self) -> bool:
        return True  # Event2's tab, to switch to (saying so, without results)

    def has_results(self) -> bool:
        return self.event2.has_results()

    def _plot_selected_array(self) -> None:
        """Draw the array chosen in Event2 (the panel shown doesn't change)."""
        values = self.event2.selected_plot()
        if values is None:
            self.plot_view.clear(None if self.has_results() else self.NO_RESULTS_TITLE)
        else:
            self.plot_view.show_values(*values)

    def _show_plot_values(self, title, y, x, xlabel, ylabel, style) -> None:
        """An Event2 plot (Plot, Raster), in the Plot panel."""
        self.plot_view.show_values(title, y, x, xlabel, ylabel, style)
        self.view_requested.emit("plot")

    def edit_in_event1(self, name: str) -> None:
        """Event2's Folder ⋯ › Edit in Event1: the subfolder edited in
        Event1, its first event shown (the first trace's, else on into the
        next with Review advance; of the kind chosen, #683)."""
        self.review(name)
        self.mode_tabs.setCurrentWidget(self.event1_page)
        if self.reviewed() is None or not self._has_trace():
            return
        if self._recording() is not None:  # a continuous recording: its first
            self.step_event("first")
            return
        self._step_trace("first")
        self._shown = None
        self.step_event("next")

    def show_in_event2(self) -> None:
        """Event1's Subfolder ⋯ › Show in Event2: the subfolder edited."""
        reviewed = self.reviewed()
        if reviewed is not None:
            self.event2.show_toolfolder(reviewed)
            self.mode_tabs.setCurrentWidget(self.event2)

    def decimals(self) -> int:
        """Decimal places of Event2's values (Settings: event_decimals)."""
        return getattr(self._settings, "event_decimals", 3)

    def apply_settings(self) -> None:
        super().apply_settings()  # the Display control
        self.event2.tables.decimals = self.decimals()  # Event2's own tables
        self.event2.reload()


    def run_folder(self):
        return self._run_folder

    # --- Settings › Event ----------------------------------------------------

    _BOOL_OPTIONS = {
        "overwrite": ("Overwrite results",
                      "Clear and reuse the run's first Event subfolder (…_0), instead "
                      "of making a new one each run"),
        "results_all_epochs": ("One row per epoch",
                               "For a data series, one row per epoch of the series in "
                               "EV_count, EV_reject_count and EV_rate (NaN where an epoch "
                               "wasn't analysed)"),
        "save_rejected": ("Save rejected events",
                          "A run keeps the events rejected (an onset or peak not "
                          "found) in a rejection table (EVR_)"),
        "search_slope": ("Limit crossings by slope",
                         "Threshold: a crossing counts only on the event's slope "
                         "(as in iNM)"),
        "search_advance": ("Find next: advance to the next epoch",
                           "At the end of a trace, Find next goes on to the next one "
                           "and searches from its X begin"),
        "find_next_after_saving": ("Edit: Find next after Accept",
                                   "With Edit on: after Accept, find the next event (as "
                                   "iNM)"),
        "find_next_after_deleting": ("Edit: Find next after Reject or Delete",
                                     "With Edit on: after Reject or Delete, find the "
                                     "next event (as iNM)"),
        "table_all_columns": ("Event2: all event table columns",
                              "Event2's Events and Rejected tables: every column "
                              "(each time's y, the baseline), else time, onset, "
                              "peak and epoch"),
        "review_advance": ("< >: advance to the next epoch",
                           "Past a trace's first or last event, < > go on to the "
                           "previous or next trace's"),
    }
    _NUMBER_OPTIONS = {
        # Settings, not the panel (#659): the panel's last line is for step 3's Edit
        "refractory": ("Refractory",
                       "The least time between events (x units; 0: none): Run drops "
                       "an event sooner than this after the last, and Find next "
                       "searches on from this far past the event shown", (0.0, 1e9)),
        "search_skip": ("Search skip (points)",
                        "After an event, the next search starts this many points past "
                        "its peak (or its crossing, with no peak), as iNM", (0, 10000)),
        "uniqueness_window": ("Uniqueness window",
                              "An event within this (x units) of one already found or "
                              "saved is the same event", (0.0, 1e6)),
        "view_width": ("View width",
                       "The Plot's x view around the event shown (x units; 0: the "
                       "whole trace)", (0.0, 1e9)),
        "view_fraction": ("Event position in view",
                          "Where the event sits across the view (0: left, 0.5: "
                          "centred, 1: right)", (0.0, 1.0)),
    }
    _CHOICE_OPTIONS: dict = {  # (key: (label, tip, {value: shown}))
        "waveforms_to": ("Save waveforms to",
                         "Where Event2's Waveforms... saves the event waveforms: the "
                         "subfolder (with its events), or the folder, as a data "
                         "series to analyse with its data (EVT_, EVT1_...)",
                         {"subfolder": "Subfolder", "folder": "Folder"}),
    }
    # Kept in the tool's config only (the tool has no property)
    _VIEW_OPTIONS = ("search_advance", "review_advance", "view_width", "view_fraction",
                     "find_next_after_saving", "find_next_after_deleting",
                     "table_all_columns")

    def _option_value(self, key: str):
        if key in self._VIEW_OPTIONS:
            return self._option(key)
        return getattr(self._tool, key)

    def config_options(self) -> list[tuple]:
        """(key, label, value, tip[, range]) of each option in Settings › Event."""
        options: list[tuple] = [(key, label, bool(self._option_value(key)), tip)
                                for key, (label, tip) in self._BOOL_OPTIONS.items()]
        for key, (label, tip, limits) in self._NUMBER_OPTIONS.items():
            options.append((key, label, self._option_value(key), tip, limits))
        for key, (label, tip, choices) in self._CHOICE_OPTIONS.items():
            options.append((key, label, self._option_value(key), tip, dict(choices)))
        if self._settings is not None:  # how values show: the app's settings
            spec = self._settings._schema["event_decimals"]
            options.append((
                "decimals", "Decimals displayed", self.decimals(),
                "Decimal places of the values in Event2's tables and Results "
                "(copying keeps them all)", (spec["min"], spec["max"])))
        return options

    def set_config_option(self, key: str, value: Any) -> None:
        """Set an option from Settings › Event (kept between sessions)."""
        if key == "decimals":  # how values show (settings, not the tool's)
            self._settings.event_decimals = int(value)
            self._settings.save_user()  # only if loaded from the user's file
            self.apply_settings()
            return
        if (key not in self._BOOL_OPTIONS and key not in self._NUMBER_OPTIONS
                and key not in self._CHOICE_OPTIONS):
            raise KeyError(f"Event has no option {key!r}")
        if key in ("search_skip",):
            value = int(value)
        elif key in self._NUMBER_OPTIONS:
            value = float(value)
        if key in self._VIEW_OPTIONS:
            setattr(self._tool.config, key, value)
        else:
            setattr(self._tool, key, value)
        self._keep_config()
        if key in ("search_slope", "refractory"):
            self._found.clear()  # found with other settings
            self._after_change()
        if key == "table_all_columns":
            self.event2.set_all_columns(bool(value))


__all__ = ["EVENT_ALGORITHMS", "EVENT_POLARITIES", "EventToolTab", "REVIEW_EVENTS"]
