"""Event1: the Event tool's detection tab (#659), backed by NMToolEvent.

As iNM Event tab: set up detection (polarity, algorithm and
its value, baseline, onset and peak searches, X range), then
step through the events of the trace shown, one at a time: Find next
searches from the search time (X =, also a draggable line on the Plot) for
the next event, accepted or rejected, and shows it; < > step back and
forward through the events found, |< >| go to the first and last. At the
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
from pyneuromatic.gui.plot_levels import PlotLevel
from pyneuromatic.gui.plot_marks import SAVED_COLOR, UNSAVED_COLOR, PlotMark
from pyneuromatic.gui.plot_ranges import PlotRange
from pyneuromatic.gui.tool_run import SelectionRunTab
from pyneuromatic.gui.tool_tab import fit_number_edit
from pyneuromatic.tools.nm_tool_event import (
    NMToolEvent, NMToolEventConfig, event_baseline)

# The algorithms shown (Template matching: step 6), and their value's name
# The algorithms shown. Nstdv (the core's, as iNM) isn't, for now (#659):
# its SD, each baseline window's, rises on an earlier event's decay, so it
# misses events close together; and a fixed SD makes it Threshold by another
# name. Template matching: step 6.
EVENT_ALGORITHMS = (("threshold", "Threshold"), ("level", "Level"))
EVENT_POLARITIES = (("negative", "Negative"), ("positive", "Positive"))
_VALUE_TIPS = {
    "threshold": "The event's amplitude from the baseline that it must cross "
                 "(on the Plot, dashed: from the event's baseline to its crossing)",
    "nstdv": "The number of standard deviations from the baseline an event must "
             "cross (set by a script: Nstdv isn't one of Event1's algorithms)",
    "level": "The y level an event crosses (or drag it on the Plot); suits a "
             "steady baseline",
}

# The settings kept between sessions (#659): beside the user's settings file
CONFIG_FILE = "event.toml"
# The tool's settings saved there (its config's, as the tool has them)
_SAVED_KEYS = ("algorithm", "polarity", "threshold", "nstdv", "level", "baseline_avg",
               "baseline_dt", "onset_search", "onset_avg", "onset_nstdv", "onset_limit",
               "peak_search", "peak_avg", "peak_nstdv", "peak_limit", "refractory",
               "xbgn", "xend", "overwrite", "results_all_epochs", "search_slope",
               "uniqueness_window", "search_skip", "save_rejected")


class EventToolTab(SelectionRunTab):
    """Event1: set up event detection, step through the events, and run it."""

    RUN_TIP = ("Find the events of each selected trace and save them in an "
               "Event subfolder: an event table (EV_x, EV_amp...) and a "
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
    SAVED_COLOR = SAVED_COLOR  # a run's events: filled green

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

        # Event1 (Event2, its results, from step 4)
        self.mode_tabs = QtWidgets.QTabWidget(self)
        self.mode_tabs.setObjectName("eventModeTabs")
        self.use_tabs_for_parameters(self.mode_tabs)
        self.event1_page = QtWidgets.QWidget(self.mode_tabs)
        self.mode_tabs.addTab(self.event1_page, "Event1")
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
            "Threshold: an amplitude from a sliding baseline; Level: a y level")
        row.addWidget(self.algorithm_combo)
        self.value_edit = self._number_edit("eventValue", "")
        row.addWidget(self.value_edit)
        row.addStretch(1)
        layout.addLayout(row)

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
        row.addStretch(1)
        layout.addLayout(row)

        # Stepping through the events: |< < [Find next] > >|, and X =
        layout.addSpacing(4)
        row = QtWidgets.QHBoxLayout()
        self.first_button = self._step_button("|<", "The trace's first event found")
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
        self.last_button = self._step_button(">|", "The trace's last event found")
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
        return {"nstdv": "nstdv", "level": "level"}.get(algorithm, "threshold")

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
        for control in self._controls():
            control.blockSignals(False)
        self._enable_controls()
        self._after_change()

    def _enable_controls(self) -> None:
        """The baseline isn't used by Level; the searches' values by theirs."""
        baseline = self._tool.algorithm != "level"
        for widget in (self.baseline_label, self.baseline_avg_edit, self.baseline_dt_label,
                       self.baseline_dt_edit):
            widget.setEnabled(baseline)
        for box, edits in ((self.onset_box, (self.onset_avg_edit, self.onset_nstdv_edit,
                                             self.onset_limit_edit)),
                           (self.peak_box, (self.peak_avg_edit, self.peak_nstdv_edit,
                                            self.peak_limit_edit))):
            for edit in edits:
                edit.setEnabled(box.isChecked())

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
        values[key] = self._number(self.value_edit, key.title(),
                                   minimum=None if key == "level" else 0.0)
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
        folder = self._folder()
        if self._run_folder is not None and (
                folder is None or self._run_folder not in list(folder.toolfolders.values())):
            self._run_folder = None  # deleted, or another folder's
            self._after_change()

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
        self.set_search_x(x)

    # --- the events ------------------------------------------------------------

    def _run_events(self, data) -> list[dict]:
        """*data*'s events in the last run's subfolder (green), in time order."""
        folder = self._run_folder
        if folder is None or data is None:
            return []
        tool = self._tool
        try:
            if tool.row_of(folder, data) is None:
                return []
            accepted = [dict(e, accepted=True, saved=True) for e in tool.events_of(folder, data)]
            rejected = [dict(e, accepted=False, saved=True, base=math.nan, amp=math.nan)
                        for e in tool.events_of(folder, data, rejected=True)]
        except (KeyError, ValueError):
            return []
        return sorted(accepted + rejected, key=lambda e: e["x"])

    def events(self, data=None) -> list[dict]:
        """The events of *data* (the trace shown) to step through: the last
        run's (saved) and those Find next found (not saved), in time order."""
        data = self._trace if data is None else data
        if data is None:
            return []
        saved = self._run_events(data)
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
                "base": value(found["base"]), "amp": value(found["amp"]),
                "accepted": bool(found["accepted"]), "saved": False}

    def _add_found(self, data, event: dict) -> None:
        events = self._found.setdefault(data.name, [])
        index = self._tool._matching(events, event["x"], data)
        if index is not None:
            events.pop(index)
        events.append(event)
        events.sort(key=lambda e: e["x"])

    def _step_trace(self, where: str) -> bool:
        """Step the Plot to the *where* trace ("next", "previous"); False if
        it can't (the last, or no Plot)."""
        if not self._can_step.get(where):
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
                self._add_found(data, event)
                self._search_x = tool.next_search_x(data, event["x"])
                self._show_event(event)
                return event
            if not (self._option("search_advance") and self._step_trace("next")):
                break
        self._shown = None
        self._after_change(info=f"{self._trace.name}: no more events after "
                                f"{self._x_text(start)}")
        return None

    def step_event(self, where: str) -> dict | None:
        """|< < > >|: the first, previous, next or last event of the trace;
        past its first or last, the previous or next trace's (Review
        advance)."""
        if not self._has_trace():
            return None
        events = self.events()
        current = self._shown["x"] if self._shown is not None else None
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
            events = self.events()
            if events:
                event = events[0] if where == "next" else events[-1]
        if event is None:
            name = self._trace.name
            text = {"first": "no events found", "last": "no events found",
                    "next": "no more events found", "previous": "no events found before"}
            self._after_change(info=f"{name}: {text[where]}")
            return None
        self._search_x = self._tool.next_search_x(self._trace, event["x"])
        self._show_event(event)
        return event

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
        """What's shown, e.g. "RecordA3: event 4 at 152.3 ms, amp -11.6 pA"."""
        data, event = self._trace, self._shown
        if data is None:
            return ""
        if event is None:
            return f"{data.name}: Find next searches from {self._x_text(self.search_start())}"
        x = self._x_text(event["x"])
        if not event["accepted"]:
            why = ("no onset" if self._tool.onset_search and not math.isfinite(event["onset"])
                   else "no peak")
            text = f"{data.name}: rejected ({why}) at {x}"
        else:
            accepted = [e["x"] for e in self.events() if e["accepted"]]
            number = accepted.index(event["x"]) + 1 if event["x"] in accepted else 1
            text = f"{data.name}: event {number} at {x}"
            if math.isfinite(event["amp"]):
                units = data.yscale.units or ""
                text += f", amp {event['amp']:.4g}" + (f" {units}" if units else "")
        if event.get("saved") and self._run_folder is not None:
            text += f" ({self._run_folder.name})"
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
        lines.append(f"{'amp':<9} {event['amp']:.6g}")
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
        tool = self._tool
        return event_baseline(data, x, tool.baseline_avg, tool.baseline_dt)

    def plot_levels(self, data) -> list[PlotLevel]:
        """Level's level, a line across the trace (draggable): the level
        everywhere. Threshold's follows each event's own baseline, so it's
        not a line across the trace (see :meth:`plot_marks`)."""
        tool = self._tool
        if tool.algorithm == "level":
            return [PlotLevel("detect", "Event level", tool.level, self.LEVEL_COLOR)]
        return []

    def set_plot_level(self, key: str, y: float, final: bool) -> None:
        """Level's line dragged: the level follows, saved when released."""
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

    def plot_marks(self, data) -> list[PlotMark]:
        """The trace's events (a run's green, found red), the event shown's
        crossing, onset and peak, and the guides: the baseline window and
        its average, the onset and peak search limits."""
        if data is None or data.nparray is None or data.nparray.size == 0:
            return []
        tool = self._tool
        marks: list[PlotMark] = []
        events = self.events(data)
        shown_x = self._shown["x"] if self._shown is not None else None
        for saved in (True, False):
            chosen = [e for e in events if e.get("saved") == saved and e["x"] != shown_x
                      and math.isfinite(e["y"])]
            if chosen:
                marks.append(PlotMark(
                    "points", [e["x"] for e in chosen], [e["y"] for e in chosen],
                    self.SAVED_COLOR if saved else self.MARK_COLOR,
                    label="events saved" if saved else "events found", filled=saved,
                    size=7))
        x = self._guide_x()
        if not math.isfinite(x):
            return marks
        if tool.algorithm != "level":
            base = self._base(data)
            if math.isfinite(base):
                centre = x - tool.baseline_dt
                half = tool.baseline_avg / 2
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
                for on, limit_x, label in (
                        (tool.onset_search, x - tool.onset_limit, "onset limit"),
                        (tool.peak_search, x + tool.peak_limit, "peak limit")):
                    if on:
                        marks.append(PlotMark("line", [limit_x, limit_x], [low, high],
                                              self.LIMIT_COLOR, dashed=True, label=label,
                                              width=1))
            # The crossing: red (found) or green (saved); the onset and peak
            # as their limits, cyan; filled if saved
            crossing = self.SAVED_COLOR if event.get("saved") else self.MARK_COLOR
            for key, y_key, label, color in (
                    ("x", "y", "event crossing", crossing),
                    ("onset", "onset_y", "event onset", self.LIMIT_COLOR),
                    ("peak", "peak_y", "event peak", self.LIMIT_COLOR)):
                if math.isfinite(event[key]) and math.isfinite(event[y_key]):
                    marks.append(PlotMark("points", [event[key]], [event[y_key]], color,
                                          label=label, filled=bool(event.get("saved")),
                                          size=11))
        return marks

    # --- Run -------------------------------------------------------------------

    def check_run(self) -> None:
        if not self._save_controls():
            raise RuntimeError(self.warnings[-1] if self.warnings else "Check the settings")

    def check_results(self) -> None:
        if not any(getattr(self._tool, "_events", [])):
            self.show_warning("No events found")

    def show_run_results(self) -> None:
        """< > now step through the run's events (green)."""
        self._run_folder = self._tool.toolfolder
        self._shown = None
        self.results_changed.emit()
        self._after_change()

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
                        "its crossing", (0, 10000)),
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
    _CHOICE_OPTIONS: dict = {}  # (key: (label, tip, {value: shown}))
    # Kept in the tool's config only (the tool has no property)
    _VIEW_OPTIONS = ("search_advance", "review_advance", "view_width", "view_fraction")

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
        return options

    def set_config_option(self, key: str, value: Any) -> None:
        """Set an option from Settings › Event (kept between sessions)."""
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


__all__ = ["EVENT_ALGORITHMS", "EVENT_POLARITIES", "EventToolTab"]
