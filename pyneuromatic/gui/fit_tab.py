"""Fit1: the Fit tool's tab (#571), backed by NMToolFit (#570).

Fit1 sets a fit up and runs it over the strip's selection, as Stats1 and
Spike1 do: a function (its equation shown), an X range (draggable on the
Plot), and a row per parameter with its Guess and Hold. Fit this trace fits
the trace shown (an epoch, or a Data Set's array) and saves nothing: its
curve is drawn over the trace and its values fill the table's Fit column.
The table's right-click menu (#580): Use Fit as guesses copies them to
Guess; Plot guess draws, once, the curve the guesses make.
Run saves FT_ arrays in a Fit subfolder, and the fit curves (Fit_) and
residuals (Res_) in the folder, as data series (#622); while stepping,
each trace's fitted curve is drawn.

Fit2 (#572) shows the saved results: a Fit subfolder's FT_ arrays, fit
curves (over their data) and residuals, in the Plot and Table panels' Fit2
tab; after a run, its fit curves.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.fit2_view import Fit2Panel, FitPlotView
from pyneuromatic.gui.plot_marks import SAVED_COLOR, UNSAVED_COLOR, PlotMark
from pyneuromatic.gui.plot_ranges import PlotRange
from pyneuromatic.gui.results_panel import fit_names_width, menu_button
from pyneuromatic.gui.tool_run import SelectionRunTab
from pyneuromatic.gui.tool_tab import fit_number_edit
from pyneuromatic.tools.nm_tool_fit import NMToolFit, fit_params

# The function menu: (shown, the tool's func_name; "poly": polyN, N beside
# it); first "Choose…", as Main1's and Stats1's
FIT_FUNCTIONS = (("Choose…", None), ("Line", "line"), ("Poly N", "poly"),
                 ("Exp", "exp"), ("Exp2", "exp2"), ("Gauss", "gauss"),
                 ("Boltzmann", "boltzmann"))
POLY_DEGREES = (2, 9)  # Poly N's N: the tool's poly2 to poly9
CHOOSE_TEXT = "Choose a function to fit"

_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def equation(func_name: str) -> str:
    """*func_name*'s equation, as shown under the menu, e.g.
    ``y = A·exp(−(x−X0)/Tau) + Y0``."""
    if func_name == "line":
        return "y = M·x + B"
    if func_name.startswith("poly"):
        degree = int(func_name[4:])
        terms = ["C0", "C1·x"] + [f"C{k}·x{str(k).translate(_SUPERSCRIPTS)}"
                                  for k in range(2, degree + 1)]
        return "y = " + " + ".join(terms)
    return {
        "exp": "y = A·exp(−(x−X0)/Tau) + Y0",
        "exp2": "y = A1·exp(−(x−X0)/Tau1) + A2·exp(−(x−X0)/Tau2) + Y0",
        "gauss": "y = A·exp(−((x−Mu)/Sigma)²/2) + Y0",
        "boltzmann": "y = A/(1 + exp(−(x−X50)/K)) + Y0",
    }[func_name]


class FitToolTab(SelectionRunTab):
    """Fit1: set up a curve fit, try it on the trace shown, and run it."""

    NAME, GUESS, HOLD, FIT, ERROR = range(5)  # the parameter table's columns
    RANGE_COLOR = "#2563eb"  # as Main1's, Stats1's and Spike1's
    # With Edit on, the subfolder's fits in green, as Spike1's saved spikes
    # (and Fit2's curves); any other (Edit off: a run's too) in red (#604)
    CURVE_COLOR = UNSAVED_COLOR
    SAVED_COLOR = SAVED_COLOR
    RUN_TIP = ("Fit the function to each selected trace and save the results "
               "in a Fit subfolder (FT_ arrays, a row per trace), and the Fit_ "
               "curves in the folder, as a data series. Esc or Progress Cancel "
               "stops the run")
    NONLINEAR = ("exp", "exp2", "gauss", "boltzmann")  # fits that start from guesses

    def __init__(self, manager: NMManager, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Fit", manager, parent)
        tool = manager.fit  # nm.fit (#570)
        if not isinstance(tool, NMToolFit):
            raise TypeError("manager Fit tool must be an NMToolFit instance")
        self._tool = tool
        self._trace = None  # the trace the Plot shows (set_trace)
        # Each function's guesses and holds, kept while switching functions
        self._guesses: dict[str, dict[str, str]] = {}
        self._holds: dict[str, set[str]] = {}
        # Fits to draw: Fit this trace's and the last run's, by array name
        self._preview: dict[str, dict] = {}
        self._run_fits: dict[str, tuple[Any, dict | None]] = {}
        self._failed: dict[str, str] = {}  # Fit this trace's failures: why
        self._auto: tuple[Any, dict | None] | None = None  # Auto fit's last
        self._shown_fit: dict | None = None  # the fit in the Fit column
        # Plot guess's curve (#580): (data, func, xbgn, xend, x, y), drawn
        # until another trace, a fit, or another function or X range
        self._guess: tuple | None = None
        self._last_run_names: list | None = None  # the run before this one's
        self._loading = False
        # "Choose…" until a function is chosen (or set by a command)
        self._chosen = False
        self._initial_func = tool.func_name

        self.mode_tabs = QtWidgets.QTabWidget(self)
        self.mode_tabs.setObjectName("fitModeTabs")
        self.use_tabs_for_parameters(self.mode_tabs)  # no box around them (#539)
        self.fit1_page = QtWidgets.QWidget(self.mode_tabs)
        self.mode_tabs.addTab(self.fit1_page, "Fit1")
        self.fit2 = Fit2Panel(manager, self.mode_tabs)  # the saved results (#572)
        self.mode_tabs.addTab(self.fit2, "Fit2")
        layout = QtWidgets.QVBoxLayout(self.fit1_page)
        layout.setContentsMargins(6, 8, 6, 8)  # as Stats1's (#537)
        layout.setSpacing(3)  # compact: the parameter table gets the height

        # The function, and its equation under it
        function_row = QtWidgets.QHBoxLayout()
        function_row.addWidget(QtWidgets.QLabel("Function", self))
        self.function_combo = QtWidgets.QComboBox(self)
        self.function_combo.setObjectName("fitFunction")
        for shown, func_name in FIT_FUNCTIONS:
            self.function_combo.addItem(shown, func_name)
        self.function_combo.setToolTip("Choose a fit function")
        function_row.addWidget(self.function_combo)
        # Poly N: its degree, N
        self.degree_label = QtWidgets.QLabel("N", self)
        self.degree_label.setToolTip("Polynomial degree: the highest power of x")
        function_row.addWidget(self.degree_label)
        self.degree_spin = QtWidgets.QSpinBox(self)
        self.degree_spin.setObjectName("fitDegree")
        self.degree_spin.setRange(*POLY_DEGREES)
        self.degree_spin.setValue(POLY_DEGREES[0])
        self.degree_spin.setToolTip("Polynomial degree: the highest power of x")
        function_row.addWidget(self.degree_spin)
        self.reset_button = QtWidgets.QPushButton("Reset", self)
        self.reset_button.setToolTip(
            "Reset function parameters X begin/end, Guess, Hold, X0")
        self.reset_button.clicked.connect(self.reset_function)
        function_row.addSpacing(8)  # apart from the function (as Weights)
        function_row.addWidget(self.reset_button)
        # Weighting: each array's standard deviations, by a prefix
        function_row.addSpacing(8)
        weights_tip = (
            "Weighted fits: prefix of each trace's standard deviations, "
            "e.g. Stdv_ for Stdv_RecordA0, Stdv_RecordA1…"
            "or Stdv_Avg_RecordA (Main's subfolder). "
            "Points with smaller deviations count more. "
            "Blank: unweighted")
        weights_label = QtWidgets.QLabel("Weights", self)
        weights_label.setToolTip(weights_tip)
        function_row.addWidget(weights_label)
        self.weights_edit = QtWidgets.QLineEdit(self)
        self.weights_edit.setPlaceholderText("none")
        self.weights_edit.setToolTip(weights_tip)
        fit_number_edit(self.weights_edit, "Stdv_xx")
        function_row.addWidget(self.weights_edit)
        function_row.addStretch(1)
        layout.addLayout(function_row)
        self.equation_label = QtWidgets.QLabel("", self)
        self.equation_label.setWordWrap(True)
        self.equation_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.equation_label)
        layout.addSpacing(3)  # a little apart from X begin

        # The X range fitted, as Spike1's (drag its edges on the Plot)
        x_row = QtWidgets.QHBoxLayout()
        self.xbgn_edit = QtWidgets.QLineEdit(self)
        self.xbgn_edit.setPlaceholderText("-inf")
        fit_number_edit(self.xbgn_edit)
        x_row.addWidget(QtWidgets.QLabel("X begin", self))
        x_row.addWidget(self.xbgn_edit)
        self.xend_edit = QtWidgets.QLineEdit(self)
        self.xend_edit.setPlaceholderText("inf")
        fit_number_edit(self.xend_edit)
        x_row.addSpacing(8)  # apart from X begin
        x_row.addWidget(QtWidgets.QLabel("X end", self))
        x_row.addWidget(self.xend_edit)
        # Settings › Fit's "Plot residuals above the trace", here too (#589)
        self.residuals_box = QtWidgets.QCheckBox("Residuals", self)
        self.residuals_box.setToolTip(
            "Plot the fit's residuals (data − fit) in a pane above the trace")
        self.residuals_box.toggled.connect(
            lambda on: self.set_config_option("plot_residuals", bool(on)))
        x_row.addSpacing(8)  # apart from X end
        x_row.addWidget(self.residuals_box)
        x_row.addStretch(1)
        layout.addLayout(x_row)

        # Exp, Exp2: X0, set rather than fitted
        self.x0_row = QtWidgets.QWidget(self)
        x0_layout = QtWidgets.QHBoxLayout(self.x0_row)
        x0_layout.setContentsMargins(0, 0, 0, 0)
        x0_layout.addWidget(QtWidgets.QLabel("X0", self.x0_row))
        self.x0_edit = QtWidgets.QLineEdit(self.x0_row)
        self.x0_edit.setPlaceholderText("X begin")
        self.x0_edit.setToolTip(
            "Exp x origin, a fixed value rather than fitted "
            "(blank: use X begin as X0); "
            "Tau is measured relative to X0")
        fit_number_edit(self.x0_edit)
        x0_layout.addWidget(self.x0_edit)
        x0_layout.addStretch(1)
        layout.addWidget(self.x0_row)

        # A row per parameter: its Guess and Hold, and the fit's value
        self.param_table = QtWidgets.QTableWidget(0, 5, self)
        self.param_table.setObjectName("fitParameters")
        self.param_table.setHorizontalHeaderLabels(["Coef", "Guess", "Hold", "Fit", "±"])
        self.param_table.verticalHeader().hide()
        # Rows as short as their Hold checkboxes allow: more of them shown
        rows = self.param_table.verticalHeader()
        rows.setMinimumSectionSize(1)
        rows.setDefaultSectionSize(self.param_table.fontMetrics().height() + 10)
        header = self.param_table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(self.FIT, QtWidgets.QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(self.ERROR, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.param_table.setToolTip(
            "Guess: initial guess for the coefficient (blank: estimated from the data). "
            "Hold: fixed at its Guess, not fitted. Fit ± standard error. "
            "Select cells and copy (Ctrl/Cmd+C) or right-click")
        # Cells are selected and copied, e.g. into a spreadsheet
        self.param_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        copy_action = QtGui.QAction("Copy", self.param_table)
        copy_action.setShortcut(QtGui.QKeySequence.StandardKey.Copy)
        copy_action.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        copy_action.triggered.connect(self.copy_selected)
        copy_all_action = QtGui.QAction("Copy Table", self.param_table)
        copy_all_action.triggered.connect(self.copy_table)
        separator = QtGui.QAction(self.param_table)
        separator.setSeparator(True)
        # The Fit column as the guesses, and the curve the guesses make (#580)
        self.use_fit_action = QtGui.QAction("Use Fit as guesses", self.param_table)
        self.use_fit_action.setToolTip("Copy the Fit column into the Guess column")
        self.use_fit_action.setEnabled(False)
        self.use_fit_action.triggered.connect(self.use_as_guesses)
        self.plot_guess_action = QtGui.QAction("Plot guess", self.param_table)
        self.plot_guess_action.setToolTip(
            "Plot function using Guess values")
        self.plot_guess_action.setEnabled(False)
        self.plot_guess_action.triggered.connect(self.plot_guess)
        self.param_table.addActions([copy_action, copy_all_action, separator,
                                     self.use_fit_action, self.plot_guess_action])
        self.param_table.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.ActionsContextMenu)
        # Added below Edit's rows and the info line (#604), as Spike1's Results

        # A Fit subfolder to work on (#578, #581): a run's, to review, or a
        # new empty one (⋯ › New Subfolder…), to fit by hand
        # Edit, beside the Subfolder picker and its ⋯ menu (#583)
        review_row = QtWidgets.QHBoxLayout()
        self.review_box = QtWidgets.QCheckBox("Edit", self)
        self.review_box.setToolTip(
            "Edit a Fit subfolder trace by trace via < >, "
            "Fit this trace, Save, Clear. ")
        review_row.addWidget(self.review_box)
        self.review_combo = QtWidgets.QComboBox(self)
        self.review_combo.setPlaceholderText("Subfolder")  # none chosen yet
        self.review_combo.setObjectName("fitReviewFolder")
        self.review_combo.setToolTip(
            "Edit a Fit subfolder created by Run or ⋯ New Subfolder "
            "(empty, to fit manually)")
        # As wide as its subfolder names, as Fit2's (_refresh_review_combo)
        review_row.addWidget(self.review_combo)
        review_row.addWidget(self._subfolder_menu_button())
        # How the subfolder was made: Run, or Manual (New Subfolder…)
        self.subfolder_kind_label = QtWidgets.QLabel("", self)
        self.subfolder_kind_label.setEnabled(False)  # grey: a note, not a control
        review_row.addWidget(self.subfolder_kind_label)
        review_row.addStretch(1)
        layout.addLayout(review_row)

        # Fit this trace (saved by Save, in the subfolder), Clear (Auto fit:
        # Settings › Fit); < > either side, as the Plot's (#587)
        try_row = QtWidgets.QHBoxLayout()
        self.previous_trace_button = self._step_button("previous", "Previous trace")
        try_row.addWidget(self.previous_trace_button)
        self.fit_trace_button = QtWidgets.QPushButton("Fit this trace", self)
        self.fit_trace_button.setToolTip(
            "Fit this trace: results appear in Plot and Fit1 table "
            "(saved only by Save, with Edit on)")
        try_row.addWidget(self.fit_trace_button)
        self.save_fit_button = QtWidgets.QPushButton("Save", self)
        self.save_fit_button.setToolTip(
            "Save this trace's fit to its subfolder: fit values, and its "
            "Fit_ (Res_) array in the folder")
        try_row.addWidget(self.save_fit_button)
        self.clear_fit_button = QtWidgets.QPushButton("Clear", self)
        self.clear_fit_button.setToolTip(
            "Clear this trace's fit in its subfolder: NaN values, and delete "
            "its Fit_ (Res_) array from the folder")
        try_row.addWidget(self.clear_fit_button)
        self.next_trace_button = self._step_button("next", "Next trace")
        try_row.addWidget(self.next_trace_button)
        try_row.addStretch(1)
        layout.addLayout(try_row)
        self.fit_info_label = QtWidgets.QLabel("", self)  # e.g. "RecordA3: R² = 0.998, 200 points"
        self.fit_info_label.setWordWrap(True)
        self.fit_info_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.fit_info_label)
        self.fit_info_label.hide()  # until there's a fit to describe
        # The parameter table last, taking the rest of the height (#604): the
        # settings and Edit's controls where Spike1 has them, and the buttons
        # don't move as a function's parameters change the table's height
        layout.addWidget(self.param_table, stretch=1)
        # The fit curves' and residuals' prefix (#638), as Main1's Output
        # prefix: suggested (shown greyed), or typed; what a run saves, or
        # why it can't; shown while Fit Preferences save them
        # One line (the table keeps its height): a narrow field and the
        # curves' points; what a run saves is in the field's tooltip
        self.output_row = QtWidgets.QWidget(self.fit1_page)
        rows = QtWidgets.QVBoxLayout(self.output_row)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(2)
        output_layout = QtWidgets.QHBoxLayout()
        rows.addLayout(output_layout)
        prefix_label = QtWidgets.QLabel("Output prefix", self.output_row)
        prefix_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum,
                                   QtWidgets.QSizePolicy.Policy.Preferred)
        output_layout.addWidget(prefix_label)
        self.output_prefix_edit = QtWidgets.QLineEdit(self.output_row)
        self.output_prefix_edit.setObjectName("fitOutputPrefix")
        self.output_prefix_edit.setClearButtonEnabled(True)
        self.output_prefix_edit.setFixedWidth(
            self.output_prefix_edit.fontMetrics().horizontalAdvance("FitExp12_") + 36)
        self.output_prefix_edit.textChanged.connect(self._update_output_prefix)
        output_layout.addWidget(self.output_prefix_edit)
        # Beside it, the fit curves' points (#648): Settings › Fit's "Fit
        # curve points", the same setting; 0, the data's own
        output_layout.addSpacing(8)
        self.points_label = QtWidgets.QLabel("Points", self.output_row)
        self.points_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum,
                                        QtWidgets.QSizePolicy.Policy.Preferred)
        output_layout.addWidget(self.points_label)
        self.points_spin = QtWidgets.QSpinBox(self.output_row)
        self.points_spin.setObjectName("fitCurvePoints")
        self.points_spin.setRange(0, 100000)
        self.points_spin.setSingleStep(100)
        self.points_spin.setSpecialValueText("data's")  # 0: the data's own points
        # Set when typing is done (Return, or leaving the box) or by the
        # arrows: one command for 2000, not 2, 20, 200, 2000
        self.points_spin.setKeyboardTracking(False)
        self.points_spin.setValue(self._tool.results_fit_npts)
        self.points_spin.setToolTip(
            "Points in each fit curve, evenly spaced over the fit range. "
            "0: the data's own x values. "
            "As Settings › Fit › Fit curve points")
        self.points_spin.valueChanged.connect(
            lambda value: self.set_config_option("results_fit_npts", value))
        output_layout.addWidget(self.points_spin)
        output_layout.addStretch(1)
        # Below them, a note only when there's something to say (a prefix
        # refused, or skipped): its own line, so it neither squeezes nor
        # widens the panel
        self.output_note = QtWidgets.QLabel("", self.output_row)
        self.output_note.setWordWrap(True)
        self.output_note.hide()
        rows.addWidget(self.output_note)
        layout.addWidget(self.output_row)
        self._prefix_refused: str | None = None

        self.results_group.hide()  # its values are in the table

        self.function_combo.currentIndexChanged.connect(self._on_function_changed)
        self.degree_spin.valueChanged.connect(self._on_function_changed)
        for edit in (self.xbgn_edit, self.xend_edit, self.x0_edit, self.weights_edit):
            edit.editingFinished.connect(self._save_controls)
        self.param_table.itemChanged.connect(self._on_param_edited)
        self.fit_trace_button.clicked.connect(self.fit_this_trace)
        self.review_box.toggled.connect(self._on_review_toggled)
        self.review_box.toggled.connect(lambda _on: self._lock_run())  # (#604)
        self.review_combo.currentIndexChanged.connect(self._on_review_folder_changed)
        self.clear_fit_button.clicked.connect(self.clear_this_fit)
        self.save_fit_button.clicked.connect(self.save_this_fit)
        self.run_finished.connect(self._on_run_finished)
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)

        # In the app window: Fit2's plots and its tables
        self.plot_view = FitPlotView()
        self.plot_view.values_plot.set_style_owner(self._tool, "Fit2")  # its trace style (#467)
        self.table_view = self.fit2.tables
        self.fit2.results_changed.connect(self.results_changed)
        self.fit2.plot_requested.connect(self._show_plot_values)
        self.fit2.curves_requested.connect(self._show_plot_values)
        self.fit2.table_requested.connect(lambda: self.view_requested.emit("table"))
        self.fit2.review_requested.connect(self.review)
        self.fit2.window_arrays_requested.connect(  # Array ⋯'s toggle (#585)
            lambda on: self.set_config_option("show_window_arrays", bool(on)))
        # The plot follows the array chosen in Fit2
        self.fit2.array_changed.connect(self._plot_selected_array)
        self._plot_selected_array()
        self._load_controls()
        self._refresh_review_combo()

    @property
    def fit_tool(self) -> NMToolFit:
        return self._tool

    # --- the controls and the tool ------------------------------------------

    def func_name(self) -> str | None:
        """The tool's func_name as chosen, e.g. "exp", "poly3"; None for
        "Choose…"."""
        func = self.function_combo.currentData()
        return f"poly{self.degree_spin.value()}" if func == "poly" else func

    @staticmethod
    def _format_bound(value: float) -> str:
        if value == -math.inf:
            return "-inf"
        if value == math.inf:
            return "inf"
        return f"{value:.10g}"

    def _load_controls(self) -> None:
        """The controls show the tool's settings (without saving them)."""
        tool = self._tool
        self._loading = True
        self.fit2.set_window_arrays(tool.show_window_arrays)  # Settings › Fit (#585)
        self._show_points()  # e.g. set by a command (#648)
        self.residuals_box.blockSignals(True)  # Settings › Fit (#589)
        self.residuals_box.setChecked(tool.plot_residuals)
        self.residuals_box.blockSignals(False)
        func = tool.func_name
        self._guesses[func] = {k: f"{v:.10g}" for k, v in (tool.p0 or {}).items()}
        for name, value in (tool.hold or {}).items():
            self._guesses[func][name] = f"{value:.10g}"
        self._holds[func] = set(tool.hold or {})
        if func.startswith("poly"):
            self.degree_spin.setValue(int(func[4:]))
        # "Choose…" at first, unless a command has set the function since
        self._chosen = self._chosen or func != self._initial_func
        shown = ("poly" if func.startswith("poly") else func) if self._chosen else None
        self.function_combo.setCurrentIndex(self.function_combo.findData(shown))
        self.xbgn_edit.setText(self._format_bound(tool.xbgn))
        self.xend_edit.setText(self._format_bound(tool.xend))
        self.weights_edit.setText(tool.weights_prefix)
        x0 = tool.x_origin
        self.x0_edit.setText("" if x0 == self._default_x0(tool.xbgn) else f"{x0:.10g}")
        self._show_function()
        self._loading = False
        self._emit_changed()

    def _show_function(self) -> None:
        """The equation, X0 (Exp, Exp2) and a row per parameter."""
        func = self.func_name()
        self.equation_label.setText(equation(func) if func else CHOOSE_TEXT)
        self.x0_row.setVisible(func in ("exp", "exp2"))
        poly = bool(func) and func.startswith("poly")
        self.degree_label.setVisible(poly)
        self.degree_spin.setVisible(poly)
        self.reset_button.setEnabled(func is not None)
        guesses = self._guesses.get(func, {})
        holds = self._holds.get(func, set())
        table = self.param_table
        table.blockSignals(True)
        table.setRowCount(0)
        for row, name in enumerate(fit_params(func) if func else ()):
            table.insertRow(row)
            shown = (QtCore.Qt.ItemFlag.ItemIsEnabled  # selected and copied, not typed
                     | QtCore.Qt.ItemFlag.ItemIsSelectable)
            item = QtWidgets.QTableWidgetItem(name)
            item.setFlags(shown)
            table.setItem(row, self.NAME, item)
            table.setItem(row, self.GUESS, QtWidgets.QTableWidgetItem(guesses.get(name, "")))
            hold = QtWidgets.QTableWidgetItem("")
            hold.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled
                          | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                          | QtCore.Qt.ItemFlag.ItemIsSelectable)
            hold.setCheckState(QtCore.Qt.CheckState.Checked if name in holds
                               else QtCore.Qt.CheckState.Unchecked)
            table.setItem(row, self.HOLD, hold)
            for column in (self.FIT, self.ERROR):
                value = QtWidgets.QTableWidgetItem("")
                value.setFlags(shown)
                table.setItem(row, column, value)
        table.blockSignals(False)
        self._show_fit_values()

    def _table_values(self) -> tuple[dict[str, str], set[str]]:
        """Each parameter's Guess as typed, and the held ones."""
        guesses, holds = {}, set()
        for row in range(self.param_table.rowCount()):
            name = self.param_table.item(row, self.NAME).text()
            text = self.param_table.item(row, self.GUESS).text().strip()
            if text:
                guesses[name] = text
            if self.param_table.item(row, self.HOLD).checkState() == QtCore.Qt.CheckState.Checked:
                holds.add(name)
        return guesses, holds

    @staticmethod
    def _default_x0(xbgn: float) -> float:
        return xbgn if math.isfinite(xbgn) else 0.0

    def _read_controls(self) -> dict[str, Any]:
        """The tool's settings as typed; raises ValueError (e.g. Hold with no
        Guess)."""
        try:
            xbgn = float(self.xbgn_edit.text().strip() or "-inf")
            xend = float(self.xend_edit.text().strip() or "inf")
        except ValueError as error:
            raise ValueError(f"X bounds must be numbers: {error}") from None
        if xbgn >= xend:
            raise ValueError("X begin must be less than X end")
        func = self.func_name()
        if func is None:  # "Choose…": the X range and weights only
            return {"xbgn": xbgn, "xend": xend,
                    "weights_prefix": self.weights_edit.text().strip()}
        typed, holds = self._table_values()
        guesses = {}
        for name, text in typed.items():
            try:
                guesses[name] = float(text)
            except ValueError:
                raise ValueError(f"{name}'s guess must be a number, not {text!r}") from None
            if not math.isfinite(guesses[name]):
                raise ValueError(f"{name}'s guess must be a number")
        missing = [name for name in fit_params(func) if name in holds and name not in guesses]
        if missing:
            raise ValueError(f"Hold {', '.join(missing)}: enter the value to hold "
                             f"{'it' if len(missing) == 1 else 'them'} at (Guess)")
        if holds and all(name in holds for name in fit_params(func)):
            raise ValueError("Every parameter is held: there's nothing to fit")
        x0_text = self.x0_edit.text().strip()
        try:
            x0 = float(x0_text) if x0_text else self._default_x0(xbgn)
        except ValueError:
            raise ValueError(f"X0 must be a number, not {x0_text!r}") from None
        return {
            "func_name": func, "xbgn": xbgn, "xend": xend,
            "p0": {k: v for k, v in guesses.items() if k not in holds} or None,
            "hold": {k: guesses[k] for k in fit_params(func) if k in holds} or None,
            "x_origin": x0, "weights_prefix": self.weights_edit.text().strip(),
        }

    def _save_controls(self, *_args) -> bool:
        """Save what's typed in the tool: one command for each value changed.
        False (with a warning) if a value isn't valid."""
        if self._loading:
            return True
        try:
            values = self._read_controls()
        except ValueError as error:
            self.show_warning(str(error))
            return False
        tool = self._tool
        changed = False
        for key, value in values.items():
            if getattr(tool, key) != value:
                setattr(tool, key, value)
                changed = True
        if changed:  # the fits drawn were made with other settings
            self._forget_fits()
        self.set_status("Ready")
        self._emit_changed()
        return True

    def _forget_fits(self) -> None:
        self._preview.clear()
        self._run_fits.clear()
        self._failed.clear()
        self._auto = None

    def _emit_changed(self) -> None:
        self.ranges_changed.emit()
        self.marks_changed.emit()
        self._show_fit_values()

    def _on_function_changed(self, *_args) -> None:
        if self._loading:
            return
        # The last function's guesses and holds are kept, for coming back
        if self._chosen:
            guesses, holds = self._table_values()
            previous = self._tool.func_name
            self._guesses[previous], self._holds[previous] = guesses, holds
        first_choice = not self._chosen and self.func_name() is not None
        self._chosen = self._chosen or first_choice
        self._show_function()
        before = self._tool.func_name
        if (self._save_controls() and first_choice and before == self.func_name()):
            # The first choice after "Choose…" is a command even when it's the
            # tool's default (Line), which saving skips as unchanged
            self._tool.func_name = self.func_name()

    def reset_function(self) -> None:
        """Reset: the function's parameters back to their defaults (X range
        -inf to inf, no guesses, none held, X0 at X begin), as Main1's and
        Stats1's; the weights stay."""
        func = self.func_name()
        if func is None:
            return
        self._guesses[func], self._holds[func] = {}, set()
        self._loading = True
        self.xbgn_edit.setText(self._format_bound(-math.inf))
        self.xend_edit.setText(self._format_bound(math.inf))
        self.x0_edit.clear()
        self._loading = False
        self._show_function()
        self._save_controls()

    def _on_param_edited(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() in (self.GUESS, self.HOLD):
            self._save_controls()

    def refresh(self) -> None:
        self._auto = None  # the data may have changed
        self._load_controls()  # e.g. set by a command
        self.fit2.refresh()
        self._refresh_review_combo()
        self._update_output_prefix()  # e.g. arrays added or deleted

    # --- the Output prefix (#638) ---------------------------------------------

    def _on_selection_changed(self, selection: dict[str, Any]) -> None:
        super()._on_selection_changed(selection)
        self._update_output_prefix()

    def _set_fit_info(self, text: str) -> None:
        """The trace's fit, e.g. "RecordA3: R² = 0.998, 200 points (saved)";
        hidden while there's none, the table taking its line."""
        self.fit_info_label.setText(text)
        self.fit_info_label.setVisible(bool(text))

    def _show_points(self) -> None:
        """The Points box shows the tool's fit curve points (no command)."""
        spin = getattr(self, "points_spin", None)
        if spin is not None and spin.value() != self._tool.results_fit_npts:
            spin.blockSignals(True)
            spin.setValue(self._tool.results_fit_npts)
            spin.blockSignals(False)

    def typed_output_prefix(self) -> str | None:
        """The output prefix typed in Fit1, or None (the one suggested)."""
        edit = getattr(self, "output_prefix_edit", None)
        return (edit.text().strip() or None) if edit is not None else None

    def _run_refused(self) -> str | None:
        return getattr(self, "_prefix_refused", None)

    @staticmethod
    def _saves_text(prefixes: dict[str, str], names: list[str]) -> str:
        """e.g. "Saves Fit1_RecordA0 … and Res1_RecordA0 …" (short: the
        parameter table keeps its height)."""
        more = " …" if len(names) > 1 else ""
        parts = [prefix + names[0] + more for prefix in prefixes.values() if names]
        return "Saves " + " and ".join(parts) if parts else ""

    def _update_output_prefix(self, *_args) -> None:
        """The Output prefix row, while Fit Preferences save fit curves or
        residuals: the suggested prefix (greyed), what the run would save,
        or why it can't (Run greyed); and why a prefix was skipped (arrays
        Fit didn't make)."""
        if not hasattr(self, "output_row"):
            return
        shown = bool(self._tool.curve_kinds())
        self.output_row.setVisible(shown)
        curves = "Fit_" in self._tool.curve_kinds()  # points: the curves' only
        self.points_label.setVisible(curves)
        self.points_spin.setVisible(curves)
        self._prefix_refused = None
        if not shown:
            self._lock_run()
            return
        note, warn, suggested, enabled = "", False, "", True
        try:
            planned = self._run_batches()
            targets = self._selected_targets() if planned is None else []
        except RuntimeError:
            planned, targets = None, []
        saves = ""
        if planned is not None:  # All Sets / All Groups: each its own
            enabled, suggested = False, "suggested"
            saves = "All Sets / All Groups: each run's prefix is suggested"
        elif targets and (folder := next(
                (t.get("folder") for t in targets if t.get("folder") is not None),
                self.selection.get("folder"))) is not None:
            names = self._tool.target_names(targets)
            plan = self._tool.curves_plan(folder, names)  # the one suggested
            suggested = plan["suggested"]
            typed = self.typed_output_prefix()
            try:
                if typed is not None:
                    plan = self._tool.curves_plan(folder, names, typed)
            except (TypeError, ValueError) as error:
                note, warn = str(error), True
                self._prefix_refused = note
            else:
                saves = self._saves_text(plan["prefixes"], names)
                if typed is None and plan["skipped"]:  # why not Fit_ (#638)
                    skipped, array = plan["skipped"][0]
                    note = "%s holds arrays Fit didn't make (%s): %s suggested" % (
                        skipped, array, suggested)
        self._lock_run()
        self.output_prefix_edit.setEnabled(enabled)
        self.output_prefix_edit.setPlaceholderText(suggested)
        self.output_prefix_edit.setToolTip(
            (saves + "\n\n" if saves else "")
            + "The fit curves' names start with this (their data series in the "
            "folder). The residuals' start with Res in place of Fit (Fit1_: "
            "Res1_), or Res_ before it (Exp_: Res_Exp_). Empty: the one "
            "suggested; or type your own")
        self.output_note.setText(("⚠ " if warn else "") + note)
        self.output_note.setVisible(bool(note))
        self.output_note.setStyleSheet("color: #b45309;" if warn else "")

    def _on_run_clicked(self) -> None:
        """Run: the typed Output prefix for this run (nm.fit.output_prefix
        = ..., #638), unless it's All Sets / All Groups (each suggested)."""
        if not self._running and not self._editing() and self._run_refused() is None:
            typed = self.typed_output_prefix()
            if typed is not None and self._tool.curve_kinds() and self._run_batches() is None:
                try:
                    self._tool.output_prefix = typed
                except (TypeError, ValueError) as error:
                    self.show_warning(str(error))
                    return
        super()._on_run_clicked()

    # --- the fits shown: Fit this trace, the last run's, or Auto fit ----------

    def set_trace(self, data) -> None:
        self._trace = data
        if self._guess is not None and self._guess[0] is not data:
            self._guess = None  # Plot guess: once, for the trace it was for
        if self._folder() is not self._review_folder:  # another folder: its runs
            self._refresh_review_combo()
        self._use_saved_range(data)
        self._update_review_buttons()
        self._show_fit_values()

    def _use_saved_range(self, data) -> None:
        """Edit on (#585): a trace with a saved fit sets X begin and X end
        to the range it was fitted with, to fit it again as it was (a trace
        not fitted keeps them)."""
        reviewed = self.reviewed()
        if reviewed is None or data is None or self.running:
            return
        try:
            saved = self._tool.saved_range(reviewed, data)
        except (ValueError, KeyError):
            return
        if saved is None or saved == (self._tool.xbgn, self._tool.xend):
            return
        self.xbgn_edit.setText(self._format_bound(saved[0]))
        self.xend_edit.setText(self._format_bound(saved[1]))
        self._save_controls()

    def fit_of(self, data) -> dict | None:
        """The fit to show for *data* (the trace shown): the run's (while
        running too), Fit this trace's, or, with Auto fit, a new one."""
        if data is None or data.nparray is None or self.func_name() is None:
            return None
        name = data.name
        tool = self._tool
        # As it's fitted; not the last run's, still in the tool until this
        # one starts (e.g. Gauss's, read as Line's: KeyError 'slope')
        if (self.running and tool._epoch_names is not self._last_run_names
                and name in tool._epoch_names):
            index = len(tool._epoch_names) - 1 - tool._epoch_names[::-1].index(name)
            return tool._fit_results[index]
        if self._guess_for(data) is not None:  # Plot guess: not fitted (#580)
            return None
        reviewed = self.reviewed()
        if reviewed is not None:  # (#578, #581)
            if name in self._preview:  # Fit this trace's: Save saves it
                return self._preview[name]
            if self._subfolder_function(reviewed.name) != tool.func_name:
                return None  # another function's (e.g. as a new subfolder is made)
            try:
                saved = self._tool.saved_fit(reviewed, data)
            except (ValueError, KeyError):
                saved = None
            if saved is not None or not tool.auto_fit:
                return saved
            if self._review_status(data) == "cleared":  # Clear: stays NaN
                return None
            return self._auto_fit(data)  # none saved: Auto fit's (Save saves it)
        if name in self._run_fits:
            return self._run_fits[name][1]
        if name in self._preview:
            return self._preview[name]
        if tool.auto_fit:
            return self._auto_fit(data)
        return None

    def _auto_fit(self, data) -> dict | None:
        """Auto fit's fit of *data*, once per trace (the Plot and the table
        both ask)."""
        if self._auto is None or self._auto[0] is not data:
            try:
                result = self._fit(data)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                result = None
            self._auto = (data, result)
        return self._auto[1]

    def _fit(self, data) -> dict:
        """A fit of *data* with the tool's settings, saving nothing."""
        weights = self._tool.weights_for(data, self.selection.get("folder"))
        return self._tool.fit_data(data, weights)

    def fit_this_trace(self) -> dict | None:
        """Fit the trace shown: its curve on the Plot and its values in the
        table (nothing saved). None (and why) if it can't."""
        data = self._trace
        if self.func_name() is None:
            self.show_warning("Choose a function to fit")
            return None
        if data is None or data.nparray is None:
            self.show_warning("No trace to fit")
            return None
        if not self._save_controls():
            return None
        self._guess = None  # the fit replaces Plot guess's curve
        try:
            result = self._fit(data)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            self._preview.pop(data.name, None)
            self._failed[data.name] = str(error)
            self.marks_changed.emit()
            self._show_fit_values()
            return None
        if not result.get("converged", True):
            self._preview.pop(data.name, None)
            self._failed[data.name] = "it didn't converge: try other guesses"
            self.marks_changed.emit()
            self._show_fit_values()
            return None
        self._failed.pop(data.name, None)
        self._preview[data.name] = result
        self._run_fits.pop(data.name, None)  # this one's newer
        self.marks_changed.emit()
        self._show_fit_values()
        return result

    def use_as_guesses(self) -> None:
        """The Fit column's values become the guesses (held ones keep theirs)."""
        fit = self._shown_fit
        if fit is None:
            return
        values = self._fit_values(fit)
        table = self.param_table
        table.blockSignals(True)
        for row in range(table.rowCount()):
            name = table.item(row, self.NAME).text()
            held = table.item(row, self.HOLD).checkState() == QtCore.Qt.CheckState.Checked
            if name in values and not held and math.isfinite(values[name][0]):
                table.item(row, self.GUESS).setText(f"{values[name][0]:.6g}")
        table.blockSignals(False)
        self._save_controls()

    def _fit_values(self, result: dict) -> dict[str, tuple[float, float]]:
        from pyneuromatic.tools.nm_tool_fit import _result_values
        return _result_values(self._tool.func_name, result)

    def _show_fit_values(self) -> None:
        """The Fit column and R² for the trace shown (blank: no fit)."""
        data = self._trace
        fit = self.fit_of(data) if data is not None else None
        if fit is not None and not fit.get("converged", True):
            fit = None
        self._shown_fit = fit
        values = self._fit_values(fit) if fit is not None else {}
        held = set(self._tool.hold or {})
        table = self.param_table
        table.blockSignals(True)
        for row in range(table.rowCount()):
            name = table.item(row, self.NAME).text()
            fit_text = error_text = ""
            fit_full = error_full = None  # what Copy copies: every digit
            if name in values:
                value, error = values[name]
                fit_text, fit_full = f"{value:.6g}", repr(float(value))
                if name in held:
                    error_text = "held"
                elif math.isfinite(error):
                    error_text, error_full = f"{error:.3g}", repr(float(error))
            for column, text, full in ((self.FIT, fit_text, fit_full),
                                       (self.ERROR, error_text, error_full)):
                item = table.item(row, column)
                item.setText(text)
                item.setData(QtCore.Qt.ItemDataRole.UserRole, full)
        table.blockSignals(False)
        self.use_fit_action.setEnabled(fit is not None)
        self._update_review_buttons()  # Save: a fit shown, not saved
        self.plot_guess_action.setEnabled(
            data is not None and data.nparray is not None and self.func_name() in self.NONLINEAR)
        if self._guess_for(data) is not None:
            self._set_fit_info(f"{data.name}: Guess (not fitted)")
        elif fit is not None and data is not None:
            points = fit.get("n")
            saved = ("" if self.reviewed() is None  # Edit off: nothing to save
                     else " (saved)" if fit.get("saved") else " (not saved)")
            self._set_fit_info(
                f"{data.name}: R² = {fit['r2']:.6g}"
                + (f", {points} points" if points is not None else "") + saved)
        elif data is not None and self.reviewed() is not None:
            status = self._review_status(data)
            self._set_fit_info({
                "failed": f"{data.name}: the fit failed (NaN)",
                "cleared": f"{data.name}: cleared",
                "absent": f"{data.name}: not fitted in this run",
                "not fitted": f"{data.name}: not fitted"
                              + ("" if self._manual_subfolder() else " in this run"),
                "omitted": f"{data.name}: omitted from this run",
            }.get(status, ""))
        elif data is not None and data.name in self._failed:
            self._set_fit_info(
                f"{data.name}: the fit failed ({self._failed[data.name]})")
        else:
            self._set_fit_info("")

    def _cell_text(self, row: int, column: int) -> str:
        item = self.param_table.item(row, column)
        if item is None:
            return ""
        if column == self.HOLD:
            return "held" if item.checkState() == QtCore.Qt.CheckState.Checked else ""
        full = item.data(QtCore.Qt.ItemDataRole.UserRole)  # Fit, ±: full precision
        return full if full is not None else item.text()

    def copy_selected(self) -> str:
        """The selected cells to the clipboard, tab-separated (a line per
        row, a tab between columns: a spreadsheet's paste)."""
        cells = sorted((i.row(), i.column()) for i in self.param_table.selectedIndexes())
        if not cells:
            return ""
        rows = sorted({r for r, _c in cells})
        columns = sorted({c for _r, c in cells})
        chosen = set(cells)
        text = "\n".join("\t".join(self._cell_text(r, c) if (r, c) in chosen else ""
                                    for c in columns) for r in rows)
        QtWidgets.QApplication.clipboard().setText(text)
        return text

    def copy_table(self) -> str:
        """The whole table, with its headers, to the clipboard."""
        table = self.param_table
        lines = ["\t".join(table.horizontalHeaderItem(c).text()
                           for c in range(table.columnCount()))]
        lines += ["\t".join(self._cell_text(r, c) for c in range(table.columnCount()))
                  for r in range(table.rowCount())]
        text = "\n".join(lines)
        QtWidgets.QApplication.clipboard().setText(text)
        return text

    # --- the Plot: X range and the fitted curve ---------------------------------

    def plot_ranges(self) -> list[PlotRange]:
        return [PlotRange("range", "Fit X range", self._tool.xbgn, self._tool.xend,
                          self.RANGE_COLOR)]

    def set_plot_range(self, key: str, xbgn: float, xend: float, final: bool) -> None:
        """A dragged range: X begin / X end follow, saved when released."""
        self.xbgn_edit.setText(self._format_bound(xbgn))
        self.xend_edit.setText(self._format_bound(xend))
        if final:
            self._save_controls()

    def fit_saved(self, data, fit: dict | None) -> bool:
        """*fit* (the one shown for *data*) is saved in the subfolder Edit
        shows (green). With Edit off nothing is: a run's fits, Fit this
        trace's and Auto fit's are red, as Spike1's crossings (#604)."""
        if fit is None or data is None or self.reviewed() is None:
            return False
        return bool(fit.get("saved"))

    def plot_marks(self, data) -> list[PlotMark]:
        """The fitted curve of the trace shown, if it has one, or Plot
        guess's curve (red, #580): green if saved (#604), else red; its
        residuals the same."""
        marks = []
        guess = self._guess_for(data)
        if guess is not None:
            x, y = guess
            return [PlotMark("line", [float(v) for v in x], [float(v) for v in y],
                             self.CURVE_COLOR, label="guess")]
        fit = self.fit_of(data)
        if fit is None or not fit.get("converged", True):
            return marks
        x, y = fit["curve"] if "curve" in fit else self._tool.fit_curve(data, fit)
        if len(x) == 0:
            return marks
        color = self.SAVED_COLOR if self.fit_saved(data, fit) else self.CURVE_COLOR
        marks.append(PlotMark("line", [float(v) for v in x], [float(v) for v in y],
                              color, label="fit"))
        # Its residuals, in the pane above the trace (#589)
        if self._tool.plot_residuals and "residuals" in fit and "x" in fit:
            rx = np.asarray(fit["x"], dtype=float)
            ry = np.asarray(fit["residuals"], dtype=float)
            if rx.size and rx.size == ry.size:
                marks.append(PlotMark("residuals", rx.tolist(), ry.tolist(),
                                      color, label="residuals"))
        return marks

    def residuals_pane(self) -> bool:
        """The Plot keeps a residuals pane above the trace (#589): Settings ›
        Fit's "Plot residuals above the trace"."""
        return bool(self._tool.plot_residuals)

    def plot_guess(self) -> bool:
        """Plot guess (#580): draw the curve the guesses make over the trace
        shown, once, in place of its fit (the Fit column empty). A fit,
        another trace, function or X range replaces it; an edited guess
        isn't redrawn until Plot guess again. False (and why) if it can't."""
        data = self._trace
        if data is None or data.nparray is None:
            self.show_warning("No trace shown")
            return False
        if self.func_name() not in self.NONLINEAR:
            self.show_warning("Line and Poly fits don't start from guesses")
            return False
        if not self._save_controls():
            return False
        try:
            x, y = self._tool.guess_curve(data)
        except (ValueError, FloatingPointError) as error:
            self.show_warning(f"No guess to plot: {error}")
            return False
        tool = self._tool
        self._guess = (data, tool.func_name, tool.xbgn, tool.xend, x, y)
        self.marks_changed.emit()
        self._show_fit_values()
        return True

    def _guess_for(self, data) -> tuple | None:
        """Plot guess's (x, y) if it's for *data* and still stands (the same
        function and X range); else None."""
        guess, tool = self._guess, self._tool
        if guess is None or data is None or guess[0] is not data:
            return None
        if guess[1:4] != (tool.func_name, tool.xbgn, tool.xend):
            return None
        return guess[4], guess[5]

    # --- Review a run's fits (#578) ----------------------------------------------

    def _subfolder_menu_button(self) -> QtWidgets.QToolButton:
        """The Subfolder ⋯ menu (#583): New Subfolder…, and Fit2's subfolder
        actions, for the subfolder edited."""
        menu = QtWidgets.QMenu("Subfolder", self)
        menu.setToolTipsVisible(True)
        self.new_subfolder_action = menu.addAction("New Subfolder…")
        self.new_subfolder_action.setToolTip(
            "A new empty Fit subfolder, for manual fitting")
        menu.addSeparator()
        self.rename_subfolder_action = menu.addAction("Rename…")
        self.rename_subfolder_action.setToolTip(
            "Rename the subfolder (its name keeps Fit_)")
        self.copy_subfolder_action = menu.addAction("Copy…")
        self.copy_subfolder_action.setToolTip("Copy the subfolder")
        self.notes_subfolder_action = menu.addAction("Notes…")
        self.notes_subfolder_action.setToolTip(
            "Show, add, edit, delete the subfolder's notes")
        self.delete_subfolder_action = menu.addAction("Delete…")
        self.delete_subfolder_action.setToolTip("Delete the subfolder and its data")
        menu.addSeparator()
        self.fit2_subfolder_action = menu.addAction("Show in Fit2")
        self.fit2_subfolder_action.setToolTip(
            "Show the subfolder in Fit2")
        self.browse_subfolder_action = menu.addAction("Show in Browser")
        self.browse_subfolder_action.setToolTip("Show the subfolder in the browser")
        self.subfolder_menu = menu
        menu.aboutToShow.connect(self._update_subfolder_actions)
        self.new_subfolder_action.triggered.connect(lambda: self.new_subfolder(ask=True))
        self.rename_subfolder_action.triggered.connect(lambda: self.rename_subfolder())
        self.copy_subfolder_action.triggered.connect(lambda: self.copy_subfolder())
        self.notes_subfolder_action.triggered.connect(lambda: self.subfolder_notes())
        self.delete_subfolder_action.triggered.connect(lambda: self.delete_subfolder())
        self.fit2_subfolder_action.triggered.connect(lambda: self.show_in_fit2())
        self.browse_subfolder_action.triggered.connect(lambda: self.subfolder_in_browser())
        self.subfolder_menu_button = menu_button(menu, "Subfolder actions", self)
        return self.subfolder_menu_button

    def _step_button(self, where: str, tip: str) -> QtWidgets.QToolButton:
        """< or > (#587): steps the Plot's trace, as its < > do (its step,
        its first and last); the app gives it the Plot's icon."""
        button = QtWidgets.QToolButton(self)
        button.setText("<" if where == "previous" else ">")
        button.setToolTip(tip)
        button.setFixedSize(28, 28)
        button.setEnabled(False)  # until the Plot says there's somewhere to go
        button.clicked.connect(lambda _checked=False: self.trace_step_requested.emit(where))
        return button

    def set_step_icons(self, previous: QtGui.QIcon, next_: QtGui.QIcon) -> None:
        """The Plot's < > icons, on Fit1's < > too (#587)."""
        for button, icon in ((self.previous_trace_button, previous),
                             (self.next_trace_button, next_)):
            button.setIcon(icon)
            button.setIconSize(QtCore.QSize(22, 22))

    def set_step_enabled(self, previous: bool, next_: bool) -> None:
        """As the Plot's < >: greyed out with nowhere to go (#587)."""
        self.previous_trace_button.setEnabled(previous)
        self.next_trace_button.setEnabled(next_)

    _review_folder = None  # the folder whose Fit subfolders are listed
    _edited = None  # the subfolder chosen: followed when renamed (#583)
    _named = False  # review(name): that subfolder, whatever function is chosen

    def _folder(self):
        folder = self.selection.get("folder") if self.selection else None
        return folder if folder is not None and hasattr(folder, "toolfolders") else None

    def reviewed(self):
        """The Fit subfolder reviewed, or None (Review off)."""
        if not self.review_box.isChecked():
            return None
        folder, name = self._folder(), self.review_combo.currentData()
        if folder is None or name is None:
            return None
        return folder.toolfolders.get(name)

    def _manual_subfolder(self) -> bool:
        """True if the subfolder is fitted by hand (made by New…, #581)."""
        reviewed = self.reviewed()
        try:
            return reviewed is not None and self._tool.run_settings(reviewed)["manual"]
        except ValueError:
            return False

    def _refresh_review_combo(self, select: str | None = None) -> None:
        """List the folder's Fit subfolders, keeping the one chosen (else
        *select*, else the newest)."""
        folder = self._folder()
        names = ([n for n in folder.toolfolders.keys() if n.startswith("Fit_")]
                 if folder is not None else [])
        previous = self.review_combo.currentData()
        gone = False  # the subfolder edited, deleted (#583)
        if folder is not self._review_folder:
            previous = None  # another folder's runs
        elif previous is not None and previous not in names:
            # Renamed (e.g. ⋯ › Rename…): its new name; else deleted
            previous = next((n for n in names
                             if folder.toolfolders.get(n) is self._edited), None)
            gone = previous is None
        self._review_folder = folder
        chosen = select if select in names else previous if previous in names else (
            None if gone else names[-1] if names else None)
        self.review_combo.blockSignals(True)
        self.review_combo.clear()
        for name in names:
            self.review_combo.addItem(name, name)
            self.review_combo.setItemData(
                self.review_combo.count() - 1, self._kind_tip(name),
                QtCore.Qt.ItemDataRole.ToolTipRole)
        fit_names_width(self.review_combo, names, "Fit_")  # as Fit2's
        self.review_combo.setCurrentIndex(names.index(chosen) if chosen else -1)
        self._edited = folder.toolfolders.get(chosen) if chosen else None
        self.review_combo.blockSignals(False)
        # Edit: whenever there's a folder (⋯ › New Subfolder… makes its
        # first subfolder); the picker and ⋯, while Edit is on. Its subfolder
        # deleted: Edit off, not another's fits edited instead
        self.review_box.setEnabled(folder is not None)
        if (folder is None or (gone and chosen is None)) and self.review_box.isChecked():
            self.review_box.setChecked(False)
        self._enable_picker()
        if self.review_box.isChecked() and chosen != previous:
            self._apply_run_settings()
            self._lock_for_review(self.reviewed() is not None)
        self._update_review_buttons()

    def _enable_picker(self) -> None:
        on = self.review_box.isChecked() and self.review_box.isEnabled()
        self.review_combo.setEnabled(on)
        self.subfolder_menu_button.setEnabled(on)
        self._update_subfolder_actions()
        self._show_subfolder_kind()
        self._lock_run()  # Run greyed out while editing (#604), as Spike1's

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

    def _kind_tip(self, name: str) -> str:
        kind = self._subfolder_kind(name)
        return {"Manual": "Made by New Subfolder…, to fit by hand",
                "Run": "Made by Run"}.get(kind, "")

    def _show_subfolder_kind(self) -> None:
        """Beside ⋯: how the subfolder in the dropdown was made."""
        name = self.review_combo.currentData()
        self.subfolder_kind_label.setText(self._subfolder_kind(name))
        self.subfolder_kind_label.setToolTip(self._kind_tip(name) if name else "")

    def _update_subfolder_actions(self) -> None:
        """⋯: New Subfolder…, always; the rest, for a subfolder chosen."""
        chosen = self.reviewed() is not None
        shared = chosen and self.fit2.has_folder_actions()
        self.new_subfolder_action.setEnabled(True)
        for action in (self.rename_subfolder_action, self.copy_subfolder_action,
                       self.delete_subfolder_action, self.browse_subfolder_action):
            action.setEnabled(shared)
        self.notes_subfolder_action.setEnabled(chosen)
        self.fit2_subfolder_action.setEnabled(chosen)

    def review(self, name: str) -> None:
        """Edit Fit subfolder *name* in Fit1 (Fit2's Edit in Fit1)."""
        self._refresh_review_combo(select=name)
        index = self.review_combo.findData(name)
        if index < 0:
            return
        self._named = True  # this one, whatever function is chosen
        try:
            self.review_combo.setCurrentIndex(index)
            self.review_box.setChecked(True)
        finally:
            self._named = False
        self.mode_tabs.setCurrentWidget(self.fit1_page)

    def _on_review_toggled(self, on: bool) -> None:
        if on and not self._edit_the_function_chosen():
            return  # a new subfolder made (edited), or Edit off again
        if on:
            self._apply_run_settings()
        self._enable_picker()
        # Its function, locked; none chosen yet: not locked
        self._lock_for_review(on and self.reviewed() is not None)
        self._emit_changed()
        if on and self.review_combo.count() == 0 and self._folder() is not None:
            self._offer_new_subfolder()

    def _subfolder_function(self, name: str) -> str | None:
        folder = self._folder()
        toolfolder = folder.toolfolders.get(name) if folder is not None else None
        try:
            return self._tool.run_settings(toolfolder)["func_name"] if toolfolder else None
        except ValueError:
            return None

    def _fits_the_choice(self, name: str, func: str) -> bool:
        """Subfolder *name* has function *func* and the trace shown (e.g.
        not another channel's)."""
        if self._subfolder_function(name) != func:
            return False
        folder = self._folder()
        if self._trace is None or folder is None:
            return True
        try:
            return self._tool.fit_status(folder.toolfolders[name], self._trace) != "absent"
        except (ValueError, KeyError):
            return False

    def _edit_the_function_chosen(self) -> bool:
        """Edit on, with a function chosen: the dropdown's subfolder if it
        has it and the trace shown, else the newest that does, else offer
        to make one (as New Subfolder…; Cancel: Edit off). False if it made
        one or turned Edit off (nothing more to do)."""
        func, name = self.func_name(), self.review_combo.currentData()
        if (self._named or func is None or name is None
                or self._fits_the_choice(name, func)):
            return True
        names = [self.review_combo.itemData(i) for i in range(self.review_combo.count())]
        match = next((n for n in reversed(names) if self._fits_the_choice(n, func)), None)
        if match is not None:  # the newest with it
            self.review_combo.blockSignals(True)
            self.review_combo.setCurrentIndex(self.review_combo.findData(match))
            self.review_combo.blockSignals(False)
            folder = self._folder()
            self._edited = folder.toolfolders.get(match) if folder is not None else None
            return True
        try:
            if self._scope_runs() is not None:
                raise RuntimeError("choose one channel, Epoch Set or Group")
            targets = self._selected_targets()
            if not targets:
                raise RuntimeError("nothing selected to fit")
        except RuntimeError as error:
            self.show_warning(f"No Fit subfolders for {self.function_combo.currentText()}: "
                              f"{error}")
            self.review_box.setChecked(False)
            return False
        label = self.function_combo.currentText()
        if self._confirm("New Subfolder", f"No {label} Fit subfolder for this selection "
                         "yet. Make a new one to fit by hand?\n\n"
                         + self._new_subfolder_text(targets)):
            if self.new_subfolder() is not None:  # asked already
                self._enable_picker()
                return False
        self.review_box.setChecked(False)
        return False

    def _offer_new_subfolder(self) -> None:
        """Edit on, no Fit subfolders yet: offer to make one (as ⋯ › New
        Subfolder…); Cancel turns Edit off again. With no function, or a
        selection that makes several, says how instead."""
        if self.func_name() is None:
            self.set_status("No Fit subfolders: choose a function, then "
                            "⋯ › New Subfolder…")
            return
        if self._scope_runs() is not None:
            self.set_status("No Fit subfolders: choose one channel, Epoch Set or "
                            "Group, then ⋯ › New Subfolder…")
            return
        try:
            targets = self._selected_targets()
        except RuntimeError as error:
            self.show_warning(str(error))
            return
        if not targets:
            self.set_status("No Fit subfolders: nothing selected to fit")
            return
        if not self._confirm("New Subfolder", "No Fit subfolders yet. Make a new "
                             "one to fit by hand?\n\n" + self._new_subfolder_text(targets)):
            self.review_box.setChecked(False)
            return
        self.new_subfolder()  # asked already

    def _new_subfolder_text(self, targets: list) -> str:
        """What New Subfolder… makes, e.g. "Exp · Record · channel A ·
        All epochs (3 traces)"."""
        source, args = self._run_selection_args(targets, self.selection)
        parts = [self.function_combo.currentText(), getattr(source, "name", str(source))]
        if "channel" in args:
            parts.append(f"channel {args['channel']}")
            epochs = args.get("epochs")
            if epochs == "all":
                parts.append("All epochs")
            elif epochs is not None:
                parts.append(str(epochs))
            if args.get("group") is not None:
                parts.append(f"Group {args['group']}")
        else:
            parts.append(str(args.get("data")))
        n = len(targets)
        return " · ".join(parts) + f" ({n} trace{'s' * (n != 1)})"

    def _on_review_folder_changed(self, _index: int) -> None:
        name = self.review_combo.currentData()
        folder = self._folder()
        self._edited = folder.toolfolders.get(name) if folder and name else None
        self._update_subfolder_actions()
        self._show_subfolder_kind()
        if name is not None and not self.review_box.isChecked():
            self.review_box.setChecked(True)  # chosen (Edit in Fit1): edited
            return
        if self.review_box.isChecked():
            self._apply_run_settings()
            self._lock_for_review(self.reviewed() is not None)
        self._update_review_buttons()
        self._emit_changed()

    def _apply_run_settings(self) -> None:
        """The run's function, X range, X0 and weights, in the tool and here
        (a command each that changes), so the table's rows match the run."""
        reviewed = self.reviewed()
        if reviewed is None:
            return
        try:
            settings = self._tool.run_settings(reviewed)
        except ValueError as error:
            self.show_warning(str(error))
            return
        tool = self._tool
        for key, value in settings.items():
            if key == "manual":  # how it was made, not a setting
                continue
            if key == "x_origin" and settings["func_name"] not in ("exp", "exp2"):
                continue
            if value != getattr(tool, key) and (key != "func_name" or value):
                setattr(tool, key, value)
        self._chosen = True
        self._forget_fits()
        self._load_controls()
        self._lock_for_review(True)

    def _lock_for_review(self, on: bool) -> None:
        """With Edit on: its function, locked (the rest editable)."""
        for widget in (self.function_combo, self.degree_spin, self.reset_button):
            widget.setEnabled(not on)
        if not on:
            self.reset_button.setEnabled(self.func_name() is not None)
        self._update_review_buttons()

    def _review_status(self, data) -> str:
        reviewed = self.reviewed()
        if reviewed is None or data is None:
            return "absent"
        try:
            return self._tool.fit_status(reviewed, data)
        except (ValueError, KeyError):
            return "absent"

    def _update_review_buttons(self) -> None:
        """Save: a fit shown that isn't saved, for a trace in the subfolder;
        Clear: a trace saved (or failed)."""
        status = self._review_status(self._trace)
        fit = self._shown_fit
        self.save_fit_button.setEnabled(
            status != "absent" and fit is not None and not fit.get("saved"))
        self.clear_fit_button.setEnabled(status in ("fitted", "failed"))

    def _confirm(self, title: str, text: str) -> bool:
        """Ask before a change that can't be undone (replaced in tests); OK
        is the default (Return), Cancel still a click or Esc away."""
        answer = QtWidgets.QMessageBox.question(
            self, title, text,
            QtWidgets.QMessageBox.StandardButton.Ok | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Ok)
        return answer == QtWidgets.QMessageBox.StandardButton.Ok

    def _after_review_change(self) -> None:
        """A row changed: the Plot, the table and Fit2 show it."""
        self.fit2.refresh()
        self._update_review_buttons()
        self.marks_changed.emit()
        self._show_fit_values()

    def clear_this_fit(self) -> bool:
        """Clear (#578): the trace's fit in the subfolder reviewed, asked first."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None:
            return False
        # Settings › Fit: "Ask before Clear" (on by default)
        if self._tool.confirm_clear and not self._confirm(
                "Clear Fit", f"Clear {data.name}'s fit in {reviewed.name}? "
                "Its row becomes NaN and its Fit_ and Res_ arrays are "
                "deleted (Fit this trace and Save can fit it again)."):
            return False
        try:
            self._tool.clear_fit(reviewed, data.name)
        except ValueError as error:
            self.show_warning(str(error))
            return False
        self._preview.pop(data.name, None)
        self._auto = None  # Auto fit doesn't fit it again
        self.set_status("Ready")  # "cleared": Fit1's line says it
        self._after_review_change()
        return True

    def save_this_fit(self) -> dict | None:
        """Save (#581): the fit shown (Fit this trace's, or Auto fit's) in the
        trace's row of the subfolder; nm.fit.save_fit fits it again, with the
        same settings, so the command repeats it."""
        reviewed, data = self.reviewed(), self._trace
        if reviewed is None or data is None or not self._save_controls():
            return None
        try:
            result = self._tool.save_fit(reviewed, data)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            self.show_warning(f"{data.name} not saved: {error}")
            return None
        self._preview.pop(data.name, None)  # saved: the subfolder's shown
        self._failed.pop(data.name, None)
        self._after_review_change()  # its R²: Fit1's line says it
        if self._tool.auto_advance:  # Settings › Fit: on to the next (#581)
            self.trace_step_requested.emit("next")
        return result

    def new_subfolder(self, ask: bool = False) -> str | None:
        """⋯ › New Subfolder… (#581, #583): an empty Fit subfolder for the
        strip's selection (nm.fit.new_results), edited (Edit on). With *ask*,
        what it makes is shown first, to OK (the ⋯ menu's). Its name, or
        None (and why; or cancelled)."""
        try:
            if self.func_name() is None:
                raise RuntimeError(CHOOSE_TEXT)
            if not self._save_controls():
                raise RuntimeError(self.warnings[-1] if self.warnings else "Check the settings")
            if self._scope_runs() is not None:
                raise RuntimeError("New Subfolder… makes one subfolder: choose one channel, "
                                   "Epoch Set or Group")
            targets = self._selected_targets()
            if not targets:
                raise RuntimeError("Nothing selected to fit")
            if ask and not self._confirm(
                    "New Subfolder", "Make a new Fit subfolder to fit by hand?\n\n"
                    + self._new_subfolder_text(targets)):
                return None
            source, args = self._run_selection_args(targets, self.selection)
            folder = self._tool.new_results(source, **args)
        except (RuntimeError, ValueError) as error:
            self.show_warning(str(error))
            return None
        self.fit2.refresh()
        self.review(folder.name)
        self.set_status(f"New subfolder {folder.name}: fit each trace, then Save")
        return folder.name

    # --- the Subfolder ⋯ menu's actions (#583): Fit2's, for the one edited ---

    def rename_subfolder(self) -> str | None:
        """Rename… (the strip's prompt, starting on the subfolder edited);
        still edited, by its new name."""
        name = self.fit2.rename_subfolder(self.reviewed())
        self._refresh_review_combo()  # followed (_edited)
        return name

    def copy_subfolder(self) -> str | None:
        """Copy… (the strip's prompt, starting on the subfolder edited); the
        original still edited."""
        name = self.fit2.copy_subfolder(self.reviewed())
        self._refresh_review_combo()
        return name

    def delete_subfolder(self) -> bool:
        """Delete… (the strip's prompt, starting on the subfolder edited);
        if it's deleted, Edit is turned off."""
        deleted = self.fit2.delete_subfolder(self.reviewed())
        self._refresh_review_combo()
        return deleted

    def subfolder_notes(self) -> None:
        self.fit2.show_subfolder_notes(self.reviewed())

    def subfolder_in_browser(self) -> None:
        self.fit2.show_subfolder_in_browser(self.reviewed())

    def show_in_fit2(self) -> None:
        """Show in Fit2: the subfolder edited, in Fit2 (as Edit in Fit1's
        counterpart)."""
        reviewed = self.reviewed()
        if reviewed is not None:
            self.fit2.show_toolfolder(reviewed)
            self.mode_tabs.setCurrentWidget(self.fit2)

    # --- Run -------------------------------------------------------------------

    def check_run(self) -> None:
        self._last_run_names = self._tool._epoch_names  # replaced as the run starts
        if self.func_name() is None:
            raise RuntimeError(CHOOSE_TEXT)
        if not self._save_controls():
            raise RuntimeError(self.warnings[-1] if self.warnings else "Check the settings")

    def check_results(self) -> None:
        failed = sum(r is None for r in self._tool._fit_results)
        if failed:
            n = len(self._tool._fit_results)
            self.show_warning(f"{failed} of {n} fits failed (NaN in their rows)")

    def show_run_results(self) -> None:
        """Each trace's fit, drawn while stepping."""
        tool = self._tool
        self._run_fits = {name: (data, result) for name, data, result in
                          zip(tool._epoch_names, tool._fit_data, tool._fit_results)}
        self._preview.clear()

    def _on_run_finished(self, succeeded: bool) -> None:
        self._tool.output_prefix = None  # one run's (if it didn't start)
        self._update_output_prefix()  # e.g. the next run number
        # Reviewing: the new run's subfolder
        new = self._tool.toolfolder if succeeded else None
        self._refresh_review_combo(select=new.name if new is not None else None)
        self.marks_changed.emit()
        self._show_fit_values()
        # Saved results are viewed in Fit2, as Main's, Stats' and Spike's:
        # its fit curves over their data
        if succeeded and self._tool.toolfolder is not None:
            self.fit2.show_toolfolder(self._tool.toolfolder)
            self.mode_tabs.setCurrentWidget(self.fit2)
            self.view_requested.emit("plot")

    def _on_mode_tab_changed(self, _index: int) -> None:
        fit1 = self.mode_tabs.currentWidget() is self.fit1_page
        self.run_row.setVisible(fit1)
        self.display_row.setVisible(fit1 and self._settings is not None)
        # The view follows: Fit1, the channel (its fits drawn over the
        # traces); Fit2, its tab
        self.view_requested.emit(self.preferred_view())

    def preferred_view(self) -> str:
        return "tool" if self.mode_tabs.currentWidget() is self.fit2 else "channel"

    # --- Fit2: the saved results (#572) ----------------------------------------

    view_label = "Fit2"  # its tab in the Plot and Table panels
    NO_RESULTS_TITLE = "No Fit2 results yet: Run in Fit1"

    def lists_view(self) -> bool:
        return True  # Fit2's tab, to switch to (saying so, without results)

    def has_results(self) -> bool:
        return self.fit2.has_results()

    def _plot_selected_array(self) -> None:
        """Draw the array chosen in Fit2 (the panel shown doesn't change)."""
        curves = self.fit2.selected_curves()
        if curves is not None:
            self.plot_view.show_values(*curves)
            return
        values = self.fit2.selected_plot()
        if values is None:
            self.plot_view.clear(None if self.has_results() else self.NO_RESULTS_TITLE)
        else:
            self.plot_view.show_values(*values)

    def _show_plot_values(self, *_values) -> None:
        """Fit2's Plot: the chosen array, in the Plot panel."""
        self._plot_selected_array()
        self.view_requested.emit("plot")

    def set_folder_actions(self, actions) -> None:
        self.fit2.set_folder_actions(actions)  # its Folder ⋯ menu

    def bind_selection_model(self, model: Any) -> None:
        super().bind_selection_model(model)
        self.fit2.bind_selection_model(model)

    # --- Settings › Fit ----------------------------------------------------

    # As Main's, Stats' and Spike's: Ignore NaNs and Overwrite first
    _CONFIG_LABELS = {
        "ignore_nans": "Ignore NaNs",
        "overwrite": "Overwrite results",
        "results_errors": "Save parameter errors (FT_err_ arrays)",
        "results_all_epochs": "FT_ arrays: one point per epoch",
        "show_window_arrays": "Show window and count FT_ arrays",
        "results_fit_array": "Save fit curves (Fit_ arrays)",
        "results_residuals": "Save residuals (Res_ arrays)",
        "results_fit_extend": "Extrapolate fit curves to the entire x range",
        "plot_residuals": "Plot residuals above the trace",
        "auto_fit": "Auto fit when changing traces",
        "auto_advance": "Advance to the next trace after Save",
        "confirm_clear": "Ask before Clear",
    }
    _CONFIG_TIPS = {
        "ignore_nans": "Leave NaNs out of the fit (off: a NaN in the X range results in a failed fit)",
        "overwrite": "Clear and reuse the run's first Fit subfolder (…_0), "
                     "instead of making a new one each run",
        "results_errors": "Save each parameter's standard error, e.g. FT_err_Tau",
        "results_all_epochs": "For a data series, one point per epoch of the series "
                              "(NaN where an epoch wasn't fitted), so FT_ arrays "
                              "line up with the series",
        "show_window_arrays": "Also list each fit's window and points in Fit2's "
                              "Array list and table: FT_xbgn and FT_xend (the "
                              "x range fitted), FT_n (points fitted) and FT_nans "
                              "(NaNs skipped). They're always saved",
        "results_fit_array": "Save each array's fit curve in the Fit subfolder, "
                             "e.g. Fit_RecordA0",
        "results_residuals": "Save each array's residuals (data − fit, over the X "
                             "range), e.g. Res_RecordA0",
        "results_fit_extend": "Draw and save fit curves over the data's whole x "
                              "range, extrapolated beyond X begin and X end (the "
                              "fit itself uses only X begin to X end)",
        "plot_residuals": "Plot the fit's residuals (data − fit, over the X range "
                          "fitted) in a pane above the trace, its x the trace's",
        "auto_fit": "Fit each trace as it's plotted (e.g. stepping with < >); "
                    "with Edit on, a trace with no saved fit (Save saves it), "
                    "but not a cleared one",
        "auto_advance": "Fitting by hand in a subfolder: after Save, step to the "
                        "next trace (as >)",
        "confirm_clear": "Ask before Clear clears a trace's fit (off: Clear "
                         "clears it straight away; Fit this trace and Save "
                         "can fit it again)",
    }

    def config_options(self) -> list[tuple]:
        """(key, label, value, tip[, range]) of each option in Settings › Fit."""
        tool = self._tool
        options: list[tuple] = [
            (key, label, bool(getattr(tool, key)), self._CONFIG_TIPS[key])
            for key, label in self._CONFIG_LABELS.items()]
        # Where a run saves its curves and residuals (#654)
        options.append(("curves_to", "Save curves to", tool.curves_to,
                        "Where a run saves its Fit_ and Res_ arrays: its subfolder "
                        "(copied, deleted, replaced by Overwrite), "
                        "or the folder, as a data series to analyse further "
                        "(Fit1_, Fit2_...)",
                        {"subfolder": "Subfolder", "folder": "Folder"}))
        options.append(("results_fit_npts", "Fit curve points", tool.results_fit_npts,
                        "Points in each fit curve, evenly spaced over the fit range. "
                        "0: the data's own x values",
                        (0, 100000)))
        options.append(("maxfev", "Max evaluations", tool.maxfev,
                        "Maximum times a nonlinear fit (Exp, Gauss...) may "
                        "evaluate its function before failing (NaN). "
                        "Each iteration evaluates the function once per free parameter, "
                        "plus one iteration (e.g. Exp: 4); "
                        "a fit that converges stops sooner", (1, 10000000)))
        return options

    def set_config_option(self, key: str, value: Any) -> None:
        """Set an option from Settings › Fit (used from the next fit)."""
        if key not in self._CONFIG_LABELS and key not in ("results_fit_npts", "maxfev",
                                                           "curves_to"):
            raise KeyError(f"Fit has no option {key!r}")
        if key in ("results_fit_npts", "maxfev"):
            value = int(value)
        setattr(self._tool, key, value)
        config = self._tool.config
        if config is not None and key in config._schema:
            setattr(config, key, value)
        if key == "show_window_arrays":
            self.fit2.set_window_arrays(value)
            self.results_changed.emit()  # Data Set All and the Data list follow it (#644)
        if key == "plot_residuals":
            self.residuals_box.blockSignals(True)  # shows it, asks nothing
            self.residuals_box.setChecked(bool(value))
            self.residuals_box.blockSignals(False)
            self.marks_changed.emit()
        if key in ("auto_fit", "results_fit_extend", "results_fit_npts", "ignore_nans"):
            self.marks_changed.emit()
            self._show_fit_values()
        if key in ("results_fit_array", "results_residuals", "overwrite", "curves_to"):
            self._update_output_prefix()  # shown, and what it'd save (#638, #654)
        if key == "results_fit_npts":
            self._show_points()  # Settings › Fit and the Points box agree (#648)


__all__ = ["FIT_FUNCTIONS", "FitToolTab", "equation"]
