# -*- coding: utf-8 -*-
"""Application shell for the pyNeuroMatic GUI.

This module provides the initial shell for the desktop UI: a top-level menu bar,
a persistent selection strip, a tool rail, a central tool workspace, a dynamic
right-hand context panel, and a history/results panel.
"""
from __future__ import annotations

import bisect
import ctypes
import ctypes.util
import math
import sys
from math import sin
from pathlib import Path

import numpy as np

from PyQt6 import QtCore, QtGui, QtWidgets

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover - optional GUI dependency
    pg = None

from pyneuromatic.core.nm_group import group_name
from pyneuromatic.core.nm_channel import (PLOT_RANGE_KEYS, PLOT_STYLE_KEYS, NMChannel,
                                          check_plot_style)
from pyneuromatic.core.nm_data import is_all_data
from pyneuromatic.core.nm_dataseries import NMDataSeries
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.tools.nm_tool_folder import NMToolFolder
from pyneuromatic.tools.nm_tool_event import contiguous
from pyneuromatic.core.nm_epoch import DEFAULT_EPOCH_SETS, EXCLUDE_SET
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core.nm_settings import TRACE_LINES, TRACE_SYMBOLS, NMSettings
from pyneuromatic.gui.context_views import (
    DATA_VIEW,
    SPREAD_KINDS,
    spread_of,
    ChannelToolBar,
    TablePanel,
    no_view_label as _no_view_label,
    show_tool_page as _show_tool_page,
)
from pyneuromatic.gui import list_order, table_format, tooltips
from pyneuromatic.gui.results_panel import ResultsPanel
from pyneuromatic.gui.folder_browser import FolderBrowserWidget
from pyneuromatic.gui.history_panel import HistoryPanel
from pyneuromatic.gui.plot_marks import MarkOverlay
from pyneuromatic.gui.plot_levels import LevelOverlay
from pyneuromatic.gui.plot_ranges import RangeOverlay
from pyneuromatic.gui.plot_settings_dialog import PlotSettingsDialog
from pyneuromatic.gui.range_dialog import RangeDialog
from pyneuromatic.gui.settings_dialog import LINE_LABELS, SettingsDialog
from pyneuromatic.gui.membership import set_item_group
from pyneuromatic.gui.selection_model import (
    ALL_EPOCHS,
    ALL_GROUPS,
    ALL_SETS,
    SelectionModel,
    is_stored_epoch_set,
    scoped_epoch_names,
    needs_group_operator,
    selection_summary,
    source_object,
)
from pyneuromatic.gui.selection_strip import SelectionStrip
from pyneuromatic.gui.tier_actions import (
    DataActions,
    EpochSetActions,
    FolderActions,
    ChannelActions,
    GroupActions,
    SeriesActions,
)
from pyneuromatic.gui.stats_tab import StatsToolTab
from pyneuromatic.gui.fit_tab import FitToolTab
from pyneuromatic.gui.home_panel import LOGO_RED, HomePanel, simulated_ampa
from pyneuromatic.gui.event_tab import EventToolTab
from pyneuromatic.gui.spike_tab import SpikeToolTab
from pyneuromatic.gui.main_tab import MainToolTab
from pyneuromatic.gui.tool_tab import ToolTabWidget
from pyneuromatic.gui.transform_dialog import (
    MARK,
    MENU_TEXT,
    TransformDialog,
    mark_html,
    steps_tooltip,
)


APP_NAME = "pyNeuroMatic"

# The tool tabs, in the tool rail (None: a placeholder; the Browser is a tab
# of the right-hand panel, Plot | Table | Browser, #537). The app
# window registers each the same way: see ToolTabWidget and _register_tool_tab.
HOME = "Home"  # the rail's first panel, not a tool (#592)
TOOL_TABS = {"Main": MainToolTab, "Stats": StatsToolTab, "Fit": FitToolTab,
             "Spike": SpikeToolTab, "Event": EventToolTab}


ICONS = Path(__file__).resolve().parent / "icons"


def app_icon() -> QtGui.QIcon:
    """pyNeuroMatic's icon (#545), at each size drawn: on macOS on its icon
    grid (with a margin, as other apps in the Dock), else filling its square."""
    prefix = "icon-macos" if sys.platform == "darwin" else "icon"
    icon = QtGui.QIcon()
    for size in (16, 32, 48, 64, 128, 256, 512, 1024):
        path = ICONS / f"{prefix}-{size}.png"
        if path.exists():
            icon.addFile(str(path), QtCore.QSize(size, size))
    return icon


def set_app_name(name: str = APP_NAME) -> None:
    """Name the application, e.g. in the macOS menu bar.

    Call before creating the QApplication. On macOS the first menu is named
    after the bundle, which for a script is "Python"; this renames it by
    setting the main bundle's CFBundleName through the Objective-C runtime.
    """
    QtCore.QCoreApplication.setApplicationName(name)
    if sys.platform != "darwin":
        return
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        void_p = ctypes.c_void_p
        call = ctypes.CFUNCTYPE(void_p, void_p, void_p)(send)
        call_text = ctypes.CFUNCTYPE(void_p, void_p, void_p, ctypes.c_char_p)(send)
        call_set = ctypes.CFUNCTYPE(None, void_p, void_p, void_p, void_p)(send)
        sel, cls = objc.sel_registerName, objc.objc_getClass

        def ns_string(text: str):
            return call_text(cls(b"NSString"), sel(b"stringWithUTF8String:"), text.encode())

        bundle = call(cls(b"NSBundle"), sel(b"mainBundle"))
        info = call(bundle, sel(b"infoDictionary"))
        call_set(info, sel(b"setObject:forKey:"), ns_string(name), ns_string("CFBundleName"))
    except (OSError, AttributeError, TypeError):  # pragma: no cover - cosmetic only
        pass


def _navigator_icon(kind: str, palette: QtGui.QPalette) -> QtGui.QIcon:
    """A chevron (< >), or a chevron with a bar (|< >|), all in one style.

    *kind* is "first", "previous", "next" or "last".
    """
    size, scale = 18, 3  # drawn large, so it stays crisp on Retina screens
    icon = QtGui.QIcon()
    for mode, role_group in ((QtGui.QIcon.Mode.Normal, QtGui.QPalette.ColorGroup.Active),
                             (QtGui.QIcon.Mode.Disabled, QtGui.QPalette.ColorGroup.Disabled)):
        pixmap = QtGui.QPixmap(size * scale, size * scale)
        pixmap.setDevicePixelRatio(scale)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        pen = QtGui.QPen(palette.color(role_group, QtGui.QPalette.ColorRole.ButtonText), 2.4)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        forward = kind in ("next", "last")
        jump = kind in ("first", "last")
        # Chevron, nudged away from the bar on jump buttons
        tip, back = (12.0, 7.0) if forward else (6.0, 11.0)
        if jump:
            shift = -1.5 if forward else 1.5
            tip, back = tip + shift, back + shift
        painter.drawPolyline(QtGui.QPolygonF([
            QtCore.QPointF(back, 3.5), QtCore.QPointF(tip, 9.0), QtCore.QPointF(back, 14.5),
        ]))
        if jump:
            bar = 14.0 if forward else 4.0
            painter.drawLine(QtCore.QPointF(bar, 3.5), QtCore.QPointF(bar, 14.5))
        painter.end()
        icon.addPixmap(pixmap, mode)
    return icon


def _scope_text(selection: dict) -> str:
    """A short name for the epochs selected, e.g. "Set1", "Set1 AND Group 0"."""
    epoch_set = selection.get("epoch_set")
    parts = []
    if is_stored_epoch_set(epoch_set) or epoch_set in (ALL_EPOCHS, ALL_SETS):
        parts.append(epoch_set)
    group = selection.get("group")
    if group == ALL_GROUPS:
        parts.append(ALL_GROUPS)
    elif group is not None:
        parts.append(group_name(group))
    operator = selection.get("group_operator") or "+"
    return f" {operator} ".join(parts)


class TraceSlider(QtWidgets.QSlider):
    """The navigator's slider (#567): it gives up its room first when the
    panel is narrow, and then, too short to drag, isn't drawn (nor
    clicked)."""

    MIN_USABLE_WIDTH = 40

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(QtCore.Qt.Orientation.Horizontal, parent)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                           QtWidgets.QSizePolicy.Policy.Fixed)

    def usable(self) -> bool:
        return self.width() >= self.MIN_USABLE_WIDTH

    def paintEvent(self, event) -> None:
        if self.usable():
            super().paintEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.usable():
            super().mousePressEvent(event)
        else:
            event.ignore()


class ToolRail(QtWidgets.QWidget):
    """Vertical tool selector used to switch between tool workspaces."""

    tool_selected = QtCore.pyqtSignal(str)

    def __init__(self, tool_names: list[str] | None = None, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._tool_names = list(tool_names or ["Main", "Stats", "Spike"])
        self._buttons: dict[str, QtWidgets.QPushButton] = {}
        self._current_tool: str = self._tool_names[0] if self._tool_names else ""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        for name in self._tool_names:
            button = QtWidgets.QPushButton(name)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, value=name: self.select_tool(value))
            self._buttons[name] = button
            layout.addWidget(button)
        # As wide as its widest button, no wider
        if self._buttons:
            margins = layout.contentsMargins()
            widest = max(button.sizeHint().width() for button in self._buttons.values())
            self.setFixedWidth(widest + margins.left() + margins.right())

        if self._tool_names:
            self.select_tool(self._tool_names[0], emit=False)

    def tool_names(self) -> list[str]:
        return list(self._tool_names)

    def index_for_name(self, name: str) -> int:
        try:
            return self._tool_names.index(name)
        except ValueError as exc:
            raise KeyError(f"Tool '{name}' not found") from exc

    def select_tool(self, name: str, emit: bool = True) -> None:
        if name not in self._buttons:
            raise KeyError(f"Tool '{name}' not found")
        self._current_tool = name
        for tool_name, button in self._buttons.items():
            button.setChecked(tool_name == name)
        if emit:
            self.tool_selected.emit(name)

    @property
    def current_tool_name(self) -> str:
        return self._current_tool


class _PlaceholderToolWidget(QtWidgets.QWidget):
    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        label = QtWidgets.QLabel(f"{title} tool")
        label.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(label)

        info = QtWidgets.QLabel(
            "This is a placeholder for the active tool workspace. "
            "Tool-specific controls will be added here."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        layout.addStretch()


# The Plot's trace style settings and their defaults (Settings › Plot, #465),
# and whether to draw the contiguous epochs either side (#691)
TRACE_STYLE_DEFAULTS = {key: spec["default"] for key, spec in NMSettings._schema.items()
                        if key.startswith(("plot_trace_", "plot_overlay_", "plot_contiguous"))}
_PEN_STYLES = {
    "solid": QtCore.Qt.PenStyle.SolidLine,
    "dash": QtCore.Qt.PenStyle.DashLine,
    "dot": QtCore.Qt.PenStyle.DotLine,
    "dash-dot": QtCore.Qt.PenStyle.DashDotLine,
}
_SYMBOLS = {"circle": "o", "square": "s", "triangle": "t", "diamond": "d",
            "plus": "+", "cross": "x", "star": "star"}


def _style_color(name: str, default: str) -> QtGui.QColor:
    """*name* as a colour, or *default* if it isn't one (e.g. a typo in the
    settings file)."""
    color = QtGui.QColor(name)
    return color if color.isValid() else QtGui.QColor(default)


class PlotPanel(QtWidgets.QWidget):
    """Plot panel with a trace navigator for data and dataseries modes."""

    SLIDER_WIDTH = 240  # the epoch slider's most, between < and > (#567)

    # The current epoch or data array was added to (or removed from) a set or group
    membership_changed = QtCore.pyqtSignal()
    # A note of the current epoch (or data array) was added, edited or deleted
    notes_changed = QtCore.pyqtSignal()
    # A channel's filters or transforms changed (Filter & Transform...)
    transforms_changed = QtCore.pyqtSignal()
    # Settings › Plot... (in Plot Settings...): open Settings at its Plot page
    trace_style_requested = QtCore.pyqtSignal()
    # A trace style chosen by right-clicking a trace: {setting: value}
    trace_style_set = QtCore.pyqtSignal(dict)
    # The current trace drawn, as plotted (transformed, if the channel is); None
    trace_drawn = QtCore.pyqtSignal(object)
    # Whether < and > have somewhere to go (previous, next), e.g. for Fit1's (#587)
    step_targets_changed = QtCore.pyqtSignal(bool, bool)

    # The trace menu's choices (right-click a trace)
    TRACE_WIDTHS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    SYMBOL_SIZES = (3.0, 4.0, 6.0, 8.0, 10.0, 12.0)

    def __init__(self, parent: QtWidgets.QWidget | None = None,
                 view_tabs: ChannelToolBar | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        # Channel tabs, then tabs of tools with results (e.g. Stats): the
        # window's, shared with the Table panel (#460), or its own
        self.view_tabs = view_tabs if view_tabs is not None else ChannelToolBar(self)
        self.view_tabs.view_changed.connect(self._on_view_changed)
        if view_tabs is None:
            layout.addWidget(self.view_tabs)
        self.stack = QtWidgets.QStackedWidget(self)
        layout.addWidget(self.stack, stretch=1)
        self.no_view_label = _no_view_label("plot", self.stack)
        self.stack.addWidget(self.no_view_label)
        self.trace_page = QtWidgets.QWidget(self.stack)
        trace_layout = QtWidgets.QVBoxLayout(self.trace_page)
        trace_layout.setContentsMargins(0, 0, 0, 0)
        self.stack.addWidget(self.trace_page)
        self._tool_pages: dict[str, QtWidgets.QWidget] = {}
        self._tools: list[str] = []

        navigator_layout = QtWidgets.QHBoxLayout()
        self.trace_first_button = QtWidgets.QToolButton(self)
        self.trace_first_button.setIcon(_navigator_icon("first", self.palette()))
        self.trace_first_button.setToolTip("First epoch")
        self.trace_first_button.setFixedSize(28, 28)
        self.trace_first_button.setIconSize(QtCore.QSize(22, 22))
        navigator_layout.addWidget(self.trace_first_button)

        self.trace_previous_button = QtWidgets.QToolButton(self)
        self.trace_previous_button.setIcon(_navigator_icon("previous", self.palette()))
        self.trace_previous_button.setToolTip("Previous epoch")
        self.trace_previous_button.setFixedSize(28, 28)
        self.trace_previous_button.setIconSize(QtCore.QSize(22, 22))
        navigator_layout.addWidget(self.trace_previous_button)

        # A slider through the traces < > visit (#567), between < and >:
        # quicker than < > with hundreds of epochs. Up to SLIDER_WIDTH, and
        # it gives up its room first: the panel needs no more width than
        # without it (TraceSlider)
        self.trace_slider = TraceSlider(self)
        self.trace_slider.setRange(0, 0)
        self.trace_slider.setEnabled(False)
        self.trace_slider.setToolTip("Drag through the epochs")
        self.trace_slider.setMaximumWidth(self.SLIDER_WIDTH)
        navigator_layout.addWidget(self.trace_slider, stretch=100)  # filled first

        self.trace_next_button = QtWidgets.QToolButton(self)
        self.trace_next_button.setIcon(_navigator_icon("next", self.palette()))
        self.trace_next_button.setToolTip("Next epoch")
        self.trace_next_button.setFixedSize(28, 28)
        self.trace_next_button.setIconSize(QtCore.QSize(22, 22))
        navigator_layout.addWidget(self.trace_next_button)

        self.trace_last_button = QtWidgets.QToolButton(self)
        self.trace_last_button.setIcon(_navigator_icon("last", self.palette()))
        self.trace_last_button.setToolTip("Last epoch")
        self.trace_last_button.setFixedSize(28, 28)
        self.trace_last_button.setIconSize(QtCore.QSize(22, 22))
        navigator_layout.addWidget(self.trace_last_button)

        self.trace_index = QtWidgets.QSpinBox(self)
        self.trace_index.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.trace_index.setFixedWidth(72)
        self.trace_index.setRange(0, 0)
        navigator_layout.addWidget(self.trace_index)

        self.trace_count_label = QtWidgets.QLabel("of 0", self)
        navigator_layout.addWidget(self.trace_count_label)

        # Epoch options, in a ⋯ menu beside the buttons: how far < > move,
        # whether they visit only the selected traces, and overlaid epochs
        self.step_menu = QtWidgets.QMenu("Stepping", self)
        # Its title: "Epoch" (a data series) or "Data" (a Data Set's arrays)
        self.step_menu_title = self.step_menu.addAction("Epoch")
        self.step_menu_title.setEnabled(False)
        self.step_menu.addSeparator()
        step_row = QtWidgets.QWidget(self.step_menu)
        step_layout = QtWidgets.QHBoxLayout(step_row)
        step_layout.setContentsMargins(28, 2, 8, 2)
        step_layout.addWidget(QtWidgets.QLabel("Step", step_row))
        self.step_size = QtWidgets.QSpinBox(step_row)
        self.step_size.setRange(1, 9999)
        self.step_size.setToolTip("How many traces < > move")
        step_layout.addWidget(self.step_size)
        step_action = QtWidgets.QWidgetAction(self.step_menu)
        step_action.setDefaultWidget(step_row)
        self.step_menu.addAction(step_action)
        self.selection_only_action = self.step_menu.addAction("Selected Only")
        self.selection_only_action.setCheckable(True)
        self.selection_only_action.setToolTip(
            "Step only through the traces in the strip's Epoch Set / Group or Data Set"
        )
        # Which epochs are drawn around the current one (#483)
        self.step_menu.addSeparator()
        overlay_row = QtWidgets.QWidget(self.step_menu)
        overlay_layout = QtWidgets.QHBoxLayout(overlay_row)
        overlay_layout.setContentsMargins(28, 2, 8, 2)
        overlay_layout.addWidget(QtWidgets.QLabel("Overlay", overlay_row))
        self.overlay_count = QtWidgets.QSpinBox(overlay_row)
        self.overlay_count.setRange(0, 1999)  # 0: no overlay
        self.overlay_count.setToolTip(
            "How many nearby epochs to plot with the current one (0: none), "
            "for the selected data series and channel"
        )
        overlay_layout.addWidget(self.overlay_count)
        overlay_action = QtWidgets.QWidgetAction(self.step_menu)
        overlay_action.setDefaultWidget(overlay_row)
        self.step_menu.addAction(overlay_action)
        # The current epoch's notes (or data array's, for a Data Set) (#505)
        self.step_menu.addSeparator()
        self.notes_action = self.step_menu.addAction("Notes…")
        self.notes_action.setToolTip(
            "Show, add, edit and delete the current epoch's notes (a Data Set: "
            "the current data array's)")
        self.notes_action.triggered.connect(self.show_current_notes)
        self.notes_action.setEnabled(False)
        self._current_item = None  # the epoch (or data array) shown
        self.step_button = QtWidgets.QToolButton(self)
        self.step_button.setText("⋯")
        self.step_button.setToolTip("Epoch actions")
        self.step_button.setMenu(self.step_menu)
        self.step_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        # Like the strip's ⋯ buttons: no menu arrow
        self.step_button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")
        self.step_button.setFixedHeight(28)
        navigator_layout.addWidget(self.step_button)

        self.trace_name_label = QtWidgets.QLabel("No trace", self)
        # Its whole name, e.g. RecordA5: the slider shrinks instead (#567)
        self.trace_name_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Minimum,
                                            QtWidgets.QSizePolicy.Policy.Preferred)
        navigator_layout.addWidget(self.trace_name_label)

        # While stepping through the selection only, e.g. "(Set1: 250)"
        navigator_layout.addSpacing(8)
        self.selection_scope_label = QtWidgets.QLabel("", self)
        self.selection_scope_label.setToolTip("◀ ▶ step through these traces only")
        navigator_layout.addWidget(self.selection_scope_label)
        # e.g. "Showing 3 of 8 traces" while traces are overlaid
        self.overlay_status_label = QtWidgets.QLabel("", self)
        tooltips.always_show(self.overlay_status_label)  # why not applied (#594)
        navigator_layout.addSpacing(8)
        navigator_layout.addWidget(self.overlay_status_label)
        navigator_layout.addStretch(1)  # the spare room: at the end (#567)

        # Set checkboxes (and, for epochs, a Group dropdown) for the current
        # epoch or data array, as in NeuroMatic
        self.membership_row = QtWidgets.QWidget(self)
        membership_layout = QtWidgets.QHBoxLayout(self.membership_row)
        membership_layout.setContentsMargins(0, 0, 0, 0)
        # They change the epoch (or data array) shown (#519), unlike the
        # strip's Epoch Set / Group, which choose; its tooltip names it
        self.assign_label = QtWidgets.QLabel("Assign to:", self.membership_row)
        self.assign_label.setObjectName("assignLabel")
        self.assign_label.setStyleSheet("font-weight: bold;")
        membership_layout.addWidget(self.assign_label)
        membership_layout.addSpacing(4)
        self._sets_layout = QtWidgets.QHBoxLayout()
        self._sets_layout.setContentsMargins(0, 0, 0, 0)
        membership_layout.addLayout(self._sets_layout)
        self.set_checkboxes: dict[str, QtWidgets.QCheckBox] = {}
        membership_layout.addSpacing(8)
        self.group_label = QtWidgets.QLabel("Group", self.membership_row)
        membership_layout.addWidget(self.group_label)
        self.group_combo = QtWidgets.QComboBox(self.membership_row)
        self.group_combo.setToolTip("The current epoch's group")
        self.group_combo.setMinimumContentsLength(1)
        self.group_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.group_combo.setFixedWidth(56)  # holds a group number (as the strip's)
        self.group_combo.currentIndexChanged.connect(self._on_group_combo_changed)
        membership_layout.addWidget(self.group_combo)
        membership_layout.addStretch(1)
        self._updating_membership = False
        trace_layout.addLayout(navigator_layout)
        # Directly beneath the trace navigator
        trace_layout.addWidget(self.membership_row)

        # Graph functions, in a ⋯ menu at the plot's upper-left corner
        self.graph_menu = QtWidgets.QMenu("Graph", self)
        self.graph_menu.setToolTipsVisible(True)
        # First: this channel's (or the Data plot's) settings in one place
        # (#467); its Settings › Plot... button: the defaults, for every plot
        self.plot_settings_action = self.graph_menu.addAction("Plot Settings...")
        self.plot_settings_action.setToolTip(
            "Trace style and axis ranges in one place, or Settings › Plot's defaults")
        self.plot_settings_action.triggered.connect(
            lambda _checked=False: self.edit_plot_settings())
        self.graph_menu.addSeparator()
        # The axes' scale next (#467): Rescale, and this channel's (or the
        # Data plot's) ranges, auto (ticked) or kept
        self.rescale_action = self.graph_menu.addAction("Rescale")
        self.rescale_action.setToolTip("Fit the axes to the data (a range kept: to it)")
        self.auto_range_action = self.graph_menu.addAction("Auto Range")
        self.auto_range_action.setCheckable(True)
        self.auto_range_action.setChecked(True)  # by default: the data fitted
        self.keep_range_action = self.graph_menu.addAction("Keep This Range")
        self.keep_range_action.setToolTip(
            "Keep the X and Y ranges shown for this channel, as you step through epochs")
        self.set_range_action = self.graph_menu.addAction("Set Range...")
        self.set_range_action.setToolTip("Type this channel's X and Y ranges (or auto)")
        self.graph_menu.addSeparator()
        self.grid_action = self.graph_menu.addAction("Grid")
        self.grid_action.setCheckable(True)
        # The current trace with a band of its spread, as Main2's: ± its
        # Stdv_ (or Var_) or SEM_ array, if its folder has one (#571)
        self.spread_actions: dict[str, QtGui.QAction] = {}
        for kind, label in SPREAD_KINDS.items():
            action = self.graph_menu.addAction(label)
            action.setCheckable(True)
            action.setToolTip(
                f"Plot the current trace ± its {label[7:]} with a shaded band: "
                f"the {label[7:]}_ array named after it in its folder (e.g. "
                f"{label[7:]}_Avg_RecordA for Avg_RecordA)")
            action.toggled.connect(lambda on, k=kind: self._on_spread_toggled(k, on))
            self.spread_actions[kind] = action
        self.graph_menu.addSeparator()
        # The chosen tool's X ranges (e.g. a Stats window) and Y levels (e.g.
        # its level): draggable, locked or hidden
        self.ranges_menu = self.graph_menu.addMenu("Tool Ranges && Levels")  # shows "&"
        self.ranges_menu.setToolTipsVisible(True)
        self.range_mode_actions: dict[str, QtGui.QAction] = {}
        modes = QtGui.QActionGroup(self.ranges_menu)
        for mode, text, tip in (
                ("on", "Draggable", "Shown; drag a range's edge, or its middle to move both; "
                 "drag a level up or down"),
                ("frozen", "Locked", "Shown, but can't be dragged"),
                ("off", "Hidden", "Not shown")):
            action = self.ranges_menu.addAction(text)
            action.setCheckable(True)
            action.setToolTip(tip)
            action.triggered.connect(lambda _checked=False, m=mode: self.set_range_mode(m))
            modes.addAction(action)
            self.range_mode_actions[mode] = action
        self.range_mode_actions["on"].setChecked(True)
        self.measures_action = self.graph_menu.addAction("Tool Measures")
        self.measures_action.setCheckable(True)
        self.measures_action.setChecked(True)
        self.measures_action.setToolTip(
            "Show what the chosen tool measures on the trace (e.g. the Stats "
            "window's mean, or its max point)")
        self.graph_menu.addSeparator()
        self.transform_action = self.graph_menu.addAction(MENU_TEXT)
        self.transform_action.setToolTip(
            "Filters and transforms of the channel, as plotted and analysed "
            "(e.g. by Stats); the data arrays are not changed"
        )
        self.transform_action.setEnabled(False)

        self._selection_model: SelectionModel | None = None
        self._trace_entries: list[tuple[object, object | None]] = []
        self._trace_mode: str | None = None
        # The data or epoch container being stepped through (for its sets)
        self._trace_container = None
        # The channel plotted (data series mode), and its Filter & Transform window
        self._trace_channel: NMChannel | None = None
        self._transform_dialog: TransformDialog | None = None
        self._updating_navigator = False
        self._updating_channel_tabs = False
        self._plot_dataseries = None
        self._plot_channel_name: str | None = None
        self._last_selection: dict = {}
        self.current_trace = None
        self._trace_style = dict(TRACE_STYLE_DEFAULTS)  # until set_trace_style
        # The Data plot's settings (#467): one for every array outside a data
        # series, kept for the session (a channel's are on the channel)
        self._data_plot_style: dict = {}
        self._ranges_applied = None  # (whose, x range, y range) last applied
        self._run_display = False  # showing a tool run's epochs (#468)
        self.shown_trace = None  # the current trace, as plotted (trace_drawn)
        # The contiguous epochs drawn either side of it (#691), as plotted
        self.contiguous_traces: list = []
        self._drawn_curves: list[tuple[object, bool]] = []
        self.rendered_trace_count = 0
        self.transform_error = ""  # why the plotted traces aren't transformed
        self.trace_index.valueChanged.connect(self._on_trace_index_changed)
        self.trace_index.valueChanged.connect(self._sync_slider)
        self.trace_slider.valueChanged.connect(self._on_slider_changed)
        self.trace_slider.sliderMoved.connect(self._show_slider_tip)
        self.trace_first_button.clicked.connect(lambda: self._go_to("first"))
        self.trace_previous_button.clicked.connect(lambda: self._go_to("previous"))
        self.trace_next_button.clicked.connect(lambda: self._go_to("next"))
        self.trace_last_button.clicked.connect(lambda: self._go_to("last"))
        self.step_size.valueChanged.connect(self._update_step_buttons)
        self.selection_only_action.toggled.connect(self._update_step_buttons)
        # Rows of the traces in the strip's selection (None: no selection)
        self._scope_rows: list[int] | None = None
        # Home's simulated AMPA trace (x, g), shown with no data (#592)
        self._home_trace_on = False
        self._home_trace: tuple | None = None
        self.home_curve = None
        self._scope_text = ""
        self.overlay_count.valueChanged.connect(self._render_current_traces)
        self.grid_action.toggled.connect(self._show_grid)
        self.measures_action.toggled.connect(self._show_measures)
        self.rescale_action.triggered.connect(self.rescale)
        self.keep_range_action.triggered.connect(lambda _checked=False: self.keep_range())
        self.set_range_action.triggered.connect(lambda _checked=False: self.set_range())
        # Ticked: the kept ranges forgotten; unticked: the range shown kept
        self.auto_range_action.triggered.connect(
            lambda checked: self.auto_range() if checked else self.keep_range())
        self.graph_menu.aboutToShow.connect(self._update_range_actions)
        self.transform_action.triggered.connect(self.edit_transforms)

        if pg is not None:
            self.plot_widget = pg.PlotWidget(self)
            for axis in ("left", "bottom"):  # units as they are: msec, not "kmsec"
                self.plot_widget.getAxis(axis).enableAutoSIPrefix(False)
            # No pyqtgraph "A" (auto-range) button: the Plot menu's Rescale and
            # Auto Range do that, and keep a channel's range (#467)
            self.plot_widget.getPlotItem().hideButtons()
            # A pane above it for a tool's residuals (e.g. Fit's, #589): a
            # quarter of the height, its x the trace's; shown only with some
            self.residuals_widget = pg.PlotWidget(self)
            self.residuals_widget.setBackground("w")
            self.residuals_widget.setXLink(self.plot_widget)
            self.residuals_widget.setLabel("left", "Res")
            self.residuals_widget.getPlotItem().hideAxis("bottom")  # the trace's below
            self.residuals_widget.setMouseEnabled(x=True, y=False)
            self.residuals_widget.hide()
            trace_layout.addWidget(self.residuals_widget, stretch=1)
            # The chosen tool's X ranges, with draggable edges (#436)
            self.range_overlay = RangeOverlay(self.plot_widget, self)
            # ... its Y levels, as draggable lines (#527)
            self.level_overlay = LevelOverlay(self.plot_widget, self,
                                              pane_widget=self.residuals_widget)
            # ... and its measurements of the trace shown (#463)
            self.mark_overlay = MarkOverlay(self.plot_widget, self,
                                            residuals_widget=self.residuals_widget)
            self.plot_widget.setBackground("w")
            # No title (the navigator names the trace); a small top margin
            # keeps the corner ⋯ button clear of the axis labels
            self.plot_widget.getPlotItem().setContentsMargins(0, 22, 4, 0)
            trace_layout.addWidget(self.plot_widget, stretch=3)
            self._build_plot_right_click()
            self._build_tool_edit_hooks()
            self.graph_button = QtWidgets.QToolButton(self.plot_widget)
            self.graph_button.setText("⋯")
            self.graph_button.setToolTip("Graph functions")
            self.graph_button.setAutoRaise(True)
            # Like the strip's ⋯ buttons: no menu arrow
            self.graph_button.setStyleSheet(
                "QToolButton::menu-indicator { image: none; width: 0px; }"
            )
            self.graph_button.setMenu(self.graph_menu)
            self.graph_button.setPopupMode(
                QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
            )
            self.graph_button.move(2, 2)
            # The plot starts below the button, whatever its height (the
            # platform's style): with no y label and units, the axis's top
            # value would otherwise sit under it
            top = 2 + self.graph_button.sizeHint().height() + 4
            self.plot_widget.getPlotItem().setContentsMargins(0, max(22, top), 4, 0)
        else:
            self.plot_widget = None
            self.residuals_widget = None
            self.range_overlay = None
            self.level_overlay = None
            self.mark_overlay = None
            self.plot_fallback_label = QtWidgets.QLabel(
                "Plot view unavailable. Install pyqtgraph to enable preview plots."
            )
            self.plot_fallback_label.setWordWrap(True)
            self.plot_fallback_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            trace_layout.addWidget(self.plot_fallback_label)

    # --- tool views -------------------------------------------------------

    def register_tool(self, name: str, page: QtWidgets.QWidget) -> None:
        self._tool_pages[name] = page
        self.stack.addWidget(page)

    def tool_page(self, name: str) -> QtWidgets.QWidget | None:
        return self._tool_pages.get(name)

    def set_tools(self, names: list[str]) -> None:
        """Show tabs for the tools in *names*, in that order (one without a
        plot shows a note)."""
        self._tools = list(names)
        self._update_channel_tabs(self._last_selection)

    def show_tool(self, name: str) -> None:
        self.view_tabs.select_tool(name)

    def _show_current_page(self) -> None:
        view = self.view_tabs.current_view()
        if view is not None and view[0] == "tool":
            _show_tool_page(self.stack, self._tool_pages, self.no_view_label, view[1])
        else:
            self.stack.setCurrentWidget(self.trace_page)

    def bind_selection_model(self, model: SelectionModel) -> None:
        self._selection_model = model
        model.selection_changed.connect(self.update_selection)
        self.update_selection(model.selection)

    def update_selection(self, selection: dict) -> None:
        self._last_selection = selection.copy()
        self._update_channel_tabs(selection)
        self._update_trace_entries(selection)

    def _update_channel_tabs(self, selection: dict) -> None:
        dataseries = source_object(selection, "dataseries")
        if dataseries is None:
            self._plot_dataseries = None
            self._plot_channel_name = None
            channels = [DATA_VIEW] if source_object(selection, "data") is not None else []
            self._set_views(channels, DATA_VIEW)
            return

        # Only the strip's channel (#523): the plot shows the channel being
        # analysed; channels are chosen in the strip
        names = list(dataseries.channels.keys())
        selected_channel = selection.get("channel")
        selected_name = selected_channel.name if selected_channel is not None else None
        channel = selected_name if selected_name in names else (names[0] if names else None)
        channel_names = [channel] if channel is not None else []

        self._plot_dataseries = dataseries
        self._plot_channel_name = channel
        self._set_views(channel_names, channel)
        self.view_tabs.mark_channels(dataseries.channels)

    def _set_views(self, channels: list[str], current_channel: str | None) -> None:
        self._updating_channel_tabs = True
        self.view_tabs.set_views(channels, self._tools, current_channel=current_channel)
        self._updating_channel_tabs = False
        self._show_current_page()

    def _on_view_changed(self, kind: str, name: str) -> None:
        if self._updating_channel_tabs:
            return
        self._show_current_page()
        if kind == "channel":
            if name != DATA_VIEW:
                self._plot_channel_name = name
            self._update_trace_entries(self._last_selection)

    def refresh_trace_order(self) -> None:
        """The arrays < > step through again, e.g. in a new List order
        (#650); the one shown stays shown."""
        self._update_trace_entries(self._last_selection)

    def _update_trace_entries(self, selection: dict) -> None:
        entries: list[tuple[object, object | None]] = []
        mode = None
        current_item = None
        container = None
        plotted_channel = None

        data = source_object(selection, "data")
        dataseries = source_object(selection, "dataseries")
        if data is not None:
            folder = selection.get("folder")
            context = selection.get("toolfolder") or folder
            if context is not None:
                # As the strip's Data list and Data Set All (#644): arrays of
                # numbers, not row bookkeeping, nor (unless shown) Stats'
                # index and count arrays; the current array kept
                listed = set(context.data.all_names())
                entries = [(item, item) for item in context.data.values()
                           if item.name in listed or item is data]
                # In the Data list's order (Settings › General › List order,
                # #650): < > go to the next or previous array as listed
                entries = list_order.ordered(entries, lambda entry: entry[0].name)
                mode = "data"
                current_item = data
                container = context.data
        elif dataseries is not None:
            channel = dataseries.channels.get(self._plot_channel_name)
            if channel is None:
                channel = selection.get("channel")
            if channel is None:
                channel = dataseries.channels.selected_value
            if channel is None and dataseries.channels.values():
                channel = dataseries.channels.values()[0]
            if channel is not None:
                # One pass over the series, not a lookup per epoch
                found = dataseries.epoch_data_map(channel.name)
                entries = [
                    (epoch, found.get(name)) for name, epoch in dataseries.epochs.items()
                ]
                mode = "dataseries"
                current_item = selection.get("epoch") or dataseries.epochs.selected_value
                container = dataseries.epochs
                plotted_channel = channel

        self._trace_entries = entries
        self._trace_channel = plotted_channel
        self.transform_action.setEnabled(plotted_channel is not None)
        if self._transform_dialog is not None and self._transform_dialog.isVisible():
            self._transform_dialog.set_channel(plotted_channel)
        self._trace_container = container
        self._trace_mode = mode
        if not entries:
            self._sync_trace_controls(0)
            self.trace_name_label.setText("No trace")
            self.trace_name_label.setToolTip("")
            self.current_trace = None
            self._current_item = None
            self.notes_action.setEnabled(False)
            self._render_current_traces()
            self._update_membership()
            return

        current_index = next(
            (index for index, (item, _) in enumerate(entries) if item is current_item),
            0,
        )
        self._sync_trace_controls(current_index)
        item, self.current_trace = entries[current_index]
        self._current_item = item
        self.notes_action.setEnabled(getattr(item, "notes", None) is not None)
        name = (self.current_trace.name if self.current_trace is not None
                else f"{item.name} (no data)")
        # ƒ: plotted with the channel's filters or transforms
        tip = steps_tooltip(plotted_channel)
        self.trace_name_label.setText(mark_html(name) if tip else name)  # red ƒ
        self.trace_name_label.setToolTip(tip)
        self._render_current_traces()
        self._update_membership()

    def notes_target(self) -> tuple | None:
        """(notes, owner text) of the epoch (or data array) shown, or None."""
        from pyneuromatic.gui.notes_view import notes_owner
        item = self._current_item
        notes = getattr(item, "notes", None)
        return (notes, notes_owner(item)) if notes is not None else None

    def show_current_notes(self) -> None:
        """Notes… (the epoch ⋯ menu): the current epoch's notes (#505)."""
        target = self.notes_target()
        if target is not None:
            self._open_notes(*target, choices=self.notes_choices())

    def notes_choices(self):
        """The other epochs (or a Data Set's arrays) stepped through, to
        switch to in the Notes window (#509)."""
        from pyneuromatic.gui.notes_view import NotesChoices, notes_owner
        if self._current_item is None:
            return None
        items = {item.name: item for item, _data in self._trace_entries
                 if getattr(item, "notes", None) is not None}
        return NotesChoices("Data" if self._trace_mode == "data" else "Epoch", list(items),
                            self._current_item.name,
                            lambda name: (items[name].notes, notes_owner(items[name])))

    def _open_notes(self, notes, owner: str, choices=None) -> None:
        """The Notes dialog (replaced in tests)."""
        from pyneuromatic.gui.notes_view import NotesDialog
        dialog = NotesDialog(notes, owner, self, choices)
        dialog.editor.notes_changed.connect(self.notes_changed)
        dialog.exec()

    def _sync_trace_controls(self, current_value: int) -> None:
        count = len(self._trace_entries)
        self._updating_navigator = True
        self.trace_index.setRange(0, count - 1) if count else self.trace_index.setRange(0, 0)
        if count:
            self.trace_index.setValue(current_value)
        self.trace_index.setEnabled(count > 0)
        self.trace_count_label.setText(f"of {count}")
        self._update_scope()
        self._update_step_buttons()
        can_overlay = self._trace_mode == "dataseries" and self.plot_widget is not None
        self.overlay_count.setEnabled(can_overlay)
        self._updating_navigator = False

    # --- the current item's sets and group -------------------------------

    # Epochs show Set1/Set2/SetX; data has no default sets, so the first
    # few. Either way the strip's set is added if it isn't shown.
    MAX_DATA_SET_BOXES = 3

    def current_item(self):
        """The epoch or data array shown (the blue trace when overlaid)."""
        if self._trace_mode is None or not self._trace_entries:
            return None
        index = max(0, min(self.trace_index.value(), len(self._trace_entries) - 1))
        return self._trace_entries[index][0]

    def current_epoch(self):
        """The epoch shown, when stepping through a data series' epochs."""
        return self.current_item() if self._trace_mode == "dataseries" else None

    def _membership_set_names(self) -> list[str]:
        container = self._trace_container
        if self._trace_mode == "dataseries":
            names = list(DEFAULT_EPOCH_SETS)
            chosen = self._last_selection.get("epoch_set")  # may be All, Current Epoch
        else:
            names = list(container.sets.keys())[:self.MAX_DATA_SET_BOXES]
            chosen = self._last_selection.get("data_set")
        # Plus the strip's set, so any set can be ticked while stepping
        if chosen is not None and chosen not in names and chosen in container.sets:
            names.append(chosen)
        return names

    def _rebuild_set_checkboxes(self, names: list[str]) -> None:
        if list(self.set_checkboxes) == names:
            return
        for box in self.set_checkboxes.values():
            # Gone at once: deleteLater alone leaves them drawn until the
            # event loop runs
            self._sets_layout.removeWidget(box)
            box.hide()
            box.setParent(None)
            box.deleteLater()
        self.set_checkboxes = {}
        noun = "epoch" if self._trace_mode == "dataseries" else "data array"
        for set_name in names:
            box = QtWidgets.QCheckBox(set_name, self.membership_row)
            box.setToolTip(f"Add the current {noun} to {set_name}")
            if self._trace_mode == "dataseries" and set_name == EXCLUDE_SET:
                box.setToolTip("Exclude the current epoch from all Run analyses (SetX)")
                box.setStyleSheet("QCheckBox { color: #c62828; }")
            box.toggled.connect(
                lambda checked, name=set_name: self._on_set_box_toggled(name, checked)
            )
            self.set_checkboxes[set_name] = box
            self._sets_layout.addWidget(box)

    def _update_membership(self, *_args) -> None:
        item = self.current_item()
        container = self._trace_container
        if item is None or container is None:
            self.membership_row.hide()
            return
        names = self._membership_set_names()
        # Shown only when there is a set (or group) to put the item in
        has_groups = (self._trace_mode == "dataseries"
                      and bool(container.groups.group_numbers))
        self.membership_row.setVisible(bool(names) or has_groups)
        if not names and not has_groups:
            return
        self._updating_membership = True
        noun = "epoch" if self._trace_mode == "dataseries" else "data array"
        self.assign_label.setToolTip(
            f"Change the sets and group of the {noun} shown ({item.name})"
            if self._trace_mode == "dataseries" else
            f"Change the sets of the {noun} shown ({item.name})")
        self._rebuild_set_checkboxes(names)
        for set_name, box in self.set_checkboxes.items():
            box.setEnabled(not container.sets.is_equation(set_name))
            box.setChecked(container.sets.contains(set_name, item.name))
        self.group_label.setVisible(has_groups)
        self.group_combo.setVisible(has_groups)
        if has_groups:
            self.group_combo.clear()
            self.group_combo.addItem("", None)
            for number in container.groups.group_numbers:
                self.group_combo.addItem(str(number), number)
            self.group_combo.setCurrentIndex(
                max(self.group_combo.findData(container.groups.get_group(item.name)), 0)
            )
        self._updating_membership = False

    def _on_set_box_toggled(self, set_name: str, checked: bool) -> None:
        item = self.current_item()
        if self._updating_membership or item is None:
            return
        sets = self._trace_container.sets
        if checked:
            sets.add(set_name, [item])  # creates the set if it was deleted
        else:
            sets.remove(set_name, [item], error=False)
        self.membership_changed.emit()

    def _on_group_combo_changed(self, index: int) -> None:
        epoch = self.current_epoch()
        if self._updating_membership or epoch is None:
            return
        set_item_group(self._trace_container.groups, epoch.name,
                       self.group_combo.itemData(index))
        self.membership_changed.emit()

    # --- graph functions ------------------------------------------------

    def _show_grid(self, show: bool) -> None:
        if self.plot_widget is not None:
            self.plot_widget.showGrid(x=show, y=show, alpha=0.3)

    def rescale(self) -> None:
        """Fit the axes to the plotted data again (after zooming or panning);
        an axis with a range kept (#467): back to it."""
        if self.plot_widget is not None:
            self._apply_ranges(force=True)

    def show_x_view(self, xbgn: float, xend: float) -> None:
        """Show x from *xbgn* to *xend*, y fitted to the trace shown there
        (e.g. Event1's view around an event, #659); not a range (e.g. a
        width of 0): the whole trace."""
        if self.plot_widget is None:
            return
        if not (math.isfinite(xbgn) and math.isfinite(xend) and xend > xbgn):
            self.plot_widget.enableAutoRange()
            return
        view = self.plot_widget.getPlotItem().getViewBox()
        view.setXRange(xbgn, xend, padding=0)
        # y: the trace shown's points there, and the contiguous epochs'
        # either side (#691: an event at its end, seen whole)
        lows, highs = [], []
        for data in [self.shown_trace, *self.contiguous_traces]:
            if data is None or data.nparray is None or data.nparray.size == 0:
                continue
            x = np.asarray(self._x_values(data), dtype=float)
            y = np.asarray(data.nparray, dtype=float)
            inside = (x >= xbgn) & (x <= xend) & np.isfinite(y)
            if inside.any():
                lows.append(float(y[inside].min()))
                highs.append(float(y[inside].max()))
        if not lows:
            return
        low, high = min(lows), max(highs)
        if high == low:
            low, high = low - 1.0, high + 1.0
        view.setYRange(low, high, padding=0.05)

    # --- stepping -------------------------------------------------------

    def _update_scope(self) -> None:
        """Find the traces in the strip's selection, for "Selection only"."""
        selection = self._last_selection
        names, label = None, ""
        if self._trace_mode == "dataseries" and self._plot_dataseries is not None:
            # The epochs an analysis would use (SetX left out)
            try:
                names = scoped_epoch_names(self._plot_dataseries, selection)
            except (RuntimeError, KeyError):  # e.g. Set and Group without AND/OR
                names = None
            label = _scope_text(selection)
        elif self._trace_mode == "data" and self._trace_container is not None:
            data_set = selection.get("data_set")
            container = self._trace_container
            if data_set is not None and (is_all_data(data_set) or data_set in container.sets):
                names = container.set_names(data_set)  # All: every array (#644)
                label = data_set
        if names is None:
            self._scope_rows = None
            self._scope_text = ""
        else:
            wanted = set(names)
            self._scope_rows = [
                row for row, (item, _) in enumerate(self._trace_entries) if item.name in wanted
            ]
            self._scope_text = f"({label}: {len(self._scope_rows)})"
        self.selection_only_action.setEnabled(self._scope_rows is not None)
        # Epochs of a data series, or the arrays of a Data Set
        self.step_menu_title.setText("Data" if self._trace_mode == "data" else "Epoch")

    def _step_rows(self) -> list[int]:
        """The rows ◀ ▶ |◀ ▶| visit, in order: not epochs with no array in
        the channel shown (e.g. H_Record's between the histograms of Set0's
        epochs 0, 3, 5), unless none has one."""
        if self.selection_only_action.isChecked() and self._scope_rows is not None:
            rows = self._scope_rows
        else:
            rows = list(range(len(self._trace_entries)))
        with_data = [row for row in rows if self._trace_entries[row][1] is not None]
        return with_data or rows

    def _target_row(self, where: str) -> int | None:
        """The row to go to, or None if there is nowhere to go."""
        rows = self._step_rows()
        if not rows or not self._trace_entries:
            return None
        current = self.trace_index.value()
        step = self.step_size.value()
        if where == "first":
            target = rows[0]
        elif where == "last":
            target = rows[-1]
        elif where == "next":
            after = bisect.bisect_right(rows, current)  # first row after current
            if after >= len(rows):
                return None
            target = rows[min(after + step - 1, len(rows) - 1)]
        else:
            before = bisect.bisect_left(rows, current) - 1  # last row before current
            if before < 0:
                return None
            target = rows[max(before - step + 1, 0)]
        return None if target == current else target

    def _update_step_buttons(self, *_args) -> None:
        # The scope shows beside the trace name only while stepping through it
        stepping_scope = (self.selection_only_action.isChecked()
                          and self._scope_rows is not None)
        self.selection_scope_label.setText(self._scope_text if stepping_scope else "")
        for where, button in (("first", self.trace_first_button),
                              ("previous", self.trace_previous_button),
                              ("next", self.trace_next_button),
                              ("last", self.trace_last_button)):
            button.setEnabled(self._target_row(where) is not None)
        self.step_targets_changed.emit(self.trace_previous_button.isEnabled(),
                                       self.trace_next_button.isEnabled())
        self._sync_slider()

    # --- the slider (#567) ------------------------------------------------

    def _sync_slider(self, *_args) -> None:
        """The slider: a notch per row < > visit (Selected Only: the
        selection's), at the current one (or the nearest before it); Page
        Up / Down move by Step."""
        rows = self._step_rows() if self._trace_entries else []
        position = max(bisect.bisect_right(rows, self.trace_index.value()) - 1, 0)
        self.trace_slider.blockSignals(True)
        self.trace_slider.setRange(0, max(len(rows) - 1, 0))
        self.trace_slider.setPageStep(self.step_size.value())
        self.trace_slider.setValue(position)
        self.trace_slider.blockSignals(False)
        self.trace_slider.setEnabled(len(rows) > 1 and self.trace_index.isEnabled())

    def _slider_row(self, position: int) -> int | None:
        rows = self._step_rows() if self._trace_entries else []
        return rows[position] if 0 <= position < len(rows) else None

    def _on_slider_changed(self, position: int) -> None:
        """Dragged (or keys): the trace at that notch, as < > would show it."""
        row = self._slider_row(position)
        if row is not None and self.trace_index.isEnabled():
            self.trace_index.setValue(row)

    def _show_slider_tip(self, position: int) -> None:
        """While dragging: the trace's name (e.g. E57), by the cursor."""
        row = self._slider_row(position)
        if row is None:
            return
        name = getattr(self._trace_entries[row][0], "name", str(row))
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), name, self.trace_slider)

    def _go_to(self, where: str) -> None:
        """Go to the first, previous, next or last trace (see :meth:`_target_row`)."""
        target = self._target_row(where)
        if target is not None and self.trace_index.isEnabled():
            self.trace_index.setValue(target)

    def _step_trace(self, delta: int) -> None:
        if self.trace_index.isEnabled():
            self.trace_index.setValue(self.trace_index.value() + delta)

    def _on_trace_index_changed(self, value: int) -> None:
        if self._updating_navigator or self._selection_model is None:
            return
        index = value
        if not 0 <= index < len(self._trace_entries):
            return
        item, data = self._trace_entries[index]
        if self._trace_mode == "data":
            self._selection_model.update(data=item)
        elif self._trace_mode == "dataseries":
            self._selection_model.update(epoch=item)

    def _render_current_traces(self, *_args) -> None:
        if self.plot_widget is None:
            return
        self.plot_widget.clear()
        self.home_curve = None  # cleared too; drawn again with no data (#592)
        self.rendered_trace_count = 0
        self._drawn_curves = []  # (curve, is current)
        self.contiguous_traces = []

        if not self._trace_entries:
            self.trace_count_label.setText("of 0")
            self.overlay_status_label.setText("")
            self._draw_home_trace()
            self.range_overlay.set_x(None)
            self.range_overlay.redraw()
            self.level_overlay.set_data(None)
            self.level_overlay.redraw()
            self.mark_overlay.set_data(None)
            self.mark_overlay.redraw()
            self.shown_trace = None
            self.trace_drawn.emit(None)
            return

        current_index = max(0, min(self.trace_index.value(), len(self._trace_entries) - 1))
        overlay = (self.overlay_count.value() > 0 and self._trace_mode == "dataseries"
                   and not self._run_display)  # a run shows its epoch alone
        if overlay:
            total = len(self._trace_entries)
            limit = min(self.overlay_count.value() + 1, total)  # and the current
            first_index = max(0, min(current_index - limit // 2, total - limit))
            last_index = first_index + limit
            entries = self._trace_entries[first_index:last_index]
            self.overlay_status_label.setText(f"Showing {len(entries)} of {total} traces")
        else:
            entries = [self._trace_entries[current_index]]
            self.overlay_status_label.setText("")

        current_data = self._trace_entries[current_index][1]
        if current_data is not None:
            self.plot_widget.setLabel(
                "bottom", current_data.xscale.label, units=current_data.xscale.units
            )
            self.plot_widget.setLabel(
                "left", current_data.yscale.label, units=current_data.yscale.units
            )

        # The channel's filters and transforms (copies; the arrays don't change)
        channel = self._trace_channel
        transform = channel if channel is not None and channel.transform_on else None
        if not overlay and not self._run_display:  # first: the current drawn last
            self._draw_contiguous(current_index, transform)
        error = ""
        shown = None  # the current trace, as plotted
        for item, data in entries:
            if data is None or data.nparray is None:
                continue
            if transform is not None:
                try:
                    data = transform.transformed(data)
                except Exception as e:  # shown raw, with the reason
                    error = error or f"{data.name}: {e}"
            x_values = self._x_values(data)
            is_current = item is self._trace_entries[current_index][0]
            if is_current:
                shown = data
            # As set in Settings › Plot (#465)
            style = self._current_style() if is_current else self._overlay_style()
            curve = self.plot_widget.plot(x_values, data.nparray, **style)
            curve.setDownsampling(auto=True, method="peak")
            curve.setCurveClickable(True, width=8)  # right-click: its style
            # A left click on it, as on the plot: what the tool selected,
            # deselected (e.g. Spike1's spikes, #602)
            curve.sigClicked.connect(lambda *_args: self.clear_selection())
            self._drawn_curves.append((curve, is_current))
            curve.setClipToView(True)
            self.rendered_trace_count += 1
        self.transform_error = error
        # The tool's ranges, over the current trace's x (cleared above)
        self.range_overlay.set_x(self._x_values(current_data) if current_data is not None
                                 and current_data.nparray is not None else None)
        self.range_overlay.redraw()
        self._draw_spread(current_data, shown)
        self.level_overlay.set_data(shown)  # e.g. a level from its baseline
        self.level_overlay.redraw()
        self.mark_overlay.set_data(shown)  # measured as plotted (transformed)
        self.mark_overlay.redraw()
        self.shown_trace = shown
        self._apply_ranges()  # a channel's kept ranges (#467), when it changed
        self._update_range_actions()
        self.trace_drawn.emit(shown)
        if error:
            shown = self.overlay_status_label.text()
            self.overlay_status_label.setText(
                (shown + "  " if shown else "") + f"{MARK} not applied (see Filter & Transform)"
            )
            self.overlay_status_label.setToolTip(error)
        else:
            self.overlay_status_label.setToolTip("")
        if self._transform_dialog is not None:
            self._transform_dialog.set_status(f"Can't apply to {error}" if error else "")

    def _draw_contiguous(self, current_index: int, transform) -> None:
        """The previous and next epochs, if contiguous with the current one
        (a recording saved in chunks, #691), either side of it: in the
        overlay style (opaque), behind it, to view only (not clickable, and left out
        of the axes' fit, so Rescale shows the current trace)."""
        if self._trace_mode != "dataseries" or not self._trace_style.get("plot_contiguous", True):
            return
        current = self._trace_entries[current_index][1]
        if current is None or current.nparray is None:
            return
        for index in (current_index - 1, current_index + 1):
            if not 0 <= index < len(self._trace_entries):
                continue
            data = self._trace_entries[index][1]
            if data is None or data.nparray is None or data.nparray.size == 0:
                continue
            if not (contiguous(data, current) if index < current_index
                    else contiguous(current, data)):
                continue
            if transform is not None:
                try:
                    data = transform.transformed(data)
                except Exception:  # shown raw (the current trace says why)
                    pass
            # The overlay's colour, opaque: a little darker than overlays
            style = self._overlay_style()
            color = QtGui.QColor(style["pen"].color())
            color.setAlpha(255)
            style["pen"].setColor(color)
            curve = pg.PlotDataItem(self._x_values(data), data.nparray, **style)
            curve.setZValue(-1)  # behind the current trace
            self.plot_widget.addItem(curve, ignoreBounds=True)
            curve.setDownsampling(auto=True, method="peak")  # once in the view
            curve.setClipToView(True)
            self.contiguous_traces.append(data)

    def spread_kind(self) -> str | None:
        """The band chosen: "stdv", "sem" or None."""
        return next((k for k, a in self.spread_actions.items() if a.isChecked()), None)

    def _on_spread_toggled(self, kind: str, on: bool) -> None:
        if on:  # one band at a time
            for other, action in self.spread_actions.items():
                if other != kind and action.isChecked():
                    action.blockSignals(True)
                    action.setChecked(False)
                    action.blockSignals(False)
        self._render_current_traces()

    def _draw_spread(self, data, shown) -> None:
        """The band of the current trace's spread, behind it, if chosen and
        its folder has one; the menu's items say which it has."""
        folder = getattr(data, "_parent", None)
        name = getattr(data, "name", None)
        spreads = {k: spread_of(folder, name, k) for k in self.spread_actions}
        for kind, action in self.spread_actions.items():
            action.setEnabled(spreads[kind] is not None or action.isChecked())
        self.spread_drawn = None
        error = spreads.get(self.spread_kind() or "")
        if error is None or shown is None or shown.nparray is None:
            return
        y = np.asarray(shown.nparray, dtype=float)
        n = min(len(y), len(error))
        x = np.asarray(self._x_values(shown), dtype=float)[:n]
        y, error = y[:n], error[:n]
        clear = pg.mkPen((0, 0, 0, 0))  # no outline: only the band
        upper = pg.PlotCurveItem(x, y + error, pen=clear)
        lower = pg.PlotCurveItem(x, y - error, pen=clear)
        color = _style_color(self.plot_style()["plot_trace_color"],
                             TRACE_STYLE_DEFAULTS["plot_trace_color"])
        color.setAlpha(70)
        band = pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(color))
        for item in (upper, lower, band):
            item.setZValue(-10)  # behind the traces
            self.plot_widget.addItem(item)
        self.spread_drawn = (y - error, y + error)

    def set_range_mode(self, mode: str) -> None:
        """The tool ranges and levels: "on" (draggable), "frozen" or "off" (hidden)."""
        self.range_mode_actions[mode].setChecked(True)
        if self.range_overlay is not None:
            self.range_overlay.set_mode(mode)
            self.level_overlay.set_mode(mode)

    # --- right-click: a trace's style, or the Plot menu ------------------------

    def _build_plot_right_click(self) -> None:
        """Right-click a trace: its style. Elsewhere, the axes too: the Plot
        menu (as ⋯), with Export. Not pyqtgraph's own axis menu (View All,
        X/Y axis): it changed the range around a channel's kept range
        (#467); Rescale, Auto Range and Set Range... do that."""
        view_box = self.plot_widget.getPlotItem().getViewBox()
        self.graph_menu.addSeparator()
        self.export_action = self.graph_menu.addAction("Export...")
        self.export_action.setToolTip("Save the plot as an image (PNG, SVG...) or its data (CSV)")
        self.export_action.triggered.connect(self._export_plot)
        # The axes pass their right-clicks to the view box
        view_box.raiseContextMenu = self._on_right_click

    def _export_plot(self) -> None:
        scene = self.plot_widget.scene()
        scene.contextMenuItem = self.plot_widget.getPlotItem()
        scene.showExportDialog()

    def _on_right_click(self, event) -> None:
        on_trace = self.trace_at(event.scenePos())
        menu = self.graph_menu if on_trace is None else self.trace_menu(current=on_trace)
        actions = self._tool_menu_actions(event.scenePos())
        if actions:  # the tool's first (e.g. Spike1's Delete Spike, #602)
            combined = QtWidgets.QMenu(self)
            for action in actions:
                combined.addAction(action)
            combined.addSeparator()
            for action in menu.actions():
                combined.addAction(action)
            self._tool_menu = combined  # kept while it shows
            menu = combined
        self._popup(menu, event.screenPos().toPoint())

    # --- a tool's editing on the Plot (#602) ---------------------------------

    _tool_source = None
    _box_item = None

    def _build_tool_edit_hooks(self) -> None:
        """The tool chosen can take a box dragged over the trace
        (``box_select_enabled()``, ``select_box(...)``), add items to the
        right-click menu (``plot_menu_actions(x, y, px, py)``) and take the
        Delete key (``delete_selected()``), e.g. Spike1's Edit mode."""
        view_box = self.plot_widget.getPlotItem().getViewBox()
        drag = view_box.mouseDragEvent
        view_box.mouseDragEvent = lambda event, axis=None: self._on_view_drag(
            event, axis, drag)
        click = view_box.mouseClickEvent
        view_box.mouseClickEvent = lambda event: self._on_view_click(event, click)
        # Clicked: the keys go here (Delete, Backspace on a Mac's keyboard)
        self.plot_widget.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.delete_shortcuts = []
        for key in (QtGui.QKeySequence.StandardKey.Delete,
                    QtGui.QKeySequence(QtCore.Qt.Key.Key_Backspace)):
            shortcut = QtGui.QShortcut(key, self.plot_widget)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.delete_selected)
            self.delete_shortcuts.append(shortcut)
        # Esc: deselect (a run's Esc, stopping it, is taken before it gets here)
        self.deselect_shortcut = QtGui.QShortcut(
            QtGui.QKeySequence(QtCore.Qt.Key.Key_Escape), self.plot_widget)
        self.deselect_shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.deselect_shortcut.activated.connect(self.clear_selection)

    def _tool_edits(self) -> bool:
        tool = self._tool_source
        try:
            return bool(tool is not None and tool.box_select_enabled())
        except AttributeError:
            return False

    def _on_view_drag(self, event, axis, drag) -> None:
        """A left drag over the plot: a box selecting the tool's marks, while
        it edits (Spike1's Edit mode); else the plot pans as usual."""
        if axis is not None or event.button() != QtCore.Qt.MouseButton.LeftButton \
                or not self._tool_edits():
            drag(event, axis=axis)
            return
        event.accept()
        view_box = self.plot_widget.getPlotItem().getViewBox()
        start = view_box.mapToView(event.buttonDownPos())
        end = view_box.mapToView(event.pos())
        rect = QtCore.QRectF(start, end).normalized()
        if event.isFinish():
            self._remove_box()
            add = bool(event.modifiers() & (QtCore.Qt.KeyboardModifier.ShiftModifier
                                            | QtCore.Qt.KeyboardModifier.ControlModifier))
            self.select_box(rect.left(), rect.right(), rect.top(), rect.bottom(), add)
            return
        if self._box_item is None:
            self._box_item = QtWidgets.QGraphicsRectItem()
            self._box_item.setPen(pg.mkPen("#555555", width=1,
                                           style=QtCore.Qt.PenStyle.DashLine))
            self._box_item.setZValue(20)
            view_box.addItem(self._box_item, ignoreBounds=True)
        self._box_item.setRect(rect)

    def _on_view_click(self, event, click) -> None:
        """A left click on the plot, not on a mark (marks take their own):
        what the tool selected, deselected. Right-click: the menu, as usual."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._tool_edits():
            event.accept()
            self.clear_selection()
            return
        click(event)

    def clear_selection(self) -> bool:
        """The tool deselects what it selected (Esc; a click off its marks)."""
        tool = self._tool_source
        if tool is None or not self._tool_edits() or not hasattr(tool, "clear_selection"):
            return False
        return bool(tool.clear_selection())

    def _remove_box(self) -> None:
        if self._box_item is not None:
            self.plot_widget.getPlotItem().getViewBox().removeItem(self._box_item)
            self._box_item = None

    def select_box(self, x0: float, x1: float, y0: float, y1: float,
                   add: bool = False) -> None:
        """The tool selects its marks within x0..x1, y0..y1 (plot units)."""
        if self._tool_edits():
            self._tool_source.select_box(min(x0, x1), max(x0, x1),
                                         min(y0, y1), max(y0, y1), add)

    def delete_selected(self) -> bool:
        """Delete / Backspace on the Plot: the tool deletes what's selected."""
        tool = self._tool_source
        if tool is None or not hasattr(tool, "delete_selected"):
            return False
        return bool(tool.delete_selected())

    def _tool_menu_actions(self, scene_pos) -> list:
        """The tool's right-click items at *scene_pos* (e.g. Add Spike Here)."""
        tool = self._tool_source
        if tool is None or not hasattr(tool, "plot_menu_actions"):
            return []
        view_box = self.plot_widget.getPlotItem().getViewBox()
        point = view_box.mapSceneToView(scene_pos)
        pixel = view_box.viewPixelSize()
        try:
            return list(tool.plot_menu_actions(point.x(), point.y(), pixel[0], pixel[1]))
        except Exception:  # a menu item that fails: the Plot's menu still shows
            return []

    def _popup(self, menu: QtWidgets.QMenu, pos: QtCore.QPoint) -> None:
        """Show *menu* at *pos* (replaced in tests)."""
        menu.popup(pos)

    def trace_at(self, scene_pos) -> bool | None:
        """True if *scene_pos* is on the current trace, False if on an overlay
        trace, None if on neither."""
        for curve, is_current in sorted(self._drawn_curves, key=lambda c: not c[1]):
            line, points = curve.curve, curve.scatter
            if line.isVisible() and line.mouseShape().contains(line.mapFromScene(scene_pos)):
                return is_current
            if points.isVisible() and len(points.pointsAt(points.mapFromScene(scene_pos))):
                return is_current
        return None

    def trace_menu(self, current: bool) -> QtWidgets.QMenu:
        """The style of the current trace, or of the overlay traces."""
        prefix = "plot_trace_" if current else "plot_overlay_"
        menu = QtWidgets.QMenu(self)
        header = menu.addAction(f"{'Current Trace' if current else 'Overlay Traces'} "
                                f"({self.plot_owner_text()})")
        header.setEnabled(False)
        menu.addAction("Colour...").triggered.connect(
            lambda: self._pick_trace_color(prefix + "color"))
        self._choice_menu(menu, "Line Width", prefix + "width", self.TRACE_WIDTHS)
        if current:
            self._choice_menu(menu, "Line", "plot_trace_line", TRACE_LINES, LINE_LABELS)
            self._choice_menu(menu, "Symbol", "plot_trace_symbol", TRACE_SYMBOLS,
                              {name: name.capitalize() for name in TRACE_SYMBOLS})
            self._choice_menu(menu, "Symbol Size", "plot_trace_symbol_size", self.SYMBOL_SIZES)
        menu.addSeparator()
        # This channel's style back to Settings › Plot's, or made the default (#467)
        use_default = menu.addAction("Use Default Style")
        use_default.setEnabled(any(k in PLOT_STYLE_KEYS for k in self.plot_overrides()))
        use_default.triggered.connect(lambda: self.clear_plot_style(PLOT_STYLE_KEYS))
        set_default = menu.addAction("Set as Default")
        set_default.setToolTip("This style for every channel and plot (Settings › Plot)")
        set_default.triggered.connect(self.set_style_as_default)
        menu.addAction("Plot Settings...").triggered.connect(
            lambda _checked=False: self.edit_plot_settings())
        self._trace_menu = menu  # kept while it shows
        return menu

    def _choice_menu(self, menu: QtWidgets.QMenu, title: str, key: str, values,
                     labels: dict | None = None) -> QtWidgets.QMenu:
        """A submenu of *values* for setting *key*, the current one checked."""
        current = self.plot_style()[key]
        values = list(values)
        if labels is None and current not in values:  # e.g. a width typed in Settings
            values = sorted(values + [current])
        submenu = menu.addMenu(title)
        group = QtGui.QActionGroup(submenu)
        for value in values:
            action = submenu.addAction(labels[value] if labels else f"{value:g}")
            action.setCheckable(True)
            action.setChecked(value == current)
            action.triggered.connect(  # for this channel (#467)
                lambda _checked=False, v=value: self.set_plot_style({key: v}))
            group.addAction(action)
        return submenu

    def _choose_color(self, initial: str) -> str | None:
        """A colour from the colour picker, or None if cancelled (replaced in tests)."""
        color = QtWidgets.QColorDialog.getColor(QtGui.QColor(initial), self, "Trace colour")
        return color.name() if color.isValid() else None

    def _pick_trace_color(self, key: str) -> None:
        color = self._choose_color(self.plot_style()[key])
        if color is not None:
            self.set_plot_style({key: color})

    # --- each channel's plot settings (#467) --------------------------------------

    def plot_channel(self):
        """The channel whose plot settings apply (the series' channel shown),
        or None for the Data plot."""
        if self._trace_mode == "dataseries" and isinstance(self._trace_channel, NMChannel):
            return self._trace_channel
        return None

    def plot_owner_text(self) -> str:
        """Whose settings: "Channel A Vm", or "Data"."""
        channel = self.plot_channel()
        return f"Channel {channel.title}" if channel is not None else "Data"

    def plot_overrides(self) -> dict:
        """The plot settings set for this channel (or the Data plot)."""
        channel = self.plot_channel()
        return channel.plot_style if channel is not None else dict(self._data_plot_style)

    def plot_style(self) -> dict:
        """The trace style drawn: Settings › Plot's, with this channel's (or
        the Data plot's) own on top."""
        style = dict(self._trace_style)
        style.update({k: v for k, v in self.plot_overrides().items() if k in PLOT_STYLE_KEYS})
        return style

    def set_plot_style(self, values: dict) -> None:
        """Set this channel's (or the Data plot's) plot settings, e.g.
        {"plot_trace_width": 3}; None for one: back to the default. A
        channel's: a command."""
        channel = self.plot_channel()
        if channel is not None:
            channel.set_plot_style(**values)
        else:
            for key, value in check_plot_style(values).items():
                if value is None:
                    self._data_plot_style.pop(key, None)
                else:
                    self._data_plot_style[key] = value
        self._render_current_traces()
        if any(k in PLOT_RANGE_KEYS for k in values):
            self._apply_ranges(force=True)
        self._update_range_actions()

    def clear_plot_style(self, keys) -> None:
        """These settings of this channel back to the defaults."""
        keys = [k for k in keys if k in self.plot_overrides()]
        if keys:
            self.set_plot_style({k: None for k in keys})

    def set_style_as_default(self) -> None:
        """Set as Default: this channel's trace style becomes Settings ›
        Plot's (for every channel and plot), and its own is cleared."""
        style = self.plot_style()
        self.trace_style_set.emit({k: style[k] for k in PLOT_STYLE_KEYS})
        self.clear_plot_style(PLOT_STYLE_KEYS)

    def edit_plot_settings(self) -> None:
        """Plot Settings...: this channel's (or the Data plot's) settings in
        one dialog; OK sets those changed, as one command."""
        if self.plot_widget is None:
            return
        overrides = self.plot_overrides()
        shown = self.plot_widget.getPlotItem().getViewBox().viewRange()
        values = self._ask_plot_settings(self.plot_owner_text(), dict(self._trace_style),
                                         overrides, shown)
        if values is None:
            return
        changes = {k: v for k, v in values.items() if v != overrides.get(k)}
        if changes:
            self.set_plot_style(changes)

    def _open_plot_defaults(self) -> dict:
        """Settings › Plot (from Plot Settings...), then its trace style."""
        self.trace_style_requested.emit()
        return dict(self._trace_style)

    def _ask_plot_settings(self, owner, defaults, overrides, shown) -> dict | None:
        """The Plot Settings dialog (replaced in tests): every setting, None
        for a default; None if cancelled."""
        dialog = PlotSettingsDialog(owner, defaults, overrides, shown,
                                    open_defaults=self._open_plot_defaults, parent=self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        return dialog.values()

    # Axis ranges

    def kept_ranges(self) -> tuple:
        """(x range, y range) kept for this channel, each (min, max) or None."""
        overrides = self.plot_overrides()
        return overrides.get("plot_xrange"), overrides.get("plot_yrange")

    def _apply_ranges(self, force: bool = False) -> None:
        """This channel's kept ranges on the axes, or auto-range: when the
        channel (or its ranges) changed, or *force* (Rescale), so a zoom of
        your own stays while stepping through epochs."""
        if self.plot_widget is None:
            return
        channel = self.plot_channel()
        whose = id(channel) if channel is not None else "data"
        x_range, y_range = self.kept_ranges()
        state = (whose, x_range, y_range)
        if not force and state == self._ranges_applied:
            return
        self._ranges_applied = state
        view = self.plot_widget.getPlotItem().getViewBox()
        if x_range is not None:
            view.setXRange(*x_range, padding=0)
        else:
            view.enableAutoRange(axis=view.XAxis)
        if y_range is not None:
            view.setYRange(*y_range, padding=0)
        else:
            view.enableAutoRange(axis=view.YAxis)

    def keep_range(self) -> None:
        """Keep This Range: the X and Y ranges shown, for this channel."""
        if self.plot_widget is None:
            return
        (x0, x1), (y0, y1) = self.plot_widget.getPlotItem().getViewBox().viewRange()
        self.set_plot_style({"plot_xrange": (x0, x1), "plot_yrange": (y0, y1)})

    def set_range(self) -> None:
        """Set Range...: this channel's X and Y ranges typed (or auto)."""
        if self.plot_widget is None:
            return
        shown = self.plot_widget.getPlotItem().getViewBox().viewRange()
        answer = self._ask_ranges(self.kept_ranges(), shown, self.plot_owner_text())
        if answer is not None:
            self.set_plot_style({"plot_xrange": answer[0], "plot_yrange": answer[1]})

    def _ask_ranges(self, kept, shown, owner) -> tuple | None:
        """The Set Range dialog (replaced in tests): (x range, y range), each
        (min, max) or None for auto; None if cancelled."""
        dialog = RangeDialog(kept, shown, owner, self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        return dialog.ranges()

    def auto_range(self) -> None:
        """Auto Range: this channel's kept ranges forgotten."""
        self.clear_plot_style(PLOT_RANGE_KEYS)
        self._apply_ranges(force=True)

    def _update_range_actions(self) -> None:
        """Auto Range ticked while neither axis has a range kept; its tooltip
        says which is kept (e.g. "Y kept: -90 to 40")."""
        x_range, y_range = self.kept_ranges()
        self.auto_range_action.setChecked(x_range is None and y_range is None)
        owner = self.plot_owner_text()
        kept = [f"{axis} kept: {r[0]:.6g} to {r[1]:.6g}"
                for axis, r in (("X", x_range), ("Y", y_range)) if r is not None]
        self.auto_range_action.setToolTip(
            f"{owner}: " + ("; ".join(kept) + ". Tick to fit the data again" if kept
                            else "the axes fit the data. Untick to keep the range shown"))
        self.keep_range_action.setToolTip(
            f"{owner}: keep the X and Y ranges shown, as you step through epochs")
        self.set_range_action.setToolTip(f"{owner}: type the X and Y ranges (or auto)")
        self.plot_settings_action.setToolTip(
            f"{owner}: trace style and axis ranges in one place, or Settings › Plot's defaults")

    # --- trace style (Settings › Plot, #465) ---------------------------------

    def set_trace_style(self, settings) -> None:
        """Draw traces as *settings* say (its plot_trace_* and plot_overlay_*
        values), and redraw."""
        self._trace_style = {key: getattr(settings, key) for key in TRACE_STYLE_DEFAULTS}
        self._render_current_traces()

    @property
    def trace_style(self) -> dict:
        return dict(self._trace_style)

    def _current_style(self) -> dict:
        """pyqtgraph plot() arguments for the current trace."""
        style = self.plot_style()
        color = _style_color(style["plot_trace_color"], TRACE_STYLE_DEFAULTS["plot_trace_color"])
        line = style["plot_trace_line"]
        symbol = style["plot_trace_symbol"]
        if line == "none" and symbol == "none":
            symbol = "circle"  # neither: the trace would not be seen
        kwargs: dict = {"pen": None if line == "none" else pg.mkPen(
            color, width=style["plot_trace_width"], style=_PEN_STYLES[line])}
        if symbol != "none":
            kwargs.update(symbol=_SYMBOLS[symbol], symbolSize=style["plot_trace_symbol_size"],
                          symbolPen=pg.mkPen(color), symbolBrush=pg.mkBrush(color))
        return kwargs

    def _overlay_style(self) -> dict:
        """pyqtgraph plot() arguments for an overlay trace (behind the current)."""
        style = self.plot_style()
        color = _style_color(style["plot_overlay_color"],
                             TRACE_STYLE_DEFAULTS["plot_overlay_color"])
        color.setAlpha(150)
        return {"pen": pg.mkPen(color, width=style["plot_overlay_width"])}

    # --- a tool run's epochs (#468) --------------------------------------------

    @property
    def run_display(self) -> bool:
        """True while showing a tool run's epochs."""
        return self._run_display

    def show_run_trace(self, data) -> None:
        """Show *data*, the epoch (or data array) a tool run just analysed, as
        the current trace: display only, so the selection doesn't change and
        no command is written. None: the run ended, show the selection again."""
        if data is None:
            if self._run_display:
                self._run_display = False
                self.update_selection(self._last_selection)
            return
        index = next((i for i, (_item, d) in enumerate(self._trace_entries) if d is data),
                     None)
        if index is None:  # not in this plot (e.g. another channel)
            return
        self._run_display = True
        self._sync_trace_controls(index)  # the navigator shows it
        self.current_trace = data
        self.trace_name_label.setText(data.name)
        self._render_current_traces()

    def show_home_trace(self, on: bool) -> None:
        """Home (#592): with no data, a simulated recording of AMPA
        conductances in the logo's red, rather than an empty Plot."""
        if on != self._home_trace_on:
            self._home_trace_on = on
            self._render_current_traces()

    def _draw_home_trace(self) -> None:
        self.home_curve = None
        if not self._home_trace_on:
            self.plot_widget.setLabel("bottom", "")
            self.plot_widget.setLabel("left", "")
            return
        if self._home_trace is None:
            self._home_trace = simulated_ampa()
        x, g = self._home_trace
        self.plot_widget.setLabel("bottom", "Time", units="ms")
        self.plot_widget.setLabel("left", "AMPA conductance (nS)")  # no SI prefix: nS
        self.home_curve = self.plot_widget.plot(x, g, pen=pg.mkPen(LOGO_RED, width=1.5))
        self.plot_widget.enableAutoRange()

    def set_tool(self, tool) -> None:
        """Show the X ranges (#436), Y levels (#527) and measurements (#463)
        of *tool* (a tool tab), or none."""
        self._tool_source = tool  # its box selection and menu items (#602)
        if self.range_overlay is not None:
            self.range_overlay.set_source(tool)
            self.level_overlay.set_source(tool)
            self.mark_overlay.set_source(tool)

    def _show_measures(self, show: bool) -> None:
        if self.mark_overlay is not None:
            self.mark_overlay.set_visible(show)

    def edit_transforms(self) -> None:
        """Open Filter & Transform for the channel plotted."""
        channel = self._trace_channel
        if channel is None:
            return
        if self._transform_dialog is None:
            self._transform_dialog = TransformDialog(channel, self)
            self._transform_dialog.changed.connect(self.transforms_changed)
        else:  # opened again: Undo Changes goes back to the steps now
            self._transform_dialog.set_channel(
                channel, reopened=not self._transform_dialog.isVisible())
        self._transform_dialog.show()
        self._transform_dialog.raise_()
        self._transform_dialog.activateWindow()


    @staticmethod
    def _x_values(data):
        """*data*'s x values: its x array, else from its start and delta, in
        one numpy step (a point at a time took seconds for a long array,
        e.g. 8.5 M points of a Concatenate)."""
        if data.xarray is not None:
            return data.xarray
        n = data.nparray.size
        return data.xscale.start + data.xscale.delta * np.arange(n, dtype=float)


class NMAppWindow(QtWidgets.QMainWindow):
    """Application shell for pyNeuroMatic.

    The layout follows the legacy NeuroMatic panel idea:
    - menu bar at the top
    - selection strip below
    - tool rail on the left
    - central tool/browser workspace
    - dynamic right-panel for plot/inspector
    - history/results dock at the bottom

    """

    def __init__(self, manager: NMManager | None = None, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._manager = manager or NMManager(quiet=True)
        # Tables show NaN as the general settings say
        table_format.set_nan_mode(self._manager.settings.table_nan)
        tooltips.set_shown(self._manager.settings.show_tooltips)  # #594
        list_order.set_order(self._manager.settings.list_order)  # #619
        # Notes as commands, or messages, as the settings say (#510)
        from pyneuromatic.gui.notes_view import NotesEditor
        NotesEditor.settings = self._manager.settings
        self.selection_model = SelectionModel(self._manager, self)
        # The panel to start on (Settings › General › Start with, #592)
        start = getattr(self._manager.settings, "start_tool", HOME)
        self.current_tool_name = start if start == HOME or start in TOOL_TABS else HOME

        self.setWindowTitle("pyNeuroMatic")
        # The icon (#545): the window's, and the app's (the Dock, app switcher)
        icon = app_icon()
        self.setWindowIcon(icon)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.setWindowIcon(icon)
        self.resize(1200, 800)

        # Tier actions, shared by the strip's ⋯ menus and the menu bar
        self.folder_actions = FolderActions(self.selection_model, self)
        self.data_actions = DataActions(self.selection_model, self)
        self.series_actions = SeriesActions(self.selection_model, self)
        self.channel_actions = ChannelActions(
            self.selection_model, self, remove_action=self.series_actions.remove_channel_action)
        self.epoch_set_actions = EpochSetActions(self.selection_model, self)
        self.group_actions = GroupActions(self.selection_model, self)

        self._build_menu()
        self._build_selection_strip()
        self._build_tool_shell()
        self._build_history_panel()
        self._build_view_menu()
        self.selection_model.selection_changed.connect(self._append_selection_history)
        # The selection is shown in the window title, saving plot space
        self.selection_model.selection_changed.connect(self._update_window_title)
        self._update_window_title(self.selection_model.selection)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction(self.folder_actions.open_action)
        file_menu.addAction(self.folder_actions.demo_action)  # #598
        file_menu.addAction(self.folder_actions.save_action)
        file_menu.addSeparator()
        # About pyNeuroMatic (Qt moves it to the pyNeuroMatic menu on macOS)
        self.about_action = file_menu.addAction(f"About {APP_NAME}")
        self.about_action.setMenuRole(QtGui.QAction.MenuRole.AboutRole)
        self.about_action.triggered.connect(self.show_about)
        # Settings... (⌘, ; Qt moves it to the pyNeuroMatic menu on macOS)
        self.settings_action = file_menu.addAction("Settings…")
        self.settings_action.setShortcut(
            QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Preferences)
        )
        self.settings_action.setMenuRole(QtGui.QAction.MenuRole.PreferencesRole)
        self.settings_action.triggered.connect(lambda: self.open_settings())
        self.export_history_action = file_menu.addAction("Export History…")
        self.export_history_action.setToolTip("Save the commands as a Python script")
        self.export_history_action.triggered.connect(lambda: self.export_history())
        quit_action = file_menu.addAction("Quit")
        quit_action.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Quit))
        quit_action.triggered.connect(self.close)

        folder_menu = self.folder_actions.folder_menu(self)
        folder_menu.addSeparator()
        folder_menu.addMenu(self.folder_actions.subfolder_menu(folder_menu))
        self.menuBar().addMenu(folder_menu)

        data_menu = self.data_actions.data_menu(self)
        data_menu.addSeparator()
        data_menu.addMenu(self.data_actions.data_set_menu(data_menu))
        self.menuBar().addMenu(data_menu)

        series_menu = self.series_actions.series_menu(self)
        series_menu.addSeparator()
        series_menu.addMenu(self.channel_actions.channel_menu(series_menu))
        series_menu.addMenu(self.epoch_set_actions.epoch_set_menu(series_menu))
        series_menu.addMenu(self.group_actions.group_menu(series_menu))
        self.menuBar().addMenu(series_menu)

        # Edit: Copy and Paste, for what has focus (a table, or a text box)
        self.edit_menu = self.menuBar().addMenu("Edit")
        self.copy_action = self.edit_menu.addAction("Copy")
        self.copy_action.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Copy))
        self.copy_action.triggered.connect(self.edit_copy)
        self.paste_action = self.edit_menu.addAction("Paste")
        self.paste_action.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Paste))
        self.paste_action.triggered.connect(self.edit_paste)
        # Greyed out in the open menu when there's nothing to copy or paste;
        # enabled again after, so ⌘C / ⌘V reach a table that gains focus
        self.edit_menu.aboutToShow.connect(self._update_edit_actions)
        self.edit_menu.aboutToHide.connect(self._enable_edit_actions)

        # View: filled once the tools and panels exist (_build_view_menu)
        self.view_menu = self.menuBar().addMenu("View")

    @staticmethod
    def about_text() -> str:
        """The About window's text: version, lab, licence and website."""
        import pyneuromatic

        url = "https://github.com/SilverLabUCL/pyNeuroMatic"
        return (
            f"<h3>{APP_NAME} {pyneuromatic.__version__}</h3>"
            "<p>Python tools for acquiring, analysing and simulating "
            "electrophysiological data, after NeuroMatic.</p>"
            '<p><a href="https://silverlab.org/">The Silver Lab</a> · '
            f"{pyneuromatic.__license__} License<br>"
            f'<a href="{url}">{url}</a></p>'
            f"<p><small>Python {sys.version.split()[0]} · "
            f"Qt {QtCore.qVersion()} · PyQt {QtCore.PYQT_VERSION_STR}</small></p>"
        )

    def show_about(self) -> None:
        QtWidgets.QMessageBox.about(self, f"About {APP_NAME}", self.about_text())

    def _build_view_menu(self) -> None:
        """View: the tools (as the tool rail), the Plot, Table or Browser
        panel, and the History dock."""
        menu = self.view_menu
        self.tool_view_actions: dict[str, QtGui.QAction] = {}
        tools = QtGui.QActionGroup(self)
        # Home ⌘0, the tools ⌘1... as before Home (#592)
        for number, name in enumerate(self.tool_rail.tool_names()):
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setShortcut(QtGui.QKeySequence(f"Ctrl+{number}"))  # ⌘0... on macOS
            action.triggered.connect(lambda _checked=False, n=name: self.tool_rail.select_tool(n))
            tools.addAction(action)
            self.tool_view_actions[name] = action
        self.tool_view_actions[self.current_tool_name].setChecked(True)
        menu.addSeparator()
        self.panel_view_actions: dict[str, QtGui.QAction] = {}
        panels = QtGui.QActionGroup(self)
        for name, panel in self._panels().items():
            action = menu.addAction(name)
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked=False, p=panel: self.context_panel.setCurrentWidget(p))
            panels.addAction(action)
            self.panel_view_actions[name] = action
        self._update_panel_tabs()  # checks these too
        menu.addSeparator()
        self.history_view_action = self.history_dock.toggleViewAction()  # checkable
        menu.addAction(self.history_view_action)

    # --- Edit › Copy and Paste ----------------------------------------------

    def _edit_target(self) -> tuple[str | None, QtWidgets.QWidget | None]:
        """What Copy and Paste act on: ("table", view) while the Table panel
        has focus, ("history", view) for the History panel's entries,
        ("text", widget) for a text box, ("label", widget) for text that
        can be highlighted (e.g. the Browser's Details), else (None, None)."""
        widget = QtWidgets.QApplication.focusWidget()
        if isinstance(widget, (QtWidgets.QLineEdit, QtWidgets.QPlainTextEdit,
                               QtWidgets.QTextEdit)):
            return "text", widget
        if isinstance(widget, QtWidgets.QLabel) and (
                widget.textInteractionFlags()
                & QtCore.Qt.TextInteractionFlag.TextSelectableByMouse):
            return "label", widget
        if (isinstance(widget, QtWidgets.QAbstractItemView)
                and self.table_panel.isAncestorOf(widget)):
            return "table", widget
        if widget is not None and widget is self.history_panel.view:
            return "history", widget
        if isinstance(widget, QtWidgets.QAbstractItemView) and callable(
                getattr(widget, "copy_selection", None)):  # e.g. Stats2's notes (#501)
            return "view", widget
        return None, None

    def edit_copy(self) -> None:
        kind, widget = self._edit_target()
        if kind == "table":
            self.table_panel.copy_selection()
        elif kind == "history":
            self.history_panel.copy_selection()
        elif kind == "view":
            widget.copy_selection()
        elif kind == "text":
            widget.copy()
        elif kind == "label" and widget.hasSelectedText():
            QtWidgets.QApplication.clipboard().setText(widget.selectedText())

    def edit_paste(self) -> None:
        kind, widget = self._edit_target()
        if kind == "table":
            self.table_panel.paste()
        elif kind == "text" and not widget.isReadOnly():
            widget.paste()

    def _update_edit_actions(self) -> None:
        kind, widget = self._edit_target()
        has_text = bool(QtWidgets.QApplication.clipboard().text())
        if kind == "table":
            selection = widget.selectionModel()
            can_copy = selection is not None and selection.hasSelection()
            can_paste = has_text and self.table_panel.can_paste()
        elif kind in ("history", "view"):
            can_copy = widget.selectionModel().hasSelection()
            can_paste = False
        elif kind == "text":
            can_copy = (widget.hasSelectedText() if isinstance(widget, QtWidgets.QLineEdit)
                        else widget.textCursor().hasSelection())
            can_paste = has_text and not widget.isReadOnly()
        elif kind == "label":
            can_copy, can_paste = widget.hasSelectedText(), False
        else:
            can_copy = can_paste = False
        self.copy_action.setEnabled(can_copy)
        self.paste_action.setEnabled(can_paste)

    def _enable_edit_actions(self) -> None:
        self.copy_action.setEnabled(True)
        self.paste_action.setEnabled(True)

    def _build_selection_strip(self) -> None:
        # Placed above the workspace in _build_tool_shell, leaving the menu
        # bar in its usual place
        self.selection_strip = SelectionStrip(self)
        self.selection_strip.bind_selection_model(self.selection_model)
        strip = self.selection_strip
        strip.set_actions_menu("folder", self.folder_actions.folder_menu(strip))
        strip.set_actions_menu("toolfolder", self.folder_actions.subfolder_menu(strip))
        strip.set_actions_menu("data", self.data_actions.data_menu(strip))
        strip.set_actions_menu("data_set", self.data_actions.data_set_menu(strip))
        strip.set_actions_menu("dataseries", self.series_actions.series_menu(strip))
        strip.set_actions_menu("channel", self.channel_actions.channel_menu(strip))
        strip.set_actions_menu("epoch_set", self.epoch_set_actions.epoch_set_menu(strip))
        strip.set_actions_menu("group", self.group_actions.group_menu(strip))

    def _build_tool_shell(self) -> None:
        self.tool_rail = ToolRail([HOME, *TOOL_TABS], self)
        self.tool_rail.tool_selected.connect(self._on_tool_selected)

        self.tool_workspace = QtWidgets.QStackedWidget(self)
        # Home (#592): getting started, Open / Import…; not a tool
        self.home_panel = HomePanel(self.tool_workspace)
        self.home_panel.open_requested.connect(self.folder_actions.open_action.trigger)
        self.home_panel.demo_requested.connect(self.folder_actions.demo_action.trigger)
        self.tool_workspace.addWidget(self.home_panel)

        # name -> tool tab (placeholders aren't tool tabs)
        self.tool_tabs: dict[str, ToolTabWidget] = {}
        for name, tab_class in TOOL_TABS.items():
            if tab_class is None:
                self.tool_workspace.addWidget(_PlaceholderToolWidget(name, self.tool_workspace))
            else:
                self.tool_tabs[name] = tab_class(self._manager, self.tool_workspace)
                self.tool_workspace.addWidget(self.tool_tabs[name])

        # What is shown (channel or tool) on the left, then how (Plot | Table)
        # on the right: one channel/tool bar for both panels (#460)
        self.view_tabs = ChannelToolBar(self)
        self.context_panel = QtWidgets.QStackedWidget(self)
        self.plot_widget = PlotPanel(self.context_panel, view_tabs=self.view_tabs)
        self.plot_widget.bind_selection_model(self.selection_model)
        self.plot_widget.membership_changed.connect(self._on_content_changed)
        self.plot_widget.notes_changed.connect(self._on_content_changed)
        self.plot_widget.transforms_changed.connect(self._on_transforms_changed)
        self.plot_widget.trace_style_requested.connect(lambda: self.open_settings("Plot"))
        self.plot_widget.trace_style_set.connect(self._set_trace_style)
        if self._manager is not None:
            self.plot_widget.set_trace_style(self._manager.settings)
        self.context_panel.addWidget(self.plot_widget)
        self.table_panel = TablePanel(self.context_panel, view_tabs=self.view_tabs)
        self.table_panel.bind_selection_model(self.selection_model)
        self.table_panel.show_in_browser_requested.connect(self._show_object_in_browser)
        self.context_panel.addWidget(self.table_panel)
        # The Browser: the panel's third tab, with room for its columns (#537)
        if self._manager is not None:
            browser_widget = FolderBrowserWidget(self._manager, self.context_panel)
            browser_widget.selection_requested.connect(self._on_browser_selection_requested)
        else:
            browser_widget = QtWidgets.QTreeWidget()
            browser_widget.setHeaderLabels(["Browser"])
            browser_widget.addTopLevelItem(QtWidgets.QTreeWidgetItem(["Folders"]))
            browser_widget.addTopLevelItem(QtWidgets.QTreeWidgetItem(["Data"]))
        self.browser_widget = browser_widget
        self.context_panel.addWidget(browser_widget)
        self._build_context_area()

        self.folder_actions.content_changed.connect(self._on_content_changed)
        self.data_actions.content_changed.connect(self._on_content_changed)
        self.series_actions.content_changed.connect(self._on_content_changed)
        self.series_actions.browse_requested.connect(self._show_object_in_browser)
        self.epoch_set_actions.content_changed.connect(self._on_content_changed)
        self.epoch_set_actions.browse_requested.connect(self._show_epoch_sets_in_browser)
        self.group_actions.content_changed.connect(self._on_content_changed)
        self.group_actions.browse_requested.connect(self._show_epochs_in_browser)
        self.channel_actions.browse_requested.connect(self._show_object_in_browser)
        self.folder_actions.browse_requested.connect(self._show_object_in_browser)
        self.folder_actions.folder_opened.connect(self._on_folder_opened)
        self.channel_actions.content_changed.connect(self._on_content_changed)
        self.channel_actions.transforms_requested.connect(self._edit_channel_transforms)
        self.data_actions.browse_requested.connect(self._show_in_browser)
        self.data_actions.table_requested.connect(self._show_data_table)
        self.table_panel.data_edited.connect(self._on_data_edited)
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.content_changed.connect(self._on_browser_content_changed)
            self.browser_widget.data_created.connect(self._on_browser_data_created)
            self.browser_widget.edit_scales_requested.connect(self._edit_scales_of)
            self.browser_widget.edit_transforms_requested.connect(
                self._edit_channel_transforms)
            self.browser_widget.set_folder_actions(self.folder_actions)
            self.browser_widget.set_series_actions(self.series_actions)
            self.browser_widget.set_data_actions(self.data_actions)
            self.browser_widget.set_set_actions(self.epoch_set_actions, self.group_actions)
        for name, tab in self.tool_tabs.items():
            self._register_tool_tab(name, tab)
        # The panel chosen at start (Home, or a tool: its X ranges on the
        # Plot too, as when a tool is chosen in the rail)
        self.tool_rail.select_tool(self.current_tool_name, emit=False)
        self.tool_workspace.setCurrentIndex(
            self.tool_rail.index_for_name(self.current_tool_name))
        self.plot_widget.set_tool(self.tool_tabs.get(self.current_tool_name))
        self.plot_widget.show_home_trace(self.current_tool_name == HOME)
        self._update_tool_tabs()
        # Future: Inspector tab reserved for later development.
        self.context_area.setMinimumWidth(280)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.tool_rail)
        splitter.addWidget(self.tool_workspace)
        splitter.addWidget(self.context_area)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 2)
        # The rail: its fixed width; the tools: narrow, the Plot, Table or
        # Browser the rest
        splitter.setSizes([self.tool_rail.width(), 320, 780])
        self.workspace_splitter = splitter

        container = QtWidgets.QWidget(self)
        container.setLayout(QtWidgets.QVBoxLayout())
        container.layout().addWidget(self.selection_strip)
        container.layout().addWidget(splitter, stretch=1)
        self.setCentralWidget(container)

    def _build_history_panel(self) -> None:
        history_widget = QtWidgets.QWidget(self)
        history_layout = QtWidgets.QVBoxLayout(history_widget)
        history_layout.setContentsMargins(6, 0, 6, 4)  # the dock's title names it

        # Commands, messages, warnings, errors, selection and tool runs; the
        # core history log's records as they are written
        self.history_panel = HistoryPanel(history_widget)
        self.history_panel.add("message", f"Welcome to {APP_NAME}")
        self.history_panel.attach()
        self._start_command_history()
        history_layout.addWidget(self.history_panel)

        dock = QtWidgets.QDockWidget("History", self)
        dock.setWidget(history_widget)
        # Closable (View › History shows it again) and movable (top or
        # bottom), not floatable: a floating History had no clear way back
        # (#702)
        Feature = QtWidgets.QDockWidget.DockWidgetFeature
        dock.setFeatures(Feature.DockWidgetClosable | Feature.DockWidgetMovable)
        dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
            | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
        )
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        # Short to start with (a few lines), so the tools and plot get the
        # height; drag its edge to see more
        self.resizeDocks([dock], [180], QtCore.Qt.Orientation.Vertical)
        self.history_dock = dock

    def _start_command_history(self) -> None:
        """Record Python commands for what is done (the History panel's
        Commands), starting with the manager: "nm = NMManager()"."""
        history = self._manager.command_history
        if history.enabled:
            return  # already recording (e.g. NMManager(command_history=True))
        history.enabled = True
        if len(history) == 0:
            history.add("%s = NMManager()" % history.nm_name)

    def _on_tool_selected(self, tool_name: str) -> None:
        self.current_tool_name = tool_name
        # The Plot shows the X ranges and measurements of the tool chosen only
        self.plot_widget.set_tool(self.tool_tabs.get(tool_name))
        self.plot_widget.show_home_trace(tool_name == HOME)
        idx = self.tool_rail.index_for_name(tool_name)
        self.tool_workspace.setCurrentIndex(idx)
        tab = self.tool_tabs.get(tool_name)
        if tab is not None:
            tab.tool_shown()  # e.g. Spike1's first threshold, from the trace (#623)
        action = getattr(self, "tool_view_actions", {}).get(tool_name)
        if action is not None:
            action.setChecked(True)  # View › the tool, as the rail
        # Only this tool's results tab (e.g. Stats: A | Stats2; Main: A)
        self._update_tool_tabs()
        tab = self.tool_tabs.get(tool_name)
        view = tab.preferred_view() if tab is not None else None
        if view is not None:  # e.g. Stats1: the channel; Stats2: its tab (#523)
            self._show_tool_view(tool_name, view)

    def has_session_to_lose(self) -> bool:
        """True when quitting would lose something: a folder, or commands
        recorded since the start (beyond "nm = NMManager()")."""
        if len(self._manager.folders) > 0:
            return True
        history = self._manager.command_history
        return history.enabled and len(history) > 1

    def export_history(self) -> bool:
        """Save the command history as a Python script (asks where); False
        if not saved (cancelled)."""
        path = self._export_history_path()
        if not path:
            return False
        self._manager.command_history.to_script(path)
        return True

    def _export_history_path(self) -> str:
        """Where to save the history script ("" if cancelled; replaced in tests)."""
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export History", "pyneuromatic_history.py", "Python script (*.py)")
        return path

    def _may_quit(self) -> bool:
        """Ask before quitting, if set to and there is something to lose (#445)."""
        settings = self._manager.settings
        if not settings.confirm_quit or not self.has_session_to_lose():
            return True
        choice, dont_ask = self._ask_quit()
        if choice == "cancel" or (choice == "export" and not self.export_history()):
            return False
        if dont_ask:
            settings.confirm_quit = False
            settings.save_user()
        return True

    def _ask_quit(self) -> tuple[str, bool]:
        """The quit question: ("quit", "export" or "cancel", don't ask
        again). Replaced in tests."""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        box.setWindowTitle(f"Quit {APP_NAME}")
        box.setText(f"Quit {APP_NAME}?")
        box.setInformativeText("Data and history not saved will be lost.")
        quit_button = box.addButton("Quit", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        export_button = box.addButton("Export History…",
                                      QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        export_button.setToolTip("Save the commands as a Python script, then quit")
        cancel_button = box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel_button)
        box.setEscapeButton(cancel_button)
        dont_ask = QtWidgets.QCheckBox("Don't ask again", box)
        box.setCheckBox(dont_ask)
        box.exec()
        clicked = box.clickedButton()
        choice = ("quit" if clicked is quit_button
                  else "export" if clicked is export_button else "cancel")
        return choice, dont_ask.isChecked()

    def closeEvent(self, event) -> None:
        # The close button, Quit and Cmd+Q all come here
        if not self._may_quit():
            event.ignore()
            return
        self.history_panel.detach()  # the history log no longer writes here
        # Tear pyqtgraph views down before Qt deletes them, so a queued paint
        # event never reaches a half-deleted plot (this crashed the GUI tests)
        view = getattr(self.plot_widget, "plot_widget", None)
        if view is not None and not getattr(view, "closed", False):
            view.close()
        for tab in self.tool_tabs.values():
            tab.close_views()
        super().closeEvent(event)

    def _build_context_area(self) -> None:
        """The channel/tool tabs, Plot | Table, then the panel shown."""
        self.context_area = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(self.context_area)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(6, 4, 6, 0)
        self.view_tabs.setDrawBase(False)
        # No wider than its tabs, which macOS would otherwise centre
        self.view_tabs.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum,
                                     QtWidgets.QSizePolicy.Policy.Fixed)
        header.addWidget(self.view_tabs)
        header.addStretch(1)
        header.addSpacing(8)
        # Plot | Table: views of the channel or tool, as tabs like the
        # channel/tool tabs (the one shown in blue, native style, #517)
        self.panel_tabs = QtWidgets.QTabBar(self.context_area)
        self.panel_tabs.setObjectName("panelTabs")
        self.panel_tabs.setDrawBase(False)
        self.panel_tabs.setExpanding(False)
        self.panel_tabs.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum,
                                      QtWidgets.QSizePolicy.Policy.Fixed)
        for index, name in enumerate(self.PANEL_NAMES):
            self.panel_tabs.addTab(name)
            self.panel_tabs.setTabToolTip(
                index, "Show the folders and their contents" if name == "Browser"
                else f"Show the {name.lower()} of the channel or tool chosen on the left")
        self.panel_tabs.currentChanged.connect(self._on_panel_tab_changed)
        header.addWidget(self.panel_tabs)
        layout.addLayout(header)
        layout.addWidget(self.context_panel, stretch=1)
        self.context_panel.currentChanged.connect(self._update_panel_tabs)
        self.view_tabs.view_changed.connect(self._update_panel_tabs)
        self.view_tabs.view_clicked.connect(self._on_view_tab_clicked)  # #600
        self.selection_model.selection_changed.connect(self._update_panel_tabs)
        self._update_panel_tabs()

    PANEL_NAMES = ("Plot", "Table", "Browser")

    def _panels(self) -> dict[str, QtWidgets.QWidget]:
        return {"Plot": self.plot_widget, "Table": self.table_panel,
                "Browser": self.browser_widget}

    def show_browser(self) -> None:
        """Show the Browser panel (Plot | Table | Browser, #537)."""
        self.context_panel.setCurrentWidget(self.browser_widget)

    def _on_panel_tab_changed(self, index: int) -> None:
        if 0 <= index < len(self.PANEL_NAMES):
            self.context_panel.setCurrentWidget(self._panels()[self.PANEL_NAMES[index]])

    def _panels_of_view(self) -> dict[str, bool]:
        """Whether the Plot and Table panels have a view of the current
        channel or tool: a tool may have only one (#454)."""
        view = self.view_tabs.current_view()
        if view is None or view[0] != "tool":
            return {"Plot": True, "Table": True, "Browser": True}
        return {"Plot": self.plot_widget.tool_page(view[1]) is not None,
                "Table": self.table_panel.tool_page(view[1]) is not None,
                "Browser": True}  # not a view of the tool

    def _update_panel_tabs(self, *_args) -> None:
        """Show the panel shown as the current tab; a tool's missing view
        can't be chosen. The channel/tool tabs are of Plot and Table, not
        the Browser."""
        available = self._panels_of_view()
        panels = self._panels()
        current = self.context_panel.currentWidget()
        self.view_tabs.set_not_shown(current is self.browser_widget)
        if current is self.plot_widget or current is self.table_panel:
            shown = "Plot" if current is self.plot_widget else "Table"
            other = "Table" if shown == "Plot" else "Plot"
            if not available[shown] and available[other]:
                self.context_panel.setCurrentWidget(panels[other])
                return  # back here from currentChanged
        self.panel_tabs.blockSignals(True)
        for index, name in enumerate(self.PANEL_NAMES):
            self.panel_tabs.setTabEnabled(index, available[name])
            if panels[name] is current:
                self.panel_tabs.setCurrentIndex(index)
        self.panel_tabs.blockSignals(False)
        for name, action in getattr(self, "panel_view_actions", {}).items():
            action.setEnabled(available[name])
            action.setChecked(panels[name] is current)

    def settings_dialog(self) -> SettingsDialog:
        """A Settings window: General, then each tool's options."""
        pages = [(name, tab) for name, tab in self.tool_tabs.items() if tab.config_options()]
        dialog = SettingsDialog(self._manager.settings, pages, parent=self)
        dialog.settings_changed.connect(self._apply_settings)
        return dialog

    def open_settings(self, page: str | None = None) -> None:
        """Open Settings, at *page* (e.g. "Stats", from the Stats tool's ⋯)."""
        dialog = self.settings_dialog()
        if page:
            dialog.show_page(page)
        dialog.exec()

    def _set_trace_style(self, values: dict) -> None:
        """A trace style chosen on the Plot (right-click a trace): saved, as
        if set in Settings › Plot."""
        settings = self._manager.settings
        for key, value in values.items():
            setattr(settings, key, value)
        settings.save_user()
        self._apply_settings()

    def _apply_settings(self) -> None:
        """Show the general settings, e.g. redraw tables after the NaN one."""
        table_format.set_nan_mode(self._manager.settings.table_nan)
        tooltips.set_shown(self._manager.settings.show_tooltips)  # #594
        if list_order.order() != self._manager.settings.list_order:  # #619
            list_order.set_order(self._manager.settings.list_order)
            self._show_list_order()
        self.plot_widget.set_trace_style(self._manager.settings)
        self.table_panel.channel_table.model.refresh()
        for tab in self.tool_tabs.values():
            tab.apply_settings()

    def _show_list_order(self) -> None:
        """The lists in the new list order (#619): the strip's, the
        Browser's, and the results panels' Folder lists; the arrays < >
        step through and the Table's (#650)."""
        self.selection_strip.refresh_options()
        self.plot_widget.refresh_trace_order()
        self.table_panel.update_selection(self.selection_model.selection)
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.refresh()
        for panel in self.findChildren(ResultsPanel):
            panel.refresh()

    def _edit_scales_of(self, obj) -> None:
        """The browser's Edit Scales...: a data array's, a channel's or a
        data series'."""
        if isinstance(obj, NMChannel):
            self.series_actions.edit_channel_scales(obj)
        elif isinstance(obj, NMDataSeries):
            self.series_actions.edit_scales(obj)
        else:
            self.data_actions.edit_scales(obj)

    def _update_window_title(self, selection: dict) -> None:
        """e.g. "pyNeuroMatic — Demo1 / Record / A / E0"."""
        selected = selection_summary(selection)
        self.setWindowTitle(
            "pyNeuroMatic — " + " / ".join(selected) if selected else "pyNeuroMatic"
        )

    def _edit_channel_transforms(self, channel) -> None:
        """Filter & Transform for *channel* (from the Browser): plotted, so the
        window and the plot show the same channel."""
        self.selection_model.update({"channel": channel})
        self.plot_widget.view_tabs.select_channel(channel.name)
        self.context_panel.setCurrentWidget(self.plot_widget)
        self.plot_widget.edit_transforms()

    def _on_transforms_changed(self) -> None:
        """Redraw with a channel's new filters or transforms (ƒ marks too)."""
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.refresh_info()  # its Filter & Transform rows
        self.selection_strip.refresh_options()
        selection = self.selection_model.selection
        self.plot_widget.update_selection(selection)
        self.table_panel.update_selection(selection)

    def _on_content_changed(self) -> None:
        """Reload views after folders, subfolders, data or sets change."""
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.refresh()
        self._on_browser_content_changed()
        # Notes… in each strip menu: available if there's now one to choose
        # (e.g. Epoch Sets made by Stats2's Inequality)
        for actions in (self.folder_actions, self.data_actions, self.series_actions,
                        self.channel_actions, self.epoch_set_actions, self.group_actions):
            actions._update_notes_actions()

    def _on_browser_content_changed(self) -> None:
        selection = self.selection_model.selection
        series, group = selection.get("dataseries"), selection.get("group")
        groups = series.epochs.groups.group_numbers if series is not None else []
        if series is not None and group is not None and (
            group not in groups if group != ALL_GROUPS else not groups
        ):
            self.selection_model.update(group=None)  # the group(s) were deleted
        self.selection_model.refresh()
        self.selection_strip.refresh_options()
        for tab in self.tool_tabs.values():
            tab.refresh()
            if hasattr(tab, "refresh_run_info"):  # e.g. an Epoch Set's epochs changed
                tab.refresh_run_info()
        self.folder_actions.update_enabled()
        self.data_actions.update_enabled()
        self.series_actions.update_enabled()
        self.epoch_set_actions.update_enabled()
        self.group_actions.update_enabled()
        self.channel_actions.update_enabled()
        # Names or data series membership may have changed
        selection = self.selection_model.selection
        self.plot_widget.update_selection(selection)
        self.table_panel.update_selection(selection)

    def _show_in_browser(self, owner, sets: bool = False) -> None:
        """Switch to the Browser showing *owner*'s Data list, or its data Sets,
        with the current data array (or Data Set) selected."""
        self.show_browser()
        if not isinstance(self.browser_widget, FolderBrowserWidget):
            return
        selection = self.selection_model.selection
        if sets:
            name = selection.get("data_set")
        else:
            data = selection.get("data")
            name = data.name if data is not None else None
        self.browser_widget.show_data_of(owner, sets=sets, select=name)

    def _show_object_in_browser(self, obj) -> None:
        """Switch to the Browser with *obj* (e.g. a data series) selected."""
        self.show_browser()
        if isinstance(self.browser_widget, FolderBrowserWidget):
            # A folder or subfolder opens, showing its contents
            self.browser_widget.show_object(
                obj, expand=isinstance(obj, (NMFolder, NMToolFolder)))

    def _on_folder_opened(self, folder) -> None:
        """A file opened: the Plot shows its data; the Browser, a click
        away, is at its folder, opened, with its Info (#537)."""
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.show_object(folder, expand=True)
        self.context_panel.setCurrentWidget(self.plot_widget)

    def _show_epoch_sets_in_browser(self, series, set_name) -> None:
        """Switch to the Browser with *series*' epoch set (or Sets) selected."""
        self.show_browser()
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.show_data_of(series, sets=True, select=set_name, kind="epochs")

    def _show_epochs_in_browser(self, series) -> None:
        """Switch to the Browser with *series*' current group (or its Groups,
        or Epochs, row) selected."""
        self.show_browser()
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.show_groups_of(series, self.selection_model.selection.get("group"))

    def _show_data_table(self) -> None:
        """Show the current data array in the Table panel, ready to edit."""
        self.table_panel.update_selection(self.selection_model.selection)
        self.table_panel.show_channel_table()
        self.context_panel.setCurrentWidget(self.table_panel)

    def _on_browser_data_created(self, data) -> None:
        self.selection_model.update(data=data)
        self._show_data_table()

    def _on_data_edited(self, _data) -> None:
        # Redraw the trace with the edited values
        self.plot_widget.update_selection(self.selection_model.selection)

    def _register_tool_tab(self, name: str, tab: ToolTabWidget) -> None:
        """Connect a tool tab to the window: what it provides is optional."""
        tab.bind_selection_model(self.selection_model)
        # Display while running (#468): the shared settings, and the Plot
        if self._manager is not None:
            tab.set_settings(self._manager.settings)
        tab.run_display_changed.connect(self._apply_settings)
        tab.run_trace_shown.connect(self._show_run_trace)
        if self.plot_widget.plot_widget is not None:
            tab.allow_during_run(self.plot_widget.plot_widget)  # zoom an epoch shown
        # The trace the Plot shows, e.g. for Stats' Details (#471)
        self.plot_widget.trace_drawn.connect(tab.set_trace)
        tab.set_trace(self.plot_widget.shown_trace)
        tab.settings_requested.connect(self.open_settings)
        tab.set_folder_actions(self.folder_actions)  # e.g. Stats2's Folder ⋯ (#494)
        tab.history_entry.connect(lambda kind, text: self.history_panel.add(kind, text))
        # Its views appear in both panels while the folder has its results
        if tab.view_label:
            self.view_tabs.tool_labels[name] = tab.view_label  # e.g. Stats2
        if tab.plot_view is not None:
            self.plot_widget.register_tool(name, tab.plot_view)
        if tab.table_view is not None:
            self.table_panel.register_tool(name, tab.table_view)
        tab.results_changed.connect(self._update_tool_tabs)
        # ... and the Browser: e.g. a subfolder made by New Subfolder… (#662)
        tab.results_changed.connect(self._refresh_browser)
        # A run or a deleted subfolder changes the Subfolder list
        tab.results_changed.connect(self.selection_strip.refresh_options)
        tab.view_requested.connect(lambda view, n=name: self._show_tool_view(n, view))
        tab.trace_step_requested.connect(self.plot_widget._go_to)  # as < > (#581)
        tab.x_view_requested.connect(self.plot_widget.show_x_view)  # e.g. Event1's (#659)
        if hasattr(tab, "set_step_enabled"):  # its own < > (Fit1's, #587)
            plot = self.plot_widget
            tab.set_step_icons(_navigator_icon("previous", plot.palette()),
                               _navigator_icon("next", plot.palette()))
            plot.step_targets_changed.connect(tab.set_step_enabled)
            tab.set_step_enabled(plot.trace_previous_button.isEnabled(),
                                 plot.trace_next_button.isEnabled())
        tab.run_finished.connect(self._on_tool_run_finished)

    def _show_run_trace(self, data, channel: str) -> None:
        """A tool run's epoch in the Plot (None: the run ended, and the Plot is
        as it was: its panel, channel or tool tab, and epoch)."""
        if data is not None and not self.plot_widget.run_display:  # the run's first
            self._before_run_display = (self.context_panel.currentWidget(),
                                        self.view_tabs.current_view())
            self.context_panel.setCurrentWidget(self.plot_widget)
            channels = self.view_tabs.channel_names
            if channels:  # the strip's channel (the run's, unless All channels)
                self.view_tabs.select_channel(channel if channel in channels else channels[0])
        self.plot_widget.show_run_trace(data)
        before = getattr(self, "_before_run_display", None)
        if data is None and before is not None:
            self._before_run_display = None
            panel, view = before
            if view is not None:
                kind, name = view
                (self.view_tabs.select_channel if kind == "channel"
                 else self.view_tabs.select_tool)(name)
            self.context_panel.setCurrentWidget(panel)

    def _update_tool_tabs(self) -> None:
        """The view tabs: the channel, then the current tool's results tab,
        if it has one (Stats: A | Stats2; Main: A, #523); leaving the
        tool while on its tab shows the channel."""
        current = getattr(self, "current_tool_name", None)
        tools = [name for name, tab in self.tool_tabs.items()
                 if name == current and tab.lists_view()]
        self.plot_widget.set_tools(tools)
        self.table_panel.set_tools(tools)
        self._update_panel_tabs()

    def _on_view_tab_clicked(self, kind: str, name: str) -> None:
        """A channel or results tab clicked above the Plot or Table: the
        current tool's panel follows (#600), as the view follows its panel
        (#523). Tabs the app chooses itself (e.g. after a run) don't."""
        tab = self.tool_tabs.get(getattr(self, "current_tool_name", None))
        if tab is None or (kind == "tool" and name != self.current_tool_name):
            return  # Home; or another tool's tab (not listed now)
        tab.show_panel_for_view(kind)

    def _show_tool_view(self, name: str, view: str) -> None:
        """Show tool *name*'s "plot" or "table" view; or with "tool" its tab
        and "channel" the channel's, keeping the panel shown (Plot or
        Table, e.g. following Stats1 / Stats2, #523)."""
        if view == "tool":
            self.view_tabs.select_tool(name)
            return
        if view == "channel":
            channels = self.view_tabs.channel_names
            if channels:
                self.view_tabs.select_channel(channels[0])  # the strip's only
            return
        panel = self.plot_widget if view == "plot" else self.table_panel
        panel.show_tool(name)
        self.context_panel.setCurrentWidget(panel)

    def _refresh_browser(self) -> None:
        """A tool's results changed (a run, a subfolder made or deleted, an
        event saved): the Browser shows them."""
        if isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.refresh()

    def _on_tool_run_finished(self, succeeded: bool) -> None:
        # A run may add a results subfolder: show it in the browser too
        if succeeded and isinstance(self.browser_widget, FolderBrowserWidget):
            self.browser_widget.refresh()
        # ... or change the arrays (e.g. Main's Baseline, #557): drawn again
        if succeeded:
            self.plot_widget.update_selection(self.selection_model.selection)
            self.table_panel.channel_table.model.refresh()

    def _on_browser_selection_requested(self, selection: dict) -> None:
        obj = selection.get("object")
        set_name = selection.get("set")
        if obj is None:
            self.selection_model.clear()
            if set_name is not None:
                self.selection_model.update(data_set=set_name)
            return
        tier = SelectionModel.tier_for_object(obj)
        if tier == "data" and set_name is None and "group" not in selection:
            # An array of the data series shown (e.g. RecordA10 of Record):
            # its channel and epoch (A, E10), the data series staying the
            # source, rather than the array as Data (#537)
            place = self._series_place_of(obj)
            if place is not None:
                changes = {"channel": place[0], "epoch": place[1]}
                current = self.selection_model.selection
                scoped = scoped_epoch_names(current["dataseries"], current)
                if scoped is not None and place[1].name not in scoped:
                    # Outside the Epoch Set or Group: All, so it's one of them
                    changes.update(epoch_set=ALL_EPOCHS, group=None)
                self.selection_model.update(changes)
                return
        # Sets of a data series' epochs are epoch sets; others are data sets
        set_key = "epoch_set" if tier in ("dataseries", "channel", "epoch") else "data_set"
        changes = {tier: obj}
        if set_name is not None or "group" not in selection:
            changes[set_key] = set_name
        if "group" in selection:  # a group row, or one of its epochs
            changes["group"] = selection["group"]
        self.selection_model.update(changes)

    def _series_place_of(self, data) -> tuple | None:
        """(channel, epoch) of *data* in the data series selected as the
        source, or None (Data is the source, or it isn't one of its arrays)."""
        selection = self.selection_model.selection
        series = selection.get("dataseries")
        if selection.get("source") != "dataseries" or series is None:
            return None

        def holding(container):
            for item in container.values():
                if any(d is data for d in item.data):
                    return item
            return None

        channel = holding(series.channels)
        epoch = holding(series.epochs) if channel is not None else None
        return (channel, epoch) if epoch is not None else None

    def _append_selection_history(self, selection: dict) -> None:
        selected = selection_summary(selection)
        summary = " / ".join(selected) if selected else "cleared"
        if needs_group_operator(selection):
            summary += " (choose AND or OR)"
        text = f"Selection: {summary}"
        if text == getattr(self, "_last_selection_text", None):
            return  # e.g. stepping through epochs (< >) in All Epochs or a set
        self._last_selection_text = text
        self.history_panel.add("selection", text)

    @property
    def tool_names(self) -> list[str]:
        return self.tool_rail.tool_names()


__all__ = [
    "SelectionStrip",
    "ToolRail",
    "NMAppWindow",
]
