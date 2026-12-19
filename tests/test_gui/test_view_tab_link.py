"""Tool 1/2 panel tabs and the Plot/Table's channel/results tabs, linked both
ways (#600): tool 1 goes with the channel; tool 2 with its results view."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6 import QtCore  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402

pytestmark = pytest.mark.gui

TOOLS = ["Main", "Stats", "Fit", "Spike"]  # Event: no results tab until Event2 (step 4)


def _window(qtbot, series=True):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    if series:
        folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=4)
    else:
        folder.data.new("Single", nparray=np.arange(4.0))
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.show()
    return window


@pytest.fixture
def app(qtbot):
    return _window(qtbot)


def _click(qtbot, app, kind):
    """Click the channel ("channel") or results ("tool") tab above the Plot/Table."""
    bar = app.view_tabs
    index = next(i for i in range(bar.count()) if bar.tabData(i)[0] == kind)
    qtbot.mouseClick(bar, QtCore.Qt.MouseButton.LeftButton, pos=bar.tabRect(index).center())


def _panel(app, name):
    """The tool's panel shown: 1 or 2."""
    return app.tool_tabs[name].mode_tabs.currentIndex() + 1


def _view(app):
    return app.view_tabs.current_view()[0]  # "channel" or "tool"


@pytest.mark.parametrize("panel", ["Plot", "Table"])
@pytest.mark.parametrize("name", TOOLS)
def test_a_view_tab_chooses_the_panel(qtbot, app, name, panel):
    app.tool_rail.select_tool(name)
    app.panel_tabs.setCurrentIndex(app.PANEL_NAMES.index(panel))
    assert (_panel(app, name), _view(app)) == (1, "channel")
    _click(qtbot, app, "tool")  # e.g. Stats2 above the Plot: the Stats2 panel
    assert (_panel(app, name), _view(app)) == (2, "tool")
    _click(qtbot, app, "channel")  # A: Stats1
    assert (_panel(app, name), _view(app)) == (1, "channel")
    assert app.context_panel.currentWidget() is (
        app.plot_widget if panel == "Plot" else app.table_panel)  # stays as it is


@pytest.mark.parametrize("name", TOOLS)
def test_a_panel_tab_chooses_the_view(app, name):
    """As before (#523)."""
    app.tool_rail.select_tool(name)
    tabs = app.tool_tabs[name].mode_tabs
    tabs.setCurrentIndex(1)
    assert _view(app) == "tool"
    tabs.setCurrentIndex(0)
    assert _view(app) == "channel"


def test_data_tab_chooses_tool_1(qtbot):
    """Data arrays (no data series): the Data tab goes with tool 1."""
    app = _window(qtbot, series=False)
    app.tool_rail.select_tool("Stats")
    app.tool_tabs["Stats"].mode_tabs.setCurrentIndex(1)
    _click(qtbot, app, "channel")
    assert (_panel(app, "Stats"), _view(app)) == (1, "channel")


def test_one_click_one_change(qtbot, app):
    """No loop between the two rows."""
    app.tool_rail.select_tool("Stats")
    changes = []
    app.tool_tabs["Stats"].mode_tabs.currentChanged.connect(changes.append)
    _click(qtbot, app, "tool")
    _click(qtbot, app, "tool")  # already chosen: nothing more
    assert changes == [1]


def test_tabs_the_app_chooses_dont_change_the_panel(app):
    """Only clicks: e.g. the strip's channel changing, or the app showing
    the channel's view, leave the panel as it is."""
    app.tool_rail.select_tool("Stats")
    stats = app.tool_tabs["Stats"]
    stats.mode_tabs.setCurrentIndex(1)
    series = app._manager.folders["Demo"].dataseries["Record"]
    app.selection_model.update(channel=series.channels["B"])  # the views are set again
    assert _panel(app, "Stats") == 2
    app._show_tool_view("Stats", "channel")
    assert _view(app) == "channel" and _panel(app, "Stats") == 2


def test_home_has_no_panel_to_follow(qtbot, app):
    assert app.current_tool_name == "Home"
    _click(qtbot, app, "channel")  # nothing to choose; no error
    assert app.current_tool_name == "Home"
