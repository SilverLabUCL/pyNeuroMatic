"""Home (#592): the tool rail's first panel, shown when pyNM starts."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.home_panel import (  # noqa: E402
    GITHUB_URL, LOGO_RED, HomePanel, simulated_ampa)
from pyneuromatic.gui.settings_dialog import SettingsDialog  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    window = NMAppWindow(NMManager(quiet=True))
    qtbot.addWidget(window)
    return window


def test_pynm_starts_on_home(app):
    assert app.tool_rail.tool_names()[0] == "Home"
    assert app.current_tool_name == "Home" and app.tool_rail.current_tool_name == "Home"
    assert app.tool_workspace.currentWidget() is app.home_panel
    assert "Home" not in app.tool_tabs  # not a tool: no Run, no results tab
    assert app.tool_view_actions["Home"].isChecked()
    # To a tool and back, as any rail button
    app.tool_rail.select_tool("Stats")
    assert app.tool_workspace.currentWidget() is app.tool_tabs["Stats"]
    app.tool_rail.select_tool("Home")
    assert app.tool_workspace.currentWidget() is app.home_panel
    assert app.plot_widget.mark_overlay._source is None  # no tool's marks


def test_its_logo_version_and_steps(app):
    import pyneuromatic

    home = app.home_panel
    logo = home.logo_label.pixmap()
    assert not logo.isNull()
    assert logo.height() / logo.devicePixelRatio() == pytest.approx(home.LOGO_HEIGHT, abs=1)
    assert logo.hasAlphaChannel()  # its white made transparent, for the panel's grey
    assert home.version_label.text() == f"Version {pyneuromatic.__version__}"
    steps = home.steps_label.text()
    for words in ("Open data", "Choose what to analyse", "Step through traces",
                  "Pick a tool", "History › Commands"):
        assert words in steps



def test_the_logo_for_a_dark_background(qtbot):
    """Light text on a dark background, dark on a light one; changed while
    open (#635)."""
    from PyQt6 import QtGui

    from pyneuromatic.gui.home_panel import HomePanel

    home = HomePanel()
    qtbot.addWidget(home)
    light = QtGui.QPalette()
    light.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#ECECEC"))
    home.setPalette(light)
    assert home.logo_name() == "logo.png"
    light_logo = home.logo_label.pixmap().toImage()
    dark = QtGui.QPalette()
    dark.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#1E1F24"))
    home.setPalette(dark)
    assert home.logo_name() == "logo-dark.png"
    assert home.logo_label.pixmap().toImage() != light_logo
    assert home.logo_label.pixmap().height() / home.logo_label.pixmap().devicePixelRatio() \
        == pytest.approx(home.LOGO_HEIGHT, abs=1)


def test_its_buttons(app, monkeypatch):
    home = app.home_panel
    opened = []
    app.folder_actions.open_action.triggered.connect(lambda *_a: opened.append(True))
    monkeypatch.setattr(app.folder_actions, "_ask_open_paths", lambda: [])  # cancelled
    home.open_button.click()  # File › Open / Import…
    assert opened == [True]
    visited = []
    monkeypatch.setattr(HomePanel, "open_github", lambda self: visited.append(GITHUB_URL))
    home.github_button.click()
    assert visited == [GITHUB_URL]


def test_simulated_ampa():
    x, g = simulated_ampa(seed=1)
    assert len(x) == len(g) == 4000 and x[1] - x[0] == pytest.approx(0.05)
    assert np.std(g[x < 5]) == pytest.approx(0.015, rel=0.5)  # noise before the first
    assert 0.2 < g.max() < 3  # events of about 0.5 nS (peaks can sum)
    assert np.array_equal(g, simulated_ampa(seed=1)[1])  # a seed: the same


def test_the_plot_on_home(app):
    """With no data, Home's Plot: a simulated AMPA recording, in the logo's red."""
    plot = app.plot_widget
    curve = plot.home_curve
    assert curve is not None and plot.rendered_trace_count == 0  # not a trace
    assert curve.opts["pen"].color().name().upper() == LOGO_RED
    assert plot.plot_widget.getPlotItem().getAxis("left").labelText == "AMPA conductance (nS)"
    app.tool_rail.select_tool("Stats")
    assert plot.home_curve is None  # only on Home
    assert plot.plot_widget.getPlotItem().getAxis("left").labelText == ""
    app.tool_rail.select_tool("Home")
    assert plot.home_curve is not None


def test_data_replaces_it(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("F", select=True)
    folder.data.new("Record", nparray=np.arange(5.0))
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    assert window.current_tool_name == "Home"
    assert window.plot_widget.home_curve is None
    assert window.plot_widget.rendered_trace_count == 1


@pytest.mark.parametrize("start", ["Main", "Stats", "Fit", "Spike", "Event", "Home"])
def test_start_with(qtbot, start):
    """Settings › General › Start with: the panel pyNM opens on."""
    manager = NMManager(quiet=True)
    manager.settings.start_tool = start
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    assert window.current_tool_name == start == window.tool_rail.current_tool_name
    shown = window.home_panel if start == "Home" else window.tool_tabs[start]
    assert window.tool_workspace.currentWidget() is shown
    assert window.tool_view_actions[start].isChecked()


def test_start_with_in_settings(qtbot):
    manager = NMManager(quiet=True)
    assert manager.settings.start_tool == "Home"  # the default
    dialog = SettingsDialog(manager.settings)
    qtbot.addWidget(dialog)
    combo = dialog.start_tool_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Home", "Main", "Stats", "Fit", "Spike", "Event"]
    assert combo.currentData() == "Home"
    combo.setCurrentIndex(combo.findData("Fit"))
    assert manager.settings.start_tool == "Fit"
    with pytest.raises(ValueError):
        manager.settings.start_tool = "Nowhere"


def test_open_demo_data(app):
    """Open Demo Data (#598): a folder Demo of simulated recordings, chosen
    and plotted as an opened file is; Home's own trace gives way to it."""
    app.home_panel.demo_button.click()
    folder = app._manager.folders["Demo"]
    assert app.selection_model.selection["folder"] is folder
    assert app.selection_model.selection["dataseries"] is folder.dataseries["Record"]
    plot = app.plot_widget
    assert plot.home_curve is None and plot.rendered_trace_count == 1
    assert plot.shown_trace.name == "RecordA0"  # channel A: the cell's spikes
    assert plot.shown_trace.yscale.units == "mV"
    commands = [e["command"] for e in app._manager.command_history.buffer]
    assert "nm.folders.new_demo()" in commands
    # Again, from File: another folder
    file_menu = next(a.menu() for a in app.menuBar().actions() if a.text() == "File")
    item = next(a for a in file_menu.actions() if a.text() == "Open Demo Data")
    item.trigger()
    assert "Demo_1" in app._manager.folders
    assert app.selection_model.selection["folder"] is app._manager.folders["Demo_1"]
