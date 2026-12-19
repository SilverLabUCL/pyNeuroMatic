"""Tool panels (#664): no title row (the tool rail and the tabs name the
tool); ⋯ (Settings) in the tabs' corner; the tool's name still in messages."""

import pytest

pytest.importorskip("PyQt6")

from PyQt6 import QtCore, QtWidgets  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import TOOL_TABS, NMAppWindow  # noqa: E402
from pyneuromatic.gui.settings_dialog import SettingsDialog  # noqa: E402
from pyneuromatic.gui.tool_tab import ToolTabWidget  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    window = NMAppWindow(NMManager(quiet=True))
    qtbot.addWidget(window)
    return window


@pytest.mark.parametrize("name", list(TOOL_TABS))
def test_no_title_row_and_the_settings_button_in_the_corner(app, name, monkeypatch):
    tab = app.tool_tabs[name]
    assert tab.tool_title == name
    # No heading with the tool's name
    assert not [label for label in tab.findChildren(QtWidgets.QLabel)
                if label.text() == name and label.isVisibleTo(tab)]
    # Its tabs are its first row
    first = tab.layout().itemAt(0).widget()
    assert first is tab.mode_tabs
    # ⋯ in the tabs' corner, opening Settings at the tool's page
    corner = tab.mode_tabs.cornerWidget(QtCore.Qt.Corner.TopRightCorner)
    assert corner is tab.settings_button and corner.text() == "⋯"
    assert corner.toolTip() == f"{name} settings (opens Settings at {name})"
    opened = []
    monkeypatch.setattr(SettingsDialog, "exec",
                        lambda dialog: opened.append(dialog.current_page()))
    corner.click()
    assert opened == [name]


def test_a_tool_without_tabs_keeps_its_button(qtbot):
    tab = ToolTabWidget("Bare")
    qtbot.addWidget(tab)
    assert tab.settings_button.isVisibleTo(tab)
    assert tab.tool_title == "Bare"


def test_history_still_names_the_tool(app):
    tab = app.tool_tabs["Stats"]
    entries = []
    tab.history_entry.connect(lambda kind, text: entries.append(text))
    tab.set_status("Complete")
    tab._log_run(True)
    assert entries == ["Stats: Complete"]
