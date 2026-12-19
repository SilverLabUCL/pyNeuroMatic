"""Event2 (#666): an Event subfolder's results: its Folder and Array lists,
Plot and Raster, the Events, Rejected and Epochs tables, and updates."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.event2_view import Event2Panel  # noqa: E402

pytestmark = pytest.mark.gui

# Each epoch: 2000 points, x = 0..199.9 ms; negative events (-14 pA) at
EVENTS = {0: (30, 90, 150), 1: (60,), 2: (40, 120)}


@pytest.fixture
def app(qtbot):
    """Series Record: channel A x 3 epochs, all; Event: threshold 5,
    negative, refractory 5 (one crossing per event: no second on a tail)."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=2000)
    x = np.arange(2000) * 0.1
    rng = np.random.default_rng(0)
    for number, data in enumerate(series.channels["A"].data):
        y = rng.normal(0, 0.2, 2000)
        for t0 in EVENTS[number]:
            t = x - t0
            y += np.where(t > 0, -20 * (np.exp(-t / 5) - np.exp(-t / 0.5)), 0)
        data.nparray = y
        data.xscale.delta = 0.1
        data.xscale.units = "ms"
        data.yscale.units = "pA"
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Event")
    window.selection_model.update(epoch_set="All")
    tab = window.tool_tabs["Event"]
    tab.polarity_combo.setCurrentIndex(tab.polarity_combo.findData("negative"))
    tab.value_edit.setText("5")
    tab.value_edit.editingFinished.emit()
    tab.set_config_option("refractory", 5.0)
    window.event, window.manager, window.folder = tab, manager, folder
    return window


def _run(app):
    app.event._execute()
    return app.event.run_folder()


def _arrays(panel):
    return [panel.array_combo.itemData(i) for i in range(panel.array_combo.count())]


def test_the_tab_without_results(app):
    tab = app.event
    assert tab.mode_tabs.tabText(1) == "Event2"
    assert isinstance(tab.event2, Event2Panel)
    assert not tab.has_results()
    tab.mode_tabs.setCurrentWidget(tab.event2)
    assert "No saved Event results in Demo" in tab.event2.message_label.text()
    assert not tab.run_row.isVisible()  # Run belongs to Event1


def test_after_a_run_event2_and_its_raster(app):
    tab = app.event
    tf = _run(app)
    assert tab.mode_tabs.currentWidget() is tab.event2  # the decision in #666
    panel = tab.event2
    assert panel.toolfolder() is tf
    assert panel.selected_array() == "EV_x"
    assert app.plot_widget.tool_page("Event") is tab.plot_view
    title = tab.plot_view.plot_widget.getPlotItem().titleLabel.text
    assert title == f"{tf.name}: raster"
    title, y, x, xlabel, ylabel, style = panel.raster_plot()
    assert style == "raster" and xlabel == "Time (ms)" and ylabel == "Epoch"
    assert [round(v) for v in x] == [30, 90, 150, 60, 40, 120]
    assert list(y) == [0, 0, 0, 1, 2, 2]


def test_the_array_list_by_table(app):
    tf = _run(app)
    panel = app.event.event2
    events = ["EV_x", "EV_onset", "EV_peak", "EV_epoch"]  # no amplitude (#668)
    rejected = ["EVR_x", "EVR_onset", "EVR_peak", "EVR_epoch"]
    rows = ["EV_count", "EV_reject_count", "EV_rate"]
    assert _arrays(panel) == events + rejected + rows  # the shorter set
    # Settings › Event: every column
    app.event.set_config_option("table_all_columns", True)
    assert _arrays(panel)[:8] == ["EV_" + c for c in (
        "x", "y", "onset", "onset_y", "peak", "peak_y", "base", "epoch")]
    assert app.manager.event.config.table_all_columns
    assert tf.name == panel.toolfolder().name


def test_plot_an_event_column_against_the_event_number(app):
    tf = _run(app)
    panel = app.event.event2
    panel.select_array("EV_peak")
    title, y, x, xlabel, ylabel, style = panel.selected_plot()
    assert x is None and xlabel == "event"  # the event number (#666)
    assert len(y) == 6 and ylabel == "EV_peak (ms)"
    assert not panel.plot_x_menu.menuAction().isEnabled()
    # A row array: against its epochs (Plot x: epoch), or the row index
    panel.select_array("EV_count")
    title, y, x, xlabel, ylabel, style = panel.selected_plot()
    assert list(x) == [0, 1, 2] and xlabel == "epoch" and list(y) == [3, 1, 2]
    panel.set_plot_x("index")
    _t, _y, x, xlabel, _yl, _s = panel.selected_plot()
    assert x is None and xlabel == "data index"


def test_the_tables(app):
    tf = _run(app)
    panel = app.event.event2
    tables = panel.tables
    assert app.table_panel.tool_page("Event") is tables
    panel.select_array("EV_peak")  # Events: a row per event
    assert tables.columns == ["EV_x", "EV_onset", "EV_peak", "EV_epoch"]
    headers = [tables.arrays_table.horizontalHeaderItem(c).text() for c in range(4)]
    assert headers == ["time", "onset", "peak", "epoch"]
    assert tables.arrays_table.rowCount() == 6
    assert tables.arrays_table.item(3, 3).text() == "1"  # an epoch: whole
    assert tables.selected_array() == "EV_peak"
    panel.select_array("EV_rate")  # Epochs: a row per epoch, by data name
    assert tables.columns == ["EV_count", "EV_reject_count", "EV_rate"]
    rows = [tables.arrays_table.verticalHeaderItem(r).text() for r in range(3)]
    assert rows == ["RecordA0", "RecordA1", "RecordA2"]
    assert tables.arrays_table.item(0, 0).text() == "3"
    panel.select_array("EVR_x")  # Rejected: none
    assert tables.columns[0] == "EVR_x" and tables.arrays_table.rowCount() == 0
    # The decimals: Settings › Event
    panel.select_array("EV_peak")
    app.event.set_config_option("decimals", 1)
    assert app.manager.settings.event_decimals == 1
    text = tables.arrays_table.item(0, 2).text()  # a peak's time, e.g. 31.3
    assert len(text.split(".")[1]) == 1


def test_the_results_box(app):
    tf = _run(app)
    panel = app.event.event2
    panel.select_array("EV_peak")
    first = panel.details.toPlainText().splitlines()[0]
    # No amplitude (#668); the epochs with events instead
    assert first.startswith("3 epochs (3 with events), 6 events (0 rejected), mean rate ")
    assert first.endswith(" Hz") and "amp" not in first
    assert any(line.startswith("NMEvent:") for line in panel.details.toPlainText().splitlines())


def test_updated_after_event1_edits(app):
    tab = app.event
    tf = _run(app)
    panel = tab.event2
    panel.select_array("EV_count")
    assert tab.event2.tables.arrays_table.item(0, 0).text() == "3"
    # Edit in Event1… (Folder ⋯): Event1, the subfolder edited
    panel.review_action.trigger()
    assert tab.mode_tabs.currentWidget() is tab.event1_page
    assert tab.reviewed() is tf
    tab.set_config_option("find_next_after_deleting", False)
    app.selection_model.update(epoch=app.folder.dataseries["Record"].epochs["E0"])
    tab.step_event("first")
    tab.delete_button.click()  # E0's first event
    assert panel.tables.arrays_table.item(0, 0).text() == "2"  # updated
    # Show in Event2 (Event1's Subfolder ⋯)
    tab.event2_subfolder_action.trigger()
    assert tab.mode_tabs.currentWidget() is tab.event2 and panel.toolfolder() is tf


def test_folder_menu(app, monkeypatch):
    tf = _run(app)
    panel = app.event.event2
    actions = app.folder_actions
    monkeypatch.setattr(actions, "rename_subfolder",
                        lambda sub: (app.folder.toolfolders.rename(sub.name, "Event_Mine"),
                                     "Event_Mine")[1])
    panel.rename_folder()
    assert panel.toolfolder().name == "Event_Mine"
    assert app.event.review_combo.findData("Event_Mine") >= 0  # Event1 follows
    texts = [a.text() for a in panel.folder_menu.actions() if a.text()]
    assert texts[0] == "Edit in Event1…"
