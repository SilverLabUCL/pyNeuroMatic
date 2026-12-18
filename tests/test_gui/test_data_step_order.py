"""< > step through the data arrays in the Data list's order (Settings ›
General › List order, #650), as does the Table's list; display only: runs,
the folder's order and data series' epochs unchanged."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui import list_order  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402

pytestmark = pytest.mark.gui

NAMES = ["RecordA10", "avg", "RecordA2", "Beta", "RecordA1"]  # in the order added
BY_NAME = ["avg", "Beta", "RecordA1", "RecordA2", "RecordA10"]


@pytest.fixture(autouse=True)
def _order_added():
    yield
    list_order.set_order(list_order.ADDED)  # the module's, for other tests


@pytest.fixture
def app(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    for i, name in enumerate(NAMES):
        folder.data.new(name, nparray=np.arange(5.0) + i)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(data=folder.data[NAMES[0]], source="data")
    window.folder, window.manager = folder, manager
    return window


def _set_order(app, order):
    app.manager.settings.list_order = order
    app._apply_settings()


def _data_list(app):
    combo = app.selection_strip.combo("data")
    return [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i)]


def _step_all(app, start):
    """From *start*, > to the end: the names visited."""
    app.selection_model.update(data=app.folder.data[start])
    plot = app.plot_widget
    seen = [plot.current_item().name]
    while plot.trace_next_button.isEnabled():
        plot.trace_next_button.click()
        seen.append(plot.current_item().name)
    return seen


@pytest.mark.parametrize("order, expected", [
    ("added", NAMES),
    ("newest", NAMES[::-1]),
    ("name", BY_NAME),
    ("name_reverse", BY_NAME[::-1]),
])
def test_steps_in_the_data_lists_order(app, order, expected):
    _set_order(app, order)
    assert _data_list(app) == expected
    assert _step_all(app, expected[0]) == expected
    # < back from the last, the other way
    plot = app.plot_widget
    plot.trace_previous_button.click()
    assert plot.current_item().name == expected[-2]


def test_a_data_set_and_all(app):
    _set_order(app, "name")
    app.folder.data.sets.add("Set0", ["RecordA10", "RecordA2", "avg"])
    app.selection_model.update(data=app.folder.data["avg"], data_set="Set0")
    plot = app.plot_widget
    plot.selection_only_action.setChecked(True)  # the step menu: the set's arrays only
    seen = ["avg"]
    for _ in range(2):
        plot.trace_next_button.click()
        seen.append(plot.current_item().name)
    assert seen == ["avg", "RecordA2", "RecordA10"]  # by name, within the set
    # The Table: the set's arrays, in the same order
    assert [d.name for d in app.table_panel.channel_table.model.arrays] == seen
    app.selection_model.update(data_set="All")
    assert [d.name for d in app.table_panel.channel_table.model.arrays] == BY_NAME


def test_the_order_changed_while_stepping(app):
    app.selection_model.update(data=app.folder.data["avg"])
    plot = app.plot_widget
    plot.trace_next_button.click()
    assert plot.current_item().name == "RecordA2"  # order added: after avg
    _set_order(app, "name")
    assert plot.current_item().name == "RecordA2"  # still shown
    plot.trace_next_button.click()
    assert plot.current_item().name == "RecordA10"  # by name: after RecordA2


def test_display_only(app):
    """A run on a Data Set analyses its arrays in the folder's order."""
    _set_order(app, "name")
    folder, nm = app.folder, app.manager
    folder.data.sets.add("Set0", ["RecordA10", "RecordA2", "avg"])
    nm.tool_add("stats")
    nm.stats.windows["w0"].func = "max"
    nm.stats.run_selection(folder, data="Set0")
    rows = [str(p).rsplit(".", 1)[-1] for p in
            folder.toolfolders["Stats_Data_S0_0"].data["ST_data_names"].nparray]
    assert rows == ["RecordA10", "avg", "RecordA2"]  # the folder's order
    assert list(folder.data.keys())[:5] == NAMES


def test_data_series_epochs_unchanged(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=12, n_points=3)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    manager.settings.list_order = "name_reverse"
    window._apply_settings()
    window.selection_model.update(dataseries=series, channel=series.channels["A"],
                                  epoch=series.epochs["E0"], source="dataseries")
    plot = window.plot_widget
    seen = [plot.current_item().name]
    for _ in range(3):
        plot.trace_next_button.click()
        seen.append(plot.current_item().name)
    assert seen == ["E0", "E1", "E2", "E3"]  # by epoch number
