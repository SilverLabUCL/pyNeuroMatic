"""Tests for the application shell and app-level GUI wiring."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6 import QtWidgets

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow, SelectionStrip, ToolRail
from pyneuromatic.gui.folder_browser import FolderBrowserWidget

pytestmark = pytest.mark.gui


@pytest.fixture
def nm():
    return NMManager(quiet=True)


def test_selection_strip_has_folder_data_and_series_sections(qtbot):
    strip = SelectionStrip()
    qtbot.addWidget(strip)
    assert strip.keys() == [
        "folder", "toolfolder",
        "data", "data_set",
        "dataseries", "channel", "epoch_set", "group_operator", "group",
    ]
    assert [strip.label(key) for key in strip.keys()] == [
        "Folder", "Subfolder",
        "Data", "Data Set",
        "Prefix", "Channel", "Epoch Set", "Operator", "Group",
    ]
    # Actions buttons are in place but not active yet
    for key in ("folder", "toolfolder", "data", "data_set", "dataseries",
                "epoch_set", "group"):
        assert strip.action_button(key).text() == "⋯"
        assert not strip.action_button(key).isEnabled()
    assert strip.source_button("data").text() == "Data"
    assert strip.source_button("dataseries").text() == "Data Series"


def test_menu_bar_is_not_replaced_by_selection_strip(qtbot, nm):
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    assert win.menuWidget() is win.menuBar()
    assert win.centralWidget().layout().itemAt(0).widget() is win.selection_strip


def test_plot_trace_navigator_steps_data_and_series(qtbot, nm):
    folder = nm.folders.new("Demo", select=False)
    for name, values in (
        ("RecordA0", [1.0, 2.0]),
        ("RecordA1", [3.0, 4.0]),
    ):
        folder.data.new(
            name,
            nparray=np.array(values),
            xscale={"start": 0.0, "delta": 1.0},
        )
    dataseries = folder.sync_dataseries("Record")
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    win.selection_model.update(folder=folder, data=folder.data["RecordA0"])

    navigator = win.plot_widget
    assert navigator.trace_index.minimum() == 0
    assert navigator.trace_index.maximum() == 1
    assert navigator.trace_name_label.text() == "RecordA0"

    navigator.trace_next_button.click()
    assert nm.select_values["data"] is folder.data["RecordA1"]
    assert navigator.trace_name_label.text() == "RecordA1"

    win.selection_model.update(dataseries=dataseries)
    assert navigator.trace_index.maximum() == 1
    navigator.trace_index.setValue(1)
    assert nm.select_values["epoch"] is dataseries.epochs["E1"]
    assert navigator.trace_name_label.text() == "RecordA1"

    navigator.trace_previous_button.click()
    assert nm.select_values["epoch"] is dataseries.epochs["E0"]
    assert navigator.trace_name_label.text() == "RecordA0"


def test_plot_channel_tab_is_the_strip_channel(qtbot, nm):
    """#523: only the strip's channel is listed (A; A | Stats2 in Stats): the
    plot shows the channel analysed; channels are chosen in the strip."""
    folder = nm.folders.new("Demo", select=False)
    for channel in ("A", "B"):
        for epoch in range(2):
            folder.data.new(
                f"Record{channel}{epoch}",
                nparray=np.array([epoch + (0 if channel == "A" else 10), 1.0]),
                xscale={"start": 0.0, "delta": 1.0},
                yscale={"label": "Vm", "units": "mV"},
            )
    folder.data.new(
        "StimA0",
        nparray=np.array([2.0, 3.0]),
        xscale={"start": 0.0, "delta": 1.0},
        yscale={"label": "Current", "units": "pA"},
    )
    dataseries = folder.sync_dataseries("Record", select=True)
    stim = folder.sync_dataseries("Stim")
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    plot = win.plot_widget
    if plot.plot_widget is None:
        pytest.skip("pyqtgraph is not installed")

    def tabs():
        return [plot.view_tabs.tabText(i) for i in range(plot.view_tabs.count())]

    assert tabs() == ["A Vm"]  # its label, its arrays' y label (#413); no results tab (#592)
    win.tool_rail.select_tool("Main")
    assert tabs() == ["A Vm", "Main2"]  # Main: its Main2 tab, no Stats2 tab (#523, #550)
    assert plot.view_tabs.tabText(plot.view_tabs.currentIndex()) == "A Vm"
    assert plot.current_trace is dataseries.get_data(channel="A", epoch="E0")

    win.selection_model.update(channel=dataseries.channels["B"])
    assert tabs() == ["B Vm", "Main2"]
    assert plot.view_tabs.tabText(plot.view_tabs.currentIndex()) == "B Vm"
    assert plot.current_trace is dataseries.get_data(channel="B", epoch="E0")
    assert plot.trace_name_label.text() == "RecordB0"

    plot.trace_index.setValue(1)
    assert plot.current_trace is dataseries.get_data(channel="B", epoch="E1")
    assert plot.plot_widget.getPlotItem().listDataItems()
    assert "epoch" not in win.selection_strip.keys()

    win.selection_model.update(dataseries=stim)
    assert nm.select_values["dataseries"] is stim
    assert tabs() == ["A Current", "Main2"]  # Main: its Main2 tab, no Stats2 tab (#523, #550)
    assert plot.view_tabs.tabText(plot.view_tabs.currentIndex()) == "A Current"
    assert plot.current_trace is stim.get_data(channel="A", epoch="E0")


def test_plot_overlay_limits_and_downsamples_traces(qtbot, nm):
    folder = nm.folders.new("Overlay", select=False)
    for epoch in range(8):
        folder.data.new(
            f"RecordA{epoch}",
            nparray=np.sin(np.linspace(0, 20 * np.pi, 5000) + epoch),
            xscale={"start": 0.0, "delta": 0.1},
        )
    dataseries = folder.sync_dataseries("Record", select=True)
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    navigator = win.plot_widget
    if navigator.plot_widget is None:
        pytest.skip("pyqtgraph is not installed")

    assert navigator.overlay_count.value() == 0  # no overlay
    assert len(navigator.plot_widget.getPlotItem().listDataItems()) == 1

    navigator.overlay_count.setValue(2)  # 2 epochs with the current one

    curves = navigator.plot_widget.getPlotItem().listDataItems()
    assert navigator.rendered_trace_count == 3
    assert len(curves) == 3
    assert navigator.overlay_status_label.text() == "Showing 3 of 8 traces"
    assert all(curve.opts["autoDownsample"] for curve in curves)
    assert all(curve.opts["clipToView"] for curve in curves)

    navigator.overlay_count.setValue(5)
    assert navigator.rendered_trace_count == 6
    navigator.overlay_count.setValue(0)
    assert navigator.rendered_trace_count == 1
    assert dataseries.epochs.selected_name == "E0"


def test_app_window_builds_shell(qtbot, nm):
    win = NMAppWindow(nm)
    qtbot.addWidget(win)

    assert win.menuBar() is not None
    assert hasattr(win, "selection_strip")
    assert hasattr(win, "tool_rail")
    assert hasattr(win, "tool_workspace")
    assert hasattr(win, "history_panel")
    assert hasattr(win, "selection_model")
    assert hasattr(win, "browser_widget")
    assert hasattr(win, "plot_widget")
    assert [win.panel_tabs.tabText(i) for i in range(win.panel_tabs.count())] == [
        "Plot", "Table", "Browser"]  # a toggle (#460), as tabs (#517)
    assert win.context_panel.currentWidget() is win.plot_widget
    assert win.plot_widget.view_tabs is win.table_panel.view_tabs is win.view_tabs
    assert isinstance(win.browser_widget, FolderBrowserWidget)
    assert win.tool_rail.tool_names() == ["Home", "Main", "Stats", "Fit", "Spike", "Event"]  # #592, #659
    assert win.tool_workspace.currentWidget() is win.home_panel  # Start with: Home
    win.show()
    qtbot.waitUntil(lambda: win.workspace_splitter.width() > 0)
    workspace_width, plot_width = win.workspace_splitter.sizes()[1:]
    assert workspace_width < plot_width


def test_browser_selection_updates_shared_gui_state(qtbot, nm):
    folder = nm.folders.new("folder0", select=False)
    data = folder.data.new("Record", nparray=np.array([1.0, 2.0, 3.0]))
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    win.selection_model.clear()

    model = win.browser_widget.model
    folders_group = model.index(0, 0)
    folder_index = _find_child(model, folders_group, "folder0")
    data_group = _find_child(model, folder_index, "Data")
    data_index = _find_child(model, data_group, "Record")
    win.browser_widget.tree.setCurrentIndex(data_index)

    assert win.selection_model.selection["data"] is None
    win.browser_widget._request_selection(data_index)

    assert win.selection_model.selection["data"] is data
    assert win.selection_strip.combo("data").currentText() == "Record"
    assert "Record" in win.windowTitle()
    assert "Record" in win.history_panel.text()

    win.selection_model.clear()

    assert all(value is None for value in win.selection_model.selection.values())
    assert win.selection_strip.combo("data").currentText() == ""
    assert win.windowTitle() == "pyNeuroMatic"


def test_browser_array_of_the_data_series_selects_its_channel_and_epoch(qtbot, nm):
    """With a data series the source, an array of it chosen in the Browser
    selects its channel and epoch, not the array as Data (#537)."""
    folder = nm.folders.new("Demo", select=False)
    for name in ("RecordA0", "RecordA1", "RecordB0", "RecordB1", "Other"):
        folder.data.new(name, nparray=np.array([1.0, 2.0]))
    series = folder.sync_dataseries("Record")
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    win.selection_model.update(folder=folder, dataseries=series, source="dataseries")

    win._on_browser_selection_requested({"object": folder.data["RecordB1"]})
    selection = win.selection_model.selection
    assert selection["source"] == "dataseries" and selection["dataseries"] is series
    assert selection["channel"].name == "B" and selection["epoch"].name == "E1"
    # In the Epoch Set: kept; outside it: All, so the epoch is one of them
    series.epochs.sets.add("Set1", ["E0"])
    win.selection_model.update(epoch_set="Set1")
    win._on_browser_selection_requested({"object": folder.data["RecordA0"]})
    assert win.selection_model.selection["epoch_set"] == "Set1"
    win._on_browser_selection_requested({"object": folder.data["RecordA1"]})
    selection = win.selection_model.selection
    assert selection["epoch"].name == "E1" and selection["epoch_set"] == "All"

    # Not one of its arrays: Data, as before
    win._on_browser_selection_requested({"object": folder.data["Other"]})
    selection = win.selection_model.selection
    assert selection["source"] == "data" and selection["data"].name == "Other"
    # Data the source: an array of the series is Data too
    win._on_browser_selection_requested({"object": folder.data["RecordA0"]})
    selection = win.selection_model.selection
    assert selection["source"] == "data" and selection["data"].name == "RecordA0"


def test_selection_menus_follow_folder_and_series(qtbot, nm):
    folder1 = nm.folders.new("Demo1", select=False)
    folder1.data.new(
        "AlphaA0", nparray=np.array([1.0, 2.0]),
        xscale={"start": 0.0, "delta": 1.0},
    )
    folder1.data.new(
        "AlphaB1", nparray=np.array([3.0, 4.0]),
        xscale={"start": 0.0, "delta": 1.0},
    )
    folder1.data.new(
        "BetaA0", nparray=np.array([5.0, 6.0]),
        xscale={"start": 0.0, "delta": 1.0},
    )
    alpha = folder1.sync_dataseries("Alpha")
    folder1.sync_dataseries("Beta")
    alpha.epochs.sets.add("Demo1Set", ["E0"])
    alpha.epochs.groups.assign_cyclic(["E0", "E1"], n_groups=2)

    folder2 = nm.folders.new("Demo2", select=False)
    folder2.data.new(
        "GammaA0", nparray=np.array([7.0, 8.0]),
        xscale={"start": 0.0, "delta": 1.0},
    )
    folder2.data.new(
        "GammaA1", nparray=np.array([8.0, 9.0]),
        xscale={"start": 0.0, "delta": 1.0},
    )
    folder2.data.new(
        "GammaB0", nparray=np.array([9.0, 10.0]),
        xscale={"start": 0.0, "delta": 1.0},
    )
    folder2.data.new(
        "GammaB1", nparray=np.array([9.0, 10.0]),
        xscale={"start": 0.0, "delta": 1.0},
    )
    gamma = folder2.sync_dataseries("Gamma")
    gamma.epochs.sets.add("Demo2Set", ["E0"])
    gamma.epochs.groups.assign_cyclic(["E0", "E1"], n_groups=2)

    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    strip = win.selection_strip
    (
        folder_menu,
        data_menu,
        series_menu,
        channel_menu,
        set_menu,
        operator_menu,
        group_menu,
    ) = (strip.combo(key) for key in ("folder", "data", "dataseries", "channel", "epoch_set", "group_operator", "group"))

    assert _combo_values(folder_menu) == ["", "Demo1", "Demo2"]
    assert _combo_values(data_menu) == ["", "AlphaA0", "AlphaB1", "BetaA0"]
    assert _combo_values(series_menu) == ["", "Alpha", "Beta"]
    assert folder_menu.currentText() == "Demo1"
    assert win.selection_model.selection["source"] == "dataseries"
    assert series_menu.currentText() == "Alpha"
    assert channel_menu.currentText() == "A"
    assert win.plot_widget.trace_name_label.text() == "AlphaA0"
    # Numbered sets, then named ones, then SetX (#503)
    assert _combo_values(set_menu) == ["", "All Epochs", "All Sets", "Set0", "Set1", "Demo1Set", "SetX"]
    assert _combo_values(group_menu) == ["", "All", "0", "1"]
    assert _combo_values(operator_menu) == ["", "AND", "OR"]  # always: choose it first

    operator_menu.setCurrentText("AND")
    set_menu.setCurrentText("Demo1Set")
    group_menu.setCurrentText("1")
    folder_menu.setCurrentText("Demo2")

    assert nm.select_values["folder"] is folder2
    assert win.selection_model.selection["source"] == "dataseries"
    assert nm.select_values["dataseries"] is folder2.dataseries["Gamma"]
    assert _combo_values(data_menu) == ["", "GammaA0", "GammaA1", "GammaB0", "GammaB1"]
    assert _combo_values(series_menu) == ["", "Gamma"]
    assert channel_menu.currentText() == "A"
    assert win.plot_widget.trace_name_label.text() == "GammaA0"
    assert _combo_values(set_menu) == ["", "All Epochs", "All Sets", "Set0", "Set1", "Demo2Set", "SetX"]
    assert set_menu.currentText() == "All Epochs"
    assert _combo_values(group_menu) == ["", "All", "0", "1"]
    assert group_menu.currentText() == ""
    assert operator_menu.currentText() == ""
    operator_menu.setCurrentText("OR")
    set_menu.setCurrentText("Demo2Set")
    group_menu.setCurrentText("0")

    series_menu.setCurrentText("Gamma")

    assert nm.select_values["dataseries"] is folder2.dataseries["Gamma"]
    channel_menu.setCurrentText("B")
    win.plot_widget.trace_index.setValue(1)
    assert nm.select_values["epoch"] is folder2.dataseries["Gamma"].epochs["E1"]
    data_menu.setCurrentText("GammaB1")
    assert nm.select_values["data"] is folder2.data["GammaB1"]
    assert win.plot_widget.trace_name_label.text() == "GammaB1"

    series_menu.setCurrentText("Gamma")

    assert nm.select_values["channel"] is folder2.dataseries["Gamma"].channels["B"]
    assert nm.select_values["epoch"] is folder2.dataseries["Gamma"].epochs["E1"]
    assert win.plot_widget.trace_name_label.text() == "GammaB1"

    folder_menu.setCurrentIndex(0)
    assert all(value is None for value in win.selection_model.selection.values())
    folder_menu.setCurrentText("Demo1")
    assert win.selection_model.selection["source"] == "dataseries"
    assert series_menu.currentText() == "Alpha"
    assert win.plot_widget.trace_name_label.text() == "AlphaA0"
    assert set_menu.currentText() == "Demo1Set"
    assert group_menu.currentText() == "1"
    assert operator_menu.currentText() == "AND"

    folder_menu.setCurrentText("Demo2")
    assert win.selection_model.selection["source"] == "dataseries"
    assert series_menu.currentText() == "Gamma"
    # The plot shows the strip's channel (B, remembered for Gamma)
    assert channel_menu.currentText() == "B"
    assert win.plot_widget.view_tabs.tabText(win.plot_widget.view_tabs.currentIndex()) == "B"
    assert win.plot_widget.trace_name_label.text() == "GammaB1"
    assert set_menu.currentText() == "Demo2Set"
    assert group_menu.currentText() == "0"
    assert operator_menu.currentText() == "OR"


def test_selection_memory_is_independent_per_dataseries(qtbot, nm):
    folder = nm.folders.new("Demo", select=False)
    for name, values in (
        ("AlphaA0", [1.0, 2.0]),
        ("AlphaB1", [3.0, 4.0]),
        ("BetaC2", [5.0, 6.0]),
        ("BetaD3", [7.0, 8.0]),
    ):
        folder.data.new(name, nparray=np.array(values))
    alpha = folder.sync_dataseries("Alpha", select=True)
    beta = folder.sync_dataseries("Beta")
    alpha.epochs.sets.add("AlphaSet", ["E0"])
    alpha.epochs.groups.assign_cyclic(["E0", "E1"], n_groups=2)
    beta.epochs.sets.add("BetaSet", ["E1"])
    beta.epochs.groups.assign_cyclic(["E0", "E1"], n_groups=2)

    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    _, _, series_menu, channel_menu, set_menu, operator_menu, group_menu = (
        win.selection_strip.combo(key) for key in ("folder", "data", "dataseries", "channel", "epoch_set", "group_operator", "group")
    )
    trace_navigator = win.plot_widget

    operator_menu.setCurrentText("AND")  # first: Set and Group are then both kept
    set_menu.setCurrentText("AlphaSet")
    group_menu.setCurrentText("1")
    channel_menu.setCurrentText("B")
    trace_navigator.trace_index.setValue(1)
    series_menu.setCurrentText("Beta")

    assert nm.select_values["dataseries"] is beta
    assert channel_menu.currentText() == "A"
    assert trace_navigator.trace_index.value() == 0
    assert set_menu.currentText() == "All Epochs"
    assert group_menu.currentText() == ""
    assert operator_menu.currentText() == ""

    operator_menu.setCurrentText("OR")
    set_menu.setCurrentText("BetaSet")
    group_menu.setCurrentText("0")
    series_menu.setCurrentText("Alpha")

    assert nm.select_values["dataseries"] is alpha
    assert channel_menu.currentText() == "B"
    assert trace_navigator.trace_index.value() == 1
    assert set_menu.currentText() == "AlphaSet"
    assert group_menu.currentText() == "1"
    assert operator_menu.currentText() == "AND"

    series_menu.setCurrentText("Beta")

    assert channel_menu.currentText() == "A"
    assert trace_navigator.trace_index.value() == 0
    assert set_menu.currentText() == "BetaSet"
    assert group_menu.currentText() == "0"
    assert operator_menu.currentText() == "OR"


def test_data_and_dataseries_sections_are_independent(qtbot, nm):
    folder = nm.folders.new("Demo", select=False)
    scale = {"start": 0.0, "delta": 1.0, "label": "Time", "units": "ms"}
    yscale = {"label": "Vm", "units": "mV"}
    folder.data.new("Flat0", nparray=np.array([1.0, 2.0]), xscale=scale, yscale=yscale)
    folder.data.new("RecordA0", nparray=np.array([3.0, 4.0]), xscale=scale, yscale=yscale)
    folder.data.new("RecordB1", nparray=np.array([5.0, 6.0]), xscale=scale, yscale=yscale)
    record = folder.sync_dataseries("Record", select=True)
    record.epochs.sets.add("EpochSet", ["E0"])
    record.epochs.groups.assign_cyclic(["E0", "E1"], n_groups=2)
    folder.data.sets.add("FlatSet", ["Flat0"])
    folder.data.sets.add("DataSet", ["RecordA0"])

    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    strip = win.selection_strip
    data_menu, data_set_menu, series_menu, channel_menu, epoch_set_menu, group_menu = (
        strip.combo(key)
        for key in ("data", "data_set", "dataseries", "channel", "epoch_set", "group")
    )
    plot = win.plot_widget

    assert series_menu.currentText() == "Record"
    assert strip.source_button("dataseries").isChecked()
    assert strip.is_active_section("dataseries")
    assert strip.source_button("data").isEnabled()  # a data array is selected too
    # All first (#644), then the sets in order (#503); blank (the current array) by default
    assert _combo_values(data_set_menu) == ["", "All", "DataSet", "FlatSet"]
    assert data_set_menu.currentText() == ""
    assert _combo_values(epoch_set_menu) == ["", "All Epochs", "All Sets", "Set0", "Set1", "EpochSet", "SetX"]
    assert _combo_values(group_menu) == ["", "All", "0", "1"]

    channel_menu.setCurrentIndex(channel_menu.findData("B"))  # "B <label>"
    epoch_set_menu.setCurrentText("EpochSet")
    data_menu.setCurrentText("RecordA0")

    # Choosing data makes Data the source; the data series stays selected
    assert nm.select_values["data"] is folder.data["RecordA0"]
    assert nm.select_values["dataseries"] is record
    assert strip.source_button("data").isChecked()
    assert strip.is_active_section("data")
    assert not strip.is_active_section("dataseries")
    assert series_menu.currentText() == "Record"
    assert channel_menu.currentData() == "B"
    assert epoch_set_menu.currentText() == "EpochSet"
    assert plot.trace_name_label.text() == "RecordA0"

    data_set_menu.setCurrentText("DataSet")
    assert win.selection_model.selection["data_set"] == "DataSet"
    assert win.selection_model.selection["epoch_set"] == "EpochSet"

    # The radio buttons switch the source without changing the choices
    strip.source_button("dataseries").click()
    assert win.selection_model.selection["source"] == "dataseries"
    assert plot._trace_mode == "dataseries"
    assert data_menu.currentText() == "RecordA0"
    strip.source_button("data").click()
    assert plot.trace_name_label.text() == "RecordA0"


def test_subfolder_selector_lists_toolfolder_data(qtbot, nm):
    folder = nm.folders.new("Demo", select=False)
    folder.data.new("RecordA0", nparray=np.array([1.0, 2.0]))
    stats = folder.toolfolders.new("Stats_0")
    stats.data.new("ST_w0_mean_y", nparray=np.array([1.5]))
    nm.select_value_set(folder)

    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    strip = win.selection_strip
    sub_menu, data_menu = strip.combo("toolfolder"), strip.combo("data")

    assert _combo_values(sub_menu) == ["", "Stats_0"]  # empty: the folder itself
    assert _combo_values(data_menu) == ["", "RecordA0"]

    sub_menu.setCurrentText("Stats_0")
    assert nm.select_values["toolfolder"] is stats
    assert _combo_values(data_menu) == ["", "ST_w0_mean_y"]
    data_menu.setCurrentText("ST_w0_mean_y")
    assert win.plot_widget.trace_name_label.text() == "ST_w0_mean_y"

    sub_menu.setCurrentIndex(0)
    assert nm.select_values["toolfolder"] is None
    assert _combo_values(data_menu) == ["", "RecordA0"]


def test_new_group_refreshes_group_selector(qtbot, nm, monkeypatch):
    folder = nm.folders.new("Demo", select=False)
    for name in ("RecordA0", "RecordB1"):
        folder.data.new(
            name,
            nparray=np.array([1.0, 2.0]),
            xscale={"start": 0.0, "delta": 1.0},
        )
    dataseries = folder.sync_dataseries("Record", select=True)
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    group_menu = win.selection_strip.combo("group")

    assert _combo_values(group_menu) == [""]

    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getInt",
        staticmethod(lambda *a, **k: (2, True)),
    )
    win.browser_widget._new_group(dataseries.epochs)

    assert _combo_values(group_menu) == ["", "All", "0", "1"]
    assert dataseries.epochs.groups.get_items(0) == []
    assert dataseries.epochs.groups.get_items(1) == []


def _find_child(model, parent, label):
    for row in range(model.rowCount(parent)):
        index = model.index(row, 0, parent)
        if model.data(index) == label:
            return index
    raise AssertionError(f"row not found: {label}")


def _combo_values(combo):
    return [combo.itemText(index) for index in range(combo.count())]


def test_tool_rail_switches_active_tool(qtbot, nm):
    win = NMAppWindow(nm)
    qtbot.addWidget(win)

    win.tool_rail.select_tool("Stats")

    assert win.current_tool_name == "Stats"
    assert win.tool_workspace.currentIndex() == win.tool_rail.index_for_name("Stats")


def test_data_dropdown_lists_only_numeric_arrays(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    folder.data.new("Wave", nparray=np.array([1.0, 2.0]))
    folder.data.new("Counts", nparray=np.array([1, 2], dtype=np.int16))
    folder.data.new("Paths", nparray=np.array(["nm.Demo.A0", "nm.Demo.A1"], dtype=object))
    folder.data.new("Labels", nparray=np.array(["a", "b"]))
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.refresh()
    window.selection_strip.refresh_options()
    combo = window.selection_strip.combo("data")
    names = [combo.itemText(i) for i in range(combo.count())]
    assert names == ["", "Wave", "Counts"]


def test_plot_steps_over_text_arrays(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    folder.data.new("A0", nparray=np.array([1.0, 2.0]))
    folder.data.new("Names", nparray=np.array(["x", "y"], dtype=object))
    folder.data.new("A1", nparray=np.array([3.0, 4.0]))
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(data=folder.data["A0"], source="data")
    panel = window.plot_widget
    assert panel.trace_count_label.text() == "of 2"
    panel.trace_next_button.click()
    assert panel.current_item().name == "A1"  # Names is skipped


def test_data_set_count_beside_the_dropdown(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    for name in ("A0", "A1", "A2"):
        folder.data.new(name, nparray=np.array([1.0]))
    folder.data.sets.add("Set0", [folder.data["A0"], folder.data["A2"]])
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    label = window.selection_strip.data_count_label
    window.selection_model.update(data=folder.data["A1"], source="data")
    assert label.text() == "n=1"  # the current array, without a Data Set
    window.selection_model.update(data_set="Set0")
    assert label.text() == "n=2" and label.toolTip() == "2 data arrays selected"
    folder.data.sets.add("Set1")
    window.selection_model.update(data_set="Set1")
    assert label.text() == "n=0"


def test_epoch_sets_listed_in_order(qtbot, nm):
    """The strip's Epoch Set list: All..., then Set0, Set1, Set2, ..., Set10,
    named sets, SetX; not the order they were made (#503)."""
    folder = nm.folders.new("Order", select=False)
    for epoch in range(2):
        folder.data.new(f"RecordA{epoch}", nparray=np.array([1.0, 2.0]))
    series = folder.sync_dataseries("Record", select=True)
    for name in ("Set10", "Drug", "Set2"):
        series.epochs.sets.add(name, [])
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    values = _combo_values(win.selection_strip.combo("epoch_set"))
    assert values[values.index("Set0"):] == ["Set0", "Set1", "Set2", "Set10", "Drug", "SetX"]
    assert values[1:3] == ["All Epochs", "All Sets"]  # built-in choices first


def test_window_and_app_have_the_icon(qtbot, nm):
    """pyNeuroMatic's icon (#545), at sizes from 16 to 1024 px."""
    from pyneuromatic.gui.app_window import ICONS, app_icon
    for name in ("icon.svg", "icon-macos.svg", "pyneuromatic.ico", "pyneuromatic.icns",
                 "wordmark.svg", "wordmark-dark.svg", "icon-16.png", "icon-1024.png"):
        assert (ICONS / name).exists(), name
    icon = app_icon()
    sizes = {(s.width(), s.height()) for s in icon.availableSizes()}
    assert {(16, 16), (32, 32), (512, 512), (1024, 1024)} <= sizes
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    assert not win.windowIcon().isNull()
    assert not QtWidgets.QApplication.instance().windowIcon().isNull()


def test_subfolder_fills_its_row_to_line_up_with_folder(qtbot, nm):
    """The Subfolder dropdown is as wide as its row allows, so its ⋯ lines up
    with Folder's."""
    from PyQt6 import QtCore
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    win.show()
    qtbot.waitUntil(lambda: win.selection_strip.combo("toolfolder").width() > 0)
    strip = win.selection_strip

    def right(key):
        button = strip._action_buttons[key]
        return button.mapTo(strip, QtCore.QPoint(button.width(), 0)).x()

    assert right("toolfolder") == right("folder")
    assert strip.combo("toolfolder").width() > strip.combo("toolfolder").minimumSizeHint().width()


def test_plot_axis_units_as_they_are(qtbot, nm):
    """The x and y units as the data's, with no SI prefix added: 1000 msec
    is 1000 msec, not 1 "kmsec"."""
    pytest.importorskip("pyqtgraph")
    folder = nm.folders.new("Demo", select=False)
    folder.data.new("RecordA0", nparray=np.zeros(1001),
                    xscale={"start": 0.0, "delta": 1.0, "units": "msec"},
                    yscale={"units": "pA"})
    win = NMAppWindow(nm)
    qtbot.addWidget(win)
    win.selection_model.update(folder=folder, data=folder.data["RecordA0"])
    plot = win.plot_widget.plot_widget
    plot.setXRange(0, 1000, padding=0)
    plot.setYRange(0, 5000, padding=0)
    for name, units in (("bottom", "msec"), ("left", "pA")):
        axis = plot.getAxis(name)
        assert not axis.autoSIPrefix
        assert axis.labelUnits == units
        assert axis.labelUnitPrefix == ""
        assert axis.autoSIPrefixScale == 1.0


def test_plot_x_values_in_one_numpy_step(nm):
    """The Plot's x values: from start and delta as a numpy array (a long
    array, e.g. 8.5 M points of a Concatenate, took seconds a point at a
    time); an x array's values as they are."""
    from pyneuromatic.gui.app_window import PlotPanel
    folder = nm.folders.new("Demo", select=False)
    data = folder.data.new("Cat", nparray=np.zeros(2_000_000),
                           xscale={"start": 5.0, "delta": 0.02, "units": "msec"})
    x = PlotPanel._x_values(data)
    assert isinstance(x, np.ndarray) and x.size == 2_000_000
    assert x[0] == 5.0 and x[-1] == pytest.approx(5.0 + 0.02 * 1_999_999)
    for index in (0, 1, 12345, 1_999_999):
        assert x[index] == pytest.approx(data.get_xvalue(index))
    uneven = folder.data.new("Uneven", nparray=np.array([1.0, 2.0, 3.0]))
    uneven.xarray = np.array([0.0, 1.0, 3.0])  # values set directly
    assert np.allclose(PlotPanel._x_values(uneven), [0.0, 1.0, 3.0])
