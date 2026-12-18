"""The strip's Data Set "All" (#644): every array of numbers of the folder or
subfolder, after the blank (the current array, still the default); its
count, stepping through its arrays, and a run on them."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402

pytestmark = pytest.mark.gui

X = np.arange(100) * 0.25


@pytest.fixture
def app(qtbot):
    """Demo: D0, D1, D2 (A·exp(−x/5)) and a text array, Notes; Stats run on
    Set0 = all three (subfolder Stats_Data_S0_0)."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=True)
    for i in range(3):
        folder.data.new("D%d" % i, nparray=(5.0 + i) * np.exp(-X / 5.0),
                        xscale={"delta": 0.25})
    folder.data.new("Notes", nparray=np.array(["a", "b"], dtype=object))
    folder.data.sets.add("Set0", ["D0", "D1", "D2"])
    manager.tool_add("stats")
    manager.stats.windows["w0"].func = "max"
    manager.stats.run_selection(folder, data="Set0")
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(data=folder.data["D1"], source="data")
    window.folder, window.manager = folder, manager
    return window


def _values(combo):
    return [combo.itemData(i) or "" for i in range(combo.count())]


def test_in_the_list_not_the_default(app):
    combo = app.selection_strip.combo("data_set")
    assert _values(combo) == ["", "All", "Set0"]
    assert combo.currentText() == ""  # the current array, as before
    assert app.selection_strip.data_count_label.text() == "n=1"


def test_its_count_and_stepping(app):
    app.selection_model.update(data_set="All")
    assert app.selection_strip.data_count_label.text() == "n=3"  # not Notes
    plot = app.plot_widget
    seen = [plot.current_item().name]
    for _ in range(3):
        plot.trace_next_button.click()
        seen.append(plot.current_item().name)
    assert set(seen) <= {"D0", "D1", "D2"} and "Notes" not in seen


def test_a_subfolders_results(app):
    """A Stats subfolder's arrays: All leaves out ST_data_names (text) and
    ST_epoch_num (bookkeeping); Fit runs on them, into one subfolder."""
    stats = app.folder.toolfolders["Stats_Data_S0_0"]
    app.selection_model.update(toolfolder=stats, source="data",
                               data=stats.data["ST_w0_max_y"])
    combo = app.selection_strip.combo("data_set")
    assert _values(combo)[:2] == ["", "All"]
    app.selection_model.update(data_set="All")
    n = len(stats.data.all_names())
    assert n == 2  # ST_w0_max_y, _x: not the detail arrays (Stats' preference off)
    assert app.selection_strip.data_count_label.text() == f"n={n}"
    app.tool_rail.select_tool("Fit")
    fit = app.tool_tabs["Fit"]
    fit.function_combo.setCurrentIndex(fit.function_combo.findData("line"))
    assert fit.run_info_label.text() == f"n={n}"
    fit.run_button.click()
    sub = app.folder.toolfolders["Fit_Line_Data_All_0"]
    assert len(sub.data["FT_M"].nparray) == n
    commands = [e["command"] for e in app.manager.command_history.buffer]
    assert ("nm.fit.run_selection(nm.folders['Demo'].toolfolders['Stats_Data_S0_0'], "
            "data='All')") in commands


def test_stats_detail_arrays_with_the_stats_preference(app):
    """A Stats subfolder's index and count arrays (ST_w0_max_i0, _n...) are
    in All only with Settings › Stats' "Show window and count ST_ arrays"."""
    stats = app.folder.toolfolders["Stats_Data_S0_0"]
    app.selection_model.update(toolfolder=stats, source="data",
                               data=stats.data["ST_w0_max_y"], data_set="All")
    label = app.selection_strip.data_count_label
    assert stats.data.all_names() == ["ST_w0_max_y", "ST_w0_max_x"]  # the default: off
    assert label.text() == "n=2"
    app.tool_tabs["Stats"].set_config_option("detail_arrays", True)
    assert "ST_w0_max_n" in stats.data.all_names()
    assert label.text() == f"n={len(stats.data.all_names())}"  # the count follows
    app.tool_tabs["Stats"].set_config_option("detail_arrays", False)
    assert label.text() == "n=2"


def test_the_data_list_follows_the_same_rule(app):
    """The strip's Data list, and < > with no Data Set, as All: a Stats
    subfolder's count arrays and row bookkeeping only with the preference."""
    stats = app.folder.toolfolders["Stats_Data_S0_0"]
    app.selection_model.update(toolfolder=stats, source="data",
                               data=stats.data["ST_w0_max_y"])
    combo = app.selection_strip.combo("data")
    listed = [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i)]
    assert listed == ["ST_w0_max_y", "ST_w0_max_x"]
    plot = app.plot_widget
    assert plot.trace_count_label.text() == "of 2"
    app.tool_tabs["Stats"].set_config_option("detail_arrays", True)
    listed = [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i)]
    assert "ST_w0_max_n" in listed and "ST_epoch_num" not in listed
    # A hidden array chosen (e.g. before the preference was turned off): kept
    app.selection_model.update(data=stats.data["ST_w0_max_n"])
    app.tool_tabs["Stats"].set_config_option("detail_arrays", False)
    listed = [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i)]
    assert listed == ["ST_w0_max_y", "ST_w0_max_x", "ST_w0_max_n"]
    assert combo.currentData() == "ST_w0_max_n"


def test_choosing_a_stats_subfolder_shows_its_first_result(app):
    stats = app.folder.toolfolders["Stats_Data_S0_0"]
    app.selection_model.update(toolfolder=stats, source="data")
    combo = app.selection_strip.combo("data")
    assert combo.currentData() == "ST_w0_max_y"  # not ST_data_names
    listed = [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i)]
    assert "ST_data_names" not in listed


def test_fit_window_arrays_with_fits_preference(app):
    """The Data list and All follow Fit's "Show window and count FT_
    arrays", as Fit2 does."""
    app.manager.fit.func_name = "exp"
    app.manager.fit.run_selection(app.folder, data="Set0")
    fit = app.folder.toolfolders["Fit_Exp_Data_S0_0"]
    app.selection_model.update(toolfolder=fit, source="data", data_set="All")
    combo = app.selection_strip.combo("data")

    def listed():
        return [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i)]

    assert "FT_nans" in listed()  # on by default
    with_window = app.selection_strip.data_count_label.text()
    app.tool_tabs["Fit"].set_config_option("show_window_arrays", False)
    assert "FT_nans" not in listed() and "FT_xbgn" not in listed()
    assert app.selection_strip.data_count_label.text() != with_window  # the count follows
    app.tool_tabs["Fit"].set_config_option("show_window_arrays", True)
    assert app.selection_strip.data_count_label.text() == with_window
