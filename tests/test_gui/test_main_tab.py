"""Tests for the Main tool's tab: Main2's Plot and Table of the selection (#550)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
from PyQt6 import QtCore, QtGui

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow
from pyneuromatic.gui.context_views import rainbow_color
from pyneuromatic.gui.main_tab import MainToolTab, selected_arrays
from pyneuromatic.tools.nm_main_op import NMMainOpArithmetic


@pytest.fixture
def app(qtbot):
    """Demo: series Record, channels A, B x 3 epochs of 4 points; Set1 = [E1, E2]."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=3, n_points=4)
    for channel in ("A", "B"):
        for epoch in range(3):
            data = series.get_data(channel, f"E{epoch}")
            data.nparray = np.arange(4.0) + 10 * epoch + (100 if channel == "B" else 0)
            data.xscale.delta = 0.5
            data.xscale.units = "ms"
    series.epochs.sets.add("Set1", [series.epochs["E1"], series.epochs["E2"]])
    folder.data.new("Single", nparray=np.array([1.0, 2.0]))
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.folder, window.series = folder, series
    window.tool_rail.select_tool("Main")
    window.main = window.tool_tabs["Main"]
    return window


def _entry(app, name):
    """Choose *name* in Main1's list (e.g. "Plot", "Table"), then Run."""
    app.main.function_combo.setCurrentText(name)
    app.main.run_button.click()


def _select(app, **changes):
    app.selection_model.update({"folder": app.folder, "dataseries": app.series,
                                "source": "dataseries", **changes})


def test_the_tab_has_main1_and_main2(app):
    tab = app.main
    assert isinstance(tab, MainToolTab)
    assert [tab.mode_tabs.tabText(i) for i in range(tab.mode_tabs.count())] == [
        "Main1", "Main2"]
    assert tab.parameters_group.isHidden()  # no box around them (#539)
    assert not tab.run_row.isHidden()  # Main1's functions run (#553)
    assert "Main2" in [app.view_tabs.tabText(i) for i in range(app.view_tabs.count())]


def test_selected_arrays_follow_the_strip(app):
    series = app.series
    _select(app, channel=series.channels["A"], epoch=series.epochs["E0"], epoch_set="All")
    selected = selected_arrays(app.selection_model.selection)
    assert [g.label for g in selected.groups] == ["A"]
    assert [d.name for d in selected.arrays] == ["RecordA0", "RecordA1", "RecordA2"]
    assert selected.title == "Record · A · All Epochs · 3 epochs"
    _select(app, all_channels=True, epoch_set="Set1")
    selected = selected_arrays(app.selection_model.selection)
    assert [g.label for g in selected.groups] == ["A", "B"]
    assert [d.name for d in selected.groups[1].arrays] == ["RecordB1", "RecordB2"]
    assert selected.title == "Record · A, B · Epoch Set: Set1 · 2 epochs"
    _select(app, channel=series.channels["B"], epoch=series.epochs["E2"], epoch_set=None)
    selected = selected_arrays(app.selection_model.selection)  # no set: the current epoch
    assert [d.name for d in selected.arrays] == ["RecordB2"]
    # Data: the array
    app.selection_model.update(data=app.folder.data["Single"], source="data")
    selected = selected_arrays(app.selection_model.selection)
    assert [d.name for d in selected.arrays] == ["Single"]


def test_plot_draws_each_channel_with_its_epochs_overlaid(app):
    tab = app.main
    _select(app, all_channels=True, epoch_set="All")
    _answer(app, rainbow=False)  # one line of every epoch
    tab.mode_tabs.setCurrentWidget(tab.main2_page)
    assert tab.run_info_label.text() == "n=6"  # beside Run: 2 channels x 3 epochs, one run
    _entry(app, "Plot")
    plot = tab.plot_view
    assert len(plot.plots) == 2  # A above B, x linked
    assert plot.plots[1].getViewBox().linkedView(0) is plot.plots[0].getViewBox()
    x, y = plot.plots[0].listDataItems()[0].getData()
    finite = ~np.isnan(y)
    assert np.allclose(y[finite], np.concatenate([np.arange(4.0) + 10 * e for e in range(3)]))
    assert np.allclose(x[finite][:4], [0.0, 0.5, 1.0, 1.5])
    assert plot.plots[1].getAxis("bottom").labelUnits == "ms"  # not "kms"
    assert plot.title_label.text() == "Record · A, B · All Epochs · 3 epochs"
    # Shown: the Plot panel, at Main2's tab
    assert app.context_panel.currentWidget() is app.plot_widget
    assert app.view_tabs.current_view() == ("tool", "Main")


def test_plot_shows_a_channels_filters_and_transforms(app):
    from pyneuromatic.core.nm_transform import NMTransformInvert
    tab = app.main
    channel = app.series.channels["A"]
    channel.transform = [NMTransformInvert()]
    _select(app, channel=channel, epoch_set="All")
    _answer(app, rainbow=False)
    _entry(app, "Plot")
    _x, y = tab.plot_view.plots[0].listDataItems()[0].getData()
    assert np.nanmax(y) <= 0  # inverted, as the Plot shows it


def test_table_lists_every_array_read_only(app):
    tab = app.main
    _select(app, all_channels=True, epoch_set="Set1")
    _entry(app, "Table")
    model = tab.table_view.model
    headers = [model.headerData(c, QtCore.Qt.Orientation.Horizontal)
               for c in range(model.columnCount())]
    assert headers == ["x (ms)", "RecordA1", "RecordA2", "RecordB1", "RecordB2"]
    assert model.data(model.index(2, 3)) == "112"  # RecordB1: 100 + 10 + 2
    assert not model.flags(model.index(0, 1)) & QtCore.Qt.ItemFlag.ItemIsEditable
    assert app.context_panel.currentWidget() is app.table_panel


def test_drawn_as_clicked_and_without_deleted_arrays(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _entry(app, "Plot")
    _select(app, channel=app.series.channels["B"])  # not drawn until clicked
    assert tab.plot_view.title_label.text().startswith("Record · A ·")
    app.folder.data.pop("Single")
    tab.refresh()
    assert [d.name for d in tab.plot_view.shown.arrays] == [
        "RecordA0", "RecordA1", "RecordA2"]


def test_no_selection_plots_nothing_and_says_why(qtbot):
    window = NMAppWindow(NMManager(quiet=True))
    qtbot.addWidget(window)
    tab = window.tool_tabs["Main"]
    window.main = tab
    _entry(window, "Plot")
    assert tab.plot_view.shown is None
    assert tab.status_label.text().endswith("Choose a data array or a data series")


def _answer(app, rainbow=None, **values):
    """Plot's form set to *values* (rainbow: its Color)."""
    if rainbow is not None:
        values["colors"] = "rainbow" if rainbow else "one"
    app.main.forms["Plot"].set_values(values)


def test_offsets_move_each_epoch_from_the_one_before(app):
    """X and Y offsets: epoch i drawn at x + i*dx, y + i*dy; the data don't
    change (#550)."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _answer(app, rainbow=False, x_offset=10.0, y_offset=-1.0)
    _entry(app, "Plot")
    x, y = tab.plot_view.plots[0].listDataItems()[0].getData()
    finite = ~np.isnan(y)
    epoch2 = slice(8, 12)  # the third epoch's 4 points
    assert np.allclose(x[finite][epoch2], [20.0, 20.5, 21.0, 21.5])
    assert np.allclose(y[finite][epoch2], np.arange(4.0) + 20 - 2)
    assert np.allclose(app.series.get_data("A", "E2").nparray, np.arange(4.0) + 20)
    assert tab.plot_view.options.x_offset == 10.0  # kept for next time


def test_reverse_order_starts_from_the_last_epoch(app):
    """Reverse: the last epoch has no offset and the first color; the first
    epoch is offset most, and drawn last (on top)."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _answer(app, reverse=True, y_offset=-1.0)
    _entry(app, "Plot")
    curves = tab.plot_view.plots[0].listDataItems()
    first_drawn = curves[0].getData()[1]
    last_drawn = curves[-1].getData()[1]
    assert np.allclose(first_drawn[:4], np.arange(4.0) + 20)  # E2, not offset
    assert np.allclose(last_drawn[:4], np.arange(4.0) - 2)  # E0, offset twice
    hues = [c.opts["pen"].color().hsvHueF() for c in curves]
    assert hues == sorted(hues)  # E2 red ... E0 violet


def test_a_bad_plot_option_plots_nothing(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    tab.forms["Plot"].control("y_offset").setText("wide")
    _entry(app, "Plot")
    assert tab.plot_view.shown is None
    assert tab.status_label.text().endswith("Y offset: 'wide' is not a number")


def test_color_and_rainbow(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    assert tab.forms["Plot"].values()["colors"] == "rainbow"  # by default (#550)
    _answer(app, rainbow=False, color="#1d4ed8")
    _entry(app, "Plot")
    curves = tab.plot_view.plots[0].listDataItems()
    assert len(curves) == 1 and curves[0].opts["pen"].color().name() == "#1d4ed8"
    _answer(app, rainbow=True)  # an epoch each, red to violet
    _entry(app, "Plot")
    curves = tab.plot_view.plots[0].listDataItems()
    hues = [c.opts["pen"].color().hsvHueF() for c in curves]
    assert len(curves) == 3 and hues == sorted(hues)
    form = tab.forms["Plot"]
    assert form._rows["reverse_colors"][0].isEnabled()  # with Rainbow
    form.set_values({"reverse_colors": True})  # violet to red
    _entry(app, "Plot")
    curves = tab.plot_view.plots[0].listDataItems()
    assert [c.opts["pen"].color().hsvHueF() for c in curves] == sorted(hues, reverse=True)
    form.set_values({"colors": "one"})
    assert not form._rows["reverse_colors"][0].isEnabled()  # one color: none


def test_list_tips_dont_repeat_the_name(app):
    combo = app.main.function_combo
    tips = {combo.itemText(i): combo.itemData(i, QtCore.Qt.ItemDataRole.ToolTipRole)
            for i in range(combo.count()) if combo.itemText(i)}
    assert tips["Average"] == (
        "Compute the average along each data point of the selected arrays")
    assert tips["Delete Points"].startswith("Delete points from the selected arrays")


def test_one_list_with_plot_and_its_form(app):
    """Main1's list, as Stats' measures (#555): Plot, Table, then the
    functions, divided; Plot's options are its form, Rainbow by default."""
    tab = app.main
    combo = tab.function_combo
    items = [combo.itemText(i) or "---" for i in range(combo.count())]
    assert items == ["Choose…", "---", "Plot", "Table", "---", "Average", "Sum",
                     "SumSqr", "Min", "Max", "---", "Copy", "Concatenate", "Inequality", "Histogram", "---", "Insert Points",
                     "Delete Points", "Delete NaNs", "Crop", "Redimension",
                     "Reverse", "Rotate", "---", "Rescale X", "Set X Start", "Resample",
                     "Interpolate", "Align", "---", "Arithmetic", "Arithmetic by Array", "Replace Values",
                     "Baseline", "Normalize", "dF/F", "Rescale Y", "Smooth", "Filter",
                     "Differentiate", "Integrate"]
    assert tab.entry() is None  # "Choose…", as Stats1's
    assert tab.form() is None and tab.plot_ranges() == []
    assert not tab.reset_button.isEnabled()
    tab.run_button.click()  # nothing chosen: nothing done, and why
    assert tab.status_label.text().endswith("Choose function: Plot, Average, Baseline, Filter…")
    combo.setCurrentText("Plot")
    form = tab.forms["Plot"]
    assert [p.name for p in form.params] == ["colors", "color", "reverse_colors", "x_offset", "y_offset",
                                             "reverse"]
    assert form.values()["colors"] == "rainbow"
    swatch = form.control("color")
    assert not swatch.isEnabled()  # Rainbow: no one color to choose
    form.set_values({"colors": "one"})
    assert swatch.isEnabled()
    form._ask_color = lambda current: QtGui.QColor("#dc2626")
    swatch.click()
    assert form.values()["color"] == "#dc2626"
    assert tab.display_row.isHidden()  # Plot draws: no run, no Progress
    tab.function_combo.setCurrentText("Average")
    assert tab.plot_ranges()[0].key == "x"  # a function's x range


def test_rainbow_draws_many_epochs_in_few_lines(app):
    from pyneuromatic.gui.main_tab import (
        RAINBOW_COLORS, ChannelArrays, PlotOptions, Selected, SelectionPlot)
    arrays = [app.folder.data.new(f"Many{i}", nparray=np.arange(3.0)) for i in range(200)]
    plot = SelectionPlot()
    plot.options = PlotOptions(rainbow=True)
    lines = plot._lines(ChannelArrays("Data", arrays))
    assert len(lines) == RAINBOW_COLORS
    assert sum(np.count_nonzero(~np.isnan(y)) for _x, y, _c in lines) == 600
    plot.show_selected(Selected("Many", [ChannelArrays("Data", arrays)]))
    plot.deleteLater()


# --- Functions and Main2 (#553) ---------------------------------------------------

def _run(app, name="Average", **values):
    """Run function *name* from Main1, its form set to *values* (by
    parameter name, e.g. compute_sem=True, x=(0.5, 1))."""
    tab = app.main
    tab.function_combo.setCurrentText(name)
    tab.forms[name].set_values(values)
    tab.run_button.click()


def test_average_of_all_channels_in_one_series(app):
    """One run, every channel: Avg_Record_All_A0 and Avg_Record_All_B0 in
    the folder, a data series (#616); shown in Main2 and plotted."""
    _select(app, all_channels=True, epoch_set="All")
    _run(app, "Average", compute_sem=True)
    folder = app.folder
    assert np.allclose(folder.data["Avg_Record_All_B0"].nparray, np.arange(4.0) + 110)
    series = folder.dataseries["Avg_Record_All_"]
    assert list(series.channels.keys()) == ["A", "B"]
    assert "SEM_Avg_Record_All_" in folder.dataseries
    assert folder.data["Avg_Record_All_A0"].notes[-1]["note"].startswith("NMMain: Average(")
    assert not any(name.startswith("Main_") for name in folder.toolfolders)
    tab = app.main
    assert tab.mode_tabs.currentWidget() is tab.main2
    assert tab.main2.series() is series
    assert tab.main2.selected_array() == "Avg_Record_All_A0"
    assert tab.plot_view.title_label.text() == "Avg_Record_All_: E0"
    assert len(tab.plot_view.plots) == 2  # A above B
    assert app.view_tabs.current_view() == ("tool", "Main")


def test_one_channel_and_the_command(app):
    manager = app.selection_model.manager
    manager.command_history.enabled = True
    _select(app, channel=app.series.channels["B"], epoch_set="Set1")
    _run(app, "Max")
    assert np.allclose(app.folder.data["Max_Record_S1_B0"].nparray, np.arange(4.0) + 120)
    commands = [e["command"] for e in manager.command_history.buffer]
    assert commands[-2] == "nm.main.op = NMMainOpMax(ignore_nans=True)"
    assert commands[-1] == (
        "nm.main.run_selection(nm.folders['Demo'].dataseries['Record'], "
        "channel='B', epochs='Set1')")


def test_a_value_not_valid_runs_nothing(app):
    """The form's values are checked first: a bad one is said, with no run."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    begin, end = tab.forms["Average"].control("x")
    begin.setText("2")
    end.setText("1")
    tab.function_combo.setCurrentText("Average")
    tab.run_button.click()
    assert len(app.folder.toolfolders) == 0
    assert "begin must be less than end" in tab.status_label.text()


def test_each_function_shows_and_keeps_its_own_form(app):
    """The chosen function's form (#555), kept as set when another is chosen."""
    tab = app.main
    tab.function_combo.setCurrentText("Average")
    form = tab.form()
    assert tab.form_stack.currentWidget() is form
    assert [p.name for p in form.params] == ["x", "compute_stdv", "compute_var",
                                              "compute_sem"]
    form.control("compute_stdv").setChecked(True)
    assert tab.function_info.text().startswith(
        "Compute the average along each data point of the selected arrays")
    tab.function_combo.setCurrentText("Max")
    assert [p.name for p in tab.form().params] == ["x"]
    tab.function_combo.setCurrentText("Average")
    assert tab.form().values()["compute_stdv"] is True


def test_overwrite_in_settings_replaces_the_last(app):
    tab = app.main
    assert [o[:3] for o in tab.config_options()] == [
        ("ignore_nans", "Ignore NaNs", True), ("overwrite", "Overwrite results", False),
        ("ask_before_changing", "Ask before changing arrays", True)]
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Sum")
    _run(app, "Sum")
    assert app.main._tool.outputs == ["Sum_Record_All_A1"]  # the next epoch
    tab.set_config_option("overwrite", True)
    _run(app, "Sum")
    assert app.main._tool.outputs == ["Sum_Record_All_A1"]  # the last, replaced
    assert "Sum_Record_All_A2" not in app.folder.data


def test_main2_table_lists_the_outputs(app):
    tab = app.main
    _select(app, all_channels=True, epoch_set="All")
    _run(app, "Average")
    tab.main2.select_array("Avg_Record_All_B0")
    tab.main2.table_action.trigger()
    model = tab.table_view.model
    headers = [model.headerData(c, QtCore.Qt.Orientation.Horizontal)
               for c in range(model.columnCount())]
    assert headers[1:] == ["Avg_Record_All_A0", "Avg_Record_All_B0"]
    assert tab.table_view.selected_array().name == "Avg_Record_All_B0"
    assert app.context_panel.currentWidget() is app.table_panel


def test_ignore_nans_is_in_settings_not_the_form(app):
    """Ignore NaNs: Settings › Main, as for Stats and Spike."""
    tab = app.main
    app.series.get_data("A", "E1").nparray[0] = np.nan
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Sum")
    assert app.folder.data["Sum_Record_All_A0"].nparray[0] == 0 + 20  # the NaN left out
    tab.set_config_option("ignore_nans", False)
    tab.set_config_option("overwrite", True)  # other settings: replaced
    _run(app, "Sum")
    assert np.isnan(app.folder.data["Sum_Record_All_A0"].nparray[0])
    assert app.main._tool.config.ignore_nans is False


def test_x_range_and_its_lines(app):
    """The function's x range (#555): in its form, on the Plot as lines to
    drag, and in its command."""
    manager = app.selection_model.manager
    manager.command_history.enabled = True
    tab = app.main
    tab.function_combo.setCurrentText("Average")
    ranges = tab.plot_ranges()
    assert [(r.key, r.label, r.xbgn, r.xend) for r in ranges] == [
        ("x", "Average X range", -np.inf, np.inf)]
    begin, end = tab.form().control("x")
    begin.setText("0.5")
    end.setText("1")
    end.editingFinished.emit()
    assert (tab.plot_ranges()[0].xbgn, tab.plot_ranges()[0].xend) == (0.5, 1.0)
    assert "x" in app.plot_widget.range_overlay.regions
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")
    output = app.folder.data["Avg_Record_All_A0"]
    assert np.allclose(output.nparray, [11.0, 12.0])  # points at x 0.5 and 1
    assert output.xscale.start == 0.5
    commands = [e["command"] for e in manager.command_history.buffer]
    assert any(c.startswith("nm.main.op = NMMainOpAverage(") and "xbgn=0.5, xend=1.0" in c
               for c in commands)
    tab.set_plot_range("x", 0.0, 1.5, final=True)  # dragged: the boxes follow
    assert (begin.text(), end.text()) == ("0", "1.5")
    tab.function_combo.setCurrentText("Max")  # its own range, all of each array
    assert (tab.plot_ranges()[0].label, tab.plot_ranges()[0].xbgn) == ("Max X range", -np.inf)


def test_average_plotted_over_its_data(app):
    """Main2: an average over the arrays it was made from, in the overlay
    color; Plot with its data off: the average alone."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")
    group = tab.plot_view.shown.groups[0]
    assert [d.name for d in group.background] == ["RecordA0", "RecordA1", "RecordA2"]
    curves = tab.plot_view.plots[0].listDataItems()
    assert len(curves) == 2  # the data, then the average over it
    assert curves[0].opts["pen"].color().name() == tab.plot_view.background_color
    assert tab.main2.background_action.isEnabled()
    tab.main2.background_action.setChecked(False)
    assert len(tab.plot_view.plots[0].listDataItems()) == 1
    tab.main2.background_action.setChecked(True)
    _run(app, "Sum")  # not an average, min or max: no data behind
    assert not tab.main2.background_action.isEnabled()
    assert tab.plot_view.shown.groups[0].background == []



def test_average_with_a_stdv_or_sem_band(app):
    """Plot ± Stdv / ± SEM: a shaded band about the average, from its saved
    Stdv (or Var's root) or SEM; one at a time; greyed out without them."""
    import pyqtgraph as pg
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average", compute_var=True, compute_sem=True)  # no Stdv: from Var
    main2 = tab.main2
    main2.background_action.setChecked(False)
    stdv, sem = main2.error_actions["stdv"], main2.error_actions["sem"]
    assert stdv.isEnabled() and sem.isEnabled()

    def bands():
        return [i for i in tab.plot_view.plots[0].items if isinstance(i, pg.FillBetweenItem)]

    assert bands() == []  # off by default
    stdv.setChecked(True)
    assert len(bands()) == 1
    group = tab.plot_view.shown.groups[0]
    var = app.folder.data["Var_Avg_Record_All_A0"].nparray
    assert np.allclose(group.errors[0], np.sqrt(var))
    assert tab.plot_view.title_label.text().endswith("Avg_Record_All_: E0 ± Stdv")
    sem.setChecked(True)  # one band at a time
    assert not stdv.isChecked()
    assert np.allclose(tab.plot_view.shown.groups[0].errors[0],
                       app.folder.data["SEM_Avg_Record_All_A0"].nparray)
    main2.show_series("SEM_Avg_Record_All_")  # an average's band: not listed
    assert main2.series().name == "Avg_Record_All_"
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Average", compute_var=False, compute_sem=False)  # no band to make
    assert tab._tool.outputs == ["Avg_Record_All_A1"]  # the same average: next epoch
    assert not stdv.isEnabled() and not sem.isEnabled()


def test_main_range_lines_show_from_the_start(qtbot):
    """Main as the tool chosen at start (Settings › General › Start with,
    #592): its range lines are on the Plot without choosing another tool
    and back."""
    manager = NMManager(quiet=True)
    manager.settings.start_tool = "Main"
    folder = manager.folders.new("Demo", select=True)
    folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=4)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.refresh()
    assert window.tool_rail.current_tool_name == "Main"
    window.tool_tabs["Main"].function_combo.setCurrentText("Average")  # has an x range
    assert "x" in window.plot_widget.range_overlay.regions  # its X range



def test_ask_then_omit_leaves_epochs_out_of_the_average(app):
    """Progress › Ask after each: Omit leaves the epoch shown out of the
    function's outputs; the command says so, to repeat the run (#553)."""
    manager = app.selection_model.manager
    manager.command_history.enabled = True
    manager.settings.run_display = "ask"
    app._apply_settings()
    tab = app.main
    answers = ["continue", "omit", "all"]  # E1 omitted
    shown = []

    def prompt(_text):
        shown.append(tab.prompt_buttons["omit"].isVisibleTo(tab))
        answer = answers.pop(0) if answers else "cancel"
        QtCore.QTimer.singleShot(0, lambda: tab.answer_prompt(answer))

    tab.prompt_shown.connect(prompt)
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")
    assert shown[0]  # Omit offered, for a function
    folder = app.folder
    assert np.allclose(folder.data["Avg_Record_All_A0"].nparray, np.arange(4.0) + 10)  # E0, E2
    assert [d.name for d in folder.sources["Avg_Record_All_A0"]] == ["RecordA0", "RecordA2"]
    assert tab.status_label.text() == "Complete (omitted E1)"
    runs = [e["command"] for e in manager.command_history.buffer if "run_selection" in e["command"]]
    assert runs[-1].endswith("epochs='all', omit=['E1'])")


def test_main2_keeps_the_status_line(app):
    """As on Stats2's and Spike2's tabs: Run and Progress go, the status stays."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")
    assert tab.mode_tabs.currentWidget() is tab.main2
    assert tab.run_row.isHidden() and tab.display_row.isHidden()
    assert not tab.status_label.isHidden()
    assert tab.status_label.text() == "Complete"


def test_main2_shows_each_runs_own_output(app):
    """After each run, Main2 chooses and plots that run's first output, in
    its data series, not the one chosen before."""
    tab = app.main
    tab.set_config_option("overwrite", True)
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    for name, output in (("Average", "Avg_Record_All_A0"), ("Max", "Max_Record_All_A0"),
                         ("Sum", "Sum_Record_All_A0"), ("Average", "Avg_Record_All_A0")):
        tab.mode_tabs.setCurrentWidget(tab.main1_page)
        _run(app, name)
        assert tab.main2.series().name == output[:-2]
        assert tab.main2.selected_array() == output
        assert tab.plot_view.title_label.text() == f"{output[:-2]}: E0"


def test_overwrite_shows_this_runs_outputs_not_an_earlier_stdv(app):
    """With Overwrite, an earlier Average's Stdv isn't a later run's output:
    Max chooses Max_; an Average without Stdv makes Avg_ alone."""
    tab = app.main
    tab.set_config_option("overwrite", True)
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average", compute_stdv=True)
    assert tab._tool.outputs == ["Avg_Record_All_A0", "Stdv_Avg_Record_All_A0"]
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Max")
    assert tab._tool.outputs == ["Max_Record_All_A0"]
    assert tab.main2.selected_array() == "Max_Record_All_A0"
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Average", compute_stdv=False)  # the form kept it: unticked
    assert tab._tool.outputs == ["Avg_Record_All_A0"]  # the Stdv is the earlier run's
    assert tab.main2.selected_array() == "Avg_Record_All_A0"


def test_main2_bands_and_data_behind_an_average(app):
    """Main2's ± SEM and the data behind an average, found in the folder."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average", compute_sem=True)
    assert tab._tool.outputs == ["Avg_Record_All_A0", "SEM_Avg_Record_All_A0"]
    main2 = tab.main2
    assert main2.selected_array() == "Avg_Record_All_A0"
    assert main2.error_actions["sem"].isEnabled()
    assert not main2.error_actions["stdv"].isEnabled()  # not computed
    assert main2.background_action.isEnabled()
    assert main2._listed_names() == ["Avg_Record_All_"]  # not its SEM_


def test_reset_sets_the_chosen_functions_form_back(app):
    """Reset: the chosen function's parameters back to their defaults; the
    other functions' forms keep theirs."""
    tab = app.main
    tab.forms["Max"].set_values({"x": (1.0, 2.0)})
    tab.function_combo.setCurrentText("Average")
    tab.form().set_values({"x": (0.5, 1.0), "compute_sem": True})
    tab.reset_button.click()
    assert tab.form().values() == {"x": (-np.inf, np.inf), "compute_stdv": False,
                                   "compute_var": False, "compute_sem": False}
    assert tab.plot_ranges()[0].xbgn == -np.inf  # its lines follow
    assert tab.forms["Max"].values()["x"] == (1.0, 2.0)


# --- Operations (#557) ---------------------------------------------------------

def test_baseline_changes_the_arrays_after_asking(app):
    """An operation changes the selected arrays themselves, asked first
    (Settings › Main); its window on the Plot in its own color."""
    manager = app.selection_model.manager
    manager.command_history.enabled = True
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    tab.function_combo.setCurrentText("Baseline")
    assert tab.function_info.text().startswith("Permanent operation")
    tab.form().set_values({"window": (0.0, 0.5)})
    (window,) = tab.plot_ranges()
    assert (window.label, window.xbgn, window.xend, window.color) == (
        "Baseline", 0.0, 0.5, "#16a34a")
    asked = []
    tab._confirm = lambda title, text: asked.append(text) or False  # No
    tab.run_button.click()
    assert asked == ["Baseline changes 3 arrays of Record. Continue?"]
    assert np.allclose(app.series.get_data("A", "E1").nparray, np.arange(4.0) + 10)
    tab._confirm = lambda title, text: True
    tab.run_button.click()
    assert np.allclose(app.series.get_data("A", "E1").nparray, [-0.5, 0.5, 1.5, 2.5])
    commands = [e["command"] for e in manager.command_history.buffer]
    assert commands[-2].startswith("nm.main.op = NMMainOpBaseline(xbgn=0.0, xend=0.5")
    assert len(app.folder.toolfolders) == 0  # no subfolder: the arrays changed
    assert np.allclose(app.plot_widget.current_trace.nparray, [-0.5, 0.5, 1.5, 2.5])


def test_a_locked_series_is_refused(app):
    tab = app.main
    app.series.locked = True
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    tab.set_config_option("ask_before_changing", False)
    tab.function_combo.setCurrentText("Smooth")
    tab.run_button.click()
    assert tab.status_label.text().endswith(
        "Record is locked: unlock it, or copy it and run on the copy")
    assert np.allclose(app.series.get_data("A", "E1").nparray, np.arange(4.0) + 10)


def test_operation_forms(app):
    """Filter's and Smooth's settings apply by method; Rescale needs units."""
    tab = app.main
    tab.set_config_option("ask_before_changing", False)
    form = tab.forms["Filter"]
    high, q = form._rows["cutoff_high"][1], form._rows["q"][1]
    assert not high.isEnabled() and not q.isEnabled()  # low-pass Butterworth
    form.set_values({"btype": "bandpass"})
    assert high.isEnabled()
    form.set_values({"filter_type": "notch"})
    assert q.isEnabled() and not form._rows["order"][1].isEnabled()
    smooth = tab.forms["Smooth"]
    smooth.set_values({"method": "binomial"})
    assert not smooth._rows["window"][1].isEnabled()
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    tab.function_combo.setCurrentText("Rescale Y")
    tab.run_button.click()  # no units: nothing changed, and why
    assert tab.status_label.text().endswith("To units: enter it")
    tab.function_combo.setCurrentText("Arithmetic")
    tab.form().set_values({"op": "+", "factor": 1.0})
    tab.run_button.click()
    assert np.allclose(app.series.get_data("A", "E0").nparray, np.arange(4.0) + 1)


# --- Points operations (#559) ---------------------------------------------------

def _operate(app, name, **values):
    """Run operation *name* on channel A's epochs, not asked first (a
    question it still asks, e.g. channel B left as it is: Yes, unless the
    test answers)."""
    tab = app.main
    tab.set_config_option("ask_before_changing", False)
    if hasattr(tab._confirm, "__self__"):  # still the dialog: no one to answer it
        tab._confirm = lambda title, text: True
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, name, **values)


def _a1(app):
    return app.series.get_data("A", "E1").nparray


def test_points_operations_change_the_arrays_points(app):
    """Each Points operation from Main1 (A1 starts as 10, 11, 12, 13)."""
    _operate(app, "Insert Points", index=1, n_points=2, fill=np.nan)
    assert np.allclose(_a1(app), [10, np.nan, np.nan, 11, 12, 13], equal_nan=True)
    assert app.main.status_label.text() == "Complete"
    _operate(app, "Replace Values", old_value=np.nan, new_value=-1.0)
    assert np.allclose(_a1(app), [10, -1, -1, 11, 12, 13])
    _operate(app, "Delete Points", index=1, n_points=2)
    assert np.allclose(_a1(app), [10, 11, 12, 13])
    _operate(app, "Rotate", n_points=-1)
    assert np.allclose(_a1(app), [11, 12, 13, 10])
    _operate(app, "Reverse")
    assert np.allclose(_a1(app), [10, 13, 12, 11])
    _operate(app, "Redimension", n_points=6, fill=0.0)
    assert np.allclose(_a1(app), [10, 13, 12, 11, 0, 0])
    assert len(app.plot_widget.current_trace.nparray) == 6  # the Plot follows
    assert app.table_panel.channel_table.model.rowCount() == 6  # and the Table
    app.series.get_data("A", "E1").nparray = np.array([1.0, np.nan, np.inf, 2.0])
    _operate(app, "Delete NaNs", delete_nans=True, delete_infs=True)
    assert np.allclose(_a1(app), [1.0, 2.0])
    assert np.allclose(app.series.get_data("B", "E1").nparray,
                       np.arange(4.0) + 110)  # channel B wasn't selected


def test_points_operations_forms(app):
    """Points' own wording; what can't run says why, nothing changed."""
    tab = app.main
    tab.function_combo.setCurrentText("Delete Points")
    assert tab.function_info.text().startswith(
        "Permanent operation: delete points from the selected arrays")
    assert "Filter & Transform" not in tab.function_info.text()  # no virtual one
    tab.function_combo.setCurrentText("Smooth")
    assert tab.function_info.text().endswith(
        "See channel Filter & Transform to apply virtual operations.")
    _operate(app, "Delete NaNs", delete_nans=False, delete_infs=False)
    assert tab.status_label.text().endswith("Choose Delete NaNs, Delete ±inf, or both")
    _operate(app, "Redimension")  # no number of points yet
    assert tab.status_label.text().endswith("Points: enter a number")
    assert np.allclose(_a1(app), np.arange(4.0) + 10)
    replace = tab.forms["Replace Values"]  # empty: typed each time
    assert (replace.control("old_value").text(), replace.control("new_value").text()) == ("", "")
    _operate(app, "Replace Values")
    assert tab.status_label.text().endswith("Replace: enter a number")
    replace.set_values({"old_value": 1.0, "new_value": 2.0})
    replace.reset()  # back to empty
    assert replace.control("old_value").text() == ""


def test_points_in_x_follow_the_selection(app):
    """Rotate by 3 points: 1.5 ms, by the selected arrays' x scale (delta 0.5)."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    rotate = tab.forms["Rotate"]
    rotate.set_values({"n_points": 3})
    assert rotate.x_text("n_points") == "(= 1.5 ms)"
    assert tab.forms["Insert Points"].x_text("index") == "(x = 0 ms)"
    app.series.get_data("A", "E0").xscale.delta = 0.1  # the first selected
    tab.refresh()
    assert rotate.x_text("n_points") == "(= 0.3 ms)"


def test_redimension_says_how_many_points_now(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    form = tab.forms["Redimension"]
    assert form.note("n_points") == "currently 4 points"
    _operate(app, "Delete Points", index=0, n_points=1)  # A0, A1, A2: 3 points
    assert form.note("n_points") == "currently 3 points"
    app.series.get_data("A", "E1").nparray = np.arange(6.0)
    tab.refresh()
    assert form.note("n_points") == "currently 3 to 6 points"


def test_delete_and_insert_points_on_the_plot(app):
    """Delete Points' points as a range, Insert Points' place as a line
    (x by delta 0.5); dragged, their point numbers follow."""
    import pyqtgraph as pg
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch=app.series.epochs["E0"],
            epoch_set="All")
    tab.function_combo.setCurrentText("Delete Points")
    tab.form().set_values({"index": 1, "n_points": 2})
    (points,) = tab.plot_ranges()
    assert (points.key, points.label, points.xbgn, points.xend, points.line) == (
        "points", "Delete Points 1 to 2", 0.5, 1.0, False)
    tab.form().set_values({"n_points": 9})  # past the end: to its last point
    assert tab.plot_ranges()[0].xend == 1.5
    tab.set_plot_range("points", 0.0, 1.0, final=True)  # dragged
    assert (tab.form().values()["index"], tab.form().values()["n_points"]) == (0, 3)
    tab.form().set_values({"index": 4})  # no points there: nothing drawn
    assert tab.plot_ranges() == []
    tab.function_combo.setCurrentText("Insert Points")
    tab.form().set_values({"index": 2})
    (line,) = tab.plot_ranges()
    assert (line.label, line.xbgn, line.line) == ("Insert Points at point 2", 1.0, True)
    assert isinstance(app.plot_widget.range_overlay.regions["points"], pg.InfiniteLine)
    tab.set_plot_range("points", 1.5, 1.5, final=True)
    assert tab.form().values()["index"] == 3


def test_points_operations_warn_of_an_x_array_first(app):
    """Arrays with an x array: asked first, even without "Ask before
    changing arrays", as their x values aren't changed."""
    xs = app.folder.data.new("Xs", nparray=np.array([0.0, 1.0, 4.0, 9.0]))
    for epoch in ("E0", "E1", "E2"):
        app.series.get_data("A", epoch).set_xarray_from(xs)
    tab = app.main
    asked = []
    tab._confirm = lambda title, text: asked.append(text) or False  # No
    _operate(app, "Delete Points", index=0, n_points=1)
    assert asked == ["Delete Points changes 3 arrays of Record. Their x array (Xs) "
                     "isn't changed: it won't fit their new number of points, so x "
                     "values will come from the x scale's start and delta. Continue?"]
    assert np.allclose(_a1(app), np.arange(4.0) + 10)  # No: nothing changed
    _operate(app, "Rotate")
    assert asked[-1].endswith("isn't changed: each point will be at a "
                              "different x. Continue?")
    _operate(app, "Arithmetic")  # not a Points operation: not asked
    assert len(asked) == 2


def test_an_x_array_that_no_longer_fits_is_said(app):
    """Points deleted from arrays with an x array: their x values are from
    start and delta, and the status says so."""
    xs = app.folder.data.new("Xs", nparray=np.array([0.0, 1.0, 4.0, 9.0]))
    for epoch in ("E0", "E1"):
        app.series.get_data("A", epoch).set_xarray_from(xs)
    app.main._confirm = lambda title, text: True  # Yes, despite the x array
    _operate(app, "Delete Points", index=0, n_points=1)
    assert app.main.status_label.text() == (
        "Warning: The x array of RecordA0 (and 1 more) no longer fits its points; "
        "x values come from the x scale's start and delta")
    app.series.get_data("A", "E2").set_xarray_from(None)
    _operate(app, "Reverse")  # still doesn't fit: still said
    assert app.main.status_label.text().startswith("Warning: The x array of RecordA0")


# --- X scale operations (#561) ---------------------------------------------------

def test_rescale_x_and_its_channel_template(app):
    """Rescale X: ms to s, each epoch; the channel's template follows a run
    on all its epochs. Its form says the arrays' units now."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    assert tab.forms["Rescale X"].note("from_units") == "currently ms"
    assert tab.forms["Rescale Y"].note("from_units") == "currently (none)"
    app.series.get_data("A", "E0").yscale.units = "pA"
    tab.refresh()
    assert tab.forms["Rescale Y"].note("from_units") == "currently (none), pA"
    _operate(app, "Rescale X", to_units="s")
    a1 = app.series.get_data("A", "E1")
    assert (a1.xscale.delta, a1.xscale.units) == (0.0005, "s")
    channel = app.series.channels["A"]
    assert (channel.xscale.delta, channel.xscale.units) == (0.0005, "s")
    assert app.series.get_data("B", "E1").xscale.units == "ms"  # B not run
    assert tab.forms["Rescale X"].note("from_units") == "currently s"


def test_x_scale_only_operations_arent_permanent(app):
    """Rescale X and Align change only the x scale: said, and not asked
    about (Ask before changing arrays); Resample changes the values."""
    tab = app.main
    tab.function_combo.setCurrentText("Align")
    assert tab.function_info.text().startswith("X scale only: shift the x")
    assert tab.function_info.text().endswith("The y-values aren't changed.")
    tab.function_combo.setCurrentText("Resample")
    assert tab.function_info.text().startswith("Permanent operation")
    asked = []
    tab._confirm = lambda title, text: asked.append(text) or True
    _select(app, all_channels=True, epoch_set="All")  # (one channel: asked)
    _run(app, "Rescale X", to_units="s")  # Ask before changing arrays: on
    assert asked == [] and app.series.get_data("A", "E0").xscale.units == "s"
    _run(app, "Resample", delta=0.001)
    assert len(asked) == 1  # permanent: asked


def test_rescale_x_and_align_on_one_channel_ask_first(app):
    """Channel A of A and B: B keeps its x, so asked first (even without
    Ask before changing arrays); All channels: not asked."""
    tab = app.main
    asked = []
    tab._confirm = lambda title, text: asked.append(text) or False  # No
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Rescale X", to_units="s")
    assert asked == ["Rescale X changes 3 arrays of Record. Channel B isn't changed, "
                     "so its x units will differ from A's (choose All channels to "
                     "change them together). Continue?"]
    assert app.series.get_data("A", "E0").xscale.units == "ms"  # No: unchanged
    _run(app, "Set X Start", value=1.0)
    assert "its epochs will no longer line up in time with A's" in asked[-1]
    _run(app, "Resample", delta=0.25)  # values kept at their x: not about B
    assert "Channel B" not in asked[-1]
    tab.set_config_option("ask_before_changing", False)
    _select(app, all_channels=True, epoch_set="All")
    _run(app, "Rescale X", to_units="s")
    assert app.series.get_data("B", "E0").xscale.units == "s" and len(asked) == 3


def test_rescale_x_refuses_an_x_array(app):
    xs = app.folder.data.new("Xs", nparray=np.array([0.0, 1.0, 4.0, 9.0]))
    app.series.get_data("A", "E1").set_xarray_from(xs)
    _operate(app, "Rescale X", to_units="s")
    assert app.main.status_label.text() == (
        "Warning: RecordA1 has an x array (Xs): Rescale X changes start and "
        "delta, not its values; change the x array itself")
    assert app.series.get_data("A", "E0").xscale.units == "ms"  # none changed


def test_resample_says_the_points_now_and_after(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    form = tab.forms["Resample"]
    assert form.note("delta") == "currently 0.5 ms, 4 points"
    form.control("delta").setText("1")
    form.control("delta").editingFinished.emit()
    assert form.note("delta") == "currently 0.5 ms, 4 points; then about 2"
    _operate(app, "Resample", delta=1.0)
    a1 = app.series.get_data("A", "E1")
    assert a1.xscale.delta == 1.0 and a1.nparray.size == 2
    assert form.note("delta").startswith("currently 1 ms, 2 points")


def test_interpolate_onto_each_channels_common_x(app):
    """A common x axis per channel: A's epochs shifted apart are put onto
    their overlap; B (its own x) onto its own."""
    for epoch, start in (("E0", 0.0), ("E1", 0.5), ("E2", 1.0)):
        app.series.get_data("A", epoch).xscale.start = start
    _select(app, all_channels=True, epoch_set="All")
    _operate_all = app.main
    _operate_all.set_config_option("ask_before_changing", False)
    _run(app, "Interpolate")
    a0, b0 = app.series.get_data("A", "E0"), app.series.get_data("B", "E0")
    assert (a0.xscale.start, a0.nparray.size) == (1.0, 2)  # overlap: x 1 to 1.5
    assert np.allclose(a0.nparray, [2.0, 3.0])  # A0's points at x 1 and 1.5
    assert (b0.xscale.start, b0.nparray.size) == (0.0, 4)  # B: unchanged x
    # Onto a template's x: picked from the folder (or a subfolder)
    form = app.main.forms["Interpolate"]
    form.set_values({"x_source": "template"})
    names = [form.control("template_name").itemText(i)
             for i in range(form.control("template_name").count())]
    assert "Single" in names


def test_align_from_an_array_of_values(app):
    """Align: one value per array from an array (e.g. Stats2's), at x = 0;
    a NaN reference: that array left as it is, and said."""
    tab = app.main
    app.folder.data.new("Onsets", nparray=np.array([0.5, np.nan, 1.5]),
                        yscale={"units": "ms"})
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    form = tab.forms["Align"]
    assert [p.name for p in form.params] == ["values_array", "target"]  # an array only
    _operate(app, "Align", values_array="Onsets", target=0.0)
    starts = [app.series.get_data("A", e).xscale.start for e in ("E0", "E1", "E2")]
    assert starts == [-0.5, 0.0, -1.5]
    assert tab.status_label.text() == (
        "Warning: RecordA1 not aligned: its reference value is NaN")
    app.folder.data.new("Twos", nparray=np.array([1.0, 1.0, 1.0]), yscale={"units": "ms"})
    tab.refresh()  # as the app does when arrays are added: Twos to pick
    _operate(app, "Align", values_array="Twos", target="mean")  # mean 1: no shift
    assert app.series.get_data("A", "E0").xscale.start == -0.5


def test_set_x_start_sets_or_shifts(app):
    """Set X Start: every array starts at the value, or each is shifted by
    it (their differences kept); X scale only; refuses an x array."""
    tab = app.main
    for epoch, start in (("E0", 0.0), ("E1", 2.0), ("E2", 4.0)):
        app.series.get_data("A", epoch).xscale.start = start
    tab.function_combo.setCurrentText("Set X Start")
    assert tab.function_info.text().startswith("X scale only: set the x-scale start")
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    assert tab.forms["Set X Start"].note("value") == "ms"  # the arrays' x units
    _operate(app, "Set X Start", mode="shift", value=-10.0)
    starts = [app.series.get_data("A", e).xscale.start for e in ("E0", "E1", "E2")]
    assert starts == [-10.0, -8.0, -6.0]
    _operate(app, "Set X Start", mode="set", value=0.0)
    starts = [app.series.get_data("A", e).xscale.start for e in ("E0", "E1", "E2")]
    assert starts == [0.0, 0.0, 0.0]
    assert app.series.channels["A"].xscale.start == 0.0  # the template too
    xs = app.folder.data.new("Xs", nparray=np.array([0.0, 1.0, 4.0, 9.0]))
    app.series.get_data("A", "E1").set_xarray_from(xs)
    _operate(app, "Set X Start", mode="set", value=5.0)
    assert tab.status_label.text().endswith(
        "Set X Start changes start and delta, not its values; change the x array itself")


def test_align_lists_only_a_value_per_array(app):
    """Align's Reference x: only arrays of one x value per selected array
    (3 epochs: 3 values), as Arithmetic by Array lists (#563)."""
    folder = app.folder
    folder.data.new("Two", nparray=np.array([0.5, 1.0]), yscale={"units": "ms"})
    folder.data.new("Three", nparray=np.array([0.5, 1.0, 1.5]), yscale={"units": "ms"})
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    tab = app.main
    tab.function_combo.setCurrentText("Align")
    combo = tab.form().control("values_array")
    names = [combo.itemText(i) for i in range(combo.count())]
    assert "Three" in names and "Two" not in names
    assert tab.form().note("values_array") == "arrays of 3 x values, one per selected array"
    _select(app, channel=app.series.channels["A"], epoch_set="Set1")  # 2 epochs
    names = [combo.itemText(i) for i in range(combo.count())]
    assert "Two" in names and "Three" not in names


def test_align_lists_only_x_values(app):
    """Align's Array: only arrays in the selected arrays' x units (ms),
    e.g. Stats2's ..._x, not their y values, a duration (_dx) or text."""
    folder = app.folder
    sub = folder.toolfolders.new(name="Stats_Record_A_All_0")
    sub.data.new("ST_w0_max_x", nparray=np.array([1.0, 1.5, 0.5]), yscale={"units": "ms"})
    sub.data.new("ST_w0_max_y", nparray=np.array([3.0, 13.0, 23.0]), yscale={"units": "mV"})
    sub.data.new("ST_w0_rt_p_dx", nparray=np.array([0.2, 0.3, 0.1]), yscale={"units": "ms"})
    sub.data.new("ST_data_names", nparray=np.array(["a", "b", "c"], dtype=object))
    spike = folder.toolfolders.new(name="Spike_Record_A_All_0")
    for name in ("SP_first", "SP_isi", "SP_RX"):  # not x positions, one per array
        spike.data.new(name, nparray=np.array([1.0, 2.0, 3.0]), yscale={"units": "ms"})
    sub.data.new("ST_w0_rt_p_p0_x", nparray=np.array([np.nan, 1.0, 1.2]))  # no units
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    app.main.function_combo.setCurrentText("Align")
    combo = app.main.form().control("values_array")
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Stats_Record_A_All_0/ST_w0_max_x", "Stats_Record_A_All_0/ST_w0_rt_p_p0_x"]
    template = app.main.forms["Interpolate"].control("template_name")
    assert template.count() > 1  # Interpolate: any array's x will do


# --- Arithmetic by Array, Inequality, Histogram (#563) -----------------------------

def test_arithmetic_by_array_lists_only_arrays_as_long(app):
    """Its Array: only arrays with the selected arrays' points (4: not
    Single's 2), e.g. an average; applied point by point."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")  # Avg_Record_All_A0: 11, 12, 13, 14, in the folder
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    tab.function_combo.setCurrentText("Arithmetic by Array")
    form = tab.form()
    combo = form.control("ref")
    names = [combo.itemText(i) for i in range(combo.count())]
    assert "Avg_Record_All_A0" in names and "Single" not in names
    assert form.note("ref") == "arrays of 4 points"
    _operate(app, "Arithmetic by Array", op="-", ref="Avg_Record_All_A0")
    assert np.allclose(_a1(app), [0.0, 0.0, 0.0, 0.0])  # A1 is the average
    assert np.allclose(app.series.get_data("A", "E0").nparray, [-10.0] * 4)
    app.series.get_data("A", "E2").nparray = np.arange(6.0)  # lengths differ
    tab.refresh()
    assert form.control("ref").count() == 0
    assert form.note("ref").startswith("the selected arrays differ in length")


def test_arithmetic_by_array_a_value_per_array(app):
    """A value per array (#566): its Array lists only Stats results with a
    row per selected array (channel A's, not B's); each epoch gets its own
    row's value, e.g. its baseline mean subtracted."""
    folder, series = app.folder, app.series
    for channel, means in (("A", [1.0, 2.0, 3.0]), ("B", [7.0, 8.0, 9.0])):
        sub = folder.toolfolders.new(name=f"Stats_Record_{channel}_All_0")
        paths = [series.get_data(channel, f"E{i}").path_str for i in (2, 0, 1)]
        sub.data.new("ST_data_names", nparray=np.array(paths, dtype=object))
        sub.data.new("ST_epoch_num", nparray=np.array([2, 0, 1]))
        sub.data.new("ST_w0_mean_y", nparray=np.array(means))
        for suffix in ("i0", "n", "nans", "infs", "x", "var"):  # not y measures
            sub.data.new(f"ST_w0_mean_{suffix}", nparray=np.array(means))
        sub.data.new("ST_w0_mean_std", nparray=np.array(means))
    tab = app.main
    _select(app, channel=series.channels["A"], epoch_set="All")
    tab.function_combo.setCurrentText("Arithmetic by Array")
    form = tab.form()
    combo = form.control("ref")
    assert "Stats_Record_A_All_0/ST_w0_mean_y" not in [
        combo.itemText(i) for i in range(combo.count())]  # point by point: 3 != 4
    form.control("apply").setCurrentIndex(1)  # a value per array
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Stats_Record_A_All_0/ST_w0_mean_y", "Stats_Record_A_All_0/ST_w0_mean_std"]
    assert form.note("ref") == "Stats results with a row per selected array"
    _operate(app, "Arithmetic by Array", apply="arrays", op="-",
             ref="Stats_Record_A_All_0/ST_w0_mean_y")
    assert tab.status_label.text() == "Complete"
    assert np.allclose(series.get_data("A", "E2").nparray, np.arange(4.0) + 19)  # - 1
    assert np.allclose(series.get_data("A", "E0").nparray, np.arange(4.0) - 2)
    assert np.allclose(_a1(app), np.arange(4.0) + 7)  # 10.. - 3
    _select(app, all_channels=True, epoch_set="All")  # no rows for both channels
    assert combo.count() == 0
    assert form.note("ref") == "no Stats results with a row per selected array"


def test_arithmetic_by_array_lists_a_new_stats_window(app):
    """A Stats run's new ST_ arrays (e.g. window w1) are listed on coming
    back to Main, without changing Apply (#566)."""
    folder, series = app.folder, app.series
    sub = folder.toolfolders.new(name="Stats_Record_A_All_0")
    paths = [series.get_data("A", f"E{i}").path_str for i in range(3)]
    sub.data.new("ST_data_names", nparray=np.array(paths, dtype=object))
    sub.data.new("ST_w0_mean_y", nparray=np.array([1.0, 2.0, 3.0]))
    app.show()
    tab = app.main
    _select(app, channel=series.channels["A"], epoch_set="All")
    tab.function_combo.setCurrentText("Arithmetic by Array")
    form = tab.form()
    form.control("apply").setCurrentIndex(1)  # a value per array
    combo = form.control("ref")
    assert combo.count() == 1
    app.tool_rail.select_tool("Stats")
    sub.data.new("ST_w1_max_y", nparray=np.array([4.0, 5.0, 6.0]))  # Stats, w1
    app.tool_rail.select_tool("Main")
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Stats_Record_A_All_0/ST_w0_mean_y", "Stats_Record_A_All_0/ST_w1_max_y"]


def test_inequality_outputs_a_series_in_the_folder(app):
    """An output per array, IQ_RecordA0..2, made a data series IQ_Record
    (an epoch each) in the folder (#616), shown in Main2; a and b on the
    Plot, dragged."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch=app.series.epochs["E0"],
            epoch_set="All")
    tab.function_combo.setCurrentText("Inequality")
    form = tab.form()
    form.set_values({"op": "<<", "a": 11.0, "b": 22.0})
    form.changed.emit()
    assert [(l.key, l.y) for l in tab.plot_levels(None)] == [("a", 11.0), ("b", 22.0)]
    tab.set_plot_level("a", 10.5, final=True)  # dragged
    assert form.values()["a"] == 10.5
    _run(app, "Inequality", op="<<", a=10.5, b=22.0)
    folder = app.folder
    assert tab._tool.outputs == ["IQ_RecordA0", "IQ_RecordA1", "IQ_RecordA2"]
    assert np.allclose(folder.data["IQ_RecordA1"].nparray, [0, 1, 1, 1])  # 10..13
    series = folder.dataseries["IQ_Record"]
    assert list(series.channels.keys()) == ["A"] and len(series.epochs) == 3
    assert tab.mode_tabs.currentWidget() is tab.main2
    main2 = tab.main2  # all its arrays first, overlaid
    assert main2._array_names() == ["All (overlaid)", "IQ_RecordA0", "IQ_RecordA1",
                                    "IQ_RecordA2"]
    assert main2.selected_array() == "All (overlaid)"
    plotted = main2.selected_outputs()
    assert [d.name for d in plotted.arrays] == ["IQ_RecordA0", "IQ_RecordA1",
                                                "IQ_RecordA2"]
    # Drawn as segments, not one path: NaN-where-false outputs of long arrays
    # (many runs between NaNs) crashed Qt's stroker (a segfault)
    items = [i for p in tab.plot_view.plots for i in p.listDataItems()]
    assert items and all(i.curve.opts["segmentedLineMode"] == "on" for i in items)
    # The table too (the Plot | Table toggle): the data series' outputs
    assert [d.name for d in tab.table_view.shown.arrays] == [
        "IQ_RecordA0", "IQ_RecordA1", "IQ_RecordA2"]
    # Overlaid: in a rainbow, an array a colour (red first)
    colors = [i.opts["pen"].color().name() for i in items]
    assert len(set(colors)) == 3 and colors[0] == rainbow_color(1 / 6).name()
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    form.set_values({"op": ">"})
    assert [l.key for l in tab.plot_levels(None)] == ["a"]  # one level


def test_histogram_of_each_array_or_all_together(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Histogram", bins=2)
    folder = app.folder
    assert tab._tool.outputs == ["H_RecordA0", "H_RecordA1", "H_RecordA2"]
    assert np.allclose(folder.data["H_RecordA0"].nparray, [2, 2])
    assert "H_Record" in folder.dataseries
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Histogram", combine="all", bins_by="width", bin_width=10.0)
    hist = folder.data["H_Record_All_A0"]  # of them all: as an average
    # 0..3, 10..13, 20..23: 4 in each bin of 10
    assert np.allclose(hist.nparray, [4, 4, 4])
    assert tab.main2._array_names() == ["H_Record_All_A0"]  # one epoch: itself
    items = tab.plot_view.plots[0].listDataItems()  # one array: the Plot's color
    assert items[0].opts["pen"].color().name() == tab.plot_view.options.color
    assert (hist.xscale.start, hist.xscale.delta) == (0.0, 10.0)
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Histogram", combine="each", bins_by="number", value_min=5.0,
         value_max=1.0)
    assert tab.status_label.text().endswith("Limit y-values from must be less than to")


def test_main2_remembers_each_folders_series(app):
    """Another folder chosen, then this one again: Main2 shows the data
    series chosen here before, not the newest."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Max")  # a second data series, the newest
    main2 = tab.main2
    names = [main2.folder_combo.itemData(i) for i in range(main2.folder_combo.count())]
    assert names == ["Avg_Record_All_", "Max_Record_All_"]
    main2.folder_combo.setCurrentIndex(0)  # the first
    other = app._manager.folders.new("Other")
    app.selection_model.update({"folder": other, "dataseries": None, "source": None})
    assert main2.series() is None
    app.selection_model.update({"folder": app.folder, "dataseries": app.series,
                                "source": "dataseries"})
    assert main2.folder_combo.currentData() == names[0]


# --- Arithmetic "= set to" NaN, inf or -inf (#577) ------------------------------


def test_arithmetic_set_to_nan(qtbot):
    """= set to nan: every point NaN; recorded as float('nan'), its commands
    run again on another manager to the same arrays."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=True)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=4, fill=1.0)
    app = NMAppWindow(manager)
    qtbot.addWidget(app)
    app.folder, app.series = folder, series
    app.tool_rail.select_tool("Main")
    app.main = app.tool_tabs["Main"]
    assert "nan, inf or -inf" in app.main.forms["Arithmetic"].control("factor").toolTip()
    _operate(app, "Arithmetic", op="=", factor=np.nan)
    assert app.main.status_label.text() == "Complete"
    assert np.isnan(series.get_data("A", "E1").nparray).all()
    assert (series.get_data("B", "E1").nparray == 1).all()  # not selected
    commands = [e["command"] for e in manager.command_history.buffer]
    assert "nm.main.op = NMMainOpArithmetic(factor=float('nan'), op='=')" in commands
    other = NMManager(quiet=True)
    for command in (c for c in commands if c.startswith("nm.")):
        exec(command, {"nm": other, "NMMainOpArithmetic": NMMainOpArithmetic})
    again = other.folders["Demo"].dataseries["Record"]
    assert np.isnan(again.get_data("A", "E0").nparray).all()
    _operate(app, "Arithmetic", op="=", factor=np.inf)
    assert (series.get_data("A", "E0").nparray == np.inf).all()


@pytest.mark.parametrize("op", ["x", "/", "+", "-", "**"])
def test_arithmetic_nan_only_with_set_to(app, op):
    """Value nan with another operation (e.g. = changed to +): a warning,
    nothing run."""
    _operate(app, "Arithmetic", op=op, factor=np.nan)
    assert app.main.status_label.text().endswith(
        "Value: a finite number (nan, inf or -inf only with = set to)")
    assert np.allclose(_a1(app), np.arange(4.0) + 10)


# --- Crop (#611) ------------------------------------------------------------------


def test_crop_keeps_x_begin_to_x_end(app):
    """A1 is 10, 11, 12, 13 at x 0, 0.5, 1, 1.5 ms: cropped to 0.5 to 1."""
    tab = app.main
    manager = app.selection_model.manager
    manager.command_history.enabled = True
    tab.function_combo.setCurrentText("Crop")
    assert tab.function_info.text().startswith("Permanent operation: keep the points")
    assert [(r.key, r.label, r.xbgn, r.xend) for r in tab.plot_ranges()] == [
        ("x", "Crop X range", -np.inf, np.inf)]  # dragged on the Plot
    tab.set_plot_range("x", 0.5, 1.0, final=True)
    assert [c.text() for c in tab.form().control("x")] == ["0.5", "1"]
    _operate(app, "Crop", x=(0.5, 1.0))
    assert tab.status_label.text() == "Complete"
    a1 = app.series.get_data("A", "E1")
    assert np.allclose(a1.nparray, [11, 12]) and a1.xscale.start == 0.5
    assert app.series.channels["A"].xscale.start == 0.5  # all its epochs: the template too
    assert np.allclose(app.series.get_data("B", "E1").nparray, np.arange(4.0) + 110)
    assert len(app.plot_widget.current_trace.nparray) == 2  # the Plot follows
    commands = [e["command"] for e in manager.command_history.buffer]
    assert "nm.main.op = NMMainOpCrop(xbgn=0.5, xend=1.0)" in commands


def test_crop_refused(app):
    """Outside the arrays, or arrays with an x array: why, nothing changed."""
    _operate(app, "Crop", x=(10.0, 20.0))
    assert app.main.status_label.text().endswith(
        "Crop: x 10 to 20 has none of RecordA0's points (and 2 more); nothing cropped")
    assert np.allclose(_a1(app), np.arange(4.0) + 10)
    xs = app.folder.data.new("Xs", nparray=np.array([0.0, 1.0, 4.0, 9.0]))
    app.series.get_data("A", "E1").set_xarray_from(xs)
    _operate(app, "Crop", x=(0.5, 1.0))
    assert app.main.status_label.text() == (
        "Warning: RecordA1 has an x array (Xs): Crop finds X begin and X end by the "
        "x scale's start and delta, not the x array's values; change the x array itself")
    assert np.allclose(_a1(app), np.arange(4.0) + 10)


def test_copy_keeps_the_arrays_before_an_operation(app):
    """Copy (#631): C_RecordA1, C_RecordA2, a data series of the folder,
    suggested as Inequality's are; on one array too; Baseline of the
    copies leaves the recordings."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="Set1")
    tab.function_combo.setCurrentText("Copy")
    assert tab.form().values() == {}
    assert tab.output_prefix_edit.placeholderText() == "C_Record"
    assert tab.output_note.text() == "Saves C_RecordA1, C_RecordA2"
    assert tab.run_button.isEnabled()
    _run(app, "Copy")
    folder = app.folder
    assert tab._tool.outputs == ["C_RecordA1", "C_RecordA2"]
    copies = folder.dataseries["C_Record"]
    assert np.array_equal(copies.get_data("A", "E1").nparray, app.series.get_data("A", "E1").nparray)
    assert copies.get_data("A", "E1").xscale.delta == 0.5
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _select(app, channel=app.series.channels["A"], epoch_set=None,
            epoch=app.series.epochs["E0"])  # one array: allowed (#630)
    tab.function_combo.setCurrentText("Copy")
    assert tab.run_button.isEnabled()


# --- Output prefix: suggested, or typed (#616) -----------------------------------

def test_output_prefix_suggested_and_what_it_saves(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="Set1")
    tab.function_combo.setCurrentText("Average")
    assert tab.output_row.isVisibleTo(tab)
    edit = tab.output_prefix_edit
    assert edit.text() == "" and edit.placeholderText() == "Avg_Record_S1_"
    assert tab.output_note.text() == "Saves Avg_Record_S1_A0"
    _select(app, channel=app.series.channels["A"], epoch_set="All")  # follows the strip
    assert edit.placeholderText() == "Avg_Record_All_"
    tab.function_combo.setCurrentText("Inequality")
    assert edit.placeholderText() == "IQ_Record"
    assert tab.output_note.text() == "Saves IQ_RecordA0, IQ_RecordA1 …"
    tab.function_combo.setCurrentText("Baseline")  # changes the arrays: no outputs
    assert not tab.output_row.isVisibleTo(tab)


def test_a_clashing_prefix_warned_then_refused(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    tab.function_combo.setCurrentText("Average")
    tab.output_prefix_edit.setText("Record")
    assert tab.output_note.text().startswith(
        "⚠ Record is not a Main output data series (RecordA0)")
    before = list(app.folder.data.keys())
    _run(app, "Average")
    assert tab.status_label.text().startswith("Failed: Record is not a Main output")
    assert list(app.folder.data.keys()) == before
    assert tab._tool.output_prefix is None  # not kept for the next run


def test_a_typed_prefix_is_used_and_recorded(app):
    manager = app.selection_model.manager
    manager.command_history.enabled = True
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    tab.function_combo.setCurrentText("Average")
    tab.output_prefix_edit.setText("Control_")
    assert tab.output_note.text() == "Saves Control_A0"
    _run(app, "Average")
    assert tab._tool.outputs == ["Control_A0"]
    assert tab.main2.series().name == "Control_"
    commands = [e["command"] for e in manager.command_history.buffer]
    assert "nm.main.output_prefix = 'Control_'" in commands
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    assert tab.output_note.text() == "Saves Control_A1"  # kept: the next epoch


def test_all_sets_each_its_own_prefix(app):
    from pyneuromatic.gui.selection_model import ALL_SETS
    tab = app.main
    app.series.epochs.sets.add("Set2", [app.series.epochs["E0"], app.series.epochs["E1"]])
    _select(app, channel=app.series.channels["A"], epoch_set=ALL_SETS)
    tab.function_combo.setCurrentText("Average")
    assert not tab.output_prefix_edit.isEnabled()
    assert tab.output_prefix_edit.placeholderText() == "one per set or group, suggested"
    _run(app, "Average")
    assert "Avg_Record_S1_A0" in app.folder.data and "Avg_Record_S2_A0" in app.folder.data


def test_main2_deletes_a_series_and_its_bands(app):
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average", compute_sem=True)
    main2 = tab.main2
    main2._confirm_delete = lambda _text: True
    main2.delete_folder_action.trigger()
    assert "Avg_Record_All_" not in app.folder.dataseries
    assert "Avg_Record_All_A0" not in app.folder.data
    assert "SEM_Avg_Record_All_A0" not in app.folder.data
    assert main2.series() is None


def test_run_count_follows_the_epoch_sets_epochs(app):
    """Epochs added to or removed from the Epoch Set (the Plot's Set boxes):
    the count beside Run follows, as the strip's does."""
    tab = app.main
    tab.function_combo.setCurrentText("Average")
    _select(app, channel=app.series.channels["A"], epoch=app.series.epochs["E0"],
            epoch_set="Set1")
    assert tab.run_info_label.text() == "n=2"  # E1, E2
    box = app.plot_widget.set_checkboxes["Set1"]
    box.setChecked(True)  # E0 added
    assert "E0" in app.series.epochs.sets.get_items("Set1", get_keys=True)
    assert tab.run_info_label.text() == "n=3"
    assert tab.output_note.text() == "Saves Avg_Record_S1_A0"
    box.setChecked(False)  # removed again
    assert tab.run_info_label.text() == "n=2"


def test_main2_says_each_averages_run(app):
    """An Average's epochs are its runs: said in Main2's Array list; an
    output per array (IQ_RecordA1: from epoch 1) as it is."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Average")
    combo = tab.main2.array_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "All (overlaid)", "Avg_Record_All_A0 (run 0)", "Avg_Record_All_A1 (run 1)"]
    assert combo.itemData(2) == "Avg_Record_All_A1"
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Inequality", op=">", a=11.0)
    assert [combo.itemText(i) for i in range(combo.count())][1:] == [
        "IQ_RecordA0", "IQ_RecordA1", "IQ_RecordA2"]


def test_main2_compares_the_averages_of_each_set(app):
    """Set1's and Set2's averages: Main2's "Avg_Record (all selections)"
    plots them overlaid, each named in a legend, its ± SEM band its colour;
    not over their data."""
    import pyqtgraph as pg
    tab = app.main
    app.series.epochs.sets.add("Set2", [app.series.epochs["E0"], app.series.epochs["E1"]])
    for epoch_set in ("Set1", "Set2"):
        tab.mode_tabs.setCurrentWidget(tab.main1_page)
        _select(app, channel=app.series.channels["A"], epoch_set=epoch_set)
        _run(app, "Average", compute_sem=True)
    main2 = tab.main2
    names = [main2.folder_combo.itemData(i) for i in range(main2.folder_combo.count())]
    assert names == ["Avg_Record (all selections)", "Avg_Record_S1_", "Avg_Record_S2_"]
    main2.folder_combo.setCurrentIndex(0)
    assert main2.combined() and main2.series() is None
    assert main2._array_names() == ["All (overlaid)", "Avg_Record_S1_A0", "Avg_Record_S2_A0"]
    main2.select_array("All (overlaid)")
    main2.error_actions["sem"].setChecked(True)
    main2.plot_action.trigger()
    group = tab.plot_view.shown.groups[0]
    assert [d.name for d in group.arrays] == ["Avg_Record_S1_A0", "Avg_Record_S2_A0"]
    assert group.legend and group.background == []  # not over their data
    plot = tab.plot_view.plots[0]
    lines = [item for item in plot.listDataItems() if item.name()]  # not the bands' edges
    assert [item.name() for item in lines] == ["Avg_Record_S1_A0", "Avg_Record_S2_A0"]
    colors = [item.opts["pen"].color().name() for item in lines]
    assert colors[0] != colors[1]
    bands = [i for i in plot.items if isinstance(i, pg.FillBetweenItem)]
    assert [b.brush().color().name() for b in bands] == colors  # each its colour
    assert tab.plot_view.title_label.text() == "Avg_Record (all selections) ± SEM"
    assert not main2.delete_folder_action.isEnabled()  # one data series at a time
    main2.select_array("Avg_Record_S2_A0")  # one: as its own data series shows it
    assert tab.plot_view.title_label.text().startswith("Avg_Record_S2_: E0")


def _choose_series(app, name):
    combo = app.selection_strip.combo("dataseries")
    combo.setCurrentIndex(combo.findText(name))


def _plotted_points(app):
    items = app.plot_widget.plot_widget.getPlotItem().listDataItems()
    return [len(i.getData()[0]) for i in items if i.getData()[0] is not None]


def test_an_output_series_chosen_in_the_strip_is_plotted(app):
    """Outputs of channel B alone (channel A: empty), or of epochs from E1
    (E0: empty): choosing their data series in the strip shows an array,
    not the empty channel or epoch."""
    tab = app.main
    _select(app, channel=app.series.channels["B"], epoch_set="Set1")
    _run(app, "Average")
    tab.mode_tabs.setCurrentWidget(tab.main1_page)
    _run(app, "Inequality", op=">", a=11.0)
    tab.mode_tabs.setCurrentWidget(tab.main1_page)  # the Plot: the strip's channel
    _choose_series(app, "Avg_Record_S1_")
    selection = app.selection_model.selection
    assert (selection["channel"].name, selection["epoch"].name) == ("B", "E0")
    assert _plotted_points(app) == [4]
    _choose_series(app, "IQ_Record")  # IQ_RecordB1, IQ_RecordB2: E0 empty
    selection = app.selection_model.selection
    assert (selection["channel"].name, selection["epoch"].name) == ("B", "E1")
    assert _plotted_points(app) == [4]


def test_main2_plot_cleared_when_its_folder_is_deleted(app):
    """The only folder deleted (its arrays still listed in its own data):
    Main2's Plot and Table cleared, as Stats2's."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    _run(app, "Average")
    assert tab.plot_view.shown is not None
    tab.main2.table_action.trigger()
    assert tab.table_view.shown is not None
    app.folder_actions.delete_folders(["Demo"])
    assert len(app._manager.folders) == 0
    assert tab.plot_view.shown is None and tab.plot_view.plots == []
    assert tab.plot_view.title_label.text() == tab.plot_view.EMPTY_TITLE
    assert tab.table_view.shown is None


def test_align_lists_only_stats_x_measures_without_x_units(app):
    """Arrays without x units: any numbers are x values, but of Stats'
    only its x measures (_x), not y values, point numbers or counts."""
    for d in app.series.channels["A"].data:
        d.xscale.units = ""
    sub = app.folder.toolfolders.new(name="Stats_Record_A_All_0")
    for name in ("ST_w0_max_x", "ST_w0_max_y", "ST_w0_max_i", "ST_w0_max_i0",
                 "ST_w0_max_n", "ST_w0_max_nans", "ST_w0_max_infs"):
        sub.data.new(name, nparray=np.array([1.0, 1.5, 0.5]))
    app.folder.data.new("Onsets", nparray=np.array([1.0, 2.0, 3.0]))  # not Stats': listed
    _select(app, channel=app.series.channels["A"], epoch_set="All")
    app.main.function_combo.setCurrentText("Align")
    combo = app.main.form().control("values_array")
    names = [combo.itemText(i) for i in range(combo.count())]
    assert [n for n in names if "ST_" in n] == ["Stats_Record_A_All_0/ST_w0_max_x"]
    assert "Onsets" in names


def test_data_averages_are_combined_outputs(qtbot):
    """Averages of arrays (Avg_Data_, no "Sel", #628) and of Data Set0
    (Avg_Data_S0_): one function and source, so Main2 compares them as
    "Avg_Data (all selections)"; each array labelled with its run."""
    from pyneuromatic.gui.main_tab import combined_groups
    from pyneuromatic.tools.nm_main_op import NMMainOpAverage
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=4)
    for e, data in enumerate(series.channels["A"].data):
        data.nparray = np.full(4, float(e))
    folder.data.sets.add("Set0", ["RecordA0", "RecordA1"])
    manager.main.op = NMMainOpAverage()
    manager.main.run_selection(folder, data=["RecordA1", "RecordA2"])
    manager.main.run_selection(folder, data="Set0")
    assert combined_groups(folder, ["Avg_Data_", "Avg_Data_S0_"]) == {
        "Avg_Data (all selections)": ["Avg_Data_", "Avg_Data_S0_"]}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    main2 = window.tool_tabs["Main"].main2
    assert main2._array_label("Avg_Data_A0") == "Avg_Data_A0 (run 0)"


def test_one_array_greys_run(app):
    """Average of one array (the current epoch; Data without a Data Set):
    Run greyed, the note and its tip say why; a set of two: Run again;
    Histogram of one: Run (#630)."""
    tab = app.main
    _select(app, channel=app.series.channels["A"], epoch_set=None)  # the current epoch
    tab.function_combo.setCurrentText("Average")
    reason = ("Average needs 2 or more arrays; the selection has 1 (RecordA0): "
              "choose a Data Set or an Epoch Set, or use Copy for a copy")
    assert not tab.run_button.isEnabled()
    assert tab.run_button.toolTip() == reason
    assert tab.output_note.text() == "⚠ " + reason
    tab._on_run_clicked()  # (greyed: as if clicked)
    assert "Avg_Record_E0_" not in app.folder.dataseries
    assert tab.status_label.text() == reason
    _select(app, channel=app.series.channels["A"], epoch_set="Set1")
    assert tab.run_button.isEnabled() and tab.run_button.toolTip() == tab.RUN_TIP
    assert tab.output_note.text().startswith("Saves Avg_Record_S1_A0")
    _select(app, channel=app.series.channels["A"], epoch_set=None)
    tab.function_combo.setCurrentText("SumSqr")
    assert not tab.run_button.isEnabled()
    tab.function_combo.setCurrentText("Histogram")
    assert tab.run_button.isEnabled()
    tab.function_combo.setCurrentText("Max")
    app.selection_model.update({"folder": app.folder, "source": "data",
                                "data": app.folder.data["RecordA1"], "data_set": None})
    assert not tab.run_button.isEnabled()
    assert "the selection has 1 (RecordA1)" in tab.run_button.toolTip()


def test_a_set_of_one_greys_run(app):
    """All Sets with a set of one epoch: Run greyed, naming the set; a set
    changed to one epoch (Run's count refreshed): greyed then too."""
    from pyneuromatic.gui.selection_model import ALL_SETS
    tab = app.main
    app.series.epochs.sets.add("Set2", [app.series.epochs["E0"]])
    _select(app, channel=app.series.channels["A"], epoch_set=ALL_SETS)
    tab.function_combo.setCurrentText("Average")
    assert not tab.run_button.isEnabled()
    assert tab.run_button.toolTip() == (
        "Set2: Average needs 2 or more arrays; the selection has 1 (RecordA0): "
        "add epochs to Set2, or choose another Epoch Set")
    _select(app, channel=app.series.channels["A"], epoch_set="Set1")
    assert tab.run_button.isEnabled()
    app.series.epochs.sets.remove("Set1", [app.series.epochs["E2"]])  # now E1 alone
    tab.refresh_run_info()
    assert not tab.run_button.isEnabled()
    assert tab.output_note.text() == (
        "⚠ Average needs 2 or more arrays; the selection has 1 (RecordA1): "
        "add epochs to Set1, or choose another Epoch Set")
    # A Data Set of one
    app.folder.data.sets.add("DSet", ["RecordA1"])
    app.selection_model.update({"folder": app.folder, "source": "data",
                                "data": app.folder.data["RecordA1"], "data_set": "DSet"})
    assert tab.run_button.toolTip().endswith(": add arrays to DSet, or choose another Data Set")
