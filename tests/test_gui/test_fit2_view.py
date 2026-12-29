"""Fit2: the Fit tool's saved results (#572)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow
from pyneuromatic.gui.context_views import ValuesPlot
from pyneuromatic.gui.fit2_view import (
    CURVES, FIT_COLOR, RESIDUAL_COLOR, RESIDUALS, WINDOW_ARRAYS, Fit2Panel, FitTables, per_trace)

pytestmark = pytest.mark.gui

X = np.arange(200) * 0.25  # ms


def _series(folder, name="Record", n_epochs=3):
    series = folder.new_dataseries(name, n_channels=1, n_epochs=n_epochs, n_points=200)
    for number, data in enumerate(series.channels["A"].data):
        data.nparray = (10.0 + number) * np.exp(-X / 5.0) - 70.0
        data.xscale.delta, data.xscale.units, data.yscale.units = 0.25, "ms", "mV"
    return series


def _drawn(tab):
    """What Fit2's plot was given for the curves (#715): a dict of the
    title, ys, xs, labels, colour and background."""
    title, ys, xs, xlabel, ylabel, style, color, background = tab.fit2.selected_curves()
    assert style == "curves"
    assert tab.plot_view.title_label.text() == title
    return dict(title=title, ys=ys, xs=xs, xlabel=xlabel, ylabel=ylabel,
                color=color, background=background)


def _same(ys, arrays):
    """*ys* are *arrays*' values, in order."""
    return len(ys) == len(arrays) and all(
        np.allclose(y, a.nparray, equal_nan=True) for y, a in zip(ys, arrays))


@pytest.fixture
def app(qtbot):
    """Series Record (channel A x 3 epochs) fitted with Exp by Run; Fit2 shown;
    the curves in the run's subfolder (the default, #654)."""
    return _app(qtbot, "subfolder")


@pytest.fixture
def folder_app(qtbot):
    """As *app*, the curves saved in the folder (#622)."""
    return _app(qtbot, "folder")


def _app(qtbot, curves_to):
    manager = NMManager(quiet=True, command_history=True)
    manager.fit.curves_to = curves_to
    folder = manager.folders.new("Demo", select=False)
    series = _series(folder)
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Fit")
    tab = window.tool_tabs["Fit"]
    tab.set_config_option("auto_fit", False)
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("exp"))
    tab.set_config_option("results_residuals", True)
    tab.run_button.click()
    assert tab.status_label.text() == "Complete"
    window.fit, window.fit2 = tab, tab.fit2
    window.manager, window.folder, window.series = manager, folder, series
    return window


def test_a_run_shows_its_fit_curves_in_fit2(app):
    tab, fit2 = app.fit, app.fit2
    assert tab.mode_tabs.currentWidget() is fit2
    assert tab.preferred_view() == "tool"
    assert fit2.toolfolder().name == "Fit_Exp_Record_A_All_0"
    assert fit2.selected_array() == CURVES
    plot = tab.plot_view
    assert isinstance(plot.values_plot, ValuesPlot)  # one widget (#715)
    drawn = _drawn(tab)
    assert drawn["title"] == "Fit_Exp_Record_A_All_0: Fit_ (3 fit curves)"
    curves = per_trace(fit2.toolfolder(), CURVES)
    assert [d.name for d in curves] == ["Fit_RecordA0", "Fit_RecordA1", "Fit_RecordA2"]
    assert _same(drawn["ys"], curves) and drawn["color"] == FIT_COLOR
    # Over the data they fit, as Main2's averages
    data = [app.series.channels["A"].data[i] for i in range(3)]
    assert _same([y for _x, y in drawn["background"]], data)
    assert drawn["ylabel"] == "Fit_ (mV)" and drawn["xlabel"] == "(ms)"
    items = plot.values_plot.plot_widget.getPlotItem().listDataItems()
    assert len(items) == 2  # the data, then the curves (a line each)
    fit2.data_action.setChecked(False)
    assert _drawn(tab)["background"] == []
    assert len(plot.values_plot.plot_widget.getPlotItem().listDataItems()) == 1


def test_a_second_run_shows_its_own_curves(folder_app):
    app = folder_app
    """The curves are in the folder (#622): a second run's are Fit1_, and
    Fit2 shows each subfolder's own."""
    tab, fit2 = app.fit, app.fit2
    tab.run_button.click()  # Overwrite off: Fit_Exp_Record_A_All_1, Fit1_
    assert fit2.toolfolder().name == "Fit_Exp_Record_A_All_1"
    drawn = _drawn(tab)
    assert drawn["title"] == "Fit_Exp_Record_A_All_1: Fit1_ (3 fit curves)"
    curves = per_trace(fit2.toolfolder(), CURVES)
    assert [d.name for d in curves] == ["Fit1_RecordA0", "Fit1_RecordA1", "Fit1_RecordA2"]
    assert _same(drawn["ys"], curves)
    assert _same([y for _x, y in drawn["background"]], app.series.channels["A"].data)
    assert "Fit1_Record" in app.folder.dataseries
    combo = fit2.array_combo  # listed by its own prefixes; the keys as before
    labels = {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
    assert (labels[CURVES], labels["Res_"]) == ("Fit1_", "Res1_")
    fit2.folder_combo.setCurrentIndex(fit2.folder_combo.findData("Fit_Exp_Record_A_All_0"))
    labels = {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
    assert (labels[CURVES], labels["Res_"]) == ("Fit_", "Res_")
    fit2.select_array(CURVES)
    fit2.plot_selected()
    curves = per_trace(fit2.toolfolder(), CURVES)
    assert [d.name for d in curves] == ["Fit_RecordA0", "Fit_RecordA1", "Fit_RecordA2"]
    assert _same(_drawn(tab)["ys"], curves)


def test_delete_with_or_without_its_curves(folder_app):
    app = folder_app
    """Folder ⋯ › Delete…: the subfolder; its fit curves and residuals, in
    the folder (#622), kept unless the box is ticked."""
    tab, fit2, folder = app.fit, app.fit2, app.folder
    tab.run_button.click()  # a second run: Fit1_, Res1_
    asked = []

    def choose(title, **options):
        check = options["extras"][0][1]  # as the prompt shows them, while open
        asked.append((options["message"](options["current"]), check.enabled(options["current"])))
        return (options["current"], None, ticked)

    fit2._folder_actions._choose = choose
    ticked = False  # the second run's: its curves kept
    history = app.manager.command_history  # its buffer: a copy each time
    count = len(history.buffer)
    fit2.delete_folder_action.trigger()
    assert [e["command"] for e in history.buffer][count:] == [  # one command, as before
        "nm.folders['Demo'].toolfolders.pop('Fit_Exp_Record_A_All_1')"]
    assert "Fit_Exp_Record_A_All_1" not in folder.toolfolders
    assert "Fit1_RecordA0" in folder.data and "Fit1_Record" in folder.dataseries
    message, enabled = asked[-1]
    assert "Fit1_Record, Res1_Record" in message and enabled
    ticked = True  # the first run's: its curves too, and their data series
    fit2.folder_combo.setCurrentIndex(fit2.folder_combo.findData("Fit_Exp_Record_A_All_0"))
    count = len(history.buffer)
    fit2.delete_folder_action.trigger()
    assert "Fit_Record, Res_Record" in asked[-1][0] and asked[-1][1]
    # Two commands (#639): the curves, then the subfolder; none per array
    assert [e["command"] for e in history.buffer][count:] == [
        "nm.fit.delete_curves(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'])",
        "nm.folders['Demo'].toolfolders.pop('Fit_Exp_Record_A_All_0')"]
    assert "Fit_Exp_Record_A_All_0" not in folder.toolfolders
    assert not [n for n in folder.data.keys() if n.startswith(("Fit_", "Res_"))]
    assert "Fit_Record" not in folder.dataseries and "Res_Record" not in folder.dataseries
    assert "Fit1_RecordA0" in folder.data  # another subfolder's: kept
    assert "RecordA0" in folder.data  # the data fitted, of course


def test_only_fit_subfolders_are_listed(app):
    app.folder.toolfolders.new("Stats_Record_A_All_0")  # another tool's
    fit2 = app.fit2
    fit2.refresh()
    assert [fit2.folder_combo.itemText(i) for i in range(fit2.folder_combo.count())] == [
        "Fit_Exp_Record_A_All_0"]


def test_the_arrays_listed(app):
    fit2 = app.fit2
    names = [fit2.array_combo.itemData(i) for i in range(fit2.array_combo.count())]
    assert names == ["FT_A", "FT_Tau", "FT_X0", "FT_Y0", "FT_R2", "FT_ChiSqr",
                     "FT_Converged", "FT_xbgn", "FT_xend", "FT_n", "FT_nans",
                     "FT_err_A", "FT_err_Tau", "FT_err_Y0",
                     CURVES, RESIDUALS]  # each series once; not the rows' arrays
    # Without "Show window and count FT_ arrays" (#585, on by default)
    app.fit.set_config_option("show_window_arrays", False)
    names = [fit2.array_combo.itemData(i) for i in range(fit2.array_combo.count())]
    assert "FT_n" not in names and "FT_xbgn" not in names


def test_an_ft_array_plots_against_its_epochs(app):
    tab, fit2 = app.fit, app.fit2
    fit2.select_array("FT_Tau")
    title, y, x, xlabel, ylabel, style = fit2.selected_plot()
    assert np.allclose(y, 5.0, rtol=1e-4)
    assert list(x) == [0, 1, 2] and xlabel == "epoch"
    assert ylabel == "FT_Tau (ms)" and style == "points"
    assert "FT_Tau  (values in ms)" in fit2.details.toPlainText()
    assert "mean" in fit2.details.toPlainText()


def test_the_residuals_plot(app):
    tab, fit2 = app.fit, app.fit2
    fit2.select_array(RESIDUALS)
    drawn = _drawn(tab)
    assert drawn["title"].endswith("Res_ (3 residuals)")
    assert drawn["background"] == [] and drawn["color"] == RESIDUAL_COLOR
    assert drawn["ylabel"].startswith("Res_")
    assert np.allclose(drawn["ys"][0], 0.0, atol=1e-3)
    assert not fit2.data_action.isEnabled()  # Fit_ only


def test_the_table_a_row_per_trace(app):
    fit2 = app.fit2
    tables = fit2.tables
    fit2.select_array("FT_A")  # Fit_ (after a run): its curves' table
    assert tables.columns[:2] == ["FT_A", "FT_Tau"]
    table = tables.arrays_table
    assert [table.verticalHeaderItem(r).text() for r in range(table.rowCount())] == [
        "RecordA0", "RecordA1", "RecordA2"]
    assert table.horizontalHeaderItem(1).text() == "Tau"
    assert table.item(1, 0).text() == f"{11.0:.6g}" or float(table.item(1, 0).text()) == \
        pytest.approx(11.0, rel=1e-4)
    # A column clicked picks its array
    tables.select_array("FT_Y0")
    assert fit2.selected_array() == "FT_Y0"
    # Table (Array ⋯) shows them
    seen = []
    app.fit.view_requested.connect(seen.append)
    fit2.table_action.trigger()
    assert seen == ["table"]


def test_values_to_significant_digits_not_decimals(qtbot):
    tables = FitTables()
    qtbot.addWidget(tables)
    assert tables.decimals is None  # significant digits (#626: the table's own)
    assert tables._value_text(1.234567e-11) == "1.23457e-11"
    assert tables._value_text(1250.0) == "1250"
    assert tables._value_text(float("nan")) == "NaN"


def test_the_subfolder_is_remembered_per_folder(app):
    tab, fit2 = app.fit, app.fit2
    tab.run_button.click()  # a second run: Fit_Exp_Record_A_All_1
    assert fit2.toolfolder().name == "Fit_Exp_Record_A_All_1"
    fit2.folder_combo.setCurrentIndex(fit2.folder_combo.findData("Fit_Exp_Record_A_All_0"))
    other = app.manager.folders.new("Other", select=False)
    series = _series(other, "Wave")
    app.selection_model.update({"folder": other, "dataseries": series,
                                "source": "dataseries", "channel": series.channels["A"],
                                "epoch": series.epochs["E0"]})
    assert fit2.toolfolder() is None
    assert "No saved Fit results in Other" in fit2.message_label.text()
    app.selection_model.update({"folder": app.folder, "dataseries": app.series,
                                "source": "dataseries", "channel": app.series.channels["A"],
                                "epoch": app.series.epochs["E0"]})
    assert fit2.toolfolder().name == "Fit_Exp_Record_A_All_0"


def test_delete_a_subfolder(app):
    fit2 = app.fit2

    class Actions:  # the app's folder actions, as the strip's Delete...
        def delete_subfolder(self, toolfolder):
            app.folder.toolfolders.pop(toolfolder.name)

    fit2._folder_actions = Actions()
    fit2.delete_folder()
    assert fit2.toolfolder() is None
    assert not fit2.has_results()


def test_the_fit_curves_follow_the_channel_transforms(app):
    """Run fits the data as the Plot shows it (#571): the curves are drawn
    over the transformed data."""
    from pyneuromatic.core.nm_transform import NMTransformInvert
    channel = app.series.channels["A"]
    data = channel.data[0]
    fit2 = app.fit2
    assert fit2.fitted_data("RecordA0") is data  # no transforms: the array itself
    channel.transform = [NMTransformInvert()]
    shown = fit2.fitted_data("RecordA0")
    assert shown is not data and np.allclose(shown.nparray, -data.nparray)
    assert fit2.fitted_data("Gone") is None


def test_switching_tabs_switches_the_view(app):
    tab = app.fit
    seen = []
    tab.view_requested.connect(seen.append)
    tab.mode_tabs.setCurrentWidget(tab.fit1_page)
    assert seen[-1] == "channel" and tab.run_row.isVisibleTo(tab)
    tab.mode_tabs.setCurrentWidget(tab.fit2)
    assert seen[-1] == "tool" and not tab.run_row.isVisibleTo(tab)


def test_the_table_shows_the_chosen_arrays(app):
    """FT_ arrays a row per trace; Fit_ or Res_: a column per curve, rows
    named by their x."""
    fit2 = app.fit2
    tables = fit2.tables
    fit2.select_array(CURVES)
    assert tables.columns == ["Fit_RecordA0", "Fit_RecordA1", "Fit_RecordA2"]
    # The Plot's title and the Table's, the same and as plain
    title = "Fit_Exp_Record_A_All_0: Fit_ (3 fit curves)"
    assert tables.title_label.text() == title == app.fit.plot_view.title_label.text()
    assert tables.title_label.styleSheet() == ""
    table = tables.arrays_table
    assert table.horizontalHeaderItem(0).text() == "RecordA0"
    # 1000 points each (#648), the rows named by their shared x (0 to 49.75 ms)
    assert table.rowCount() == 1000
    assert float(table.verticalHeaderItem(1).text()) == pytest.approx(49.75 / 999, rel=1e-3)
    fit2.select_array(RESIDUALS)
    assert tables.columns == ["Res_RecordA0", "Res_RecordA1", "Res_RecordA2"]
    fit2.select_array("FT_A")
    assert tables.columns[0] == "FT_A"
    title = "Fit_Exp_Record_A_All_0: FT_A (3 traces)"
    assert tables.title_label.text() == title == app.fit.plot_view.title_label.text()
    assert table.verticalHeaderItem(0).text() == "RecordA0"


def test_results_summary_and_all_epochs(app):
    fit2 = app.fit2
    fit2.select_array("FT_Tau")
    assert fit2.results_combo.currentData() == "summary"
    text = fit2.details.toPlainText()
    assert text.startswith("FT_Tau  (values in ms)\nNMFit: Record, channel A")
    assert "NaN for" not in text
    # Every fit parameter's summary, a row each (and R²)
    lines = text.split("\n")
    start = lines.index("Fit parameters")
    assert lines[start + 1].split() == ["mean", "std", "N", "min", "max"]  # SEM: std, N
    rows = {line.split("  ")[0].strip(): line.split()[-5:] for line in lines[start + 2:]}
    assert list(rows) == ["A (mV)", "Tau (ms)", "X0 (ms)", "Y0 (mV)", "R²"]
    assert float(rows["Tau (ms)"][0]) == pytest.approx(5.0, rel=1e-4)  # mean
    assert rows["Tau (ms)"][2] == "3"  # N
    # An array that isn't a parameter: its own summary too
    fit2.select_array("FT_ChiSqr")
    text = fit2.details.toPlainText()
    assert "Fit parameters" in text and "\nFT_ChiSqr\nmean  " in text
    fit2.select_array(CURVES)
    assert "Fit parameters" in fit2.details.toPlainText()
    fit2.select_array("FT_Tau")
    fit2.results_combo.setCurrentIndex(fit2.results_combo.findData("epochs"))
    lines = fit2.details.toPlainText().split("\n")
    assert lines[0] == ("Fit_Exp_Record_A_All_0  y = A·exp(−(x−X0)/Tau) + Y0  "
                        "(y in mV, x in ms)")
    assert len(lines) == 4
    assert lines[1].startswith("RecordA0: A = 10 ± ")
    assert "; Tau = 5 ± " in lines[1] and "; X0 = 0; Y0 = -70 ± " in lines[1]
    assert lines[1].endswith("; R² = 1; x = 0 to 49.75 ms, 200 points")  # its window (#585)
    # The same, whichever array is chosen
    fit2.select_array(CURVES)
    assert fit2.details.toPlainText().split("\n") == lines


def test_a_failed_fit_in_the_results(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = _series(folder)
    series.channels["A"].data[1].nparray[:] = np.nan  # nothing to fit
    manager.fit.func_name = "exp"
    manager.fit.run_selection(series, channel="A", epochs="all")
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    fit2 = window.tool_tabs["Fit"].fit2
    fit2.refresh()
    fit2.select_array("FT_A")
    text = fit2.details.toPlainText()
    assert text.endswith("NaN for: RecordA1")
    tau = next(line for line in text.split("\n") if line.startswith("Tau"))
    assert tau.split()[-3] == "2"  # N: the failed fit left out
    fit2.results_combo.setCurrentIndex(fit2.results_combo.findData("epochs"))
    assert "RecordA1: the fit failed (NaN)" in fit2.details.toPlainText().split("\n")


def test_one_point_per_epoch_in_fit2_and_review(qtbot):
    """FT_ arrays: one point per epoch (#580): the epochs not fitted are NaN
    rows, named by their epoch, and "not fitted in this run"."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = _series(folder)
    series.epochs.sets.add("Set1", ["E0", "E2"])
    manager.fit.func_name = "exp"
    manager.fit.results_all_epochs = True
    manager.fit.run_selection(series, channel="A", epochs="Set1")
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Fit")
    tab = window.tool_tabs["Fit"]
    fit2 = tab.fit2
    fit2.refresh()
    fit2.select_array("FT_A")
    table = fit2.tables.arrays_table
    assert [table.verticalHeaderItem(r).text() for r in range(table.rowCount())] == [
        "RecordA0", "E1", "RecordA2"]
    assert table.item(1, 0).text() == "NaN"
    text = fit2.details.toPlainText()
    assert "NaN for" not in text  # none failed
    assert text.endswith("Not fitted in this run: E1")
    fit2.results_combo.setCurrentIndex(fit2.results_combo.findData("epochs"))
    assert "E1: not fitted in this run" in fit2.details.toPlainText().split("\n")
    # Fit1 review: the same
    tab.review(manager.fit.toolfolder.name)
    window.selection_model.update(epoch=series.epochs["E1"])
    assert tab.fit_info_label.text() == "RecordA1: not fitted in this run"
    assert not tab.clear_fit_button.isEnabled()
    tab.fit_this_trace()
    assert tab.save_this_fit()["A"] == pytest.approx(11.0, rel=1e-3)  # E1 saved
    assert tab.fit_info_label.text().startswith("RecordA1: R² = 1")
    assert [table.verticalHeaderItem(r).text() for r in range(table.rowCount())] == [
        "RecordA0", "RecordA1", "RecordA2"]
    window.selection_model.update(epoch=series.epochs["E2"])
    assert tab.fit_info_label.text().startswith("RecordA2: R² = 1")


def test_window_arrays_listed_only_if_asked(qtbot):
    """FT_xbgn, FT_xend, FT_n and FT_nans (#585): saved, but listed in Fit2
    (Array list and table) only with "Show window and count FT_ arrays"."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = _series(folder)
    fit = manager.fit
    fit.func_name = "exp"
    fit.run_selection(series, channel="A", epochs="all")
    toolfolder = fit.toolfolder
    assert all(name in toolfolder.data for name in WINDOW_ARRAYS)
    fit2 = Fit2Panel(manager)
    qtbot.addWidget(fit2)
    fit2.show_toolfolder(toolfolder)
    combo = fit2.array_combo
    fit2.select_array("FT_A")  # the FT_ arrays' table

    def listed():
        return [combo.itemData(i) for i in range(combo.count())]

    def columns():
        return fit2.tables._columns

    assert not set(WINDOW_ARRAYS) & set(listed())
    assert not set(WINDOW_ARRAYS) & set(columns())
    fit2.set_window_arrays(True)
    assert set(WINDOW_ARRAYS) <= set(listed())
    assert set(WINDOW_ARRAYS) <= set(columns())
    fit2.select_array("FT_n")
    assert "\nFT_n\nmean  " in fit2.details.toPlainText()  # its own summary
    fit2.set_window_arrays(False)
    assert not set(WINDOW_ARRAYS) & set(listed())


def test_the_tool_plots_menu_and_ranges(app):
    """Fit2's plot is a ValuesPlot (#715): its ⋯ menu, no pyqtgraph "A"
    button; a range kept for the curves isn't the residuals' or an FT_
    array's."""
    tab, fit2 = app.fit, app.fit2
    plot = tab.plot_view.values_plot
    assert plot.graph_button.menu() is plot.graph_menu
    assert plot.plot_widget.getPlotItem().buttonsHidden
    fit2.select_array(CURVES)
    plot._ask_ranges = lambda kept, shown, owner: (None, (-80.0, -50.0))
    plot.set_range()
    assert plot.kept_ranges() == (None, (-80.0, -50.0))
    assert plot.owner_text() == "Curves: Fit_ (mV) vs (ms)"
    fit2.select_array(RESIDUALS)
    assert plot.kept_ranges() == (None, None)
    fit2.select_array("FT_Tau")
    assert plot.kept_ranges() == (None, None)
    fit2.select_array(CURVES)
    assert plot.kept_ranges() == (None, (-80.0, -50.0))
