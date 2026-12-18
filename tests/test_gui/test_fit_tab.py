"""Fit1: the Fit tool's tab (#571)."""

import math

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from PyQt6 import QtCore

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow
from pyneuromatic.gui.fit_tab import FitToolTab, equation

pytestmark = pytest.mark.gui

X = np.arange(200) * 0.25  # ms


@pytest.fixture
def app(qtbot):
    """Series Record: channel A x 3 epochs, each A·exp(−x/5) − 70 (A = 10, 11,
    12); Fit chosen, function Exp."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=200)
    for number, data in enumerate(series.channels["A"].data):
        data.nparray = (10.0 + number) * np.exp(-X / 5.0) - 70.0
        data.xscale.delta, data.xscale.units, data.yscale.units = 0.25, "ms", "mV"
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Fit")
    tab = window.tool_tabs["Fit"]
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("exp"))
    window.fit, window.manager, window.folder, window.series = tab, manager, folder, series
    return window


def _type(edit, text):
    edit.setText(text)
    edit.editingFinished.emit()


def _rows(tab):
    table = tab.param_table
    return [table.item(r, tab.NAME).text() for r in range(table.rowCount())]


def _cell(tab, name, column):
    row = _rows(tab).index(name)
    return tab.param_table.item(row, column)


def _set_guess(tab, name, text, hold=None):
    _cell(tab, name, tab.GUESS).setText(text)
    if hold is not None:
        _cell(tab, name, tab.HOLD).setCheckState(
            QtCore.Qt.CheckState.Checked if hold else QtCore.Qt.CheckState.Unchecked)


def _marks(app):
    return app.plot_widget.mark_overlay.marks


def test_the_tab(app):
    tab = app.fit
    assert isinstance(tab, FitToolTab)
    assert [tab.mode_tabs.tabText(i) for i in range(2)] == ["Fit1", "Fit2"]
    combo = tab.function_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Choose…", "Line", "Poly N", "Exp", "Exp2", "Gauss", "Boltzmann"]
    assert tab.degree_label.text() == "N"


def test_choose_is_first_and_nothing_is_fitted(qtbot):
    manager = NMManager(quiet=True)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    tab = window.tool_tabs["Fit"]
    assert tab.function_combo.currentText() == "Choose…" and tab.func_name() is None
    assert tab.equation_label.text() == "Choose a function to fit"
    assert tab.param_table.rowCount() == 0
    assert tab.fit_this_trace() is None
    assert tab.status_label.text() == "Warning: Choose a function to fit"
    tab.run_button.click()
    assert tab.status_label.text().startswith("Failed: Choose a function")


def test_choosing_a_function_is_a_command_even_the_default(qtbot):
    """Line is the tool's default: choosing it from Choose… still records
    nm.fit.func_name = 'line'."""
    manager = NMManager(quiet=True, command_history=True)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Fit")
    tab = window.tool_tabs["Fit"]
    assert manager.fit.func_name == "line"
    manager.command_history.enabled = True

    def commands():
        return [e["command"] for e in manager.command_history.buffer]

    tab.function_combo.setCurrentIndex(tab.function_combo.findData("line"))
    assert commands().count("nm.fit.func_name = 'line'") == 1
    count = len(commands())
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("exp"))
    assert commands()[count:] == ["nm.fit.func_name = 'exp'"]  # once
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("line"))
    assert commands()[count + 1:] == ["nm.fit.func_name = 'line'"]


def test_a_first_choice_other_than_the_default_is_one_command(qtbot):
    manager = NMManager(quiet=True, command_history=True)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    tab = window.tool_tabs["Fit"]
    manager.command_history.enabled = True
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("exp"))
    commands = [e["command"] for e in manager.command_history.buffer]
    assert commands.count("nm.fit.func_name = 'exp'") == 1


def test_auto_fit_is_a_preference(app):
    """Auto fit: Settings › Fit only (no checkbox in Fit1), off by default."""
    tab, tool = app.fit, app.fit.fit_tool
    assert not hasattr(tab, "auto_fit_box")
    assert tool.auto_fit is False
    tab.set_config_option("auto_fit", True)
    assert tool.auto_fit is True and tool.config.auto_fit is True
    assert dict((o[0], o[2]) for o in tab.config_options())["auto_fit"] is True


def test_weights_have_a_tooltip(app):
    assert "Stdv_RecordA0" in app.fit.weights_edit.toolTip()


def test_the_function_changes_the_rows_and_equation(app):
    tab, tool = app.fit, app.fit.fit_tool
    assert _rows(tab) == ["A", "Tau", "Y0"]
    assert tab.equation_label.text() == "y = A·exp(−(x−X0)/Tau) + Y0"
    assert not tab.x0_row.isHidden()  # Exp: X0 is set
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("gauss"))
    assert tool.func_name == "gauss"
    assert _rows(tab) == ["A", "Mu", "Sigma", "Y0"]
    assert tab.x0_row.isHidden()
    assert tab.degree_spin.isHidden()  # Polynomial's only
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("poly"))
    assert not tab.degree_spin.isHidden() and tab.degree_spin.value() == 2  # default
    assert tool.func_name == "poly2"
    assert _rows(tab) == ["C0", "C1", "C2"]
    tab.degree_spin.setValue(3)
    assert tool.func_name == "poly3"
    assert _rows(tab) == ["C0", "C1", "C2", "C3"]
    assert tab.equation_label.text() == "y = C0 + C1·x + C2·x² + C3·x³"
    assert equation("line") == "y = M·x + B"


def test_a_polynomial_set_by_a_command_shows_its_degree(app):
    tab = app.fit
    app.manager.fit.func_name = "poly5"
    tab.refresh()
    assert tab.function_combo.currentData() == "poly" and tab.degree_spin.value() == 5
    assert _rows(tab)[-1] == "C5"


def test_guesses_are_kept_per_function(app):
    tab, tool = app.fit, app.fit.fit_tool
    _set_guess(tab, "Tau", "4")
    assert tool.p0 == {"Tau": 4.0}
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("gauss"))
    assert tool.p0 is None
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("exp"))
    assert _cell(tab, "Tau", tab.GUESS).text() == "4"
    assert tool.p0 == {"Tau": 4.0}


def test_reset_clears_the_x_range_and_parameters(app):
    tab, tool = app.fit, app.fit.fit_tool
    _type(tab.xbgn_edit, "2")
    _type(tab.weights_edit, "Stdv_")
    _set_guess(tab, "Tau", "4")
    _set_guess(tab, "Y0", "-70", hold=True)
    _type(tab.x0_edit, "3")
    assert (tool.p0, tool.hold, tool.x_origin) == ({"Tau": 4.0}, {"Y0": -70.0}, 3.0)
    tab.reset_button.click()
    assert [_cell(tab, name, tab.GUESS).text() for name in _rows(tab)] == ["", "", ""]
    assert not any(_cell(tab, name, tab.HOLD).checkState() == QtCore.Qt.CheckState.Checked
                   for name in _rows(tab))
    assert (tool.p0, tool.hold) == (None, None)
    assert (tool.xbgn, tool.xend) == (-math.inf, math.inf)
    assert (tab.xbgn_edit.text(), tab.xend_edit.text()) == ("-inf", "inf")
    assert (tool.x_origin, tab.x0_edit.text()) == (0.0, "")  # X0 at X begin (or 0)
    assert tool.weights_prefix == "Stdv_"  # kept


def test_reset_is_off_until_a_function_is_chosen(app):
    tab = app.fit
    assert tab.reset_button.isEnabled()
    tab.function_combo.setCurrentIndex(0)  # Choose…
    assert not tab.reset_button.isEnabled()


def test_plot_guess_draws_the_curve_the_guesses_make_once(app):
    """Plot guess, in the table's menu (#580): a one-off, in the fit's red."""
    tab = app.fit
    assert [a.text() for a in tab.param_table.actions()] == [
        "Copy", "Copy Table", "", "Use Fit as guesses", "Plot guess"]
    tab.fit_this_trace()  # Auto fit or not: the guess replaces the fit shown
    _set_guess(tab, "A", "8")
    _set_guess(tab, "Tau", "4")
    _set_guess(tab, "Y0", "-69")
    assert tab.plot_guess_action.isEnabled()
    tab.plot_guess_action.trigger()
    marks = _marks(app)
    assert [(m.label, m.color) for m in marks] == [("guess", tab.CURVE_COLOR)]
    assert marks[0].y[0] == pytest.approx(8.0 - 69.0)
    assert tab.fit_info_label.text() == "RecordA0: Guess (not fitted)"
    assert _cell(tab, "A", tab.FIT).text() == ""  # not fitted
    assert not tab.use_fit_action.isEnabled()
    _set_guess(tab, "A", "6")  # not redrawn: once
    assert _marks(app)[0].y[0] == pytest.approx(8.0 - 69.0)
    tab.fit_this_trace()  # the fit replaces it
    assert [m.label for m in _marks(app)] == ["fit"]
    assert tab.fit_info_label.text().startswith("RecordA0: R² = ")


def test_plot_guess_is_replaced_by_another_trace_or_x_range(app):
    tab = app.fit
    tab.set_config_option("auto_fit", False)
    assert tab.plot_guess()
    assert [m.label for m in _marks(app)] == ["guess"]
    _type(tab.xbgn_edit, "2")  # another X range
    assert _marks(app) == []
    assert tab.plot_guess()
    app.selection_model.update(epoch=app.series.epochs["E1"])  # another trace
    assert _marks(app) == []
    app.selection_model.update(epoch=app.series.epochs["E0"])  # back: still gone
    assert _marks(app) == []


def test_plot_guess_is_off_for_line_and_poly(app):
    tab = app.fit
    assert tab.plot_guess_action.isEnabled()
    for func in ("line", "poly"):
        tab.function_combo.setCurrentIndex(tab.function_combo.findData(func))
        assert not tab.plot_guess_action.isEnabled()
        assert not tab.plot_guess()


def test_the_x_range_follows_its_lines(app):
    tab, tool = app.fit, app.fit.fit_tool
    _type(tab.xbgn_edit, "2")
    regions = app.plot_widget.range_overlay.regions
    assert list(regions) == ["range"]
    assert regions["range"].getRegion()[0] == pytest.approx(2.0)
    tab.set_plot_range("range", 1.0, 30.0, final=True)  # dragged
    assert (tool.xbgn, tool.xend) == (1.0, 30.0)
    assert tab.xend_edit.text() == "30"


def test_hold_with_no_guess_is_refused(app):
    tab, tool = app.fit, app.fit.fit_tool
    _set_guess(tab, "Y0", "", hold=True)
    assert "Hold Y0: enter the value to hold it at" in tab.status_label.text()
    assert tool.hold is None
    _set_guess(tab, "Y0", "-70")  # now held at -70
    assert tool.hold == {"Y0": -70.0}
    assert tool.p0 is None  # a held value isn't a guess


def test_fit_this_trace_draws_shows_and_saves_nothing(app):
    tab = app.fit
    assert tab.fit_trace_button.text() == "Fit this trace"
    tab.set_config_option("auto_fit", False)  # only what Fit this trace fits
    assert _marks(app) == []  # nothing fitted yet
    result = tab.fit_this_trace()
    assert result["A"] == pytest.approx(10.0, rel=1e-4)
    marks = _marks(app)
    assert len(marks) == 1 and marks[0].kind == "line"
    assert marks[0].y[0] == pytest.approx(-60.0, abs=1e-3)  # 10·exp(0) − 70
    assert float(_cell(tab, "Tau", tab.FIT).text()) == pytest.approx(5.0, rel=1e-4)
    assert float(_cell(tab, "Tau", tab.ERROR).text()) < 1e-3  # ± shown, not hovered
    assert tab.fit_info_label.text().startswith("RecordA0: R² = ")
    assert tab.fit_info_label.text().endswith(", 200 points")
    _type(tab.xbgn_edit, "10")  # 10 ≤ x ≤ 49.75 ms: points 40 to 199
    tab.fit_this_trace()
    assert tab.fit_info_label.text().endswith(", 160 points")
    assert not any(n.startswith("Fit_") for n in app.folder.toolfolders)
    # Another epoch: not fitted, so no curve and no values
    app.selection_model.update(epoch=app.series.epochs["E1"])
    assert _marks(app) == [] and _cell(tab, "Tau", tab.FIT).text() == ""


def test_use_fit_as_guesses(app):
    tab, tool = app.fit, app.fit.fit_tool
    tab.set_config_option("auto_fit", False)
    assert not tab.use_fit_action.isEnabled()  # no Fit column yet
    _set_guess(tab, "Y0", "-70", hold=True)
    tab.fit_this_trace()
    assert tab.use_fit_action.isEnabled()
    assert _cell(tab, "Y0", tab.FIT).text() == "-70"
    assert _cell(tab, "Y0", tab.ERROR).text() == "held"
    tab.use_fit_action.trigger()
    assert float(_cell(tab, "Tau", tab.GUESS).text()) == pytest.approx(5.0, rel=1e-4)
    assert _cell(tab, "Y0", tab.GUESS).text() == "-70"  # held: kept
    assert tool.p0["A"] == pytest.approx(10.0, rel=1e-4)
    assert tool.hold == {"Y0": -70.0}


def test_a_failed_fit_says_why(app):
    tab = app.fit
    _type(tab.xbgn_edit, "0")
    _type(tab.xend_edit, "0.3")  # two points: too few for an exp
    assert tab.fit_this_trace() is None
    assert tab.fit_info_label.text().startswith("RecordA0: the fit failed (")
    assert _marks(app) == []


def test_run_writes_a_fit_subfolder_and_draws_each_epoch(app):
    tab = app.fit
    app.selection_model.update(epoch_set="All")
    tab.run_button.click()
    assert tab.status_label.text() == "Complete"
    folder = app.folder.toolfolders["Fit_Exp_Record_A_All_0"]
    assert np.allclose(folder.data["FT_A"].nparray, [10.0, 11.0, 12.0], rtol=1e-4)
    assert folder.data["FT_Tau"].yscale.units == "ms"
    # Stepping: each epoch's fitted curve
    app.selection_model.update(epoch=app.series.epochs["E2"])
    assert _marks(app)[0].y[0] == pytest.approx(-58.0, abs=1e-3)  # 12 − 70
    assert float(_cell(tab, "A", tab.FIT).text()) == pytest.approx(12.0, rel=1e-4)
    # Changing the settings: the curves were made with others (Auto fit
    # off: none drawn; on: fitted again, from x = 1)
    tab.set_config_option("auto_fit", False)
    _type(tab.xbgn_edit, "1")
    assert _marks(app) == []
    tab.set_config_option("auto_fit", True)
    assert _marks(app)[0].x[0] == pytest.approx(1.0)


def test_run_again_with_another_function(app):
    """The last run's fits (Exp) aren't read as the new function's (Line,
    Gauss) as the new run starts: it failed with KeyError 'slope' or 'A'."""
    tab = app.fit
    tab.set_config_option("auto_fit", False)
    tab.run_button.click()
    assert tab.status_label.text() == "Complete"
    for func, first in (("line", "FT_M"), ("gauss", "FT_A"), ("exp", "FT_A")):
        tab.function_combo.setCurrentIndex(tab.function_combo.findData(func))
        tab.run_button.click()
        assert tab.status_label.text().startswith("Complete"), (func, tab.status_label.text())
        assert first in tab.fit_tool.toolfolder.data


def test_weights_by_prefix(app):
    tab, tool = app.fit, app.fit.fit_tool
    for data in app.series.channels["A"].data:
        app.folder.data.new("Stdv_" + data.name, nparray=np.full(200, 0.5))
    _type(tab.weights_edit, "Stdv_")
    assert tool.weights_prefix == "Stdv_"
    assert tab.fit_this_trace()["A"] == pytest.approx(10.0, rel=1e-4)
    _type(tab.weights_edit, "SEM_")  # none: the fit fails, saying so
    assert tab.fit_this_trace() is None
    assert "no weights array SEM_RecordA0" in tab.fit_info_label.text()


def test_auto_fit_while_stepping(app):
    tab = app.fit
    tab.set_config_option("auto_fit", True)  # off by default (#580)
    assert _marks(app)[0].y[0] == pytest.approx(-60.0, abs=1e-3)
    app.selection_model.update(epoch=app.series.epochs["E1"])
    assert _marks(app)[0].y[0] == pytest.approx(-59.0, abs=1e-3)
    assert not any(n.startswith("Fit_") for n in app.folder.toolfolders)


def test_fit_curve_clipped_or_over_the_whole_x_range(app):
    tab = app.fit
    _type(tab.xbgn_edit, "10")
    tab.fit_this_trace()
    assert _marks(app)[0].x[0] == pytest.approx(10.0)
    tab.set_config_option("results_fit_extend", True)
    assert _marks(app)[0].x[0] == pytest.approx(0.0)
    tab.set_config_option("results_fit_npts", 11)
    assert len(_marks(app)[0].x) == 11


def test_settings_options(app):
    tab, tool = app.fit, app.fit.fit_tool
    keys = [option[0] for option in tab.config_options()]
    assert keys == ["ignore_nans", "overwrite", "results_errors", "results_all_epochs",
                    "show_window_arrays", "results_fit_array", "results_residuals", "results_fit_extend",
                    "plot_residuals", "auto_fit", "auto_advance", "confirm_clear", "curves_to",
                    "results_fit_npts", "maxfev"]  # as Main's, Stats' and Spike's
    labels = {option[0]: option[1] for option in tab.config_options()}
    assert labels["results_fit_extend"] == "Extrapolate fit curves to the entire x range"
    assert labels["auto_fit"] == "Auto fit when changing traces"
    assert labels["results_all_epochs"] == "FT_ arrays: one point per epoch"
    assert labels["auto_advance"] == "Advance to the next trace after Save"
    assert tool.auto_advance is False  # off by default
    assert labels["confirm_clear"] == "Ask before Clear"
    assert labels["show_window_arrays"] == "Show window and count FT_ arrays"
    assert tool.show_window_arrays is True  # on by default
    action = tab.fit2.window_arrays_action
    assert action.isChecked() and tab.fit2.tables.window_arrays
    tab.set_config_option("show_window_arrays", False)
    assert not action.isChecked() and not tab.fit2.tables.window_arrays
    tab.set_config_option("show_window_arrays", True)
    assert tab.fit2.tables.window_arrays and tool.config.show_window_arrays
    assert action.isChecked()  # Fit2's Array ⋯ shows it
    action.trigger()  # and sets it
    assert tool.show_window_arrays is False and tool.config.show_window_arrays is False
    assert not tab.fit2.tables.window_arrays
    action.trigger()
    assert tool.show_window_arrays is True
    tab.set_config_option("show_window_arrays", False)
    assert not action.isChecked()
    assert tool.confirm_clear is True  # on by default
    assert labels["maxfev"] == "Max evaluations"
    assert tool.results_errors is True and tool.maxfev == 1000  # defaults
    tab.set_config_option("maxfev", 500)
    tab.set_config_option("results_residuals", True)
    assert (tool.maxfev, tool.results_residuals) == (500, True)
    tab.set_config_option("results_all_epochs", True)
    assert tool.results_all_epochs and tool.config.results_all_epochs
    app.selection_model.update(epoch_set="All")
    tab.run_button.click()
    # In the run's subfolder (the default, #654)
    assert "Res_RecordA0" in app.folder.toolfolders["Fit_Exp_Record_A_All_0"].data
    with pytest.raises(KeyError):
        tab.set_config_option("nothing", True)


def test_fit_values_are_selected_and_copied(app):
    tab = app.fit
    tab.fit_this_trace()
    table = tab.param_table
    table.clearSelection()
    for name in ("A", "Tau"):  # A and Tau: Fit and ±
        row = _rows(tab).index(name)
        for column in (tab.FIT, tab.ERROR):
            table.item(row, column).setSelected(True)
    lines = tab.copy_selected().split("\n")
    assert len(lines) == 2 and all(len(line.split("\t")) == 2 for line in lines)
    assert float(lines[1].split("\t")[0]) == pytest.approx(5.0, rel=1e-4)
    # Copied with every digit, though shown to 6 (Fit) and 3 (±)
    result = tab.fit_of(app.fit._trace)
    tau, tau_err = tab._fit_values(result)["Tau"]
    assert lines[1].split("\t") == [repr(float(tau)), repr(float(tau_err))]
    row = _rows(tab).index("Tau")
    assert table.item(row, tab.FIT).text() == f"{tau:.6g}"
    from PyQt6 import QtWidgets
    assert QtWidgets.QApplication.clipboard().text() == "\n".join(lines)
    whole = tab.copy_table().split("\n")
    assert whole[0] == "Coef\tGuess\tHold\tFit\t±"
    assert whole[1].startswith("A\t\t\t10")
    assert [a.text() for a in table.actions()][:2] == ["Copy", "Copy Table"]  # right-click


def test_the_run_button_says_what_a_run_does(app):
    tab = app.fit
    assert tab.run_button.toolTip().startswith("Fit the function to each selected trace")
    tab._show_run_button(running=True)
    assert tab.run_button.toolTip() == "Stop the run (Esc)"
    tab._show_run_button(running=False)
    assert tab.run_button.toolTip() == tab.RUN_TIP


def test_ask_then_omit_leaves_epochs_out_of_the_run(app):
    """Progress › Ask after each: Omit, as on Stats1 and Spike1 (#472)."""
    app.manager.settings.run_display = "ask"
    app._apply_settings()
    tab = app.fit
    tab.set_config_option("auto_fit", False)
    answers = ["continue", "omit", "all"]  # E1 omitted
    shown = []

    def prompt(_text):
        shown.append(tab.prompt_buttons["omit"].isVisibleTo(tab))
        answer = answers.pop(0) if answers else "cancel"
        QtCore.QTimer.singleShot(0, lambda: tab.answer_prompt(answer))

    tab.prompt_shown.connect(prompt)
    app.selection_model.update(epoch_set="All")
    tab.run_button.click()
    assert shown[0]  # Omit offered
    folder = tab.fit_tool.toolfolder
    assert np.allclose(folder.data["FT_A"].nparray, [10.0, 12.0], rtol=1e-4)  # E0, E2
    assert "Fit_RecordA1" not in folder.data
    assert tab.status_label.text() == "Complete (omitted E1)"
    runs = [e["command"] for e in app.manager.command_history.buffer
            if "run_selection" in e["command"]]
    assert runs[-1].endswith("epochs='all', omit=['E1'])")


def test_output_prefix(app):
    """Fit1's Output prefix (#638), as Main1's: the curves' prefix suggested
    (greyed) with what a run saves; typed for one run; refused (Run greyed)
    for arrays Fit didn't make, or another fit's with Overwrite off."""
    tab, folder = app.fit, app.folder
    tab.set_config_option("curves_to", "folder")  # run numbers: the folder's (#654)
    app.selection_model.update(epoch_set="All")
    edit, note = tab.output_prefix_edit, tab.output_note
    assert tab.output_row.isVisibleTo(tab)
    assert edit.placeholderText() == "Fit_" and edit.text() == ""
    assert note.text() == "" and not note.isVisibleTo(tab.output_row)  # nothing to say
    assert edit.toolTip().startswith("Saves Fit_RecordA0 …\n")  # curves only
    tab.set_config_option("results_residuals", True)
    assert edit.toolTip().startswith("Saves Fit_RecordA0 … and Res_RecordA0 …\n")
    # Typed: this run's
    edit.setText("FitExp_")
    assert edit.toolTip().startswith("Saves FitExp_RecordA0 … and ResExp_RecordA0 …")
    assert note.text() == ""
    tab.run_button.click()
    assert "FitExp_RecordA2" in folder.data and "ResExp_RecordA2" in folder.data
    assert app.manager.fit.output_prefix is None  # one run's
    commands = [e["command"] for e in app.manager.command_history.buffer]
    assert "nm.fit.output_prefix = 'FitExp_'" in commands
    # Typed again, Overwrite off: another fit's, refused
    assert note.text().startswith("⚠ FitExp_ holds another fit's curves")
    assert not tab.run_button.isEnabled() and "turn on Overwrite" in tab.run_button.toolTip()
    edit.setText("")  # suggested: Fit_ (FitExp_ is another prefix)
    assert tab.run_button.isEnabled() and edit.toolTip().startswith("Saves Fit_RecordA0")
    # Arrays Fit didn't make: skipped, and said why; typed: refused
    folder.data.new("Fit_RecordA0", nparray=np.zeros(3))
    tab.refresh()
    assert edit.placeholderText() == "Fit1_"
    assert note.text() == "Fit_ holds arrays Fit didn't make (Fit_RecordA0): Fit1_ suggested"
    assert note.isVisibleTo(tab.output_row) and edit.toolTip().startswith("Saves Fit1_RecordA0")
    edit.setText("Fit_")
    assert note.text().startswith("⚠ Fit_RecordA0 exists and wasn't made by Fit")
    assert not tab.run_button.isEnabled()
    edit.setText("1bad")
    assert note.text().startswith("⚠ output prefix '1bad'") and not tab.run_button.isEnabled()
    # Not saving curves or residuals: no row
    tab.set_config_option("results_fit_array", False)
    tab.set_config_option("results_residuals", False)
    assert not tab.output_row.isVisibleTo(tab) and tab.run_button.isEnabled()


def test_points_beside_the_output_prefix(app):
    """Fit1's Points (#648): Settings › Fit's "Fit curve points", the same
    setting both ways; 0 reads "data's"; shown while fit curves are saved."""
    tab, tool = app.fit, app.manager.fit
    spin = tab.points_spin
    assert spin.value() == tool.results_fit_npts == 1000
    assert spin.isVisibleTo(tab.output_row)
    spin.setValue(500)  # Fit1: the setting
    assert tool.results_fit_npts == 500 and tool.config.results_fit_npts == 500
    tab.set_config_option("results_fit_npts", 0)  # Settings › Fit: the box
    assert spin.value() == 0 and spin.text() == "data's"
    tab.set_config_option("results_fit_npts", 1000)
    # Residuals only: no fit curves, so no points
    tab.set_config_option("results_residuals", True)
    tab.set_config_option("results_fit_array", False)
    assert tab.output_row.isVisibleTo(tab) and not spin.isVisibleTo(tab.output_row)
    tab.set_config_option("results_fit_array", True)
    assert spin.isVisibleTo(tab.output_row)


def test_points_typed_is_one_command(app, qtbot):
    """Typing 2000 in Points records one command, not one per digit."""
    from PyQt6 import QtCore
    spin = app.fit.points_spin
    spin.setFocus()
    spin.lineEdit().selectAll()
    count = len(app.manager.command_history.buffer)
    qtbot.keyClicks(spin.lineEdit(), "2000")
    assert app.manager.fit.results_fit_npts == 1000  # not yet: still typing
    qtbot.keyClick(spin.lineEdit(), QtCore.Qt.Key.Key_Return)
    commands = [e["command"] for e in app.manager.command_history.buffer][count:]
    assert commands == ["nm.fit.results_fit_npts = 2000"]
