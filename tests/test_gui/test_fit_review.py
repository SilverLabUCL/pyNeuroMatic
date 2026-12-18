"""Fit1: review a run's saved fits, trace by trace (#578)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow

pytestmark = pytest.mark.gui

X = np.arange(200) * 0.25  # ms


def a_at(a: float, x0: float) -> float:
    """A trace's A at X0: X0 blank is X begin (1 ms here, as Run)."""
    return a * np.exp(-x0 / 5.0)


@pytest.fixture
def app(qtbot):
    """Series Record (channel A x 3 epochs, A·exp(−x/5) − 70, A = 10, 11, 12)
    fitted with Exp by Run (x 1 to 40); Auto fit off."""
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
    tab.set_config_option("results_residuals", True)
    tab.xbgn_edit.setText("1")
    tab.xend_edit.setText("40")
    tab.run_button.click()
    assert tab.status_label.text() == "Complete"
    tab._confirm = lambda *_a: True  # Clear's question: OK
    window.fit, window.manager, window.folder, window.series = tab, manager, folder, series
    window.toolfolder = folder.toolfolders["Fit_Exp_Record_A_All_0"]
    return window


def _step(app, epoch):
    app.selection_model.update(epoch=app.series.epochs[epoch])


def _fit_column(tab):
    table = tab.param_table
    return {table.item(r, tab.NAME).text(): table.item(r, tab.FIT).text()
            for r in range(table.rowCount())}


def _marks(app):
    return [m.label for m in app.plot_widget.mark_overlay.marks]


def _commands(app):
    return [e["command"] for e in app.manager.command_history.buffer]


def test_review_in_fit1_from_fit2(app):
    tab = app.fit
    assert tab.mode_tabs.currentWidget() is tab.fit2  # after a Run
    tab.fit2.review_action.trigger()
    assert tab.review_box.isChecked()
    assert tab.reviewed() is app.toolfolder
    assert tab.mode_tabs.currentWidget() is tab.fit1_page


def test_stepping_shows_each_saved_fit(app):
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    for epoch, a in (("E0", 10.0), ("E2", 12.0), ("E1", 11.0)):
        _step(app, epoch)
        assert float(_fit_column(tab)["A"]) == pytest.approx(a_at(a, 1.0), rel=1e-4)
        assert tab.fit_info_label.text().startswith(f"RecordA{epoch[1]}: R² = 1")
        assert tab.fit_info_label.text().endswith(", 157 points (saved)")  # x 1 to 40
        assert _marks(app) == ["fit"]
    # Its curve: its saved Fit_ array, in the folder (#622)
    mark = app.plot_widget.mark_overlay.marks[0]
    assert mark.x[0] == pytest.approx(1.0)
    assert np.allclose(mark.y, app.toolfolder.data["Fit_RecordA1"].nparray)  # #654


def test_after_the_folder_is_reselected(app):
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    other = app.manager.folders.new("Other", select=False)
    series = other.new_dataseries("Wave", n_channels=1, n_epochs=1, n_points=10)
    app.selection_model.update({"folder": other, "dataseries": series,
                                "source": "dataseries", "channel": series.channels["A"],
                                "epoch": series.epochs["E0"]})
    assert tab.reviewed() is None  # no runs there (Edit stays, for New…)
    app.selection_model.update({"folder": app.folder, "dataseries": app.series,
                                "source": "dataseries", "channel": app.series.channels["A"],
                                "epoch": app.series.epochs["E2"]})
    tab.review("Fit_Exp_Record_A_All_0")
    assert float(_fit_column(tab)["A"]) == pytest.approx(a_at(12.0, 1.0), rel=1e-4)


def test_review_takes_the_runs_settings_and_locks_its_function(app):
    tab, tool = app.fit, app.fit.fit_tool
    tab.mode_tabs.setCurrentWidget(tab.fit1_page)
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("gauss"))
    tab.xbgn_edit.setText("5")
    tab._save_controls()
    app.manager.command_history.enabled = True
    tab.review("Fit_Exp_Record_A_All_0")
    assert (tool.func_name, tool.xbgn, tool.xend) == ("exp", 1.0, 40.0)
    assert tab.function_combo.currentData() == "exp"
    assert "nm.fit.func_name = 'exp'" in _commands(app)
    assert not tab.function_combo.isEnabled() and not tab.reset_button.isEnabled()
    assert tab.xbgn_edit.isEnabled()  # the rest stays editable, to fit and Save
    tab.review_box.setChecked(False)
    assert tab.function_combo.isEnabled()


def test_auto_fit_shows_saved_fits_and_skips_cleared_ones(app):
    """Auto fit, with Edit on (#581): a saved fit is shown as it is; a
    cleared trace stays cleared (Fit this trace and Save can fit it again)."""
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    assert tab.fit_trace_button.isEnabled()
    tab.fit_tool.clear_fit(app.toolfolder, "RecordA1")
    tab.set_config_option("auto_fit", True)
    _step(app, "E1")
    assert _marks(app) == []  # cleared: not Auto fit's
    assert tab.fit_info_label.text() == "RecordA1: cleared"
    assert not tab.save_fit_button.isEnabled()  # nothing to save
    _step(app, "E2")  # saved: its saved fit, not Auto fit's
    assert _marks(app) == ["fit"]
    assert tab.fit_info_label.text().endswith(" (saved)")
    assert not tab.save_fit_button.isEnabled()
    _step(app, "E1")
    tab.fit_this_trace()
    assert tab.fit_info_label.text().endswith("(not saved)")
    assert tab.save_fit_button.isEnabled()
    assert np.isnan(app.toolfolder.data["FT_A"].nparray[1])  # not saved


def test_a_trace_not_in_the_run(app):
    tab = app.fit
    app.manager.fit.run_selection(app.series, channel="A", epochs="E0")  # E0 only
    name = app.manager.fit.toolfolder.name
    tab.review(name)
    _step(app, "E2")
    assert tab.fit_info_label.text() == "RecordA2: not fitted in this run"
    assert _marks(app) == []
    assert not tab.clear_fit_button.isEnabled() and not tab.save_fit_button.isEnabled()


def test_clear_this_fit(app):
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    _step(app, "E1")
    app.manager.command_history.enabled = True
    count = len(_commands(app))
    tab._confirm = lambda *_a: False  # Cancel: nothing changes
    assert not tab.clear_this_fit()
    assert float(app.toolfolder.data["FT_A"].nparray[1]) == pytest.approx(
        a_at(11.0, 1.0), rel=1e-4)
    assert len(_commands(app)) == count
    tab._confirm = lambda *_a: True
    assert tab.clear_this_fit()
    assert np.isnan(app.toolfolder.data["FT_A"].nparray[1])
    assert "Fit_RecordA1" not in app.toolfolder.data
    assert _commands(app)[count:] == [
        "nm.fit.clear_fit(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'], "
        "'RecordA1')"]
    assert tab.fit_info_label.text() == "RecordA1: cleared"
    assert tab.status_label.text() == "Ready"  # not said twice
    assert _marks(app) == [] and _fit_column(tab)["A"] == ""
    assert not tab.clear_fit_button.isEnabled()
    tab.fit_this_trace()
    assert tab.save_fit_button.isEnabled()  # Fit this trace's: to Save



def test_clear_without_asking(app):
    """Settings › Fit: "Ask before Clear" off: Clear clears straight away."""
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    _step(app, "E1")
    asked = []
    tab._confirm = lambda *a: asked.append(a) or False  # would cancel
    tab.set_config_option("confirm_clear", False)
    assert tab.fit_tool.confirm_clear is False
    assert tab.fit_tool.config.confirm_clear is False
    assert tab.clear_this_fit()
    assert asked == [] and np.isnan(app.toolfolder.data["FT_A"].nparray[1])
    tab.set_config_option("confirm_clear", True)  # on: asked again
    _step(app, "E2")
    assert not tab.clear_this_fit() and len(asked) == 1

def test_fit_this_trace_then_save(app):
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    _step(app, "E2")
    tab.clear_this_fit()
    app.manager.command_history.enabled = True
    count = len(_commands(app))
    tab.xbgn_edit.setText("2")
    tab.param_table.item(1, tab.GUESS).setText("4")  # Tau
    assert not tab.save_fit_button.isEnabled()  # no fit shown yet
    tab.fit_this_trace()
    assert tab.fit_info_label.text().endswith("(not saved)")
    assert tab.save_fit_button.isEnabled()
    result = tab.save_this_fit()
    assert result["A"] == pytest.approx(a_at(12.0, 2.0), rel=1e-4)  # X0: X begin 2
    assert float(app.toolfolder.data["FT_A"].nparray[2]) == pytest.approx(
        a_at(12.0, 2.0), rel=1e-4)
    assert app.toolfolder.data["Fit_RecordA2"].xscale.start == pytest.approx(2.0)  # #654
    assert _commands(app)[-1] == (
        "nm.fit.save_fit(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'], "
        "nm.folders['Demo'].data['RecordA2'])")
    assert "nm.fit.p0 = {'Tau': 4.0}" in _commands(app)[count:]
    assert str(list(app.toolfolder.notes)[-1]["note"]).startswith("RecordA2 saved: x 2 to 40")
    assert _marks(app) == ["fit"]
    assert tab.fit_info_label.text().startswith("RecordA2: R² = 1")
    assert tab.fit_info_label.text().endswith(" (saved)")
    assert not tab.save_fit_button.isEnabled()  # saved
    assert tab.status_label.text() == "Ready"  # not said twice


def test_a_failed_save_leaves_the_row(app):
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    _step(app, "E1")
    before = app.toolfolder.data["FT_A"].nparray.copy()
    tab.xbgn_edit.setText("100")
    tab.xend_edit.setText("200")  # no points
    assert tab.save_this_fit() is None
    assert "RecordA1 not saved" in tab.status_label.text()
    np.testing.assert_array_equal(app.toolfolder.data["FT_A"].nparray, before)


def test_fit2_follows_a_clear_and_a_save(app):
    tab, fit2 = app.fit, app.fit.fit2
    fit2.select_array("FT_A")
    tab.review("Fit_Exp_Record_A_All_0")
    _step(app, "E1")
    tab.clear_this_fit()
    table = fit2.tables.arrays_table
    assert table.item(1, 0).text() == "NaN"
    assert fit2.details.toPlainText().endswith("NaN for: RecordA1")
    tab.save_this_fit()
    assert float(table.item(1, 0).text()) == pytest.approx(a_at(11.0, 1.0), rel=1e-4)
    # The curves in the rows' order, the saved one made last
    fit2.select_array("Fit_")
    assert fit2.tables.columns == ["Fit_RecordA0", "Fit_RecordA1", "Fit_RecordA2"]


def test_a_new_run_is_reviewed(app):
    """Run is greyed out while editing (#604); with Edit off, Run, then Edit
    on again: the new run's subfolder is edited."""
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    assert not tab.run_button.isEnabled()
    tab.review_box.setChecked(False)
    tab.run_button.click()
    tab.review_box.setChecked(True)
    assert tab.reviewed().name == "Fit_Exp_Record_A_All_1"


def test_an_omitted_epoch_is_fitted_and_saved_in_review(app):
    """Omitted at the run's prompt (a fit not liked): fitted again and saved,
    into a row of its own (#580)."""
    tab, fit = app.fit, app.manager.fit
    fit.progress = lambda done, total: (done == 2 and fit.omit_last()) or True
    fit.run_selection(app.series, channel="A", epochs="all")  # E1 omitted
    fit.progress = None
    name = fit.toolfolder.name
    tab.review(name)
    _step(app, "E1")
    assert tab.fit_info_label.text() == "RecordA1: omitted from this run"
    assert not tab.clear_fit_button.isEnabled()
    tab.param_table.item(1, tab.GUESS).setText("4")  # tweaked: Tau
    tab.fit_this_trace()
    assert tab.save_fit_button.isEnabled()
    assert tab.save_this_fit()["A"] == pytest.approx(a_at(11.0, 1.0), rel=1e-4)
    folder = app.folder.toolfolders[name]
    assert len(folder.data["FT_A"].nparray) == 3
    assert tab.fit_info_label.text().startswith("RecordA1: R² = 1")
    assert tab.clear_fit_button.isEnabled()


def test_stepping_sets_each_saved_fit_s_x_range(app):
    """Edit on (#585): stepping to a trace with a saved fit sets X begin and
    X end to the range it was fitted with; one not fitted keeps them."""
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    _step(app, "E1")
    tab.xbgn_edit.setText("10")
    tab.xend_edit.setText("inf")
    tab.save_this_fit()  # E1: x 10 to inf
    _step(app, "E0")  # the run's: x 1 to 40
    assert (tab.xbgn_edit.text(), tab.xend_edit.text()) == ("1", "40")
    assert (tab.fit_tool.xbgn, tab.fit_tool.xend) == (1.0, 40.0)
    _step(app, "E1")
    assert (tab.xbgn_edit.text(), tab.xend_edit.text()) == ("10", "inf")
    tab.fit_tool.clear_fit(app.toolfolder, "RecordA2")
    _step(app, "E2")  # cleared: kept
    assert (tab.xbgn_edit.text(), tab.xend_edit.text()) == ("10", "inf")
    tab.review_box.setChecked(False)
    _step(app, "E0")  # Edit off: kept
    assert tab.xbgn_edit.text() == "10"
