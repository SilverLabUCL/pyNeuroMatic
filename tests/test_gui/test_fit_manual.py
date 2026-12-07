"""Fit1: fitting by hand in a new, empty Fit subfolder (#581)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow

pytestmark = pytest.mark.gui

X = np.arange(200) * 0.25  # ms


@pytest.fixture
def app(qtbot):
    """Series Record (channel A x 3 epochs, A·exp(−x/5) − 70, A = 10, 11, 12);
    Fit1 with Exp, All epochs; no runs yet."""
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
    window.selection_model.update(epoch_set="All")
    tab._confirm = lambda *_a: True
    window.fit, window.manager, window.folder, window.series = tab, manager, folder, series
    return window


def _step(app, epoch):
    app.selection_model.update(epoch=app.series.epochs[epoch])


def _marks(app):
    return [m.label for m in app.plot_widget.mark_overlay.marks]


def _commands(app):
    return [e["command"] for e in app.manager.command_history.buffer]


def _new(app):
    """Edit on, then New… in the Subfolder picker."""
    app.fit.review_box.setChecked(True)
    combo = app.fit.review_combo
    assert combo.isEnabled()
    combo.setCurrentIndex(combo.findData(app.fit.NEW))


def test_new_makes_an_empty_subfolder_and_works_on_it(app):
    tab = app.fit
    combo = tab.review_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["New Subfolder…"]
    assert tab.review_box.text() == "Edit"
    assert combo.currentIndex() == -1 and combo.placeholderText() == "Subfolder"
    assert tab.review_box.isEnabled()  # no subfolders yet: for New…
    assert not combo.isEnabled()  # Edit off
    count = len(_commands(app))
    _new(app)
    folder = app.folder.toolfolders["Fit_Exp_Record_A_All_0"]
    assert tab.review_box.isChecked() and tab.reviewed() is folder
    assert combo.currentText() == "Fit_Exp_Record_A_All_0"
    assert combo.itemText(combo.count() - 1) == "New Subfolder…"  # still last
    assert not tab.function_combo.isEnabled()  # its function, locked
    assert tab.fit_trace_button.isEnabled()
    assert _commands(app)[count:] == [
        "nm.fit.new_results(nm.folders['Demo'].dataseries['Record'], "
        "channel='A', epochs='all')"]
    assert tab.status_label.text().startswith("New subfolder Fit_Exp_Record_A_All_0")
    assert tab.fit_info_label.text() == "RecordA0: not fitted yet"
    assert _marks(app) == []
    assert not tab.save_fit_button.isEnabled() and not tab.clear_fit_button.isEnabled()


def test_step_fit_save_and_clear(app):
    tab = app.fit
    _new(app)
    folder = tab.reviewed()
    _step(app, "E1")
    assert tab.fit_info_label.text() == "RecordA1: not fitted yet"
    tab.fit_this_trace()
    assert _marks(app) == ["fit"]
    assert tab.fit_info_label.text().endswith("(not saved)")
    assert np.isnan(folder.data["FT_A"].nparray[1])  # not yet
    assert tab.save_fit_button.isEnabled()
    count = len(_commands(app))
    result = tab.save_this_fit()
    assert result["A"] == pytest.approx(11.0, rel=1e-3)
    assert float(folder.data["FT_A"].nparray[1]) == pytest.approx(result["A"])
    assert "Fit_RecordA1" in folder.data
    assert _commands(app)[count:][-1] == (
        "nm.fit.save_fit(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'], "
        "nm.folders['Demo'].data['RecordA1'])")
    assert not tab.fit_info_label.text().endswith("(not saved)")
    assert not tab.save_fit_button.isEnabled() and tab.clear_fit_button.isEnabled()
    # Stepping away and back: its saved fit
    _step(app, "E2")
    assert _marks(app) == [] and tab.fit_info_label.text() == "RecordA2: not fitted yet"
    _step(app, "E1")
    assert _marks(app) == ["fit"]
    assert tab.clear_this_fit()
    assert tab.fit_info_label.text() == "RecordA1: cleared"
    assert np.isnan(folder.data["FT_A"].nparray[1])


def test_auto_fit_then_save(app):
    tab = app.fit
    _new(app)
    tab.set_config_option("auto_fit", True)
    _step(app, "E2")
    assert _marks(app) == ["fit"]
    assert tab.fit_info_label.text().endswith("(not saved)")
    tab.save_fit_button.click()
    assert float(tab.reviewed().data["FT_A"].nparray[2]) == pytest.approx(12.0, rel=1e-3)
    assert not tab.fit_info_label.text().endswith("(not saved)")



def test_auto_fit_skips_a_cleared_trace(app):
    """Clear leaves the row NaN: Auto fit doesn't fit it again, now or
    when stepping back to it; Fit this trace still can."""
    tab = app.fit
    _new(app)
    tab.set_config_option("auto_fit", True)
    _step(app, "E1")
    tab.save_this_fit()
    assert tab.clear_this_fit()
    assert _marks(app) == [] and tab.fit_info_label.text() == "RecordA1: cleared"
    assert not tab.save_fit_button.isEnabled()
    _step(app, "E2")
    assert _marks(app) == ["fit"]  # not cleared: Auto fit's
    _step(app, "E1")
    assert _marks(app) == [] and tab.fit_info_label.text() == "RecordA1: cleared"
    tab.fit_this_trace()
    assert _marks(app) == ["fit"] and tab.save_fit_button.isEnabled()

def test_fit2_shows_the_rows_not_fitted_yet(app):
    tab, fit2 = app.fit, app.fit.fit2
    _new(app)
    _step(app, "E1")
    tab.fit_this_trace()
    tab.save_this_fit()
    fit2.select_array("FT_A")
    text = fit2.details.toPlainText()
    assert text.endswith("Not fitted yet: RecordA0, RecordA2")
    assert "NaN for" not in text
    fit2.results_combo.setCurrentIndex(fit2.results_combo.findData("epochs"))
    lines = fit2.details.toPlainText().split("\n")
    assert "RecordA0: not fitted yet" in lines
    assert any(line.startswith("RecordA1: A = ") for line in lines)


def test_new_needs_a_function(app):
    tab = app.fit
    tab.function_combo.setCurrentIndex(0)  # Choose…
    _new(app)
    assert "Choose" in tab.status_label.text()
    assert not app.folder.toolfolders or not any(
        n.startswith("Fit_") for n in app.folder.toolfolders)
    assert tab.review_combo.currentData() != tab.NEW  # not left on New…


def test_edit_and_the_subfolder_picker(app):
    tab = app.fit
    tab.run_button.click()  # Fit_Exp_Record_A_All_0
    tab.review_box.setChecked(False)
    _new(app)  # Fit_Exp_Record_A_All_1
    tab.review_box.setChecked(False)
    combo = tab.review_combo
    assert not combo.isEnabled() and tab.reviewed() is None  # Edit off
    assert tab.function_combo.isEnabled()
    tab.review_box.setChecked(True)
    assert combo.isEnabled() and not tab.function_combo.isEnabled()
    combo.setCurrentIndex(combo.findData("Fit_Exp_Record_A_All_0"))
    assert tab.reviewed().name == "Fit_Exp_Record_A_All_0"


def test_edit_with_no_subfolders_leaves_the_function_free(app):
    """Edit on, nothing chosen (only New…): the function can still be
    chosen, for New…."""
    tab = app.fit
    tab.review_box.setChecked(True)
    assert tab.reviewed() is None
    assert tab.function_combo.isEnabled()


def test_auto_advance_after_save(app):
    """Settings › Fit: "Advance to the next trace after Save" (#581)."""
    tab = app.fit
    _new(app)
    tab.save_this_fit()  # off: stays
    assert tab._trace.name == "RecordA0"
    tab.set_config_option("auto_advance", True)
    assert tab.fit_tool.auto_advance and tab.fit_tool.config.auto_advance
    _step(app, "E1")
    tab.fit_this_trace()
    tab.save_fit_button.click()
    assert tab._trace.name == "RecordA2"  # on to the next, as >
    assert tab.fit_info_label.text() == "RecordA2: not fitted yet"
    tab.fit_this_trace()
    tab.save_this_fit()  # the last: nowhere to go
    assert tab._trace.name == "RecordA2"
    folder = tab.reviewed()
    assert not np.isnan(folder.data["FT_A"].nparray).any()  # all three saved
    # A failed Save doesn't advance
    _step(app, "E0")
    tab.xbgn_edit.setText("100")
    tab.xend_edit.setText("200")
    assert tab.save_this_fit() is None
    assert tab._trace.name == "RecordA0"
