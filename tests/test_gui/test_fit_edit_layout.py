"""Fit1's Edit mode, as Spike1's (#604): the parameter table at the bottom,
saved fits green and unsaved red, Run greyed out while editing."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.fit2_view import CURVES, FIT_COLOR  # noqa: E402
from pyneuromatic.gui.plot_marks import SAVED_COLOR, UNSAVED_COLOR  # noqa: E402
from pyneuromatic.gui.spike_tab import SpikeToolTab  # noqa: E402

pytestmark = pytest.mark.gui

X = np.arange(200) * 0.25  # ms


@pytest.fixture
def app(qtbot):
    """Series Record (channel A x 3 epochs, A·exp(−x/5) − 70) fitted with Exp
    by Run (x 1 to 40), residuals saved and plotted."""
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
    tab.set_config_option("plot_residuals", True)
    tab.xbgn_edit.setText("1")
    tab.xend_edit.setText("40")
    tab.run_button.click()
    assert tab.status_label.text() == "Complete"
    tab._confirm = lambda *_a: True  # Clear's question: OK
    tab.mode_tabs.setCurrentWidget(tab.fit1_page)
    window.fit, window.manager, window.folder, window.series = tab, manager, folder, series
    return window


def _colors(tab):
    """The fit's marks: {label: colour}."""
    return {m.label: m.color for m in tab.plot_marks(tab._trace)}


def test_the_table_is_at_the_bottom(app):
    """As Spike1's Results box: below Edit's rows and the info line,
    taking the rest of the height; only the Output prefix row (#638),
    as Main1's above Run, below it."""
    tab = app.fit
    layout = tab.fit1_page.layout()
    widgets = [layout.itemAt(i).widget() for i in range(layout.count())]
    assert widgets[-2:] == [tab.param_table, tab.output_row]
    assert layout.stretch(layout.count() - 2) == 1
    order = [i for i, w in enumerate(widgets) if w is tab.fit_info_label]
    assert order and order[0] < len(widgets) - 1  # the info line above it


def test_one_colour_scheme_with_spike1():
    assert (SpikeToolTab.SAVED_COLOR, SpikeToolTab.MARK_COLOR) == (SAVED_COLOR, UNSAVED_COLOR)


def test_fit2_curves_green(app):
    """Fit2 shows saved fits: green, as Fit1's with Edit on."""
    tab = app.fit
    tab.mode_tabs.setCurrentWidget(tab.fit2)
    tab.fit2.select_array(CURVES)
    _selected, options = tab.fit2.selected_curves()
    assert FIT_COLOR == options.color == SAVED_COLOR


def test_saved_fits_green_unsaved_red(app):
    tab = app.fit
    # Edit off: red, as Spike1's crossings, the run's fit too
    assert _colors(tab) == {"fit": UNSAVED_COLOR, "residuals": UNSAVED_COLOR}
    assert "saved" not in tab.fit_info_label.text()
    tab.fit_this_trace()
    assert _colors(tab) == {"fit": UNSAVED_COLOR, "residuals": UNSAVED_COLOR}
    # Edit on: the subfolder's (green), its residuals too; Fit this
    # trace's (red) until Save
    tab.review("Fit_Exp_Record_A_All_0")
    assert _colors(tab) == {"fit": SAVED_COLOR, "residuals": SAVED_COLOR}
    assert "(saved)" in tab.fit_info_label.text()
    tab.fit_this_trace()
    assert _colors(tab)["fit"] == UNSAVED_COLOR
    assert "(not saved)" in tab.fit_info_label.text()
    tab.save_this_fit()
    assert _colors(tab)["fit"] == SAVED_COLOR
    assert "(saved)" in tab.fit_info_label.text()


def test_plot_guess_red(app):
    tab = app.fit
    tab.review("Fit_Exp_Record_A_All_0")
    assert tab.plot_guess()
    assert _colors(tab) == {"guess": UNSAVED_COLOR}


def test_run_greyed_out_while_editing(app):
    """As Spike1's: Run acts on the strip's selection (a new subfolder, or
    with Overwrite results the …_0 one, maybe the one edited)."""
    tab = app.fit
    assert tab.run_button.isEnabled()
    tab.review_box.setChecked(True)
    assert not tab.run_button.isEnabled()
    assert tab.run_button.toolTip() == "Turn Edit off to Run"
    assert "QPushButton:disabled" in tab.run_button.styleSheet()  # grey, not green
    n = len(app.folder.toolfolders)
    tab._on_run_clicked()  # e.g. called directly: refused, nothing made
    assert len(app.folder.toolfolders) == n
    tab.review_box.setChecked(False)
    assert tab.run_button.isEnabled() and tab.run_button.toolTip() == tab.RUN_TIP
    tab.run_button.click()
    assert len(app.folder.toolfolders) == n + 1


def test_compact_so_the_table_shows_more_rows(app):
    """Fit1's rows close together, and the trace's info line hidden while
    there's no fit to describe: the parameter table gets the height."""
    tab = app.fit
    page = tab.fit1_page
    assert page.layout().spacing() == 3
    rows = tab.param_table.verticalHeader()
    assert rows.defaultSectionSize() < 30  # was the style's 30
    tab._set_fit_info("")
    assert not tab.fit_info_label.isVisibleTo(page)
    tab._set_fit_info("RecordA0: R² = 1, 200 points")
    assert tab.fit_info_label.isVisibleTo(page)
