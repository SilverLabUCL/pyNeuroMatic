"""Fit1: fitting by hand in a new, empty Fit subfolder (#581)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from PyQt6 import QtCore  # noqa: E402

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
    """Edit on (with no Fit subfolders: its prompt, OK'd, makes one), else
    ⋯ › New Subfolder… (#583)."""
    tab = app.fit
    before = set(app.folder.toolfolders)
    tab.review_box.setChecked(True)
    if set(app.folder.toolfolders) == before:
        assert tab.subfolder_menu_button.isEnabled()
        assert tab.new_subfolder_action.isEnabled()
        tab.new_subfolder_action.trigger()


def test_new_makes_an_empty_subfolder_and_works_on_it(app):
    tab = app.fit
    combo = tab.review_combo
    assert combo.count() == 0  # subfolders only (#583)
    assert tab.review_box.text() == "Edit"
    assert combo.currentIndex() == -1 and combo.placeholderText() == "Subfolder"
    assert tab.review_box.isEnabled()  # no subfolders yet: for New…
    assert not combo.isEnabled()  # Edit off
    assert not tab.subfolder_menu_button.isEnabled()
    count = len(_commands(app))
    _new(app)
    folder = app.folder.toolfolders["Fit_Exp_Record_A_All_0"]
    assert tab.review_box.isChecked() and tab.reviewed() is folder
    assert combo.currentText() == "Fit_Exp_Record_A_All_0"
    assert [combo.itemText(i) for i in range(combo.count())] == [folder.name]
    assert not tab.function_combo.isEnabled()  # its function, locked
    assert tab.fit_trace_button.isEnabled()
    assert _commands(app)[count:] == [
        "nm.fit.new_results(nm.folders['Demo'].dataseries['Record'], "
        "channel='A', epochs='all')"]
    assert tab.status_label.text().startswith("New subfolder Fit_Exp_Record_A_All_0")
    assert tab.fit_info_label.text() == "RecordA0: not fitted"
    assert _marks(app) == []
    assert not tab.save_fit_button.isEnabled() and not tab.clear_fit_button.isEnabled()


def test_step_fit_save_and_clear(app):
    tab = app.fit
    _new(app)
    folder = tab.reviewed()
    _step(app, "E1")
    assert tab.fit_info_label.text() == "RecordA1: not fitted"
    tab.fit_this_trace()
    assert _marks(app) == ["fit"]
    assert tab.fit_info_label.text().endswith("(not saved)")
    assert np.isnan(folder.data["FT_A"].nparray[1])  # not yet
    assert tab.save_fit_button.isEnabled()
    count = len(_commands(app))
    result = tab.save_this_fit()
    assert result["A"] == pytest.approx(11.0, rel=1e-3)
    assert float(folder.data["FT_A"].nparray[1]) == pytest.approx(result["A"])
    assert "Fit_RecordA1" in folder.data  # in the subfolder (the default, #654)
    assert "Fit_RecordA1" not in folder._parent.data
    assert _commands(app)[count:][-1] == (
        "nm.fit.save_fit(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'], "
        "nm.folders['Demo'].data['RecordA1'])")
    assert tab.fit_info_label.text().endswith(" (saved)")
    assert not tab.save_fit_button.isEnabled() and tab.clear_fit_button.isEnabled()
    # Stepping away and back: its saved fit
    _step(app, "E2")
    assert _marks(app) == [] and tab.fit_info_label.text() == "RecordA2: not fitted"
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
    assert tab.fit_info_label.text().endswith(" (saved)")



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
    assert text.endswith("Not fitted: RecordA0, RecordA2")
    assert "NaN for" not in text
    fit2.results_combo.setCurrentIndex(fit2.results_combo.findData("epochs"))
    lines = fit2.details.toPlainText().split("\n")
    assert "RecordA0: not fitted" in lines
    assert any(line.startswith("RecordA1: A = ") for line in lines)


def test_new_needs_a_function(app):
    tab = app.fit
    tab.function_combo.setCurrentIndex(0)  # Choose…
    _new(app)
    assert "Choose" in tab.status_label.text()
    assert not app.folder.toolfolders or not any(
        n.startswith("Fit_") for n in app.folder.toolfolders)
    assert tab.review_combo.count() == 0 and tab.reviewed() is None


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


def test_edit_with_no_subfolders_asks_to_make_one(app):
    """Edit on, no Fit subfolders (#583): asked to make one (OK: made, and
    edited); Cancel: Edit off again."""
    tab = app.fit
    asked = []
    tab._confirm = lambda title, text: asked.append((title, text)) or False
    tab.review_box.setChecked(True)
    assert asked == [("New Subfolder", "No Fit subfolders yet. Make a new one to "
                      "fit by hand?\n\nExp · Record · channel A · All epochs (3 traces)")]
    assert not tab.review_box.isChecked() and not app.folder.toolfolders
    tab._confirm = lambda *_a: True
    tab.review_box.setChecked(True)
    assert tab.reviewed().name == "Fit_Exp_Record_A_All_0"
    tab.review_box.setChecked(False)
    tab.review_box.setChecked(True)  # one now: not asked
    assert len(app.folder.toolfolders) == 1



def test_new_subfolder_asks_first(app):
    """⋯ › New Subfolder…: what it makes, shown to OK (#583); Cancel makes
    nothing."""
    tab = app.fit
    tab.run_button.click()  # Fit_Exp_Record_A_All_0
    tab.review_box.setChecked(True)  # edited (a subfolder: not asked)
    asked = []
    tab._confirm = lambda title, text: asked.append((title, text)) or False
    tab.new_subfolder_action.trigger()
    assert asked == [("New Subfolder", "Make a new Fit subfolder to fit by hand?"
                      "\n\nExp · Record · channel A · All epochs (3 traces)")]
    assert list(app.folder.toolfolders) == ["Fit_Exp_Record_A_All_0"]
    assert tab.reviewed().name == "Fit_Exp_Record_A_All_0"
    tab._confirm = lambda *_a: True
    tab.new_subfolder_action.trigger()
    assert tab.reviewed().name == "Fit_Exp_Record_A_All_1"
    # Not asked when it can't be made: told why
    tab.function_combo.setCurrentIndex(0)  # Choose…
    tab.review_box.setChecked(False)
    tab._confirm = lambda *_a: pytest.fail("asked")
    tab.new_subfolder(ask=True)
    assert tab.status_label.text() == "Warning: Choose a function to fit"

def test_edit_with_no_subfolders_leaves_the_function_free(app):
    """Edit on, no subfolders, no function: not asked, but told how; the
    function can still be chosen, for ⋯ › New Subfolder…; the rest of ⋯
    needs a subfolder."""
    tab = app.fit
    tab.function_combo.setCurrentIndex(0)  # Choose…
    tab._confirm = lambda *_a: pytest.fail("asked")
    tab.review_box.setChecked(True)
    assert tab.review_box.isChecked() and tab.reviewed() is None
    assert tab.status_label.text() == ("No Fit subfolders: choose a function, "
                                       "then ⋯ › New Subfolder…")
    assert tab.function_combo.isEnabled()
    assert tab.subfolder_menu_button.isEnabled() and tab.new_subfolder_action.isEnabled()
    for action in (tab.rename_subfolder_action, tab.copy_subfolder_action,
                   tab.notes_subfolder_action, tab.delete_subfolder_action,
                   tab.fit2_subfolder_action, tab.browse_subfolder_action):
        assert not action.isEnabled()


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
    assert tab.fit_info_label.text() == "RecordA2: not fitted"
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


def _answer(app, asked, new):
    """The strip's prompts (Rename, Copy, Delete Subfolder): the subfolder
    they start on, and *new* (its new name; None: cancelled)."""
    def choose(title, **options):
        asked.append((title, options["current"]))
        return (options["current"], new) if new is not False else None
    app.fit.fit2._folder_actions._choose = choose


def test_the_subfolder_menu(app):
    """Edit's ⋯ (#583): New Subfolder…, and Fit2's subfolder actions, for
    the subfolder edited."""
    tab, fit2 = app.fit, app.fit.fit2
    texts = [a.text() for a in tab.subfolder_menu.actions()]
    assert texts == ["New Subfolder…", "", "Rename…", "Copy…", "Notes…", "Delete…",
                     "", "Show in Fit2", "Show in Browser"]
    _new(app)  # Fit_Exp_Record_A_All_0
    tab.review_box.setChecked(False)  # Run: greyed out while editing (#604)
    tab.run_button.click()  # Fit_Exp_Record_A_All_1
    tab.review_box.setChecked(True)
    combo = tab.review_combo
    combo.setCurrentIndex(combo.findData("Fit_Exp_Record_A_All_0"))
    edited = tab.reviewed()
    for action in (tab.rename_subfolder_action, tab.copy_subfolder_action,
                   tab.notes_subfolder_action, tab.delete_subfolder_action,
                   tab.fit2_subfolder_action, tab.browse_subfolder_action):
        assert action.isEnabled()
    fit2.refresh(select="Fit_Exp_Record_A_All_1")  # Fit2 on another
    asked = []

    # Rename…: still edited, by its new name; Fit2 stays on its own
    _answer(app, asked, "Fit_Control")
    tab.rename_subfolder_action.trigger()
    assert asked[-1] == ("Rename Subfolder", "Fit_Exp_Record_A_All_0")
    assert tab.reviewed() is edited and edited.name == "Fit_Control"
    assert combo.currentText() == "Fit_Control" and tab.review_box.isChecked()
    assert fit2.toolfolder().name == "Fit_Exp_Record_A_All_1"

    # Copy…: the original still edited
    _answer(app, asked, "Fit_Control_copy")
    tab.copy_subfolder_action.trigger()
    assert asked[-1] == ("Copy Subfolder", "Fit_Control")
    assert "Fit_Control_copy" in app.folder.toolfolders
    assert tab.reviewed() is edited
    assert fit2.toolfolder().name == "Fit_Exp_Record_A_All_1"

    # Notes…, Show in Browser, Show in Fit2
    opened = []
    fit2._open_notes = lambda notes, owner, choices=None: opened.append(choices.current)
    tab.notes_subfolder_action.trigger()
    assert opened == ["Fit_Control"]
    shown = []
    fit2._folder_actions.browse_requested.connect(shown.append)
    tab.browse_subfolder_action.trigger()
    assert shown == [edited]
    tab.fit2_subfolder_action.trigger()
    assert fit2.toolfolder() is edited and tab.mode_tabs.currentWidget() is fit2
    tab.mode_tabs.setCurrentWidget(tab.fit1_page)

    # Delete… cancelled: still edited; deleted: Edit off (the picker, on
    # the newest again, for Edit)
    _answer(app, asked, False)
    tab.delete_subfolder_action.trigger()
    assert tab.reviewed() is edited
    _answer(app, asked, None)
    tab.delete_subfolder_action.trigger()
    assert asked[-1] == ("Delete Subfolder", "Fit_Control")
    assert "Fit_Control" not in app.folder.toolfolders
    assert not tab.review_box.isChecked() and tab.reviewed() is None
    assert combo.currentText() == "Fit_Control_copy"
    assert not combo.isEnabled() and not tab.subfolder_menu_button.isEnabled()
    assert tab.function_combo.isEnabled()


def test_a_subfolder_deleted_elsewhere_turns_edit_off(app):
    """Fit2's Delete… of the subfolder edited: Edit off, not another's fits
    edited instead (#583)."""
    tab = app.fit
    tab.run_button.click()  # Fit_Exp_Record_A_All_0
    _new(app)  # Fit_Exp_Record_A_All_1, edited
    fit2 = tab.fit2
    fit2.refresh(select="Fit_Exp_Record_A_All_1")
    fit2._folder_actions._choose = lambda title, **options: (options["current"], None)
    fit2.delete_folder_action.trigger()
    tab.refresh()
    assert not tab.review_box.isChecked() and tab.reviewed() is None


def test_fit1_and_fit2_subfolder_lists_match_in_width(app):
    """Fit1's Subfolder list is as wide as Fit2's (#583): an example name's
    width with none, then the longest name's."""
    tab = app.fit
    assert tab.review_combo.width() == tab.fit2.folder_combo.width()
    _new(app)
    tab.fit2._folder_actions._choose = (
        lambda title, **options: (options["current"], "Fit_A_much_longer_name_than_before"))
    tab.rename_subfolder_action.trigger()
    assert tab.review_combo.width() == tab.fit2.folder_combo.width()
    assert tab.review_combo.width() > tab.review_combo.fontMetrics().horizontalAdvance(
        "Fit_Exp_Record_A_All_0")


def test_fit1_steps_as_the_plot_does(app):
    """Fit1's < > (#587): step the Plot's trace, greyed out at the first and
    last as the Plot's, with Edit on or off; with the Plot's icons."""
    tab, plot = app.fit, app.plot_widget
    previous, next_ = tab.previous_trace_button, tab.next_trace_button
    assert previous.toolTip() == "Previous trace" and next_.toolTip() == "Next trace"
    assert not previous.icon().isNull() and not next_.icon().isNull()
    assert tab._trace.name == "RecordA0"
    assert not previous.isEnabled() and next_.isEnabled()  # the first
    next_.click()
    assert tab._trace.name == "RecordA1"
    assert previous.isEnabled() and next_.isEnabled()
    assert previous.isEnabled() == plot.trace_previous_button.isEnabled()
    next_.click()
    assert tab._trace.name == "RecordA2"
    assert previous.isEnabled() and not next_.isEnabled()  # the last
    next_.click()  # nowhere to go
    assert tab._trace.name == "RecordA2"
    _new(app)  # Edit on: the same
    previous.click()
    assert tab._trace.name == "RecordA1"
    assert tab.fit_info_label.text() == "RecordA1: not fitted"


def test_edit_keeps_the_function_chosen(app):
    """Edit on with another function chosen than the subfolder's: its
    newest subfolder with that function, else asked to make one (Cancel:
    Edit off, the function kept)."""
    tab = app.fit
    _new(app)  # Fit_Exp_Record_A_All_0
    tab.review_box.setChecked(False)
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("line"))
    asked = []
    tab._confirm = lambda title, text: asked.append(text) or False
    tab.review_box.setChecked(True)  # Cancel
    assert asked == ["No Line Fit subfolder for this selection yet. Make a new one "
                     "to fit by hand?\n\nLine · Record · channel A · All epochs (3 traces)"]
    assert not tab.review_box.isChecked() and tab.func_name() == "line"
    tab._confirm = lambda *_a: True
    tab.review_box.setChecked(True)  # OK
    assert tab.reviewed().name == "Fit_Line_Record_A_All_0"
    assert tab.func_name() == "line" and not tab.function_combo.isEnabled()
    # Back to Exp: its subfolder, not asked
    tab.review_box.setChecked(False)
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("exp"))
    tab._confirm = lambda *_a: pytest.fail("asked")
    tab.review_box.setChecked(True)
    assert tab.reviewed().name == "Fit_Exp_Record_A_All_0" and tab.func_name() == "exp"
    # Line again: its subfolder
    tab.review_box.setChecked(False)
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("line"))
    tab.review_box.setChecked(True)
    assert tab.reviewed().name == "Fit_Line_Record_A_All_0"


def test_run_or_manual_beside_the_subfolder(app):
    """Beside ⋯: how the subfolder in the dropdown was made, Run or Manual;
    each item's tooltip says so too."""
    tab = app.fit
    combo, label = tab.review_combo, tab.subfolder_kind_label
    assert label.text() == ""  # none yet
    tab.run_button.click()  # Fit_Exp_Record_A_All_0
    assert label.text() == "Run"
    _new(app)  # Fit_Exp_Record_A_All_1
    assert label.text() == "Manual"
    assert label.toolTip() == "Made by New Subfolder…, to fit by hand"
    tips = [combo.itemData(i, QtCore.Qt.ItemDataRole.ToolTipRole)
            for i in range(combo.count())]
    assert tips == ["Made by Run", "Made by New Subfolder…, to fit by hand"]
    combo.setCurrentIndex(0)
    assert label.text() == "Run"
    tab.review_box.setChecked(False)  # still said, greyed with the dropdown
    assert label.text() == "Run"
    # Fit2's Folder too
    fit2 = tab.fit2
    fit2.refresh(select="Fit_Exp_Record_A_All_1")
    assert fit2.folder_kind_label.text() == "Manual"
    fit2.refresh(select="Fit_Exp_Record_A_All_0")
    assert fit2.folder_kind_label.text() == "Run"
    assert fit2.folder_kind_label.toolTip() == "Made by Run"
    tips = [fit2.folder_combo.itemData(i, QtCore.Qt.ItemDataRole.ToolTipRole)
            for i in range(fit2.folder_combo.count())]
    assert tips == ["Made by Run", "Made by New Subfolder…, to fit by hand"]


def test_switching_function_and_channel(qtbot):
    """A saved Boltzmann fit shown, then Line: its new subfolder is made
    (not stopped by the Boltzmann fit read as Line's); on channel B, Edit
    edits channel B's subfolders, not A's."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=3, n_points=200)
    for channel in "AB":
        for number, data in enumerate(series.channels[channel].data):
            data.nparray = (10.0 + number) / (1 + np.exp((20 - X) / 3)) - 70.0
            data.xscale.delta = 0.25
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Fit")
    window.selection_model.update(epoch_set="All")
    tab = window.tool_tabs["Fit"]
    tab._confirm = lambda *_a: True

    def edit(channel, func):
        window.selection_model.update(channel=series.channels[channel])
        tab.review_box.setChecked(False)
        tab.function_combo.setCurrentIndex(tab.function_combo.findData(func))
        tab.review_box.setChecked(True)
        return tab.reviewed().name

    assert edit("A", "boltzmann") == "Fit_Boltz_Record_A_All_0"
    tab.fit_this_trace()
    tab.save_this_fit()  # a saved Boltzmann fit shown
    assert edit("A", "line") == "Fit_Line_Record_A_All_0"
    assert edit("B", "boltzmann") == "Fit_Boltz_Record_B_All_0"  # not A's
    assert edit("B", "line") == "Fit_Line_Record_B_All_0"
    assert edit("A", "boltzmann") == "Fit_Boltz_Record_A_All_0"  # A's again
    assert list(folder.toolfolders) == ["Fit_Boltz_Record_A_All_0", "Fit_Line_Record_A_All_0",
                                        "Fit_Boltz_Record_B_All_0", "Fit_Line_Record_B_All_0"]


def test_residuals_above_the_trace(app):
    """The fit's residuals in a pane above the trace (#589), off by default:
    on, the pane stays put (empty with no fit); Fit this trace's, a saved
    fit's (Save); x linked; Fit1's Residuals checkbox sets it; another tool: none."""
    tab, plot = app.fit, app.plot_widget
    pane, overlay = plot.residuals_widget, plot.mark_overlay
    assert tab.fit_tool.plot_residuals is False and not tab.residuals_box.isChecked()
    tab.fit_this_trace()
    assert pane.isHidden() and overlay.residuals == []  # off
    tab.residuals_box.click()  # on
    assert tab.fit_tool.plot_residuals is True and tab.fit_tool.config.plot_residuals is True
    assert not pane.isHidden()
    assert [m.label for m in overlay.residuals] == ["residuals"]
    assert _marks(app) == ["fit"]  # the trace's marks as before
    res = overlay.residuals[0]
    assert len(res.x) == 200 and max(abs(v) for v in res.y) < 1e-6  # an exact fit
    assert pane.getViewBox().linkedView(0) is plot.plot_widget.getViewBox()
    # A saved fit's, from its values (no Res_ arrays)
    _new(app)
    tab.fit_this_trace()
    tab.save_this_fit()
    assert overlay.residuals and len(overlay.residuals[0].x) == 200
    # Not fitted: the pane stays, empty
    _step(app, "E1")
    assert not pane.isHidden() and overlay.residuals == []
    _step(app, "E0")
    assert not pane.isHidden() and overlay.residuals
    # Off: hidden
    tab.set_config_option("plot_residuals", False)
    assert not tab.residuals_box.isChecked() and pane.isHidden()
    assert _marks(app) == ["fit"]
    tab.set_config_option("plot_residuals", True)
    # Another tool: hidden
    app.tool_rail.select_tool("Main")
    assert pane.isHidden()
    app.tool_rail.select_tool("Fit")
    assert not pane.isHidden()
