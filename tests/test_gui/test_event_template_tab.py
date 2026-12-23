"""Event1's Template (#673, step 6b): Algorithm › Template, its value the
criterion threshold; the Template row and its ⋯ (Make from function...,
Use data array..., Show template); settings kept; EV_template in Event2."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core import nm_math  # noqa: E402
from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.event_template_dialogs import (  # noqa: E402
    TemplateDataDialog, TemplateFunctionDialog)

pytestmark = pytest.mark.gui

DX = 0.1  # ms
EVENTS = {0: (30, 90, 150), 1: (60,)}


def _series(folder):
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=2000,
                                   dx=DX, x_units="ms")
    x = np.arange(2000) * DX
    rng = np.random.default_rng(0)
    for number, data in enumerate(series.channels["A"].data):
        y = rng.normal(0, 0.2, 2000)
        for t0 in EVENTS[number]:
            t = x - t0
            y += np.where(t > 0, -20 * (np.exp(-t / 5) - np.exp(-t / 0.5)), 0)
        data.nparray = y
        data.yscale.units = "pA"
    return series


def _window(manager, qtbot):
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Event")
    return window, window.tool_tabs["Event"]


@pytest.fixture
def app(qtbot):
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = _series(folder)
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window, tab = _window(manager, qtbot)
    tab.polarity_combo.setCurrentIndex(tab.polarity_combo.findData("negative"))
    window.event, window.manager = tab, manager
    manager.command_history.clear()
    return window


def _commands(app):
    return [e["command"] for e in app.manager.command_history.buffer]


def _choose_template(tab):
    tab.algorithm_combo.setCurrentIndex(tab.algorithm_combo.findData("template"))


def test_algorithm_template(app):
    tab = app.event
    assert not tab.template_row.isVisibleTo(tab)  # Threshold: hidden
    _choose_template(tab)
    assert app.manager.event.algorithm == "template"
    assert "nm.event.algorithm = 'template'" in _commands(app)
    assert tab.template_row.isVisibleTo(tab)
    assert tab.value_edit.text() == "4"  # the criterion threshold
    assert "criterion" in tab.value_edit.toolTip()
    # The baseline and the onset search aren't used (the onset limit is)
    assert not tab.baseline_avg_edit.isEnabled() and not tab.onset_box.isEnabled()
    assert not tab.onset_avg_edit.isEnabled() and tab.onset_limit_edit.isEnabled()
    assert tab.peak_box.isEnabled()
    tab.value_edit.setText("3.5")
    tab.value_edit.editingFinished.emit()
    assert app.manager.event.criterion_threshold == 3.5
    tab.value_edit.setText("0")
    tab.value_edit.editingFinished.emit()
    assert app.manager.event.criterion_threshold == 3.5  # not > 0: kept


def test_template_row_text(app):
    tab = app.event
    _choose_template(tab)
    assert tab.template_label.text() == "2-exp: τ1 2, τ2 3, duration 8; baseline 4"
    app.manager.event.set_template_function("alpha", tau1=0.5, tau2=0.0, baseline=1.0,
                                            duration=6.0)
    tab.refresh()
    assert tab.template_label.text() == "alpha: τ1 0.5, duration 6; baseline 1"


def test_make_from_function(app):
    tab = app.event
    _choose_template(tab)
    tab._ask_template_function = lambda: {"function": "2-exp", "tau1": 0.5, "tau2": 5.0,
                                          "baseline": 2.0, "duration": 20.0}
    assert tab.make_template_function()
    assert _commands(app)[-1] == ("nm.event.set_template_function('2-exp', tau1=0.5, "
                                  "tau2=5.0, baseline=2.0, duration=20.0)")
    assert tab.template_label.text() == "2-exp: τ1 0.5, τ2 5, duration 20; baseline 2"
    tab._ask_template_function = lambda: None  # cancelled
    assert not tab.make_template_function()


def test_function_dialog(qtbot):
    dialog = TemplateFunctionDialog({"function": "alpha", "tau1": 1.0, "tau2": 3.0,
                                     "baseline": 4.0, "duration": 8.0}, "ms")
    qtbot.addWidget(dialog)
    assert not dialog.edits["tau2"].isEnabled()  # alpha
    assert dialog.kwargs() == {"function": "alpha", "tau1": 1.0, "tau2": 3.0,
                               "baseline": 4.0, "duration": 8.0}
    dialog.edits["duration"].setText("0")
    with pytest.raises(ValueError):
        dialog.kwargs()
    dialog.function_combo.setCurrentIndex(dialog.function_combo.findData("2-exp"))
    assert dialog.edits["tau2"].isEnabled()


def _average(folder, delta=DX, start=-2.0, name="Avg_EVT_A"):
    shape = -nm_math.template_function("2-exp", 0.5, 5.0, 2.0, 20.0, delta)
    return folder.data.new(name, nparray=shape * 20.0,
                           xscale={"start": start, "delta": delta, "units": "ms"})


def test_use_data_array(app):
    tab = app.event
    _choose_template(tab)
    folder = app.manager.folders["Demo"]
    avg = _average(folder)
    _average(folder, delta=0.05, name="Other")  # another sample interval: not listed
    assert tab.template_arrays()[-1] is avg
    assert all(d.name != "Other" for d in tab.template_arrays())
    tab._ask_template_data = lambda: {"data": avg, "baseline": 2.0}
    assert tab.use_template_data()
    assert _commands(app)[-2:] == [
        "nm.event.template_data = nm.folders['Demo'].data['Avg_EVT_A']",
        "nm.event.template_baseline = 2.0"]
    assert tab.template_label.text() == "Avg_EVT_A; baseline 2"
    assert app.manager.event.template_source == "data"


def test_data_dialog_suggests_the_baseline(app, qtbot):
    folder = app.manager.folders["Demo"]
    avg = _average(folder, start=-1.5)
    plain = folder.data.new("Plain", nparray=np.ones(50),
                            xscale={"start": 0.0, "delta": DX, "units": "ms"})
    dialog = TemplateDataDialog([plain, avg], None, 4.0, "ms")
    qtbot.addWidget(dialog)
    assert dialog.baseline_edit.text() == "4"  # Plain starts at 0: as it was
    dialog.array_combo.setCurrentIndex(1)
    assert dialog.baseline_edit.text() == "1.5"  # its x from -1.5: Waveforms' Before
    assert dialog.kwargs() == {"data": avg, "baseline": 1.5}
    assert "220 points" in dialog.note.text()
    dialog.baseline_edit.setText("100")
    with pytest.raises(ValueError):
        dialog.kwargs()  # longer than the array


def test_show_template(app):
    tab = app.event
    _choose_template(tab)
    assert tab.show_template()
    title = tab.plot_view.plot_widget.getPlotItem().titleLabel.text
    assert "Event template" in title
    items = tab.plot_view.plot_widget.getPlotItem().listDataItems()
    x, y = items[0].getData()
    assert y.max() == pytest.approx(1.0) and x[0] == pytest.approx(-4.0)  # its baseline


def test_detect_with_template(app):
    tab = app.event
    _choose_template(tab)
    tab._ask_template_function = lambda: {"function": "2-exp", "tau1": 0.5, "tau2": 5.0,
                                          "baseline": 2.0, "duration": 20.0}
    tab.make_template_function()
    tab.find_next()
    assert tab._shown is not None and tab._shown["onset"] == pytest.approx(30.0, abs=0.15)


def test_template_kept_between_sessions(qtbot, tmp_path):
    def window():
        manager = NMManager(quiet=True)
        manager.settings.load_user(tmp_path / "settings.toml")
        folder = manager.folders.new("Demo", select=False) if "Demo" not in \
            manager.folders else manager.folders["Demo"]
        if "Record" not in folder.dataseries:
            _series(folder)
        _average(folder)
        manager.select_keys = {"folder": "Demo", "dataseries": "Record", "channel": "A",
                               "epoch": "E0"}
        return _window(manager, qtbot)

    first, tab = window()
    _choose_template(tab)
    tab.value_edit.setText("3")
    tab.value_edit.editingFinished.emit()
    folder = first._manager.folders["Demo"]
    tab._ask_template_data = lambda: {"data": folder.data["Avg_EVT_A"], "baseline": 2.0}
    tab.use_template_data()
    second, tab2 = window()
    tool = tab2.event_tool
    assert tool.algorithm == "template" and tool.criterion_threshold == 3.0
    # The array is in the new session's folder: used (by its reference)
    assert tool.template_source == "data" and tool.template_data.name == "Avg_EVT_A"
    assert tool.template_baseline == 2.0
    assert tab2.template_label.text() == "Avg_EVT_A; baseline 2"


def test_event2_lists_and_plots_ev_template(app):
    tab = app.event
    _choose_template(tab)
    tab._ask_template_function = lambda: {"function": "2-exp", "tau1": 0.5, "tau2": 5.0,
                                          "baseline": 2.0, "duration": 20.0}
    tab.make_template_function()
    tab._execute()
    panel = tab.event2
    panel.show_toolfolder(app.manager.event.toolfolder)
    # Listed right after EV_rate, in the EV_ group
    group = panel._array_groups()[0]
    assert group[group.index("EV_rate") + 1] == "EV_template"
    panel.select_array("EV_template")
    assert panel.table_key("EV_template") == "template"
    assert panel.tables.columns == ["EV_template"]
    title, y, x, xlabel, ylabel, style = panel.selected_plot()
    assert style == "line" and y.max() == pytest.approx(1.0)
    assert x[1] - x[0] == pytest.approx(DX) and xlabel == "Time (ms)"
    assert not panel.histogram_action.isEnabled()


def _labelled(tab, label):
    """The trace's marks *label* (not the criterion pane's, 6c)."""
    return [m for m in tab.plot_marks(tab._trace) if m.label == label and not m.pane]


def test_marks_at_the_onset(app):
    # Template (#673): each event's mark at its onset (the end of the
    # template's baseline where it fits), not its crossing (the criterion's,
    # a baseline earlier)
    tab = app.event
    _choose_template(tab)
    tab._ask_template_function = lambda: {"function": "2-exp", "tau1": 0.5, "tau2": 5.0,
                                          "baseline": 2.0, "duration": 20.0}
    tab.make_template_function()
    tab.find_next()
    shown = tab._shown
    assert shown["x"] < shown["onset"] - 1.0  # the crossing: before the event
    (mark,) = _labelled(tab, "event onset")
    assert list(mark.x) == [shown["onset"]] and list(mark.y) == [shown["onset_y"]]
    assert _labelled(tab, "event crossing") == []  # (its baseline: before the onset)
    assert "at 30" in tab.info_text()
    # The peak limit from the onset; no onset limit
    (limit,) = _labelled(tab, "peak limit")
    assert limit.x[0] == pytest.approx(shown["onset"] + app.manager.event.peak_limit)
    assert _labelled(tab, "onset limit") == []
    # A run's events (green): at their onsets; one clicked is shown
    tab._execute()
    tab._shown = None
    (saved,) = _labelled(tab, "events saved")
    np.testing.assert_allclose(saved.x, [30.0, 90.0, 150.0], atol=0.15)
    tab.mark_clicked("saved", [saved.x[1]], False)
    assert tab._shown["onset"] == saved.x[1]


def test_marks_at_the_crossing_for_threshold(app):
    tab = app.event
    tab.value_edit.setText("5")
    tab.value_edit.editingFinished.emit()
    tab.find_next()
    (mark,) = _labelled(tab, "event crossing")
    assert list(mark.x) == [tab._shown["x"]]


# --- 6c: the criterion, in a pane above the trace ------------------------------------

def _use_function(tab):
    _choose_template(tab)
    tab._ask_template_function = lambda: {"function": "2-exp", "tau1": 0.5, "tau2": 5.0,
                                          "baseline": 2.0, "duration": 20.0}
    tab.make_template_function()


def _pane(app, label):
    return [m for m in app.plot_widget.mark_overlay.residuals if m.label == label]


def test_criterion_pane(app):
    tab, plot = app.event, app.plot_widget
    pane = plot.residuals_widget
    assert not tab.residuals_pane() and pane.isHidden()  # Threshold: none
    _use_function(tab)
    assert tab.residuals_pane() and not pane.isHidden()
    assert pane.getPlotItem().getAxis("left").labelText == "Criterion"
    assert pane.getViewBox().linkedView(0) is plot.plot_widget.getViewBox()  # x linked
    (criterion,) = _pane(app, "criterion")
    data = tab._trace
    expected = app.manager.event._get_match_criterion(data)
    n_template = len(app.manager.event.template_for(data))
    y = np.asarray(criterion.y)
    assert len(y) == len(data.nparray)
    np.testing.assert_allclose(y[:len(y) - n_template + 1],
                               expected[:len(y) - n_template + 1])
    assert np.isnan(y[len(y) - n_template + 1:]).all()  # the template past the end
    # The criterion threshold: a level in the pane (blue, draggable, as
    # Level's), at -4 for negative events; the criterion black
    assert criterion.color == "#000000"
    (level,) = tab.plot_levels(data)
    assert level.pane and level.y == -4.0 and level.color == tab.LEVEL_COLOR
    line = plot.level_overlay.lines["criterion"]
    assert line.getViewBox() is pane.getViewBox() and line.movable
    assert _pane(app, "criterion threshold") == []  # (not a mark)
    # Its y range: the criterion's bulk, with the threshold and 0
    low, high = tab.pane_yrange()
    assert low < -4.0 and high > 0.0
    # The event shown: its crossing on the criterion's threshold
    tab.find_next()
    (crossing,) = _pane(app, "event crossing")
    assert crossing.x == [tab._shown["x"]] and crossing.y == [-4.0]
    # The pane redrawn (Find next): the level's line stays in it
    assert plot.level_overlay.lines["criterion"].scene() is not None
    # Dragged: the criterion threshold follows (its size), saved when released
    tab.set_plot_level("criterion", -3.0, False)
    assert tab.value_edit.text() == "3" and app.manager.event.criterion_threshold == 4.0
    tab.set_plot_level("criterion", -3.0, True)
    assert app.manager.event.criterion_threshold == 3.0
    assert "nm.event.criterion_threshold = 3.0" in _commands(app)
    assert plot.level_overlay.lines["criterion"].value() == -3.0
    tab.set_plot_level("criterion", 0.0, True)  # not more than 0: ignored
    assert app.manager.event.criterion_threshold == 3.0
    # Back to Threshold: the pane goes
    tab.algorithm_combo.setCurrentIndex(tab.algorithm_combo.findData("threshold"))
    assert pane.isHidden() and plot.mark_overlay.residuals == []


def test_crossings_of_a_run(app):
    tab = app.event
    _use_function(tab)
    tab._execute()
    tab._shown = None
    tab.refresh()
    (saved,) = _pane(app, "crossings saved")
    events = [e for e in app.manager.event.table(app.manager.event.toolfolder)
              if e["epoch"] == 0]
    assert saved.x == [e["x"] for e in events] and saved.filled
    assert set(saved.y) == {-4.0}


def test_edit_with_template(app):
    # Find next, Save, Reject and Delete, as for Threshold
    tab, tool = app.event, app.manager.event
    _use_function(tab)
    tab._confirm = lambda *_a: True  # New Subfolder…: OK
    for key in ("find_next_after_saving", "find_next_after_deleting"):
        tab.set_config_option(key, False)
    tab.review_box.setChecked(True)  # New Subfolder… (an empty one)
    tf = tab.reviewed()
    event = tab.find_next()
    tab.save_button.click()
    assert [round(e["onset"], 1) for e in tool.table(tf)] == [30.0]
    assert tab.shown_event()["saved"]
    (crossing,) = _pane(app, "event crossing")
    assert crossing.filled and crossing.x == [event["x"]]
    tab.find_next()  # the next: 90
    assert tab._shown["onset"] == pytest.approx(90.0, abs=0.15)
    tab.reject_button.click()
    assert [round(e["onset"], 1) for e in tool.table(tf, True)] == [90.0]
    tab.delete_button.click()
    assert tool.table(tf, True) == []


def test_baseline_drawn_before_the_onset(app):
    # Template (#673): the event shown's baseline over the template's
    # baseline, just before its onset, as Threshold's baseline line
    tab = app.event
    _use_function(tab)  # baseline 2
    tab.find_next()
    shown = tab._shown
    (line,) = _labelled(tab, "event baseline")
    assert line.x == pytest.approx([shown["onset"] - 2.0, shown["onset"]])
    assert line.y == [shown["base"], shown["base"]]
    assert abs(shown["base"]) < 0.5  # the noise's mean, before the event
    assert _labelled(tab, "event threshold") == []  # its threshold: the criterion's
