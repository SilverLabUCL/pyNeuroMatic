"""Event1: the Event tool's detection tab (#659): its settings, Find next,
< > and |< >|, the search time, the Plot (view, marks, guides), Run, and
Settings › Event."""

import math

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from PyQt6 import QtCore  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.core.nm_settings import NMSettings  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.event_tab import EventToolTab  # noqa: E402
from pyneuromatic.gui.settings_dialog import SettingsDialog  # noqa: E402

pytestmark = pytest.mark.gui

# Each epoch: 2000 points, x = 0..199.9 ms; negative events (-14 pA) at
EVENTS = {0: (30, 90, 150), 1: (60,), 2: (), 3: (120,)}


def _series(folder, n_epochs=4):
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=n_epochs, n_points=2000)
    x = np.arange(2000) * 0.1
    rng = np.random.default_rng(0)
    for number, data in enumerate(series.channels["A"].data):
        y = rng.normal(0, 0.2, 2000)
        for t0 in EVENTS[number]:
            t = x - t0
            y += np.where(t > 0, -20 * (np.exp(-t / 5) - np.exp(-t / 0.5)), 0)
        data.nparray = y
        data.xscale.delta = 0.1
        data.xscale.units = "ms"
        data.yscale.units = "pA"
    return series


@pytest.fixture
def app(qtbot):
    """Series Record: channel A x 4 epochs; Event chosen: negative, threshold 5."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = _series(folder)
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Event")
    tab = window.tool_tabs["Event"]
    tab.polarity_combo.setCurrentIndex(tab.polarity_combo.findData("negative"))
    _type(tab.value_edit, "5")
    window.event = tab
    window.manager = manager
    manager.command_history.clear()
    return window


def _type(edit, text):
    edit.setText(text)
    edit.editingFinished.emit()


def _commands(app):
    return [e["command"] for e in app.manager.command_history.buffer]


def _epoch(app):
    return app.plot_widget.shown_trace.name  # the trace shown


def _marks(app, label):
    return [m for m in app.plot_widget.mark_overlay.marks if m.label == label]


def test_the_tool_rail_and_settings_pages(app):
    assert app.tool_rail.tool_names() == ["Home", "Main", "Stats", "Fit", "Spike", "Event"]
    assert isinstance(app.tool_tabs["Event"], EventToolTab)
    assert "Event" in app.settings_dialog().page_titles()
    assert app.event.mode_tabs.tabText(0) == "Event1"


def test_each_setting_is_one_command(app):
    tab = app.event
    _type(tab.baseline_avg_edit, "3")
    tab.algorithm_combo.setCurrentIndex(tab.algorithm_combo.findData("level"))
    _type(tab.value_edit, "-6")
    tab.onset_box.setChecked(False)
    _type(tab.peak_limit_edit, "4")
    _type(tab.xbgn_edit, "10")
    commands = _commands(app)
    assert commands[2].startswith("nm.event.level = ")  # suggested (#659)
    del commands[2]
    assert commands == [
        "nm.event.baseline_avg = 3.0", "nm.event.algorithm = 'level'",
        "nm.event.level = -6.0", "nm.event.onset_search = False",
        "nm.event.peak_limit = 4.0", "nm.event.xbgn = 10.0"]
    assert not tab.baseline_avg_edit.isEnabled()  # Level: no baseline
    assert not tab.onset_avg_edit.isEnabled()
    # A script's change is shown again
    app.manager.event.algorithm = "threshold"
    app.manager.event.threshold = 7.5
    tab.refresh()
    assert tab.algorithm_combo.currentData() == "threshold"
    assert tab.value_edit.text() == "7.5"


def test_a_value_not_valid(app):
    tab = app.event
    _type(tab.value_edit, "-1")
    assert tab.warnings[-1] == "Threshold must be at least 0"
    assert app.manager.event.threshold == 5.0
    assert _commands(app) == []


def test_find_next_in_order_and_the_search_time(app):
    tab = app.event
    assert tab.search_edit.text() == "0"  # X begin: the trace's start
    seen = []
    for _ in range(3):
        event = tab.find_next()
        seen.append(round(event["x"], 1))
        # From its peak, plus the skip (#674, as iNM)
        assert tab.search_start() == pytest.approx(event["peak"] + 5 * 0.1)
    assert seen == [30.2, 90.2, 150.2]
    # The peak's y (no amplitude, #668)
    assert tab.info_label.text().startswith("RecordA0: event 3 at 150.2 ms, peak -1")
    assert "amp" not in tab.info_label.text() and "amp" not in tab.details.toPlainText()
    assert tab.info_label.text().endswith(" pA")
    assert _epoch(app) == "RecordA0"


def test_find_next_advances_to_the_next_epoch(app):
    tab = app.event
    for _ in range(3):
        tab.find_next()
    event = tab.find_next()  # E1's
    assert _epoch(app) == "RecordA1"
    assert round(event["x"], 1) == 60.2
    event = tab.find_next()  # E2 has none: on to E3
    assert _epoch(app) == "RecordA3" and round(event["x"], 1) == 120.2
    assert tab.find_next() is None  # the last
    assert tab.info_label.text().startswith("RecordA3: no more events after")


def test_find_next_without_advancing(app):
    tab = app.event
    tab.set_config_option("search_advance", False)
    for _ in range(3):
        tab.find_next()
    assert tab.find_next() is None
    assert _epoch(app) == "RecordA0"
    # After the last event's peak + the skip (#674)
    assert tab.info_label.text().startswith("RecordA0: no more events after 152 ms")


def test_a_rejected_event(app):
    tab = app.event
    _type(tab.peak_limit_edit, "0.3")
    event = tab.find_next()
    assert not event["accepted"]
    assert tab.info_label.text() == "RecordA0: rejected (no peak) at 30.2 ms"
    assert not _marks(app, "event peak")  # not found: no mark
    assert _marks(app, "event crossing") and _marks(app, "event onset")


def test_a_new_trace_starts_at_x_begin(app):
    tab = app.event
    _type(tab.xbgn_edit, "50")
    event = tab.find_next()
    assert round(event["x"], 1) == 90.2
    app.plot_widget.trace_next_button.click()  # the Plot's > : epochs
    assert _epoch(app) == "RecordA1"
    assert tab.search_start() == 50.0 and tab.shown_event() is None


def test_step_through_the_events_found(app):
    tab = app.event
    for _ in range(4):  # E0's three, and E1's
        tab.find_next()
    assert _epoch(app) == "RecordA1"
    assert round(tab.step_event("previous")["x"], 1) == 150.2  # back to E0's last
    assert _epoch(app) == "RecordA0"
    assert tab.info_label.text().startswith("RecordA0: event 3 at 150.2 ms")
    assert round(tab.step_event("first")["x"], 1) == 30.2
    assert tab.step_event("previous") is None  # E0: the first epoch
    assert round(tab.step_event("last")["x"], 1) == 150.2
    assert round(tab.step_event("next")["x"], 1) == 60.2  # on to E1's
    assert _epoch(app) == "RecordA1"
    # Without advancing: stays
    tab.set_config_option("review_advance", False)
    assert tab.step_event("previous") is None
    assert _epoch(app) == "RecordA1"


def test_x_typed_moves_the_view(app):
    # X = typed: the view from it (its left edge, View width wide), so the
    # search time's green line is in view; e.g. 0
    tab = app.event
    tab.find_next()  # the view around the first event (30)
    view = app.plot_widget.plot_widget.getPlotItem().getViewBox()
    tab.search_edit.setText("0")
    tab.search_edit.editingFinished.emit()
    assert tab.search_start() == 0.0
    (x0, x1), _y = view.viewRange()
    assert (x0, x1) == pytest.approx((0.0, 50.0))
    tab.set_config_option("view_width", 20.0)
    tab.search_edit.setText("100")
    tab.search_edit.editingFinished.emit()
    (x0, x1), _y = view.viewRange()
    assert (x0, x1) == pytest.approx((100.0, 120.0))
    # The same value again (e.g. focus lost): the view the user panned to stays
    view.setXRange(130.0, 150.0, padding=0)
    tab.search_edit.editingFinished.emit()
    assert view.viewRange()[0] == pytest.approx([130.0, 150.0])


def test_the_view_and_the_marks(app):
    tab = app.event
    event = tab.find_next()
    view = app.plot_widget.plot_widget.getPlotItem().getViewBox()
    (x0, x1), (y0, y1) = view.viewRange()
    assert (x0, x1) == pytest.approx((event["x"] - 25, event["x"] + 25))  # 50, centred
    assert y0 < -14 and y1 < 2  # fitted to the data shown
    tab.set_config_option("view_fraction", 0.25)
    tab.set_config_option("view_width", 20.0)
    event = tab.find_next()
    (x0, x1), _y = view.viewRange()
    assert (x0, x1) == pytest.approx((event["x"] - 5, event["x"] + 15))
    for label, x, y, color in (
            ("event crossing", "x", "y", EventToolTab.MARK_COLOR),
            ("event onset", "onset", "onset_y", EventToolTab.LIMIT_COLOR),  # as its limit
            ("event peak", "peak", "peak_y", EventToolTab.LIMIT_COLOR)):
        mark, = _marks(app, label)
        assert (mark.x, mark.y) == ([event[x]], [event[y]])
        assert mark.color == color and not mark.filled
    found, = _marks(app, "events found")  # the one found before
    assert len(found.x) == 1
    base, = _marks(app, "event baseline")
    centre = event["x"] - 2.0  # dt
    assert base.x == pytest.approx([centre - 2, centre + 2])  # avg 4
    assert base.y == pytest.approx([event["base"]] * 2)
    onset, = _marks(app, "onset limit")
    peak, = _marks(app, "peak limit")
    assert onset.x == pytest.approx([event["x"] - 2.0] * 2)  # onset limit 2
    assert peak.x == pytest.approx([event["x"] + 3.0] * 2)  # peak limit 3
    for mark in (onset, peak):  # cyan, thin, dashed
        assert (mark.color, mark.width, mark.dashed) == (EventToolTab.LIMIT_COLOR, 1, True)


def test_threshold_a_segment_at_the_event(app):
    """Threshold: the event's own baseline ± threshold, from its baseline
    window to its crossing; no line across the trace (it would match only
    the event shown)."""
    tab = app.event
    event = tab.find_next()
    assert tab.plot_levels(app.plot_widget.shown_trace) == []
    assert "detect" not in app.plot_widget.level_overlay.lines
    segment, = _marks(app, "event threshold")
    centre = event["x"] - 2.0  # dt 2: the baseline window's middle
    level = event["base"] - 5.0  # negative: below
    # Down from the baseline by the threshold, then across to the crossing
    assert segment.x == pytest.approx([centre, centre, event["x"]])
    assert segment.y == pytest.approx([event["base"], level, level])
    assert segment.dashed and segment.color == EventToolTab.BASELINE_COLOR
    tab.set_plot_level("detect", -8.0, final=True)  # nothing to drag
    assert app.manager.event.threshold == 5.0


def test_level_a_line_and_dragging_it(app):
    tab = app.event
    tab.algorithm_combo.setCurrentIndex(tab.algorithm_combo.findData("level"))
    level, = tab.plot_levels(app.plot_widget.shown_trace)
    assert level.y == app.manager.event.level
    assert "detect" in app.plot_widget.level_overlay.lines
    assert not _marks(app, "event baseline")  # Level: no baseline
    app.manager.command_history.clear()
    tab.set_plot_level("detect", -6.0, final=True)
    assert app.manager.event.level == -6.0
    assert _commands(app) == ["nm.event.level = -6.0"]


def test_the_search_time_typed_or_dragged(app):
    tab = app.event
    _type(tab.search_edit, "100")
    assert round(tab.find_next()["x"], 1) == 150.2
    tab.set_plot_range("search", 60.0, 60.0, final=True)  # its line dragged
    assert tab.search_edit.text() == "60"
    line = app.plot_widget.range_overlay.regions["search"]
    assert line.value() == pytest.approx(60.0)
    assert line.pen.style() == QtCore.Qt.PenStyle.DashLine  # a cursor (#659)
    assert round(tab.find_next()["x"], 1) == 90.2
    assert _commands(app) == []  # display only


def test_run_then_step_through_its_events(app):
    tab = app.event
    app.selection_model.update(epoch_set="All")
    tab._execute()
    commands = _commands(app)
    assert len(commands) == 1 and commands[0].startswith("nm.event.run_selection(")
    folder = tab.run_folder()
    assert folder is not None and folder.name.startswith("Event_Record_A_")
    event = tab.step_event("next")
    assert round(event["x"], 1) == 30.2 and event["saved"]
    mark, = _marks(app, "event crossing")
    assert mark.color == EventToolTab.SAVED_COLOR and mark.filled
    peak, = _marks(app, "event peak")
    assert peak.color == EventToolTab.LIMIT_COLOR and peak.filled
    saved, = _marks(app, "events saved")
    assert len(saved.x) == 2
    assert tab.info_label.text().endswith(f", accepted in {folder.name}")  # #662, #683
    for _ in range(3):
        event = tab.step_event("next")
    assert _epoch(app) == "RecordA1" and round(event["x"], 1) == 60.2


def test_settings_event_page(app):
    tab = app.event
    options = {o[0]: o for o in tab.config_options()}
    assert set(options) == {"refractory", "table_all_columns", "decimals", "waveforms_to",
                            "find_next_after_saving",
                            "find_next_after_deleting", "overwrite", "results_all_epochs", "save_rejected",
                            "search_slope", "search_advance", "review_advance",
                            "search_skip", "uniqueness_window", "view_width",
                            "view_fraction"}
    assert options["view_width"][2] == 50.0 and options["search_skip"][2] == 5
    dialog = SettingsDialog(app.manager.settings, [("Event", tab)])
    spins = dialog.tool_spinboxes["Event"]
    spins["uniqueness_window"].setValue(0.05)
    spins["search_skip"].setValue(3)
    dialog.tool_checkboxes["Event"]["save_rejected"].setChecked(False)
    tool = app.manager.event
    assert tool.uniqueness_window == 0.05 and tool.search_skip == 3
    assert not tool.save_rejected and not tool.config.save_rejected


def test_kept_between_sessions(qtbot, tmp_path):
    def window():
        manager = NMManager(quiet=True)
        manager.settings.load_user(tmp_path / "settings.toml")
        app = NMAppWindow(manager)
        qtbot.addWidget(app)
        return app

    first = window()
    tab = first.tool_tabs["Event"]
    tab.polarity_combo.setCurrentIndex(tab.polarity_combo.findData("negative"))
    _type(tab.value_edit, "7")
    _type(tab.xend_edit, "150")
    tab.set_config_option("view_width", 30.0)
    tab.set_config_option("search_skip", 2)
    assert (tmp_path / "event.toml").exists()
    second = window()
    tool = second.tool_tabs["Event"].event_tool
    assert (tool.polarity, tool.threshold, tool.xend, tool.search_skip) == (
        "negative", 7.0, 150.0, 2)
    assert tool.config.view_width == 30.0
    tab = second.tool_tabs["Event"]
    assert tab.value_edit.text() == "7" and tab.xend_edit.text() == "150"
    assert math.isinf(tool.xbgn)


def test_not_kept_without_a_settings_file(app, tmp_path):
    assert app.manager.settings.path is None
    assert app.event._config_path() is None
    assert isinstance(app.manager.settings, NMSettings)


def test_find_next_honours_refractory(app):
    """Refractory (Settings › Event): Find next finds the events a run keeps."""
    tab = app.event
    tab.set_config_option("refractory", 70.0)
    assert _commands(app) == ["nm.event.refractory = 70.0"]
    assert not hasattr(tab, "refractory_edit")  # not on the panel
    seen = [round(tab.find_next()["x"], 1)]
    assert tab.search_start() == pytest.approx(30.2 + 70.0)  # not the skip's 30.7
    seen.append(round(tab.find_next()["x"], 1))
    assert seen == [30.2, 150.2]  # 90.2: too soon after 30.2
    tool = app.manager.event
    tool.run_selection(app.selection_model.selection["dataseries"], channel="A",
                       epochs="E0")
    assert [round(e["x"], 1) for e in tool.table(tool.toolfolder)] == seen


def _choose_level(tab):
    tab.algorithm_combo.setCurrentIndex(tab.algorithm_combo.findData("level"))


def test_level_suggested_when_chosen(app):
    """Level chosen with none given (the default 0): one from the trace
    shown, 5 × noise from its baseline, on the polarity's side (#659)."""
    tab, tool = app.event, app.manager.event
    assert not tool.level_given
    _choose_level(tab)
    expected = tool.suggest_level(app.plot_widget.shown_trace)
    assert -2.5 < expected < -0.5  # noise 0.2 (the events add a little), below
    assert _commands(app) == ["nm.event.algorithm = 'level'",
                              f"nm.event.level = {expected!r}"]
    assert tool.level == expected and tool.level_given
    assert tab.value_edit.text() == f"{expected:.10g}"
    # Kept: not suggested again, per trace or on choosing Level again
    app.plot_widget.trace_next_button.click()
    tab.algorithm_combo.setCurrentIndex(tab.algorithm_combo.findData("threshold"))
    _choose_level(tab)
    assert tool.level == expected
    assert round(tab.find_next()["x"], 1) == pytest.approx(60.1, abs=0.3)  # E1's event


def test_a_level_given_is_kept(app):
    tab, tool = app.event, app.manager.event
    tool.level = 0.0  # a script's: given, even 0
    _choose_level(tab)
    assert tool.level == 0.0
    assert _commands(app) == ["nm.event.level = 0.0", "nm.event.algorithm = 'level'"]


def test_a_level_typed_is_kept_even_0(app):
    tab, tool = app.event, app.manager.event
    _choose_level(tab)
    _type(tab.value_edit, "0")
    assert tool.level == 0.0 and _commands(app)[-1] == "nm.event.level = 0.0"


def test_level_not_suggested_for_another_tool(qtbot):
    """Event not the tool shown: no command."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = _series(folder)
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    manager.event.algorithm = "level"
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    manager.command_history.clear()
    window.tool_rail.select_tool("Spike")
    window.plot_widget.trace_next_button.click()
    assert not manager.event.level_given
    assert not [c for c in [e["command"] for e in manager.command_history.buffer]
                if c.startswith("nm.event.level")]
    window.tool_rail.select_tool("Event")  # shown: suggested
    assert manager.event.level_given


def test_level_given_kept_between_sessions(qtbot, tmp_path):
    def window():
        manager = NMManager(quiet=True)
        manager.settings.load_user(tmp_path / "settings.toml")
        app = NMAppWindow(manager)
        qtbot.addWidget(app)
        return app

    first = window()
    _type(first.tool_tabs["Event"].baseline_avg_edit, "3")  # saved, level not given
    tool = window().tool_tabs["Event"].event_tool
    assert tool.baseline_avg == 3.0 and not tool.level_given
    first.tool_tabs["Event"].event_tool.level = -2.5
    first.tool_tabs["Event"]._keep_config()
    tool = window().tool_tabs["Event"].event_tool
    assert tool.level == -2.5 and tool.level_given



def test_nstdv_not_an_algorithm(app):
    """Nstdv isn't one of Event1's algorithms for now (#659); set by a
    script, its value is still shown (and the core's still runs it)."""
    tab = app.event
    shown = [tab.algorithm_combo.itemData(i) for i in range(tab.algorithm_combo.count())]
    assert shown == ["threshold", "level", "template"]  # Template: #673
    app.manager.event.algorithm = "nstdv"
    tab.refresh()
    assert tab.algorithm_combo.currentIndex() == -1
    assert tab.value_edit.text() == "4"
    assert not _marks(app, "event threshold")


def test_reset_asks_then_one_command(app):
    """Reset (#666): the detection settings back to their defaults, asked
    first; one command; the Settings › Event preferences kept."""
    tab, tool = app.event, app.manager.event
    _type(tab.baseline_avg_edit, "3")
    _type(tab.xbgn_edit, "10")
    tab.peak_box.setChecked(False)
    tab.set_config_option("refractory", 2.0)
    asked = []
    tab._confirm = lambda title, text: asked.append(title) or False  # Cancel
    assert not tab.reset_settings()
    assert asked == ["Reset"] and tool.baseline_avg == 3.0
    app.manager.command_history.clear()
    tab._confirm = lambda *_a: True  # OK
    tab.reset_button.click()
    assert _commands(app) == ["nm.event.reset()"]
    assert (tool.polarity, tool.threshold, tool.baseline_avg, tool.peak_search) == (
        "positive", 1.0, 4.0, True)
    assert math.isinf(tool.xbgn) and not tool.level_given
    assert tool.refractory == 2.0  # a preference: kept
    assert tab.polarity_combo.currentData() == "positive"
    assert tab.value_edit.text() == "1" and tab.xbgn_edit.text() == "-inf"
    assert tab.peak_box.isChecked()
