"""Event1's Edit (#662): an Event subfolder's events saved, rejected and
deleted one at a time; the Edit row, its subfolder and ⋯; the Plot."""

import math

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.event_tab import EventToolTab  # noqa: E402

pytestmark = pytest.mark.gui

# Each epoch: 2000 points, x = 0..199.9 ms; negative events (-14 pA) at
EVENTS = {0: (30, 90, 150), 1: (60,), 2: ()}


@pytest.fixture
def app(qtbot):
    """Series Record: channel A x 3 epochs, all; Event chosen: negative,
    threshold 5; Find next after Accept/Delete off (each test says)."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=2000)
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
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Event")
    window.selection_model.update(epoch_set="All")
    tab = window.tool_tabs["Event"]
    tab.polarity_combo.setCurrentIndex(tab.polarity_combo.findData("negative"))
    tab.value_edit.setText("5")
    tab.value_edit.editingFinished.emit()
    tab._confirm = lambda *_a: True  # New Subfolder…: OK
    for key in ("find_next_after_saving", "find_next_after_deleting"):
        tab.set_config_option(key, False)
    window.event, window.manager, window.folder = tab, manager, folder
    return window


def _commands(app):
    return [e["command"] for e in app.manager.command_history.buffer]


def _marks(app, label):
    return [m for m in app.plot_widget.mark_overlay.marks if m.label == label]


def _manual(app):
    """Edit on: no subfolder yet, so New Subfolder… (OK): an empty one."""
    tab = app.event
    tab.review_box.setChecked(True)
    return tab.reviewed()


def _table(app, rejected=False):
    tool, tf = app.manager.event, app.event.reviewed()
    return [round(e["x"], 1) for e in tool.table(tf, rejected)]


def test_the_edit_row(app):
    tab = app.event
    assert not tab.edit_buttons_row.isVisibleTo(tab)  # Edit off
    assert tab.run_button.isEnabled()
    app.manager.command_history.clear()
    tf = _manual(app)  # offered New Subfolder…
    assert tf is not None and tf.name == "Event_Record_A_All_0"
    assert _commands(app) == [
        "nm.event.new_results(nm.folders['Demo'].dataseries['Record'], "
        "channel='A', epochs='all')"]
    assert tab.subfolder_kind_label.text() == "Manual"
    assert tab.edit_buttons_row.isVisibleTo(tab)
    assert [b.text() for b in (tab.save_button, tab.reject_button, tab.delete_button)] == [
        "Accept", "Reject", "Delete"]  # Accept was Save (#683)
    assert not tab.run_button.isEnabled()  # Edit on: Run greyed
    assert [tab.review_combo.itemData(i) for i in range(tab.review_combo.count())] == [
        tf.name]


def test_save_reject_delete_each_one_command(app):
    tab, tool = app.event, app.manager.event
    tf = _manual(app)
    event = tab.find_next()
    assert tab.info_label.text().endswith(", not saved")
    app.manager.command_history.clear()
    tab.save_button.click()
    assert _table(app) == [30.2]
    assert _commands(app) == [
        "nm.event.save_event(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'], "
        f"nm.folders['Demo'].data['RecordA0'], {event['x']:.12g})"]
    assert tf.notes[-1]["note"] == "RecordA0 edited: 1 saved, 0 rejected (1 save)"
    assert tab.shown_event()["saved"]
    assert tab.info_label.text().endswith(f"accepted in {tf.name}")
    mark, = _marks(app, "event crossing")
    assert mark.color == EventToolTab.SAVED_COLOR and mark.filled
    assert tf.data["EV_count"].nparray[0] == 1
    # Reject it: into the rejection table (grey)
    tab.reject_button.click()
    assert _table(app) == [] and _table(app, rejected=True) == [30.2]
    mark, = _marks(app, "event crossing")
    assert mark.color == EventToolTab.REJECTED_COLOR
    assert tab.info_label.text().endswith(f"rejected in {tf.name}")
    assert tf.data["EV_reject_count"].nparray[0] == 1
    # Delete it
    tab.delete_button.click()
    assert _table(app, rejected=True) == []
    # One note for the trace, kept up to date (#662)
    edits = [n["note"] for n in tf.notes if n["note"].startswith("RecordA0 edited:")]
    assert edits == ["RecordA0 edited: 0 saved, 0 rejected "
                     "(1 save, 1 rejection, 1 delete)"]
    assert [c.split("(")[0] for c in _commands(app)] == [
        "nm.event.save_event", "nm.event.reject_event", "nm.event.delete_event"]
    assert not tab.delete_button.isEnabled()  # shown: not saved now


def test_reject_off_for_a_rejected_event(app):
    """As Accept for an accepted one: Reject off for a rejected one shown
    (and not in its right-click menu); Delete removes it."""
    tab = app.event
    _manual(app)
    tab.find_next()
    assert tab.reject_button.isEnabled()  # found
    tab.reject_button.click()
    assert _table(app, rejected=True) == [30.2]
    assert not tab.reject_button.isEnabled()
    assert tab.save_button.isEnabled() and tab.delete_button.isEnabled()
    x, y = tab._mark_xy(tab.shown_event())
    texts = [a.text() for a in tab.plot_menu_actions(x, y, 0.01, 0.01)]
    assert not any(t.startswith("Reject") for t in texts)
    assert any(t.startswith("Accept") for t in texts)
    tab.delete_button.click()
    assert _table(app, rejected=True) == []
    # An accepted one: Reject on, Accept off
    tab.find_next()
    tab.save_button.click()
    assert not tab.save_button.isEnabled() and tab.reject_button.isEnabled()


def test_find_next_after_save_and_delete(app):
    tab = app.event
    _manual(app)
    tab.set_config_option("find_next_after_saving", True)
    tab.set_config_option("find_next_after_deleting", True)
    tab.find_next()
    tab.save_button.click()
    assert round(tab.shown_event()["x"], 1) == 90.2  # the next, found
    tab.reject_button.click()
    assert round(tab.shown_event()["x"], 1) == 150.2
    assert _table(app) == [30.2] and _table(app, rejected=True) == [90.2]


def test_step_through_saved_rejected_and_found(app):
    tab = app.event
    _manual(app)
    for action in ("save", "reject", None):  # 30 saved, 90 rejected, 150 found
        tab.find_next()
        if action == "save":
            tab.save_button.click()
        elif action == "reject":
            tab.reject_button.click()
    tab.find_next()  # E1's 60, found (on to E1)
    assert app.plot_widget.shown_trace.name == "RecordA1"
    kinds = []
    event = tab.step_event("previous")
    while event is not None:
        kinds.append((round(event["x"], 1), EventToolTab._kind(event)))
        event = tab.step_event("previous")
    assert kinds == [(150.2, "found"), (90.2, "rejected"), (30.2, "saved")]
    saved, = _marks(app, "events rejected")  # not the one shown (30.2)
    assert saved.color == EventToolTab.REJECTED_COLOR and saved.key == "rejected"


def test_find_next_shows_a_saved_event_as_saved(app):
    tab = app.event
    _manual(app)
    tab.find_next()
    tab.save_button.click()
    tab.set_search_x(None)  # from X begin again
    event = tab.find_next()
    assert event["saved"] and round(event["x"], 1) == 30.2


def test_the_plot_click_menu_and_delete_key(app):
    tab = app.event
    _manual(app)
    for _ in range(2):
        tab.find_next()
        tab.save_button.click()
    # Click a saved event's mark: shown
    tab.mark_clicked("saved", [tab.events()[0]["x"]], add=False)
    assert round(tab.shown_event()["x"], 1) == 30.2
    # Right-click on it: Reject, Delete (accepted: no Accept)
    event = tab.shown_event()
    texts = [a.text() for a in tab.plot_menu_actions(event["x"], event["y"], 0.01, 0.01)]
    assert texts == ["Reject Event at 30.2 ms", "Delete Event at 30.2 ms"]
    tab.reject_button.click()  # rejected: Accept offered
    texts = [a.text() for a in tab.plot_menu_actions(event["x"], event["y"], 0.01, 0.01)]
    assert texts[0] == "Accept Event at 30.2 ms"
    tab.save_button.click()  # accepted again
    # Off the events: Accept Event Here (the event at or after)
    actions = tab.plot_menu_actions(140.0, 5.0, 0.01, 0.01)
    assert [a.text() for a in actions] == ["Accept Event Here"]
    actions[0].trigger()
    assert _table(app) == [30.2, 90.2, 150.2]
    # The Delete key: the event shown
    tab.mark_clicked("saved", [tab.events()[1]["x"]], add=False)
    assert app.plot_widget.delete_selected()
    assert _table(app) == [30.2, 150.2]


def test_choosing_a_run_subfolder_applies_its_settings(app):
    tab, tool = app.event, app.manager.event
    tab._execute()  # a run, threshold 5
    tf = tab.run_folder()
    assert tab.review_combo.currentData() == tf.name  # chosen, to edit
    tab.value_edit.setText("8")
    tab.value_edit.editingFinished.emit()
    tab.peak_box.setChecked(False)
    app.manager.command_history.clear()
    tab.review_box.setChecked(True)  # Edit on: the run's settings back
    assert tool.threshold == 5.0 and tool.peak_search
    assert tab.value_edit.text() == "5" and tab.peak_box.isChecked()
    assert sorted(_commands(app)) == ["nm.event.peak_search = True",
                                      "nm.event.threshold = 5.0"]
    assert tab.subfolder_kind_label.text() == "Run"
    # Its events: saved, green; < > step through them
    event = tab.step_event("next")
    assert event["saved"] and tab.info_label.text().endswith(f"accepted in {tf.name}")


def test_subfolder_menu(app, monkeypatch):
    tab = app.event
    tf = _manual(app)
    actions = app.folder_actions
    monkeypatch.setattr(actions, "rename_subfolder",
                        lambda sub: (app.folder.toolfolders.rename(sub.name, "Event_Mine"),
                                     "Event_Mine")[1])
    assert tab.rename_subfolder() == "Event_Mine"
    assert tab.review_combo.currentData() == "Event_Mine"  # still edited
    assert tab.reviewed() is tf
    seen = []
    tab._open_notes = lambda notes, owner, choices=None: seen.append(owner)
    tab.subfolder_notes()
    assert seen and "Event_Mine" in seen[0]
    monkeypatch.setattr(actions, "delete_subfolder",
                        lambda sub: app.folder.toolfolders.pop(sub.name))
    assert tab.delete_subfolder()
    assert not tab.review_box.isChecked()  # deleted: Edit off
    assert tab.run_button.isEnabled()


def test_edit_options_kept(app):
    tab, config = app.event, app.manager.event.config
    tab.set_config_option("find_next_after_saving", True)
    assert config.find_next_after_saving
    options = {o[0]: o for o in tab.config_options()}
    assert options["find_next_after_saving"][2] is True
    assert options["find_next_after_deleting"][2] is False
    assert math.isinf(app.manager.event.xbgn)


def _saved_rejected_found(app):
    """E0: 30 saved, 90 rejected, 150 found; E1: 60 found; shown: E1's 60."""
    tab = app.event
    _manual(app)
    for action in ("save", "reject", None):
        tab.find_next()
        if action == "save":
            tab.save_button.click()
        elif action == "reject":
            tab.reject_button.click()
    tab.find_next()  # on to E1
    assert app.plot_widget.shown_trace.name == "RecordA1"
    return tab


def test_step_accepted_or_rejected_only(app):
    """All, Accepted or Rejected beside Edit (#683): the events < > |< >|
    step through, also into other traces; kept in the config, not a
    command; the Plot still marks them all."""
    tab = _saved_rejected_found(app)
    combo = tab.review_events_combo
    assert combo.isVisibleTo(tab) and tab.review_events() == "all"
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "All", "Accepted", "Rejected"]
    app.manager.command_history.clear()
    combo.setCurrentIndex(combo.findData("accepted"))
    assert app.manager.event.config.review_events == "accepted"
    assert _commands(app) == []
    xs = []
    event = tab.step_event("previous")
    while event is not None:
        xs.append(round(event["x"], 1))
        event = tab.step_event("previous")
    assert xs == [150.2, 30.2]  # E0's, back from E1's 60: not 90 (rejected)
    assert app.plot_widget.shown_trace.name == "RecordA0"
    assert _marks(app, "events rejected")  # still marked
    # Rejected only: 90; none after it, here or in later traces
    tab.set_review_events("rejected")
    assert combo.currentData() == "rejected"
    assert round(tab.step_event("first")["x"], 1) == 90.2
    assert round(tab.step_event("last")["x"], 1) == 90.2
    assert tab.step_event("next") is None
    assert "no more rejected events found" in tab.info_label.text()
    # Find next finds either kind
    tab.set_review_events("accepted")
    app.plot_widget.trace_previous_button.click()
    while app.plot_widget.shown_trace.name != "RecordA0":
        app.plot_widget.trace_previous_button.click()
    tab.set_search_x(80.0)
    assert round(tab.find_next()["x"], 1) == 90.2  # rejected, found
    # All: as before
    tab.set_review_events("all")
    assert round(tab.step_event("first")["x"], 1) == 30.2
    assert round(tab.step_event("next")["x"], 1) == 90.2
    with pytest.raises(ValueError):
        tab.set_review_events("both")


def test_review_events_loaded_from_the_config(app):
    tab = app.event
    app.manager.event.config.review_events = "rejected"
    tab._load_controls()  # e.g. event.toml loaded
    assert tab.review_events_combo.currentData() == "rejected"


def test_rejected_events_magenta(app):
    """Rejected events in magenta (#683): filled if saved, hollow if found;
    the event shown's onset and peak too (cyan if accepted)."""
    tab = _saved_rejected_found(app)
    assert EventToolTab.REJECTED_COLOR == "#c026d3"
    tab.step_event("previous")  # 150, found
    rejected, = _marks(app, "events rejected")  # 90, saved
    assert rejected.color == EventToolTab.REJECTED_COLOR and rejected.filled
    onset, = _marks(app, "event onset")  # an accepted event's: cyan
    assert onset.color == EventToolTab.LIMIT_COLOR
    tab.step_event("previous")  # 90, rejected in the subfolder
    for label in ("event crossing", "event onset", "event peak"):
        for mark in _marks(app, label):
            assert mark.color == EventToolTab.REJECTED_COLOR and mark.filled
    assert _marks(app, "event crossing") and _marks(app, "event onset")


def test_a_found_rejected_event_hollow_magenta(app):
    tab = app.event
    tab.peak_limit_edit.setText("0.3")  # too short: no peak, rejected
    tab.peak_limit_edit.editingFinished.emit()
    event = tab.find_next()
    assert not event["accepted"] and EventToolTab._kind(event) == "found_rejected"
    for label in ("event crossing", "event onset"):
        mark, = _marks(app, label)
        assert mark.color == EventToolTab.REJECTED_COLOR and not mark.filled
    tab.set_search_x(0.0)
    tab.set_config_option("find_next_after_saving", False)
    tab.find_next()
    tab.find_next()  # the next (also rejected): the first, marked
    found, = _marks(app, "events found rejected")
    assert found.color == EventToolTab.REJECTED_COLOR and not found.filled
    assert found.key == "found_rejected"
    tab.mark_clicked("found_rejected", found.x, False)  # click it: shown
    assert round(tab.shown_event()["x"], 1) == round(found.x[0], 1)


def test_find_next_after_an_edit_the_kind_edited(app):
    """Edit Rejected (or Accepted), Find next after Accept/Delete on: on to
    the next event of that kind, as >, not the next found of any kind."""
    tab = app.event
    _manual(app)
    for _ in range(3):  # 30, 90, 150 rejected
        tab.find_next()
        tab.reject_button.click()
    tab.find_next()  # E1's 60, found
    tab.save_button.click()  # accepted
    assert _table(app, rejected=True) == [30.2, 90.2, 150.2]
    tab.set_config_option("find_next_after_saving", True)
    tab.set_config_option("find_next_after_deleting", True)
    tab.set_review_events("rejected")
    app.plot_widget.trace_previous_button.click()
    assert round(tab.step_event("first")["x"], 1) == 30.2
    tab.save_button.click()  # accepted: on to 90, rejected (not 60's E1)
    event = tab.shown_event()
    assert round(event["x"], 1) == 90.2 and not event["accepted"]
    tab.save_button.click()
    assert round(tab.shown_event()["x"], 1) == 150.2
    # None left, here or in later traces (as >): on to the last, none shown
    tab.save_button.click()
    assert "no more rejected events found" in tab.info_label.text()
    assert tab.shown_event() is None
    assert app.plot_widget.shown_trace.name == "RecordA2"
    assert _table(app, rejected=True) == []
    # Edit Accepted, Delete: on to the next accepted
    tab.set_review_events("accepted")
    while app.plot_widget.shown_trace.name != "RecordA0":
        app.plot_widget.trace_previous_button.click()
    assert round(tab.step_event("first")["x"], 1) == 30.2
    tab.delete_button.click()
    assert round(tab.shown_event()["x"], 1) == 90.2
    assert tab.shown_event()["accepted"]


def test_changing_the_kind_shows_the_trace_nearest(app):
    """Edit Accepted/Rejected changed (not a continuous recording): the
    nearest event of that kind in the trace shown; none: as it is."""
    tab = _saved_rejected_found(app)
    app.plot_widget.trace_previous_button.click()  # E0
    tab.set_review_events("all")
    tab.step_event("last")  # 150, found (accepted)
    tab.set_review_events("rejected")
    assert round(tab.shown_event()["x"], 1) == 90.2
    tab.set_review_events("accepted")  # 30 and 150, as near 90: the earlier
    assert round(tab.shown_event()["x"], 1) == 30.2
    app.plot_widget.trace_next_button.click()  # E1: 60 only, found
    tab.step_event("first")
    tab.set_review_events("rejected")
    assert "no rejected events in this trace" in tab.info_label.text()
    assert round(tab.shown_event()["x"], 1) == 60.2
    assert app.plot_widget.shown_trace.name == "RecordA1"
