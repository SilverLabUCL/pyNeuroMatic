"""Event1 across contiguous epochs (#686): Find next goes on into the next
trace from where the search got to, finding the events at the edges."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402

pytestmark = pytest.mark.gui

EVENTS = (30.0, 99.3, 150.0, 200.6, 260.0)  # as test_nm_event_continuous


@pytest.fixture
def app(qtbot):
    """Record: A x 3 epochs of 100 ms, x continuous; Event: negative, 5."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=1000)
    x = np.arange(3000) * 0.1
    y = np.random.default_rng(1).normal(0, 0.2, 3000)
    for t0 in EVENTS:
        t = x - t0
        y += np.where(t > 0, -20 * (np.exp(-t / 5) - np.exp(-t / 0.5)), 0)
    for i, data in enumerate(series.epoch_data_map("A").values()):
        data.nparray = y[i * 1000:(i + 1) * 1000].copy()
        data.xscale.delta = 0.1
        data.xscale.units = "ms"
    series.set_xstart_continuous()
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.tool_rail.select_tool("Event")
    tab = window.tool_tabs["Event"]
    tab.polarity_combo.setCurrentIndex(tab.polarity_combo.findData("negative"))
    tab.value_edit.setText("5")
    tab.value_edit.editingFinished.emit()
    window.event = tab
    return window


def test_find_next_across_the_edges(app):
    tab = app.event
    found = []
    for _ in range(5):
        event = tab.find_next()
        found.append((round(event["x"], 1), event["accepted"],
                      app.plot_widget.shown_trace.name))
    assert found == [(30.2, True, "RecordA0"), (99.5, True, "RecordA0"),
                     (150.2, True, "RecordA1"), (200.8, True, "RecordA2"),
                     (260.2, True, "RecordA2")]
    assert round(tab.shown_event()["peak"], 1) == 261.4
    assert tab.find_next() is None  # the end of the recording


def test_the_edge_events_peak_in_the_next_epoch(app):
    tab = app.event
    tab.find_next()
    event = tab.find_next()  # 99.5: its peak in E1, so not rejected
    assert event["accepted"] and round(event["peak"], 1) == 100.4
    # The search goes on past its peak, into E1: not from E1's start
    assert tab.search_start() > 100.0


def _run_and_edit(app):
    """Event run on all 3 epochs, its subfolder edited in Event1."""
    tab = app.event
    app.selection_model.update(epoch_set="All")
    nm = app._manager
    folder = next(iter(nm.folders.values()))
    series = folder.dataseries["Record"]
    nm.event.polarity, nm.event.threshold = "negative", 5.0
    nm.event.run_selection(series, channel="A", epochs="all")
    tab.edit_in_event1(nm.event.toolfolder.name)
    return tab, series


def test_first_and_last_of_the_recording(app):
    """|< >| (#691 follow-up): the recording's first and last events, in
    whichever trace; of the kind chosen; Edit in Event1 from its first."""
    tab, series = _run_and_edit(app)
    assert round(tab.shown_event()["x"], 1) == 30.2  # Edit in Event1: the first
    event = tab.step_event("last")
    assert round(event["x"], 1) == 260.2
    assert app.plot_widget.shown_trace.name == "RecordA2"
    event = tab.step_event("first")
    assert round(event["x"], 1) == 30.2
    assert app.plot_widget.shown_trace.name == "RecordA0"
    # From E1 (its only event 150.2): still the recording's
    app.selection_model.update(epoch=series.epochs["E1"])
    tab.last_button.click()
    assert round(tab.shown_event()["x"], 1) == 260.2
    # The kind chosen: none rejected
    tab.set_review_events("rejected")
    assert tab.step_event("first") is None
    assert "no rejected events found in the recording" in tab.info_label.text()


def test_first_and_last_of_the_trace_if_not_continuous(app):
    tab, series = _run_and_edit(app)
    for data in series.epoch_data_map("A").values():
        data.xscale.start = 0.0  # each from 0: not one recording
    app.selection_model.update(epoch=series.epochs["E1"])
    tab.set_review_events("all")
    events = tab.events()
    assert events  # E1's own
    assert tab.step_event("last")["x"] == events[-1]["x"]
    assert app.plot_widget.shown_trace.name == "RecordA1"


def test_changing_the_kind_shows_the_nearest(app):
    """Edit All/Accepted/Rejected changed: the nearest event of that kind
    to the one shown (a continuous recording: in whichever trace)."""
    tab, series = _run_and_edit(app)
    nm = app._manager
    tf = tab.reviewed()
    for x in (99.5, 260.2):  # E0's 99.5 and E2's 260.2: rejected
        nm.event.reject_event(tf, series.epoch_data_map("A")["E0" if x < 100 else "E2"], x)
    tab.set_review_events("all")
    app.selection_model.update(epoch=series.epochs["E1"])
    tab.step_event("next")  # E1's first: 150.2, accepted
    assert round(tab.shown_event()["x"], 1) == 150.2
    tab.set_review_events("rejected")  # 99.5 (E0) nearer than 260.2
    assert round(tab.shown_event()["x"], 1) == 99.5
    assert not tab.shown_event()["accepted"]
    assert app.plot_widget.shown_trace.name == "RecordA0"
    tab.set_review_events("accepted")  # nearest 99.5: 150.2 (E1), not 30.2
    assert round(tab.shown_event()["x"], 1) == 150.2
    assert app.plot_widget.shown_trace.name == "RecordA1"
    tab.review_events_combo.setCurrentIndex(tab.review_events_combo.findData("rejected"))
    assert round(tab.shown_event()["x"], 1) == 99.5  # the combo, the same
