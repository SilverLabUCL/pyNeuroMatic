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
