"""Event across contiguous epochs (#686): epochs whose x scales run on (a
recording saved in chunks, #685) searched as one recording, each with its
neighbours' data either side; an event belongs to the epoch its crossing is
in; intervals run across epochs."""

import math

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core.nm_transform import NMTransformInvert
from pyneuromatic.tools.nm_tool_event import contiguous

# One recording, 300 ms (x = 0..299.9, delta 0.1), saved as 3 epochs of
# 100 ms; negative events (-13 pA) at these times. 99.3: its peak in E1;
# 200.6: its baseline in E1
EVENTS = (30.0, 99.3, 150.0, 200.6, 260.0)
CONTINUOUS_X = [30.2, 99.5, 150.2, 200.8, 260.2]  # the crossings found
CONTINUOUS_PEAKS = [31.3, 100.4, 151.4, 202.0, 261.4]


def _recording():
    x = np.arange(3000) * 0.1
    y = np.random.default_rng(1).normal(0, 0.2, 3000)
    for t0 in EVENTS:
        t = x - t0
        y += np.where(t > 0, -20 * (np.exp(-t / 5) - np.exp(-t / 0.5)), 0)
    return y


@pytest.fixture
def nm():
    return NMManager(quiet=True, command_history=True)


def _setup(nm, continuous=True, gap=0.0, joined=False):
    """Folder Demo: series Record (A x 3 epochs of 1000 points), x
    continuous (else each epoch from 0); Joined, the whole recording.
    Event: negative, threshold 5."""
    folder = nm.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=1000)
    y = _recording()
    for i, data in enumerate(series.epoch_data_map("A").values()):
        data.nparray = y[i * 1000:(i + 1) * 1000].copy()
        data.xscale.delta = 0.1
        data.xscale.units = "ms"
    if continuous:
        series.set_xstart_continuous(gap=gap)
    if joined:
        folder.data.new("Joined", nparray=y, xscale={"start": 0.0, "delta": 0.1,
                                                     "units": "ms"})
    nm.event.polarity = "negative"
    nm.event.threshold = 5.0
    return folder, series


def _column(tf, name):
    return np.round(tf.data[name].nparray, 1).tolist() if name in tf.data else []


def _epoch(series, name):
    return series.epoch_data_map("A")[name]


def test_epochs_from_zero_miss_the_edges(nm):
    """Without continuous x, as before: the event near E0's end rejected
    (its peak beyond it), the one at E2's start missed (its baseline
    before it); no interval across epochs."""
    _folder, series = _setup(nm, continuous=False)
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    assert _column(tf, "EV_x") == [30.2, 50.2, 60.2]
    assert _column(tf, "EVR_x") == [99.5]
    assert all(math.isnan(v) for v in tf.data["EV_intervals"].nparray)


@pytest.mark.parametrize("algorithm", ["threshold", "level", "template"])
def test_as_one_recording(nm, algorithm):
    """Continuous epochs: the events of the whole recording (as the joined
    array's), each in the epoch its crossing is in; none twice."""
    folder, series = _setup(nm, joined=True)
    tool = nm.event
    if algorithm == "level":
        tool.algorithm = "level"
        tool.level = -6.0
    elif algorithm == "template":
        tool.set_template_function("2-exp", tau1=0.5, tau2=5.0, baseline=2.0,
                                   duration=15.0)
        tool.algorithm = "template"
    tool.run_selection(series, channel="A", epochs="all")
    tf = tool.toolfolder
    tool.run_selection(folder, data=["Joined"])
    joined = tool.toolfolder
    for column in ("EV_x", "EV_onset", "EV_peak", "EV_base", "EVR_x", "EV_intervals"):
        assert np.allclose(tf.data[column].nparray, joined.data[column].nparray,
                           equal_nan=True) if column in joined.data else column not in tf.data
    times = tf.data["EV_x"].nparray
    assert len(times) == 5
    # Each in the epoch of its crossing (Template's: the criterion's, a
    # baseline before its onset, so 200.6's is in E1)
    epochs = tf.data["EV_epoch"].nparray.tolist()
    assert epochs == [float(t // 100) for t in times]


def test_threshold_events_and_intervals(nm):
    _folder, series = _setup(nm)
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    # Not 99.5 again at E1's start (100.0): E1's search goes on from past
    # its peak, where E0's got to, as in one recording
    assert _column(tf, "EV_x") == CONTINUOUS_X
    assert _column(tf, "EV_peak") == CONTINUOUS_PEAKS  # 100.4: in E1
    assert _column(tf, "EVR_x") == []
    assert tf.data["EV_count"].nparray.tolist() == [2.0, 1.0, 2.0]
    # Across epochs: only the recording's first event has none
    intervals = tf.data["EV_intervals"].nparray
    assert math.isnan(intervals[0])
    assert np.allclose(intervals[1:], np.diff(tf.data["EV_x"].nparray))
    # Event2's intervals (a row per epoch): E1's and E2's first from the last before
    rows = nm.event.intervals(tf)
    assert [np.round(r, 1).tolist() for r in rows] == [[69.3], [50.7], [50.6, 59.4]]


def test_intervals_through_an_epoch_with_none(nm):
    """An epoch with no events: the next one's first interval is from the
    last event before it (E0's 30.2: its 99.5's peak, in E1, is gone)."""
    _folder, series = _setup(nm)
    data = _epoch(series, "E1")
    data.nparray = np.random.default_rng(2).normal(0, 0.2, 1000)  # no events
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    assert tf.data["EV_count"].nparray.tolist() == [1.0, 0.0, 2.0]
    assert np.round(nm.event.intervals(tf)[2], 1).tolist() == [170.6, 59.4]
    assert np.round(tf.data["EV_intervals"].nparray, 1).tolist()[1] == 170.6


def test_a_gap_isnt_contiguous(nm):
    """A gap between epochs (a pause): not one recording, so as before."""
    _folder, series = _setup(nm, gap=5.0)
    a, b = _epoch(series, "E0"), _epoch(series, "E1")
    assert not contiguous(a, b)
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    assert _column(tf, "EVR_x") == [99.5]
    assert all(math.isnan(v) for v in tf.data["EV_intervals"].nparray)


def test_contiguous():
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo", select=False)
    a = folder.data.new("A", nparray=np.zeros(10), xscale={"start": 0.0, "delta": 0.5})
    b = folder.data.new("B", nparray=np.zeros(4), xscale={"start": 5.0, "delta": 0.5})
    assert contiguous(a, b) and not contiguous(b, a)
    b.xscale.start = 5.0 + 0.5e-4  # within a thousandth of delta
    assert contiguous(a, b)
    b.xscale.start = 5.5
    assert not contiguous(a, b)
    b.xscale.start, b.xscale.delta = 5.0, 0.25  # another sample interval
    assert not contiguous(a, b)


def test_a_set_of_epochs(nm):
    """Only E0 and E2 searched: E2 still uses E1's data either side; no
    interval across the epoch left out (E0 and E2 aren't contiguous)."""
    _folder, series = _setup(nm)
    nm.event.run_selection(series, channel="A", epochs=["E0", "E2"])
    tf = nm.event.toolfolder
    assert _column(tf, "EV_x") == [30.2, 99.5, 200.8, 260.2]
    intervals = tf.data["EV_intervals"].nparray
    assert math.isnan(intervals[2])  # E2's first: E1 wasn't searched


def test_find_next_across_the_edge(nm):
    """Find next (Event1's): at E2's start, the event whose baseline is in
    E1; in E0, the one whose peak is in E1."""
    _folder, series = _setup(nm)
    tool = nm.event
    found = tool.find_next_event(_epoch(series, "E2"), -math.inf)
    assert found["accepted"] and round(found["t_event"], 1) == 200.8
    found = tool.find_next_event(_epoch(series, "E0"), 50.0)
    assert found["accepted"] and round(found["t_peak"], 1) == 100.4


def test_the_channels_filters_on_the_neighbours_too(nm):
    """A channel transform (here Invert, events then positive): the
    neighbours' data with it too."""
    _folder, series = _setup(nm)
    series.channels["A"].transform = [NMTransformInvert()]
    nm.event.polarity = "positive"
    nm.event.run_selection(series, channel="A", epochs="all")
    assert _column(nm.event.toolfolder, "EV_x") == CONTINUOUS_X


def test_edit_keeps_intervals_across_epochs(nm):
    """Edit (Delete): the tables rewritten, intervals still across epochs."""
    _folder, series = _setup(nm)
    tool = nm.event
    tool.run_selection(series, channel="A", epochs="all")
    tf = tool.toolfolder
    tool.delete_event(tf, _epoch(series, "E0"), 99.5)
    assert _column(tf, "EV_x") == [30.2, 150.2, 200.8, 260.2]
    assert np.round(tf.data["EV_intervals"].nparray, 1).tolist()[1] == 120.0
