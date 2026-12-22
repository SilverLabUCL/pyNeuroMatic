"""Event detection as iNM's (#674): one event at a time, the next search
from the event's peak (or crossing) + search_skip points; onset and peak
searches as iNM's NMFindOnset and NMFindPeak."""
import math

import numpy as np
import pytest

from pyneuromatic.core import nm_math
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_tool_utilities import find_events_nmdata, next_event_search_x


# --- Demo, channel B, threshold 0.3 nS: as iNM ------------------------------------

@pytest.fixture(scope="module")
def demo_b():
    nm = NMManager(quiet=True)
    folder = nm.folders.new_demo()
    series = folder.dataseries["Record"]
    nm.event.threshold = 0.3  # the other settings their defaults
    nm.event.run_selection(series, channel="B", epochs="all")
    return nm, series, nm.event.toolfolder


def _times(nm, tf, epoch, rejected=False):
    return [round(e["x"], 2) for e in nm.event.table(tf, rejected) if e["epoch"] == epoch]


def test_demo_b_as_inm(demo_b):
    nm, series, tf = demo_b
    assert len(_times(nm, tf, 0)) == 16 and _times(nm, tf, 0, True) == []
    events = _times(nm, tf, 1)
    assert len(events) == 20
    assert _times(nm, tf, 1, True) == [151.15]  # no peak found
    assert 69.25 not in events  # too soon after 67.20's peak (67.40)
    assert 67.2 in events and 153.4 in events  # after the rejection: its crossing + skip
    assert events[:4] == [5.2, 11.4, 16.1, 25.2]


def test_find_next_finds_a_runs_events(demo_b):
    # Find next, from each event's peak + skip, finds the run's events
    nm, series, tf = demo_b
    data = series.channels["B"].data[1]
    found, start = [], -math.inf
    while True:
        event = nm.event.find_next_event(data, start)
        if event is None:
            break
        found.append((round(event["t_event"], 2), event["accepted"]))
        start = nm.event.next_search_x(data, event["t_event"], event["t_peak"])
    assert [x for x, ok in found if ok] == _times(nm, tf, 1)
    assert [x for x, ok in found if not ok] == [151.15]


# --- Where the next search starts ----------------------------------------------------

def test_next_event_search_x():
    assert next_event_search_x(10.0, 10.4, 0.05) == pytest.approx(10.65)  # peak + 5 points
    assert next_event_search_x(10.0, None, 0.05) == pytest.approx(10.25)  # no peak: crossing
    assert next_event_search_x(10.0, math.nan, 0.05, search_skip=0) == pytest.approx(10.05)
    assert next_event_search_x(10.0, 10.4, 0.05, refractory=3.0) == pytest.approx(13.0)


def _two_events(gap, dx=0.05, n=2000):
    """A trace (dx 0.05) with two positive events, the second *gap* after the
    first (at 20); each rises (0.3) and decays (3)."""
    x = np.arange(n) * dx
    y = np.random.default_rng(1).normal(0, 0.02, n)
    for t0 in (20.0, 20.0 + gap):
        t = x - t0
        y += np.where(t > 0, (np.exp(-t / 3) - np.exp(-t / 0.3)) * 1.5, 0)
    from pyneuromatic.core.nm_data import NMData
    return NMData(name="d", nparray=y, xscale={"start": 0.0, "delta": dx, "units": "ms"})


def _find(data, **kwargs):
    args = dict(algorithm="threshold", polarity="positive", value=0.3, baseline_avg=4.0,
                baseline_dt=2.0, onset_search=True, onset_avg=0.5, onset_limit=2.0,
                peak_search=True, peak_avg=0.5, peak_limit=3.0, search_slope=True)
    args.update(kwargs)
    return find_events_nmdata(data, **args)


def test_one_event_at_a_time():
    # The next crossing is at least peak + skip + baseline_dt after the last
    result = _find(_two_events(gap=8.0))
    times, peaks = result["detect_times"], result["peak_times"]
    assert len(times) == 2
    assert times[1] >= peaks[0] + 5 * 0.05 + 2.0 - 1e-9
    # A refractory period longer than that still applies
    result = _find(_two_events(gap=8.0), refractory=10.0)
    assert len(result["detect_times"]) == 1
    # Level: from the peak + skip too (a crossing at the level itself)
    result = _find(_two_events(gap=8.0), algorithm="level", value=0.5)
    times, peaks = result["detect_times"], result["peak_times"]
    assert len(times) == 2 and times[1] >= peaks[0] + 5 * 0.05 - 1e-9


# --- Onset and peak searches, as iNM's NMFindOnset / NMFindPeak --------------------

def test_peak_needs_the_event_still_rising():
    # A small bump past the crossing that falls back below it: no peak
    y = np.zeros(200)
    y[100:] = 1.0  # the crossing at 100
    y[101], y[102] = 1.05, 1.02
    y[103:] = 0.8  # back below the crossing's value
    assert nm_math.find_event_peak(y, 0.0, 1.0, 100.0, "positive", 3.0, 1.0, 50.0) is None
    # Rising beyond it, then falling away: its peak
    y = np.concatenate([np.zeros(100), np.linspace(1, 3, 10), np.linspace(3, 0, 30), np.zeros(60)])
    t = nm_math.find_event_peak(y, 0.0, 1.0, 100.0, "positive", 3.0, 1.0, 50.0)
    assert t is not None and 105 <= t <= 110
    # Negative: the same, mirrored
    t = nm_math.find_event_peak(-y, 0.0, 1.0, 100.0, "negative", 3.0, 1.0, 50.0)
    assert t is not None and 105 <= t <= 110


def test_peak_window_inside_the_limit():
    # The peak at 110 is found only if its window (it and 3 points after)
    # fits: iNM ends the search at the limit less the window's extra points
    y = np.concatenate([np.zeros(100), np.linspace(1, 3, 10), np.linspace(3, 0, 30), np.zeros(60)])
    assert nm_math.find_event_peak(y, 0.0, 1.0, 100.0, "positive", 3.0, 1.0, 14.0) == 110.0
    assert nm_math.find_event_peak(y, 0.0, 1.0, 100.0, "positive", 3.0, 1.0, 13.0) is None


def test_window_points_and_sample_stdv():
    # floor(avg/dx) + 1 points; e.g. 0.3 / 0.1 is 3 (not 2, float); sample stdv
    assert nm_math._window_points(0.5, 0.05) == 10
    assert nm_math._window_points(0.3, 0.1) == 3
    assert nm_math._window_points(0.0, 0.1) == 1
    mean, std = nm_math._window_stats(np.array([1.0, 2.0, 3.0, np.nan]), 0, 3)
    assert mean == 2.0 and std == pytest.approx(1.0)  # NaN left out; n - 1


def test_onset_back_at_the_baseline():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.05, 300)
    y[150:] += np.linspace(0, 30, 150)  # rises from 150
    assert nm_math.find_event_onset(y, 0.0, 1.0, 170.0, "positive", 5.0, 1.0, 60.0) == 150.0
    # Mirrored
    assert nm_math.find_event_onset(-y, 0.0, 1.0, 170.0, "negative", 5.0, 1.0, 60.0) == 150.0
    # Not back at the baseline within the limit: none
    assert nm_math.find_event_onset(y, 0.0, 1.0, 290.0, "positive", 5.0, 1.0, 20.0) is None
