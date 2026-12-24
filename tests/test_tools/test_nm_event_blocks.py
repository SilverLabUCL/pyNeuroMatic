"""Event searches in blocks (#688): the sliding baseline, onset and peak
searches compute their window statistics for blocks of points at once, not
a point at a time; the results as the point-by-point searches' (here, the
reference ones below), across blocks, with NaNs and at the data's edges."""
import math

import numpy as np
import pytest

from pyneuromatic.core import nm_math
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_tool_utilities import find_events_nmdata


# --- The point-by-point searches, as before #688 -------------------------------

def _sliding_reference(y, xstart, dx, polarity, mode, threshold, baseline_avg,
                       baseline_dt, refractory=0.0, xbgn=None, xend=None,
                       max_events=0, slope=False):
    n = len(y)
    i0 = 0 if xbgn is None else max(0, round((xbgn - xstart) / dx))
    i1 = n - 1 if xend is None else min(n - 1, round((xend - xstart) / dx))
    h = max(0, round(baseline_avg / dx / 2)) if baseline_avg > 0 else 0
    dt = max(1, round(baseline_dt / dx))
    ref = max(0, round(refractory / dx))
    neg = polarity == "negative"
    events = []
    t0 = i0
    while t0 <= i1:
        det = t0 + dt
        if det > i1 or det >= n:
            break
        if h == 0:
            avg, std = y[t0], 0.0
        else:
            w = y[max(0, t0 - h):min(n - 1, t0 + h) + 1]
            avg = float(np.mean(w))
            std = float(np.std(w, ddof=1)) if mode == "nstdv" and w.size > 1 else 0.0
        offset = threshold * std if mode == "nstdv" else threshold
        crossed = y[det] <= avg - offset if neg else y[det] >= avg + offset
        if crossed and slope:
            if det < 1 or det + 1 >= n:
                crossed = False
            elif neg:
                crossed = y[det - 1] > y[det] > y[det + 1]
            else:
                crossed = y[det - 1] < y[det] < y[det + 1]
        if crossed:
            events.append(xstart + det * dx)
            if max_events and len(events) >= max_events:
                break
            t0 = det + max(1, ref)
        else:
            t0 += 1
    return events


def _onset_reference(y, xstart, dx, t, polarity, avg, nstdv, limit):
    n = len(y)
    k = nm_math._window_points(avg, dx)
    ibgn = max(0, round((t - limit - xstart) / dx)) + k
    iend = min(n - 1, round((t - xstart) / dx))
    for i in range(iend, ibgn, -1):
        mean, std = nm_math._window_stats(y, i - k, i)
        level = mean - nstdv * std if polarity == "negative" else mean + nstdv * std
        if math.isfinite(level) and (y[i] >= level if polarity == "negative"
                                     else y[i] <= level):
            return xstart + i * dx
    return None


def _peak_reference(y, xstart, dx, t, polarity, avg, nstdv, limit):
    n = len(y)
    k = nm_math._window_points(avg, dx)
    ibgn = min(n - 1, max(0, round((t - xstart) / dx)))
    iend = min(n, round((t + limit - xstart) / dx)) - k
    for i in range(ibgn + 1, iend):
        mean, std = nm_math._window_stats(y, i, i + k)
        level = mean - nstdv * std if polarity == "negative" else mean + nstdv * std
        if not math.isfinite(level):
            continue
        if polarity == "negative":
            if mean < y[ibgn] and y[i] <= level:
                return xstart + i * dx
        elif mean > y[ibgn] and y[i] >= level:
            return xstart + i * dx
    return None


def _noisy(seed, n, nans=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1, n).cumsum() * 0.1 + rng.normal(0, 1, n)
    if nans:
        y[rng.integers(0, n, nans)] = np.nan
    return y


# --- As the point-by-point searches ------------------------------------------

@pytest.mark.parametrize("seed", range(12))
def test_sliding_baseline_as_point_by_point(seed):
    rng = np.random.default_rng(100 + seed)
    y = _noisy(seed, int(rng.integers(50, 4000)), nans=5 if seed % 3 == 0 else 0)
    for mode in ("threshold", "nstdv"):
        for polarity in ("negative", "positive"):
            kw = dict(polarity=polarity, mode=mode, threshold=float(rng.uniform(0.5, 3)),
                      baseline_avg=float(rng.choice([0, 0.4, 2.0])) if mode == "threshold"
                      else float(rng.choice([0.4, 2.0])),
                      baseline_dt=float(rng.integers(1, 10)) * 0.1,
                      refractory=float(rng.integers(0, 5)) * 0.1,
                      max_events=int(rng.choice([0, 1, 3])), slope=bool(seed % 2))
            assert (nm_math.find_events_sliding_baseline(y, 1.5, 0.1, **kw)
                    == _sliding_reference(y, 1.5, 0.1, **kw))


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("search", ["onset", "peak"])
def test_onset_and_peak_as_point_by_point(seed, search):
    """Long limits (blocks of 64, 128, ... points), NaNs in some windows,
    times near the data's edges."""
    rng = np.random.default_rng(200 + seed)
    n = int(rng.integers(20, 3000))
    y = _noisy(seed, n, nans=10 if seed % 2 else 0)
    func = nm_math.find_event_onset if search == "onset" else nm_math.find_event_peak
    reference = _onset_reference if search == "onset" else _peak_reference
    for _ in range(20):
        t = 1.5 + float(rng.uniform(-1, n * 0.1 + 1))
        args = (str(rng.choice(["negative", "positive"])), float(rng.choice([0, 0.1, 0.3, 1.0])),
                float(rng.uniform(0, 2)), float(rng.integers(1, 400)) * 0.1)
        assert func(y, 1.5, 0.1, t, *args) == reference(y, 1.5, 0.1, t, *args)


def test_found_beyond_the_first_block():
    """A crossing, onset and peak hundreds of points from where each
    search starts: in a later block."""
    y = np.zeros(2000)
    y[1500:] = -10.0  # a step down at 1500
    assert nm_math.find_events_sliding_baseline(
        y, 0.0, 1.0, "negative", "threshold", 5.0, 0.0, 1.0) == [1500.0]
    y = np.maximum(np.arange(2000.0) - 300, 0)  # rising from 300: its foot 700 back
    assert nm_math.find_event_onset(y, 0.0, 1.0, 1000.0, "positive", 3.0, 0.0, 900.0) == 300.0
    y = np.arange(2000.0)  # rising until 1600, then falling
    y[1600:] = 1600 - (y[1600:] - 1600)
    # 1599: its window's (1599, 1600, 1599, 1598) mean no more than it
    assert nm_math.find_event_peak(y, 0.0, 1.0, 10.0, "positive", 3.0, 0.0, 1900.0) == 1599.0


def test_a_window_of_nans_skipped():
    """A window of all NaNs (its level NaN) is passed over, as before."""
    y = np.zeros(400)
    y[100:110] = np.nan
    y[50] = 2.0  # onset search back from 120: at the NaNs, then 50's window
    found = nm_math.find_event_onset(y, 0.0, 1.0, 120.0, "positive", 3.0, 0.0, 100.0)
    assert found == _onset_reference(y, 0.0, 1.0, 120.0, "positive", 3.0, 0.0, 100.0)


def test_float32_data_as_float64():
    """float32 data (as from Igor files): the same events as float64."""
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo", select=False)
    y = _noisy(7, 5000).astype(np.float32)
    single = folder.data.new("Single", nparray=y, xscale={"start": 0.0, "delta": 0.1})
    double = folder.data.new("Double", nparray=y.astype(float), xscale={"start": 0.0, "delta": 0.1})
    kw = dict(algorithm="threshold", value=2.0, polarity="positive")
    a, b = find_events_nmdata(single, **kw), find_events_nmdata(double, **kw)
    assert a["detect_times"] and a["detect_times"] == b["detect_times"]
    assert a["reject_times"] == b["reject_times"]
