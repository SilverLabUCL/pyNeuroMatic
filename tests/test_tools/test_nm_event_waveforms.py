"""nm.event.waveforms (#670): each event's waveform, aligned on its crossing,
onset or peak at x = 0, saved as a data series (EVT_; the rejected events'
xEVT_) in the subfolder or the folder; replaced when made again; deleted
with the subfolder's arrays in the folder."""

import math

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools import nm_tool_event as event_module

DT = 0.1


def _run(events=((30, 90), (60,)), rejected_at=None):
    """Series Record, A x 2 epochs (0.1 ms, 200 ms): negative events (-14
    pA); a run (threshold 5, refractory 5). *rejected_at*: an event so near
    the end that its peak isn't found (rejected)."""
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=len(events),
                                   n_points=2000)
    x = np.arange(2000) * DT
    rng = np.random.default_rng(0)
    for t0s, data in zip(events, series.channels["A"].data):
        y = rng.normal(0, 0.2, 2000)
        for t0 in t0s + ((rejected_at,) if rejected_at and data is series.channels["A"].data[0]
                         else ()):
            t = x - t0
            y += np.where(t > 0, -20 * (np.exp(-t / 5) - np.exp(-t / 0.5)), 0)
        data.nparray = y
        data.xscale.delta = DT
        data.xscale.units = "ms"
        data.yscale.units = "pA"
    ev = nm.event
    ev.polarity, ev.threshold, ev.refractory = "negative", 5.0, 5.0
    ev.run_selection(series, channel="A", epochs="all")
    nm.command_history.clear()
    return nm, folder, series, ev.toolfolder


def _commands(nm):
    return [e["command"] for e in nm.command_history.buffer]


def test_in_the_subfolder_one_command():
    nm, folder, series, tf = _run()
    made = nm.event.waveforms(tf, before=2.0, after=20.0)
    assert [d.name for d in made] == ["EVT_A0", "EVT_A1", "EVT_A2"]
    assert all(d.name in tf.data for d in made) and "EVT_" in tf.dataseries
    assert _commands(nm) == [
        "nm.event.waveforms(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'], "
        "before=2.0, after=20.0)"]
    first = made[0]
    assert first.xscale.start == pytest.approx(-2.0) and first.xscale.delta == DT
    assert len(first.nparray) == 221 and first.yscale.units == "pA"
    # Aligned on the crossing at 0: its value there is the crossing's y
    crossing = tf.data["EV_y"].nparray[0]
    assert first.nparray[20] == pytest.approx(crossing, abs=0.5)
    assert event_module.waveforms_prefix_of(tf) == "EVT_"
    assert tf.notes[-1]["note"] == ("Event waveforms: EVT_ (in the subfolder): 3 events, "
                                    "2 before to 20 after their crossing")
    assert str(first.notes[0]["note"]).startswith(
        "NMEvent waveform: RecordA0, an event at 30.2 (its crossing at 0)")


@pytest.mark.parametrize("align", ["onset", "peak"])
def test_aligned_on_onset_or_peak(align):
    nm, folder, series, tf = _run()
    made = nm.event.waveforms(tf, before=2.0, after=20.0, align=align)
    times = tf.data["EV_" + align].nparray
    ys = tf.data["EV_%s_y" % align].nparray
    for data, t, y in zip(made, times, ys):
        assert data.nparray[20] == pytest.approx(y, abs=0.5)  # at 0: its onset/peak
    assert _commands(nm)[-1].endswith("before=2.0, after=20.0, align=%r)" % align)


def test_left_out_and_said():
    """A window outside the recording: left out, and the note says how many."""
    nm, folder, series, tf = _run(events=((5, 90), (60,)))
    made = nm.event.waveforms(tf, before=10.0, after=20.0)
    assert len(made) == 2  # the event at 5 ms: no 10 ms before it
    assert tf.notes[-1]["note"].endswith("; left out: 1 not within the recording")
    with pytest.raises(ValueError):
        nm.event.waveforms(tf, before=300.0, after=20.0)  # none fit


def test_the_rejected_events_too():
    nm, folder, series, tf = _run(rejected_at=199.0)  # no peak within the trace
    assert len(tf.data["EVR_x"].nparray) == 1
    made = nm.event.waveforms(tf, before=2.0, after=0.5, rejected=True)
    assert [d.name for d in made] == ["EVT_A0", "EVT_A1", "EVT_A2", "xEVT_A0"]
    assert event_module.waveforms_prefix_of(tf, rejected=True) == "xEVT_"
    assert "xEVT_" in tf.dataseries
    assert _commands(nm)[-1].endswith("rejected=True)")


def test_made_again_replaced():
    nm, folder, series, tf = _run()
    nm.event.waveforms(tf, before=2.0, after=20.0)
    made = nm.event.waveforms(tf, before=1.0, after=5.0)
    names = [n for n in tf.data.keys() if n.startswith("EVT_")]
    assert names == ["EVT_A0", "EVT_A1", "EVT_A2"] and len(made[0].nparray) == 61


def test_in_the_folder_and_its_prefix():
    """Save to the folder: a data series there; another subfolder's (or the
    user's) EVT_ isn't replaced: EVT1_."""
    nm, folder, series, tf = _run()
    nm.event.waveforms_to = "folder"
    made = nm.event.waveforms(tf, before=2.0, after=20.0)
    assert [d.name for d in made] == ["EVT_A0", "EVT_A1", "EVT_A2"]
    assert all(d.name in folder.data for d in made) and "EVT_" in folder.dataseries
    assert not [n for n in tf.data.keys() if n.startswith("EVT")]
    assert nm.event.waveforms_destination(tf) == ("folder", "EVT_")  # its own: again
    # Another run's subfolder: EVT1_
    nm.event.run_selection(series, channel="A", epochs="all")
    other = nm.event.toolfolder
    assert nm.event.waveforms_destination(other) == ("folder", "EVT1_")
    made = nm.event.waveforms(other, before=2.0, after=20.0)
    assert made[0].name == "EVT1_A0" and "EVT_A0" in folder.data
    # Moved to the subfolder: the folder's removed
    made = nm.event.waveforms(other, before=2.0, after=20.0, to="subfolder")
    assert made[0].name in other.data and "EVT1_A0" not in folder.data


def test_delete_waveforms_in_the_folder():
    nm, folder, series, tf = _run()
    nm.event.waveforms_to = "folder"
    nm.event.waveforms(tf, before=2.0, after=20.0)
    nm.command_history.clear()
    deleted = nm.event.delete_waveforms(tf)
    assert deleted == ["EVT_A0", "EVT_A1", "EVT_A2"]
    assert not [n for n in folder.data.keys() if n.startswith("EVT")]
    assert "EVT_" not in folder.dataseries
    assert event_module.waveforms_prefix_of(tf) is None
    assert _commands(nm) == [
        "nm.event.delete_waveforms(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'])"]


def test_not_taken_for_spike_waveforms():
    """An Event subfolder's waveform note isn't Spike's ("Waveforms: ")."""
    from pyneuromatic.tools.nm_tool_spike import waveform_prefix
    nm, folder, series, tf = _run()
    nm.event.waveforms(tf, before=2.0, after=20.0)
    assert waveform_prefix(tf) is None


def test_bad_arguments():
    nm, folder, series, tf = _run()
    for kwargs in ({"before": 0.0, "after": 1.0}, {"before": 1.0, "after": -1.0},
                   {"before": 1.0, "after": 1.0, "align": "foot"},
                   {"before": 1.0, "after": 1.0, "to": "elsewhere"}):
        with pytest.raises(ValueError):
            nm.event.waveforms(tf, **kwargs)
    assert math.isinf(nm.event.xbgn)


def test_a_typed_prefix():
    nm, folder, series, tf = _run(rejected_at=199.0)
    made = nm.event.waveforms(tf, before=2.0, after=0.5, rejected=True, prefix="PSC_")
    assert [d.name for d in made] == ["PSC_A0", "PSC_A1", "PSC_A2", "xPSC_A0"]
    assert _commands(nm)[-1].endswith("rejected=True, prefix='PSC_')")
    made = nm.event.waveforms(tf, before=2.0, after=0.5, prefix="PSC_")  # again: its own
    assert made[0].name == "PSC_A0"
    # In use by other arrays: refused, nothing changed
    nm.event.waveforms_to = "folder"
    with pytest.raises(ValueError, match="Record is in use in the folder"):
        nm.event.waveforms(tf, before=2.0, after=20.0, prefix="Record")
    assert "PSC_A0" in tf.data
    for bad in ("2PSC", "PSC A", ""):
        with pytest.raises(ValueError, match="isn't a data series prefix"):
            nm.event.waveforms_destination(tf, prefix=bad)


def test_edge_padding():
    """At an edge: "pad" keeps the event, NaN where the window is outside."""
    nm, folder, series, tf = _run(events=((5, 90), (60,)))
    made = nm.event.waveforms(tf, before=10.0, after=20.0, edge="pad")
    assert len(made) == 3
    first = made[0]  # the event at ~5.2 ms: ~48 points before the recording
    assert np.isnan(first.nparray[:40]).all() and np.isfinite(first.nparray[60:]).all()
    assert len(first.nparray) == 301 and first.xscale.start == pytest.approx(-10.0)
    assert "; 1 padded with NaN (at an edge)" in tf.notes[-1]["note"]
    assert _commands(nm)[-1].endswith("edge='pad')")


def test_clipped_at_the_next_event():
    """NaN from the next event's crossing on; the trace's last isn't clipped."""
    nm, folder, series, tf = _run(events=((30, 42), (60,)))
    x0 = tf.data["EV_x"].nparray
    made = nm.event.waveforms(tf, before=2.0, after=20.0, clip_to_next=True)
    first = made[0]
    gap = x0[1] - x0[0]  # ~12 ms to the next crossing
    rel = first.xscale.start + first.xscale.delta * np.arange(len(first.nparray))
    assert np.isnan(first.nparray[rel >= gap - 1e-9]).all()
    assert np.isfinite(first.nparray[rel < gap - 0.15]).all()
    assert np.isfinite(made[1].nparray).all() and np.isfinite(made[2].nparray).all()
    assert "; 1 clipped at the next event" in tf.notes[-1]["note"]
    assert _commands(nm)[-1].endswith("clip_to_next=True)")


@pytest.mark.parametrize("x_origin, first_x", [("event", -2.0), ("start", 0.0),
                                                ("recording", None)])
def test_x_origin(x_origin, first_x):
    """A waveform's x: 0 at the event (default), starting at 0, or as recorded."""
    nm, folder, series, tf = _run()
    made = nm.event.waveforms(tf, before=2.0, after=20.0, x_origin=x_origin)
    if first_x is None:  # as recorded: the event's time, less 2
        first_x = round(tf.data["EV_x"].nparray[0] / DT) * DT - 2.0
    assert made[0].xscale.start == pytest.approx(first_x)
    assert made[0].xscale.delta == DT and len(made[0].nparray) == 221
    command = _commands(nm)[-1]
    assert command.endswith("x_origin=%r)" % x_origin) == (x_origin != "event")
    with pytest.raises(ValueError):
        nm.event.waveforms(tf, before=2.0, after=20.0, x_origin="zero")


# --- Intervals (#670) ---------------------------------------------------------


def test_intervals_within_each_epoch():
    nm, folder, series, tf = _run(events=((30, 50, 90), (60, 70)))
    intervals = nm.event.intervals(tf)
    assert [list(np.round(a, 1)) for a in intervals] == [[20.0, 40.0], [10.1]]
    assert [len(a) for a in nm.event.intervals(tf, xbgn=40.0)] == [1, 1]  # 50-90; 60-70


def test_intervals_array():
    # EV_intervals: a row per event, the time since its epoch's event before
    nm, folder, series, tf = _run(events=((30, 50, 90), (60, 70)))
    data = tf.data.get("EV_intervals")
    assert data.xscale is not None and data.yscale.units == "ms"
    assert data.yscale.label == "Interval"
    values = data.nparray
    assert np.isnan(values[0]) and np.isnan(values[3])  # each epoch's first
    assert list(np.round(values[[1, 2, 4]], 1)) == [20.0, 40.0, 10.1]
    # Kept up to date: deleting the middle event of epoch 0
    x = tf.data.get("EV_x").nparray[1]
    nm.event.delete_event(tf, series.channels["A"].data[0], x)
    values = tf.data.get("EV_intervals").nparray
    assert len(values) == 4 and np.isnan(values[0])
    assert round(values[1], 1) == 60.0


def test_intervals_histogram_one_command():
    nm, folder, series, tf = _run(events=((30, 50, 90), (60, 70)))
    h = nm.event.intervals_histogram(tf, binwidth=10.0)
    assert h.name == "H_EV_intervals" and h.name in tf.data
    assert list(h.nparray) == [1, 1, 1] and h.xscale.start == 10.0 and h.xscale.delta == 10.0
    assert h.xscale.units == "ms" and h.yscale.label == "Count"
    assert _commands(nm) == [
        "nm.event.intervals_histogram(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'], "
        "binwidth=10.0)"]
    assert h.notes[0]["note"] == ("NMEvent intervals: binwidth=10, bins=3, count; "
                                  "3 intervals in 2 epochs")
    # Again: replaced; probability adds up to 1
    h = nm.event.intervals_histogram(tf, bins=4, output_mode="probability")
    assert [n for n in tf.data.keys() if n.startswith("H_EV_")] == ["H_EV_intervals"]
    assert h.nparray.sum() == pytest.approx(1.0) and len(h.nparray) == 4
    # An interval range
    h = nm.event.intervals_histogram(tf, binwidth=10.0, min_interval=15.0)
    assert h.nparray.sum() == 2  # 20 and 40, not 10.1
    assert "intervals 15 to inf, count;" in h.notes[0]["note"]


def test_intervals_histogram_none_and_bad():
    nm, folder, series, tf = _run(events=((30,), (60,)))  # one event per epoch
    assert nm.event.intervals_histogram(tf) is None
    for kwargs in ({"output_mode": "density"}, {"bins": 0}, {"binwidth": -1.0}):
        with pytest.raises(ValueError):
            nm.event.intervals_histogram(tf, **kwargs)


def test_time_histogram_one_command():
    nm, folder, series, tf = _run(events=((30, 50, 90), (60, 70)))
    assert nm.event.epochs_analysed(tf) == 2
    h = nm.event.time_histogram(tf, binwidth=50.0, xbgn=0.0, xend=200.0)
    assert h.name == "H_EV_time" and h.name in tf.data
    assert list(h.nparray) == [1, 4, 0, 0]
    assert h.xscale.start == 0.0 and h.xscale.delta == 50.0
    assert h.xscale.units == "ms" and h.xscale.label == "Time"
    assert h.yscale.label == "Count"
    assert _commands(nm) == [
        "nm.event.time_histogram(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'], "
        "binwidth=50.0, xbgn=0.0, xend=200.0)"]
    assert h.notes[0]["note"] == ("NMEvent time histogram: binwidth=50, bins=4, "
                                  "x 0 to 200, count; 5 events in 2 epochs")
    # Again: replaced. Rate: count / (2 epochs x 50 ms), in Hz
    h = nm.event.time_histogram(tf, binwidth=50.0, xbgn=0.0, xend=200.0,
                                output_mode="rate")
    assert [n for n in tf.data.keys() if n.startswith("H_EV_")] == ["H_EV_time"]
    assert list(h.nparray) == [10.0, 40.0, 0.0, 0.0]
    assert h.yscale.label == "Rate" and h.yscale.units == "Hz"
    # Probability: count / epochs
    h = nm.event.time_histogram(tf, binwidth=50.0, xbgn=0.0, xend=200.0,
                                output_mode="probability")
    assert list(h.nparray) == [0.5, 2.0, 0.0, 0.0]
    # No range: the range searched, within the data (0 to 200 ms); the last
    # bin ends there (none past it)
    lo, hi = nm.event.time_range(tf)
    assert (lo, hi) == pytest.approx((0.0, 200.0))
    h = nm.event.time_histogram(tf, binwidth=50.0)
    assert len(h.nparray) == 4 and h.xscale.start == 0.0
    h = nm.event.time_histogram(tf, binwidth=30.0)  # 0, 30... 180 to 210
    assert len(h.nparray) == 7 and h.nparray.sum() == 5
    h = nm.event.time_histogram(tf, bins=4)
    assert h.xscale.start == pytest.approx(lo) and h.nparray.sum() == 5
    assert h.xscale.start + 4 * h.xscale.delta == pytest.approx(hi)


def test_time_histogram_epochs_without_events_count():
    # An epoch with no events still counts toward the rate
    nm, folder, series, tf = _run(events=((30, 50), ()))
    assert nm.event.epochs_analysed(tf) == 2
    h = nm.event.time_histogram(tf, binwidth=100.0, xbgn=0.0, xend=200.0,
                                output_mode="rate")
    assert list(h.nparray) == [10.0, 0.0]  # 2 / (2 x 100 ms)


def test_time_histogram_none_and_bad():
    nm, folder, series, tf = _run(events=((), ()))
    assert nm.event.time_histogram(tf) is None and "H_EV_time" not in tf.data
    nm, folder, series, tf = _run()
    for bad in ({"output_mode": "isi"}, {"bins": 0}, {"binwidth": -1.0},
                {"xbgn": 100.0, "xend": 50.0}):
        with pytest.raises(ValueError):
            nm.event.time_histogram(tf, **bad)


def test_stats_measures_the_waveforms():
    # #670: the waveforms (in the folder) are a data series Stats measures
    nm, folder, series, tf = _run(events=((30, 90), (60,)))
    waves = nm.event.waveforms(tf, 2.0, 20.0, to="folder")
    assert len(waves) == 3 and "EVT_" in folder.dataseries
    nm.tool_add("stats")
    nm.stats.windows["w0"].func = "min"
    nm.stats.results_to_numpy = True
    nm.stats.run_selection(folder.dataseries["EVT_"], channel="A", epochs="all")
    stf = folder.toolfolders["Stats_EVT_A_All_0"]
    mins = [n for n in stf.data.keys() if n.startswith("ST_w0_min") and n.endswith("_y")]
    values = stf.data.get(mins[0]).nparray
    assert len(values) == 3 and all(v < -5 for v in values)  # each event's peak


def test_histogram_one_command():
    nm, folder, series, tf = _run(events=((30, 50, 90), (60, 70)))
    result = nm.event.histogram(tf, "EV_intervals", binwidth=10.0)
    h = tf.data.get("H_EV_intervals")
    assert result["n"] == 3 and h.nparray.sum() == 3  # NaN (each epoch's first) left out
    assert h.xscale.delta == 10.0 and h.xscale.units == "ms"
    assert _commands(nm) == [
        "nm.event.histogram(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'], "
        "'EV_intervals', binwidth=10.0)"]
    assert h.notes[0]["note"].startswith("NMHistogram(array=EV_intervals, binwidth=10")
    # A rejection column, a row array; again: replaced
    nm.event.histogram(tf, "EV_count", bins=2, pad=0)
    assert tf.data.get("H_EV_count").nparray.sum() == 2
    nm.event.histogram(tf, "EV_count", bins=3, pad=0)
    assert len(tf.data.get("H_EV_count").nparray) == 3


def test_histogram_of_a_rejection_column():
    nm, folder, series, tf = _run(rejected_at=199.0)
    assert len(tf.data.get("EVR_x").nparray) == 1
    nm.event.histogram(tf, "EVR_x", binwidth=10.0)
    assert tf.data.get("H_EVR_x").nparray.sum() == 1


def test_histogram_bad():
    nm, folder, series, tf = _run()
    for name in ("SP_count", "EV_data_names", "H_EV_time"):
        with pytest.raises(ValueError):
            nm.event.histogram(tf, name)
    with pytest.raises(KeyError):
        nm.event.histogram(tf, "EV_nothing")
    with pytest.raises(ValueError):
        nm.event.histogram(tf, "EV_x", output="rate")
