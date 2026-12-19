"""The Event tool's core, as Spike's and Fit's (#656): run_selection into an
Event subfolder (Event_Record_A_All_0) with a run note; an event table (EV_x,
EV_onset, EV_peak, EV_base, each time's y, EV_epoch; no amplitude, #668), a
rejection table (EVR_) and a
row per epoch (EV_count, EV_reject_count, EV_rate, EV_epoch_num,
EV_data_names); save_event, reject_event, delete_event and new_results, each
one command; Level detection; Overwrite off by default."""

import math

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_tool_event import NMToolEvent, NMToolEventConfig, event_baseline

DT = 0.1  # ms
N = 2000  # 200 ms
TAU_DECAY, TAU_RISE, SIZE = 3.0, 0.5, 20.0
# A difference of exponentials peaks this long after its start, at this fraction
T_PEAK = math.log(TAU_DECAY / TAU_RISE) * TAU_DECAY * TAU_RISE / (TAU_DECAY - TAU_RISE)
PEAK = math.exp(-T_PEAK / TAU_DECAY) - math.exp(-T_PEAK / TAU_RISE)
EVENTS = {0: (30.0, 90.0, 150.0), 1: (40.0, 160.0)}  # each epoch's events (ms)


def _trace(times, sign=-1.0, seed=0):
    x = np.arange(N) * DT
    y = np.random.default_rng(seed).normal(0.0, 0.1, N)  # a little noise
    for t0 in times:
        k = x >= t0
        y[k] += sign * SIZE * (np.exp(-(x[k] - t0) / TAU_DECAY) - np.exp(-(x[k] - t0) / TAU_RISE))
    return y


def _demo(command_history=False, sign=-1.0):
    """Record: channel A, 2 epochs of negative events (EVENTS); Set0 = E1."""
    nm = NMManager(quiet=True, command_history=command_history)
    nm.tool_add("event")
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=N)
    for e, data in enumerate(series.channels["A"].data):
        data.nparray = _trace(EVENTS[e], sign, seed=e)
        data.xscale.delta, data.xscale.units, data.yscale.units = DT, "ms", "pA"
    series.epochs.sets.add("Set0", ["E1"])
    _settings(nm.event, "negative" if sign < 0 else "positive")
    return nm, folder, series


def _settings(ev, polarity="negative"):
    ev.polarity = polarity
    ev.algorithm = "threshold"
    ev.threshold = 5.0
    ev.baseline_avg, ev.baseline_dt = 1.0, 2.0
    ev.onset_search, ev.onset_avg, ev.onset_nstdv, ev.onset_limit = True, 0.5, 2.0, 3.0
    ev.peak_search, ev.peak_avg, ev.peak_nstdv, ev.peak_limit = True, 0.3, 1.0, 5.0


def _col(tf, name):
    return np.asarray(tf.data[name].nparray, dtype=float)


def test_registered_and_defaults():
    nm = NMManager(quiet=True)
    nm.tool_add("event")
    assert isinstance(nm.event, NMToolEvent)
    assert NMToolEvent.TOOLFOLDER_PREFIX == "Event_"
    config = NMToolEventConfig()
    assert config.overwrite is False and config.results_all_epochs is False
    assert config.level == 0.0


def test_a_run_on_a_data_series():
    nm, folder, series = _demo(command_history=True)
    nm.command_history.clear()
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    assert tf.name == "Event_Record_A_All_0"
    assert [e["command"] for e in nm.command_history.buffer] == [
        "nm.event.run_selection(nm.folders['Demo'].dataseries['Record'], channel='A', "
        "epochs='all')"]
    note = str(list(tf.notes)[0]["note"])
    assert note.startswith("NMEvent: Record, channel A, epochs all (n=2); threshold 5, negative;")
    assert "baseline avg 1, dt 2" in note and "x -inf to inf" in note
    # The event table: a row per event, in epoch then time order
    starts = [t for e in (0, 1) for t in EVENTS[e]]
    x, epoch = _col(tf, "EV_x"), _col(tf, "EV_epoch")
    assert list(epoch) == [0, 0, 0, 1, 1]
    for row, t0 in enumerate(starts):
        assert t0 <= x[row] <= t0 + 1.0  # crossing 5 pA early in its rise
        assert _col(tf, "EV_onset")[row] == pytest.approx(t0, abs=0.6)
        assert _col(tf, "EV_peak")[row] == pytest.approx(t0 + T_PEAK, abs=0.5)
        assert _col(tf, "EV_base")[row] == pytest.approx(0.0, abs=0.3)
        # The peak's y less the baseline: the event's size here (isolated)
        assert (_col(tf, "EV_peak_y")[row] - _col(tf, "EV_base")[row]
                == pytest.approx(-SIZE * PEAK, abs=0.8))
    assert tf.data["EV_x"].yscale.units == "ms" and tf.data["EV_peak_y"].yscale.units == "pA"
    assert "EV_amp" not in tf.data  # no amplitude (#668)
    # A row per epoch
    assert list(_col(tf, "EV_count")) == [3, 2]
    assert list(_col(tf, "EV_reject_count")) == [0, 0]
    np.testing.assert_allclose(_col(tf, "EV_rate"), [3 / 0.2, 2 / 0.2])  # Hz, 200 ms
    assert list(tf.data["EV_epoch_num"].nparray) == [0, 1]
    assert list(tf.data["EV_data_names"].nparray) == ["RecordA0", "RecordA1"]
    assert len(_col(tf, "EVR_x")) == 0


def test_a_data_set():
    nm, folder, series = _demo()
    folder.data.sets.add("Set0", ["RecordA1"])
    nm.event.run_selection(folder, data="Set0")
    tf = nm.event.toolfolder
    assert tf.name == "Event_Data_S0_0"
    assert list(_col(tf, "EV_count")) == [2]
    assert list(tf.data["EV_data_names"].nparray) == ["RecordA1"]


def test_onset_and_peak_not_searched():
    nm, folder, series = _demo()
    nm.event.onset_search = nm.event.peak_search = False
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    assert np.isnan(_col(tf, "EV_onset")).all() and np.isnan(_col(tf, "EV_peak")).all()
    assert np.isnan(_col(tf, "EV_peak_y")).all()  # no peak, no peak y
    assert np.isfinite(_col(tf, "EV_base")).all()


def test_rejections():
    """An event whose peak isn't found goes in the rejection table."""
    nm, folder, series = _demo()
    nm.event.peak_limit = 0.05  # too short to find a peak
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    assert len(_col(tf, "EV_x")) == 0
    assert list(_col(tf, "EVR_epoch")) == [0, 0, 0, 1, 1]
    assert list(_col(tf, "EV_reject_count")) == [3, 2]
    assert list(_col(tf, "EV_count")) == [0, 0]
    assert np.isfinite(_col(tf, "EVR_onset")).all()  # found before the peak failed
    assert np.isnan(_col(tf, "EVR_peak")).all()


def test_one_row_per_epoch():
    nm, folder, series = _demo()
    nm.event.results_all_epochs = True
    nm.event.run_selection(series, channel="A", epochs="Set0")  # E1 only
    tf = nm.event.toolfolder
    assert list(tf.data["EV_data_names"].nparray) == ["", "RecordA1"]
    assert list(tf.data["EV_epoch_num"].nparray) == [0, 1]
    count = _col(tf, "EV_count")
    assert math.isnan(count[0]) and count[1] == 2
    assert list(_col(tf, "EV_epoch")) == [1, 1]


def test_overwrite_off_by_default():
    nm, folder, series = _demo()
    nm.event.run_selection(series, channel="A", epochs="all")
    nm.event.run_selection(series, channel="A", epochs="all")
    assert nm.event.toolfolder.name == "Event_Record_A_All_1"


def test_recorded_commands_run_again():
    nm, folder, series = _demo(command_history=True)
    nm.command_history.clear()
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    data = series.channels["A"].data[1]
    nm.event.reject_event(tf, data, float(_col(tf, "EV_x")[3]))
    commands = [e["command"] for e in nm.command_history.buffer]
    other, other_folder, _series = _demo()
    for command in commands:
        exec(command, {"nm": other})
    again = other_folder.toolfolders[tf.name]
    for name in ("EV_x", "EV_peak_y", "EVR_x", "EV_count", "EV_reject_count"):
        np.testing.assert_allclose(_col(again, name), _col(tf, name))


# --- Editing a subfolder's events -----------------------------------------------

@pytest.fixture
def run():
    nm, folder, series = _demo(command_history=True)
    nm.event.run_selection(series, channel="A", epochs="all")
    return nm, nm.event.toolfolder, series.channels["A"].data


def _commands(nm, since):
    return [e["command"] for e in nm.command_history.buffer][since:]


def test_reject_then_save_and_delete(run):
    nm, tf, data = run
    ev = nm.event
    x0 = _col(tf, "EV_x").copy()
    count = len(nm.command_history.buffer)
    # Reject E1's second event: moved to the rejections, E0's untouched
    rejected = ev.reject_event(tf, data[1], float(x0[4]))
    assert rejected["x"] == pytest.approx(x0[4])
    assert list(_col(tf, "EV_x")) == list(x0[:4])
    assert list(_col(tf, "EVR_x")) == [x0[4]] and list(_col(tf, "EVR_epoch")) == [1]
    assert list(_col(tf, "EV_count")) == [3, 1] and list(_col(tf, "EV_reject_count")) == [0, 1]
    np.testing.assert_allclose(_col(tf, "EV_rate"), [15, 5])
    # Save it again: back in the table, in time order
    ev.save_event(tf, data[1], float(x0[4]))
    np.testing.assert_allclose(_col(tf, "EV_x"), x0)
    assert len(_col(tf, "EVR_x")) == 0
    # Delete E0's first
    assert ev.delete_event(tf, data[0], float(x0[0]))
    np.testing.assert_allclose(_col(tf, "EV_x"), x0[1:])
    assert list(_col(tf, "EV_count")) == [2, 2]
    assert not ev.delete_event(tf, data[0], 5.0)  # none there
    commands = _commands(nm, count)
    assert [c.split("(")[0] for c in commands] == [
        "nm.event.reject_event", "nm.event.save_event", "nm.event.delete_event"]
    assert commands[0] == ("nm.event.reject_event(nm.folders['Demo'].toolfolders"
                           "['Event_Record_A_All_0'], nm.folders['Demo'].data['RecordA1'], "
                           "%s)" % ("%.12g" % x0[4]))
    notes = [str(n["note"]) for n in tf.notes]
    # One note per trace edited, kept up to date (#662): A1's event
    # rejected then saved back; A0's deleted
    assert notes[1:] == ["RecordA1 edited: 2 saved, 0 rejected (1 save, 1 rejection)",
                         "RecordA0 edited: 2 saved, 0 rejected (1 delete)"]


def test_rejecting_a_rejection_deletes_it(run):
    nm, tf, data = run
    x = float(_col(tf, "EV_x")[0])
    nm.event.reject_event(tf, data[0], x)
    assert nm.event.reject_event(tf, data[0], x) is None
    assert len(_col(tf, "EVR_x")) == 0
    assert list(_col(tf, "EV_count")) == [2, 2] and list(_col(tf, "EV_reject_count")) == [0, 0]


def test_save_from_a_time_finds_the_next(run):
    """save_event from a time before an event deleted: finds it again."""
    nm, tf, data = run
    x = float(_col(tf, "EV_x")[1])
    nm.event.delete_event(tf, data[0], x)
    event = nm.event.save_event(tf, data[0], x - 5.0)
    assert event["x"] == pytest.approx(x)
    assert list(_col(tf, "EV_count")) == [3, 2]
    with pytest.raises(ValueError):
        nm.event.save_event(tf, data[0], 195.0)  # no event after


def test_new_results_then_saved():
    nm, folder, series = _demo(command_history=True)
    nm.command_history.clear()
    tf = nm.event.new_results(series, channel="A", epochs="all")
    assert tf.name == "Event_Record_A_All_0"
    assert [e["command"] for e in nm.command_history.buffer] == [
        "nm.event.new_results(nm.folders['Demo'].dataseries['Record'], channel='A', "
        "epochs='all')"]
    assert len(_col(tf, "EV_x")) == 0 and list(_col(tf, "EV_count")) == [0, 0]
    assert "manual" in str(list(tf.notes)[0]["note"])
    data = series.channels["A"].data
    nm.event.save_event(tf, data[1], 0.0)  # E1's first
    assert list(_col(tf, "EV_count")) == [0, 1]
    assert _col(tf, "EV_x")[0] == pytest.approx(EVENTS[1][0], abs=1.0)
    with pytest.raises(ValueError):
        other = folder.data.new("Other", nparray=np.zeros(10))
        nm.event.save_event(tf, other, 0.0)  # not in the subfolder


def test_find_next_event_the_first_reached():
    """The first event the search reaches, accepted or not."""
    nm, folder, series = _demo()
    ev = nm.event
    data = series.channels["A"].data[0]
    found = ev.find_next_event(data, 0.0)
    assert found["accepted"] and found["t_event"] == pytest.approx(30.0, abs=1.0)
    assert found["peak_y"] - found["base"] == pytest.approx(-SIZE * PEAK, abs=0.8)
    assert "amp" not in found  # no amplitude (#668)
    ev.peak_limit = 0.05  # none accepted now: the first, rejected
    found = ev.find_next_event(data, 50.0)
    assert not found["accepted"] and found["t_event"] == pytest.approx(90.0, abs=1.0)
    assert found["t_peak"] is None and math.isnan(found["peak_y"])
    assert ev.find_next_event(data, 195.0) is None


# --- Level detection ------------------------------------------------------------

@pytest.mark.parametrize("sign, polarity", [(-1.0, "negative"), (1.0, "positive")])
def test_level_detection(sign, polarity):
    nm, folder, series = _demo(sign=sign)
    ev = nm.event
    ev.algorithm = "level"
    ev.level = sign * 5.0
    ev.onset_search = ev.peak_search = False
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    x = _col(tf, "EV_x")
    starts = [t for e in (0, 1) for t in EVENTS[e]]
    assert len(x) == len(starts)
    for got, t0 in zip(x, starts):
        assert t0 <= got <= t0 + 1.0  # on the rise, not the decay
    assert "level %g, %s" % (sign * 5.0, polarity) in str(list(tf.notes)[0]["note"])


def test_level_detection_range_and_refractory():
    nm, folder, series = _demo()
    ev = nm.event
    ev.algorithm, ev.level = "level", -5.0
    ev.onset_search = ev.peak_search = False
    ev.xbgn, ev.xend = 50.0, 200.0
    ev.run_selection(series, channel="A", epochs="E0")
    assert len(_col(ev.toolfolder, "EV_x")) == 2  # 90, 150
    ev.xbgn, ev.xend = -math.inf, math.inf
    ev.refractory = 100.0
    ev.run_selection(series, channel="A", epochs="E0")
    assert len(_col(ev.toolfolder, "EV_x")) == 2  # 30, then 150 (90 within 100 ms)
    with pytest.raises(TypeError):
        ev.level = "a"


def test_event_baseline():
    nm, folder, series = _demo()
    data = series.channels["A"].data[0]
    assert event_baseline(data, 30.0, 1.0, 2.0) == pytest.approx(0.0, abs=0.2)
    assert event_baseline(data, 30.0, 0.0, 2.0) == pytest.approx(0.0, abs=0.5)
    assert math.isnan(event_baseline(data, -100.0, 1.0, 2.0))


# --- As iNM Event tab (#658) -------------------------------------------------

def test_igors_defaults_and_settings():
    config = NMToolEventConfig()
    assert (config.onset_avg, config.peak_avg, config.peak_limit) == (0.5, 0.5, 3.0)
    assert (config.search_slope, config.uniqueness_window, config.search_skip,
            config.save_rejected) == (True, 0.02, 5, True)
    nm = NMManager(quiet=True, command_history=True)
    nm.tool_add("event")
    ev = nm.event
    assert (ev.onset_avg, ev.peak_avg, ev.peak_limit) == (0.5, 0.5, 3.0)
    assert ev.search_slope and ev.uniqueness_window == 0.02 and ev.search_skip == 5
    nm.command_history.clear()
    ev.search_slope = False
    ev.uniqueness_window = 0.5
    ev.search_skip = 10
    ev.save_rejected = False
    assert [e["command"] for e in nm.command_history.buffer] == [
        "nm.event.search_slope = False", "nm.event.uniqueness_window = 0.5",
        "nm.event.search_skip = 10", "nm.event.save_rejected = False"]
    for name, bad, error in (("search_slope", 1, TypeError),
                             ("uniqueness_window", -1.0, ValueError),
                             ("search_skip", 1.5, TypeError),
                             ("search_skip", -1, ValueError)):
        with pytest.raises(error):
            setattr(ev, name, bad)
    config.algorithm = "level"  # in the config's choices too


def test_y_values():
    nm, folder, series = _demo()
    ev = nm.event
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    data = series.channels["A"].data[0]
    x = np.arange(N) * DT
    for row in range(3):
        for t, y in (("EV_x", "EV_y"), ("EV_onset", "EV_onset_y"), ("EV_peak", "EV_peak_y")):
            expected = np.interp(_col(tf, t)[row], x, data.nparray)
            assert _col(tf, y)[row] == pytest.approx(expected)
    assert _col(tf, "EV_y")[0] < -5.0 + 0.3  # past the 5 pA threshold, below baseline
    assert tf.data["EV_y"].yscale.units == "pA"
    # Not searched: NaN
    ev.peak_search = False
    ev.run_selection(series, channel="A", epochs="all")
    assert np.isnan(_col(ev.toolfolder, "EV_peak_y")).all()
    assert np.isfinite(_col(ev.toolfolder, "EV_y")).all()


def test_y_values_in_the_rejections_and_kept_in_step():
    nm, folder, series = _demo()
    ev = nm.event
    ev.peak_limit = 0.05  # every event rejected: no peak
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    assert np.isfinite(_col(tf, "EVR_y")).all() and np.isfinite(_col(tf, "EVR_onset_y")).all()
    assert np.isnan(_col(tf, "EVR_peak_y")).all()
    data = series.channels["A"].data[0]
    x0 = float(_col(tf, "EVR_x")[0])
    onset_y = float(_col(tf, "EVR_onset_y")[0])
    ev.save_event(tf, data, x0)  # moved to the events as it was (no peak)
    assert _col(tf, "EV_x")[0] == pytest.approx(x0)
    assert _col(tf, "EV_onset_y")[0] == pytest.approx(onset_y)
    assert np.isnan(_col(tf, "EV_peak_y")[0])
    ev.reject_event(tf, data, x0)  # back: its y values with it
    assert _col(tf, "EVR_x")[0] == pytest.approx(x0)
    assert _col(tf, "EVR_onset_y")[0] == pytest.approx(onset_y)
    assert len(_col(tf, "EV_y")) == 0


def test_search_slope():
    """An event with no rise (a step down, then decaying back) crosses the
    threshold off the event's slope: not detected with search_slope on."""
    nm, folder, series = _demo()
    data = series.channels["A"].data[0]
    y = np.random.default_rng(1).normal(0, 0.05, N)
    y[1000:] += -20.0 * np.exp(-np.arange(N - 1000) * DT / 3.0)
    data.nparray = y
    ev = nm.event
    ev.onset_search = ev.peak_search = False
    ev.run_selection(series, channel="A", epochs="E0")
    assert len(_col(ev.toolfolder, "EV_x")) == 0
    ev.search_slope = False
    ev.run_selection(series, channel="A", epochs="E0")
    assert len(_col(ev.toolfolder, "EV_x")) == 1
    # Events with a rise: found either way
    ev.search_slope = True
    ev.run_selection(series, channel="A", epochs="E1")
    assert len(_col(ev.toolfolder, "EV_x")) == 2


def test_uniqueness_window():
    nm, folder, series = _demo()
    ev = nm.event
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    data = series.channels["A"].data[0]
    x = float(_col(tf, "EV_x")[1])
    # Saving it again (found from just before): the same event, replaced
    ev.save_event(tf, data, x - 0.5)
    assert list(_col(tf, "EV_count")) == [3, 2]
    # Reject and delete find an event within the window
    ev.uniqueness_window = 0.3
    ev.reject_event(tf, data, x + 0.25)
    assert list(_col(tf, "EV_count")) == [2, 2]
    assert ev.delete_event(tf, data, x - 0.25)
    assert list(_col(tf, "EV_reject_count")) == [0, 0]
    # Outside it: nothing found
    assert not ev.delete_event(tf, data, float(_col(tf, "EV_x")[0]) + 0.5)
    # A window of 0: half a sample interval
    ev.uniqueness_window = 0.0
    assert not ev.delete_event(tf, data, float(_col(tf, "EV_x")[0]) + DT)
    assert ev.delete_event(tf, data, float(_col(tf, "EV_x")[0]) + DT / 4)


def test_search_skip_and_find_next():
    """next_search_x: past the event by the skip; Find next from there finds
    the following event, not the same one."""
    nm, folder, series = _demo()
    ev = nm.event
    data = series.channels["A"].data[0]
    first = ev.find_next_event(data, 0.0)
    after = ev.next_search_x(data, first["t_event"])
    assert after == pytest.approx(first["t_event"] + 5 * DT)
    second = ev.find_next_event(data, after)
    assert second["t_event"] == pytest.approx(90.0, abs=1.0)
    assert {"y", "onset_y", "peak_y"} <= set(first)
    ev.search_skip = 0  # at least a point
    assert ev.next_search_x(data, 30.0) == pytest.approx(30.0 + DT)


def test_save_rejected_off():
    nm, folder, series = _demo()
    ev = nm.event
    ev.peak_limit = 0.05  # every event rejected
    ev.save_rejected = False
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    assert len(_col(tf, "EVR_x")) == 0 and len(_col(tf, "EV_x")) == 0
    # No table, but still counted (#666)
    assert list(_col(tf, "EV_reject_count")) == [3, 2]


def test_next_search_x_refractory():
    """#659: the search skip's points past an event, or refractory if further."""
    import numpy as np
    from pyneuromatic.core.nm_data import NMData
    from pyneuromatic.tools.nm_tool_event import NMToolEvent
    tool = NMToolEvent()
    data = NMData(name="d", nparray=np.zeros(10), xscale={"delta": 0.1})
    assert tool.next_search_x(data, 1.0) == pytest.approx(1.5)  # skip 5
    tool.refractory = 2.0
    assert tool.next_search_x(data, 1.0) == pytest.approx(3.0)
    tool.refractory = 0.2
    assert tool.next_search_x(data, 1.0) == pytest.approx(1.5)


def test_suggest_level():
    """#659: the baseline (median) + 5 x noise (MAD / 0.6745), below it for
    negative events; 3 significant figures of the distance; None if flat."""
    import numpy as np
    from pyneuromatic.core.nm_data import NMData
    from pyneuromatic.tools.nm_tool_event import NMToolEvent
    tool = NMToolEvent()
    y = np.random.default_rng(1).normal(-70.0, 0.5, 5000)
    y[1000:1050] -= 8  # an event: barely moves the median or MAD
    data = NMData(name="d", nparray=y, xscale={"delta": 0.1})
    baseline = np.median(y)
    noise = np.median(np.abs(y - baseline)) / 0.6745
    assert not tool.level_given
    assert tool.suggest_level(data) == pytest.approx(baseline + 5 * noise, abs=0.01)
    level = tool.suggest_level(data, polarity="negative")
    assert level == pytest.approx(baseline - 5 * noise, abs=0.01)
    assert -73.0 < level < -72.0
    assert not tool.level_given  # suggested, not set
    flat = NMData(name="f", nparray=np.full(10, 3.0), xscale={"delta": 0.1})
    assert tool.suggest_level(flat) is None
    tool.level = level
    assert tool.level_given


def test_run_settings_from_the_note():
    """#662: a subfolder's run settings, from its note (Event1's Edit applies them)."""
    import numpy as np
    from pyneuromatic.core.nm_manager import NMManager
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo")
    folder.data.new("D0", nparray=np.zeros(100), xscale={"delta": 0.1})
    ev = nm.event
    ev.polarity, ev.threshold, ev.baseline_avg = "negative", 7.5, 3.0
    ev.peak_search = False
    ev.xbgn, ev.xend, ev.refractory = 1.0, 9.0, 0.5
    ev.run_selection(folder, data="D0")
    settings = ev.run_settings(ev.toolfolder)
    assert settings == {
        "algorithm": "threshold", "polarity": "negative", "threshold": 7.5,
        "manual": False, "baseline_avg": 3.0, "baseline_dt": 2.0,
        "onset_search": True, "onset_avg": 0.5, "onset_nstdv": 1.0, "onset_limit": 2.0,
        "peak_search": False, "xbgn": 1.0, "xend": 9.0, "refractory": 0.5}
    ev.algorithm, ev.level = "level", -3.0
    ev.xbgn = -np.inf
    manual = ev.new_results(folder, data="D0")
    settings = ev.run_settings(manual)
    assert (settings["algorithm"], settings["level"], settings["manual"],
            settings["xbgn"]) == ("level", -3.0, True, -np.inf)
    folder.toolfolders.new("Empty")
    with pytest.raises(ValueError):
        ev.run_settings(folder.toolfolders["Empty"])


def test_save_and_reject_the_event_at_x():
    """#662: save_event / reject_event at an event's own crossing act on it,
    not the next (a Threshold search starts baseline_dt before x)."""
    import numpy as np
    from pyneuromatic.core.nm_manager import NMManager
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo")
    x = np.arange(2000) * 0.1
    y = np.random.default_rng(0).normal(0, 0.2, x.size)
    for t0 in (30, 90):
        t = x - t0
        y += np.where(t > 0, -20 * (np.exp(-t / 5) - np.exp(-t / 0.5)), 0)
    data = folder.data.new("D0", nparray=y, xscale={"delta": 0.1})
    ev = nm.event
    ev.polarity, ev.threshold = "negative", 5.0
    tf = ev.new_results(folder, data="D0")
    first = ev.find_next_event(data, 0.0)["t_event"]
    assert ev.save_event(tf, data, first)["x"] == pytest.approx(first)
    second = ev.find_next_event(data, first + 1)["t_event"]
    assert ev.reject_event(tf, data, second)["x"] == pytest.approx(second)
    assert [round(e["x"]) for e in ev.table(tf)] == [30]
    assert [round(e["x"]) for e in ev.table(tf, rejected=True)] == [90]


def test_reset():
    """#666: nm.event.reset(), the detection settings' defaults, one command."""
    import math
    from pyneuromatic.core.nm_manager import NMManager
    nm = NMManager(quiet=True, command_history=True)
    ev = nm.event
    ev.algorithm, ev.level, ev.threshold, ev.onset_limit = "level", -3.0, 7.0, 9.0
    ev.xbgn, ev.refractory = 5.0, 1.5
    nm.command_history.clear()
    ev.reset()
    assert [c["command"] for c in nm.command_history.buffer] == ["nm.event.reset()"]
    assert (ev.algorithm, ev.level, ev.threshold, ev.onset_limit) == ("threshold", 0.0,
                                                                       1.0, 2.0)
    assert not ev.level_given and math.isinf(ev.xbgn)
    assert ev.refractory == 1.5  # a preference: kept


def _two_epochs():
    """Series Record, A x 2 epochs (0.1 ms): a fast negative event at 30 ms
    (E0) and at 60 ms (E1), peaks ~1.1 ms after their crossings."""
    import numpy as np
    from pyneuromatic.core.nm_manager import NMManager
    nm = NMManager(quiet=True)
    series = nm.folders.new("Demo").new_dataseries(
        "Record", n_channels=1, n_epochs=2, n_points=2000)
    x = np.arange(2000) * 0.1
    rng = np.random.default_rng(0)
    for t0, data in zip((30, 60), series.channels["A"].data):
        t = x - t0
        data.nparray = rng.normal(0, 0.2, 2000) + np.where(
            t > 0, -20 * (np.exp(-t / 8) - np.exp(-t / 0.5)), 0)
        data.xscale.delta = 0.1
    nm.event.polarity, nm.event.threshold, nm.event.refractory = "negative", 5.0, 5.0
    return nm, series


def test_rejected_events_counted_with_save_rejected_off():
    """#666: Save rejected off leaves out the rejection table, not the count."""
    nm, series = _two_epochs()
    ev = nm.event
    ev.peak_limit = 0.5  # too short: both rejected (no peak)
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    assert list(tf.data["EVR_x"].nparray.round(1)) == [30.2, 60.2]
    assert list(tf.data["EV_reject_count"].nparray) == [1, 1]
    ev.save_rejected = False
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    assert len(tf.data["EVR_x"].nparray) == 0  # no table
    assert list(tf.data["EV_reject_count"].nparray) == [1, 1]  # still counted


def test_rejected_for_its_onset_still_has_its_peak():
    """#666: an event rejected for its onset is searched for its peak too."""
    import math
    nm, series = _two_epochs()
    ev = nm.event
    ev.onset_limit = 0.1  # too short: both rejected (no onset)
    ev.run_selection(series, channel="A", epochs="all")
    tf = ev.toolfolder
    assert all(math.isnan(v) for v in tf.data["EVR_onset"].nparray)
    peaks = tf.data["EVR_peak"].nparray
    assert peaks == pytest.approx([31.0, 61.0], abs=1.0)  # found
    data = series.channels["A"].data[0]
    found = ev.find_next_event(data, 0.0)  # the same in Find next
    assert not found["accepted"] and found["t_onset"] is None
    assert found["t_peak"] is not None and math.isfinite(found["peak_y"])

