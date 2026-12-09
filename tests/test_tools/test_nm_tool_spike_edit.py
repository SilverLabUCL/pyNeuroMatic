"""Editing a Spike subfolder by hand (#602): save, add, delete, clear, and
new_results (an empty subfolder, to mark spikes by hand)."""

import math

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager


def _run(fmt="raster", n_epochs=3, all_epochs=False):
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new_demo(n_epochs=n_epochs)  # A: Vm with spikes
    spike = nm.spike
    spike.ylevel = -20.0
    spike.results_format = fmt
    spike.results_all_epochs = all_epochs
    return nm, folder, spike


@pytest.fixture(params=["raster", "epochs"])
def run(request):
    nm, folder, spike = _run(request.param)
    spike.run_selection(folder.dataseries["Record"], channel="A", epochs="all")
    return nm, folder, spike, spike.toolfolder


def _commands(nm, n=1):
    return [e["command"] for e in nm.command_history.buffer][-n:]


def test_run_settings(run):
    _nm, _folder, spike, toolfolder = run
    settings = spike.run_settings(toolfolder)
    assert settings["func_name"] == "level+" and settings["ylevel"] == -20.0
    assert (settings["xbgn"], settings["xend"]) == (-math.inf, math.inf)
    assert not settings["manual"]


def test_saved_spikes_are_the_runs(run):
    _nm, folder, spike, toolfolder = run
    data = folder.data["RecordA1"]
    saved = spike.saved_spikes(toolfolder, data)
    assert np.allclose(saved, spike.detect(data))
    assert toolfolder.data["SP_count"].nparray[1] == len(saved)


def test_delete_and_add(run):
    nm, folder, spike, toolfolder = run
    data = folder.data["RecordA1"]
    saved = spike.saved_spikes(toolfolder, data)
    rate = toolfolder.data["SP_rate"].nparray[1]
    assert spike.delete_spikes(toolfolder, data, [saved[0], saved[2]]) == 2
    assert np.allclose(spike.saved_spikes(toolfolder, data), np.delete(saved, [0, 2]))
    count = toolfolder.data["SP_count"].nparray
    assert count[1] == len(saved) - 2
    assert toolfolder.data["SP_rate"].nparray[1] == pytest.approx(
        rate * (len(saved) - 2) / len(saved))  # the same X range
    assert toolfolder.data["SP_first"].nparray[1] == pytest.approx(saved[1])
    assert _commands(nm)[0].startswith("nm.spike.delete_spikes(nm.folders['Demo']")
    # Added back: snapped to the crossing near the click
    time = spike.add_spike(toolfolder, data, saved[0] + 0.4)
    assert time == pytest.approx(saved[0])
    assert spike.saved_spikes(toolfolder, data)[0] == pytest.approx(saved[0])
    assert "edited: added spike at" in toolfolder.notes[-1]["note"]
    # Other epochs unchanged
    assert np.allclose(spike.saved_spikes(toolfolder, folder.data["RecordA0"]),
                       spike.detect(folder.data["RecordA0"]))


def test_add_refused(run):
    _nm, folder, spike, toolfolder = run
    data = folder.data["RecordA1"]
    saved = spike.saved_spikes(toolfolder, data)
    with pytest.raises(ValueError, match="saved already"):
        spike.add_spike(toolfolder, data, saved[0])
    quiet = data.nparray[:80]  # the first 4 ms: rest, no crossing near
    assert quiet.max() < -20
    with pytest.raises(ValueError, match="no level\\+ crossing"):
        spike.add_spike(toolfolder, data, 1.0)
    with pytest.raises(ValueError, match="no spike saved"):
        spike.delete_spikes(toolfolder, data, [1.0])


def test_clear_and_save(run):
    _nm, folder, spike, toolfolder = run
    data = folder.data["RecordA2"]
    n = len(spike.saved_spikes(toolfolder, data))
    spike.clear_spikes(toolfolder, data)
    assert len(spike.saved_spikes(toolfolder, data)) == 0
    assert toolfolder.data["SP_count"].nparray[2] == 0
    assert math.isnan(toolfolder.data["SP_first"].nparray[2])
    spike.ylevel = 0.0  # Save detects with the settings now
    times = spike.save_spikes(toolfolder, data)
    assert len(times) == n  # spikes peak above 0 mV
    assert toolfolder.notes[-1]["note"].startswith("RecordA2 saved: %d spikes (level+ 0" % n)
    assert len(spike.raster(toolfolder=toolfolder)[0][2]) == n  # Spike2 reads it


def test_not_in_the_subfolder(run):
    _nm, folder, spike, toolfolder = run
    other = folder.data["RecordB0"]  # channel B: not in the run
    assert spike.saved_spikes(toolfolder, other) is None
    with pytest.raises(ValueError, match="isn't in"):
        spike.clear_spikes(toolfolder, other)


def test_new_results_to_mark_by_hand():
    nm, folder, spike = _run()
    toolfolder = spike.new_results(folder.dataseries["Record"], channel="A", epochs="all")
    assert _commands(nm)[0] == (
        "nm.spike.new_results(nm.folders['Demo'].dataseries['Record'], channel='A', "
        "epochs='all')")
    assert spike.run_settings(toolfolder)["manual"]
    assert list(toolfolder.data["SP_count"].nparray) == [0, 0, 0]
    data = folder.data["RecordA0"]
    assert len(spike.saved_spikes(toolfolder, data)) == 0
    time = spike.add_spike(toolfolder, data, spike.detect(data)[0])
    assert toolfolder.data["SP_count"].nparray[0] == 1 and spike.saved_spikes(
        toolfolder, data)[0] == time


def test_commands_replay(run):
    nm, folder, spike, toolfolder = run
    data = folder.data["RecordA1"]
    saved = spike.saved_spikes(toolfolder, data)
    spike.delete_spikes(toolfolder, data, [saved[1]])
    spike.add_spike(toolfolder, data, saved[1] - 0.2)
    spike.clear_spikes(toolfolder, folder.data["RecordA0"])
    other = NMManager(quiet=True)
    other.folders.new_demo(n_epochs=3)
    for entry in nm.command_history.buffer:
        if entry["command"].startswith("nm."):
            exec(entry["command"], {"nm": other})
    copy = other.folders["Demo"].toolfolders[toolfolder.name]
    for name in ("SP_count", "SP_rate"):
        assert np.allclose(copy.data[name].nparray, toolfolder.data[name].nparray,
                           equal_nan=True)


def test_one_point_per_epoch_rows():
    """With one row per epoch of the series (#529): an epoch not analysed
    has a row to save spikes in."""
    nm, folder, spike = _run(all_epochs=True)
    series = folder.dataseries["Record"]
    spike.run_selection(series, channel="A", epochs=["E0", "E2"])
    toolfolder = spike.toolfolder
    middle = folder.data["RecordA1"]
    assert list(toolfolder.data["SP_data_names"].nparray) == ["RecordA0", "", "RecordA2"]
    assert len(spike.saved_spikes(toolfolder, middle)) == 0
    times = spike.save_spikes(toolfolder, middle)
    assert list(toolfolder.data["SP_data_names"].nparray)[1] == "RecordA1"
    assert toolfolder.data["SP_count"].nparray[1] == len(times) > 0
