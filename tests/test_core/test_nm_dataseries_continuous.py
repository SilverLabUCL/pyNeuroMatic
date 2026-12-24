"""A data series' continuous x scale (#685): each epoch starts where the
previous one ends (plus a gap), so a recording saved in chunks reads as one."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager


@pytest.fixture
def nm():
    return NMManager(quiet=True, command_history=True)


@pytest.fixture
def series(nm):
    """Record: channels A, B x 3 epochs of 100 points, delta 0.5 (50 ms each)."""
    folder = nm.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=3, n_points=100)
    for channel in series.channels.values():
        for data in channel.data:
            data.xscale.delta = 0.5
    nm.command_history.clear()
    return series


def _starts(series, channel="A"):
    return [d.xscale.start for d in series.epoch_data_map(channel).values()]


def _commands(nm):
    return [e["command"] for e in nm.command_history.buffer]


def test_each_epoch_from_the_previous_ones_end(nm, series):
    assert series.xstart_gap() is None  # every epoch from 0
    assert series.set_xstart_continuous() == 6
    assert _starts(series, "A") == [0.0, 50.0, 100.0]
    assert _starts(series, "B") == [0.0, 50.0, 100.0]
    assert series.xstart_gap() == 0.0
    assert _commands(nm) == [
        "nm.folders['Demo'].dataseries['Record'].set_xstart_continuous()"]


def test_a_gap_and_a_start(nm, series):
    series.set_xstart_continuous(gap=10.0, start=5.0)
    assert _starts(series) == [5.0, 65.0, 125.0]
    assert series.xstart_gap() == 10.0
    assert _commands(nm) == [
        "nm.folders['Demo'].dataseries['Record'].set_xstart_continuous(gap=10.0, start=5.0)"]


def test_epochs_of_different_lengths(series):
    epochs = series.epoch_data_map("A")
    epochs["E1"].nparray = np.zeros(40)  # 20 ms
    series.set_xstart_continuous(channel="A")
    assert _starts(series, "A") == [0.0, 50.0, 70.0]
    assert _starts(series, "B") == [0.0, 0.0, 0.0]  # not this channel
    assert series.xstart_gap("A") == 0.0
    assert series.xstart_gap() is None  # B isn't continuous


def test_back_to_one_start(series):
    series.set_xstart_continuous()
    series.set_xstart(0.0)
    assert _starts(series) == [0.0, 0.0, 0.0]
    assert series.xstart_gap() is None


def test_not_continuous(series):
    epochs = series.epoch_data_map("A")
    series.set_xstart_continuous()
    epochs["E2"].xscale.start = 120.0  # gaps of 0 and 20: not one gap
    assert series.xstart_gap() is None
    epochs["E2"].xscale.start = 90.0  # overlaps E1
    assert series.xstart_gap() is None
    epochs["E2"].xscale.start = 100.0 + 0.5e-4  # within a thousandth of delta
    assert series.xstart_gap() == 0.0


def test_one_epoch_isnt_continuous(nm):
    folder = nm.folders.new("One", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=1, n_points=10)
    assert series.xstart_gap() is None


def test_refused(series):
    for gap in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            series.set_xstart_continuous(gap=gap)
    with pytest.raises(TypeError):
        series.set_xstart_continuous(gap="1")
    with pytest.raises(TypeError):
        series.set_xstart_continuous(start=True)
    series.locked = True
    with pytest.raises(RuntimeError, match="locked"):
        series.set_xstart_continuous()
    series.locked = False
    # x from an x array: no start to set; nothing changed
    epochs = series.epoch_data_map("B")
    epochs["E1"].xarray = np.arange(100.0)
    with pytest.raises(ValueError, match="x array"):
        series.set_xstart_continuous()
    assert _starts(series, "A") == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("commands", [True, False])
def test_one_history_entry_for_the_series(commands):
    """One history entry for the series, not one per array (e.g. "RecordA1.
    xscale: set start=50.0"): its command, or with command recording off
    a note; set_xstart, set_xdelta... alike."""
    nm = NMManager(quiet=True, command_history=commands)
    folder = nm.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=3, n_points=100)
    for call in (series.set_xstart_continuous, lambda: series.set_xstart(1.0),
                 lambda: series.set_xdelta(0.5), lambda: series.set_xunits("ms"),
                 lambda: series.set_ylabel("Im")):
        before = len(nm.history.buffer)
        call()
        entries = [(e.get("path"), e.get("message")) for e in nm.history.buffer[before:]]
        assert len(entries) == 1, entries
        assert not any(".xscale" in str(p) or ".yscale" in str(p) for p, _m in entries)
        if commands:
            assert entries[0][1].startswith("nm.folders['Demo'].dataseries['Record'].set_")
        else:
            assert entries[0][0] == "Demo.Record"
