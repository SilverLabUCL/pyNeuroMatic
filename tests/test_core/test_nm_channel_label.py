"""Channel labels (#413): what a channel recorded, e.g. "Vm" or "Im",
shown beside its name ("A Vm"); by default its arrays' y label, if they
share one."""

import copy

import numpy as np
import pytest

import pyneuromatic.core.nm_command_history as nmch
from pyneuromatic.core.nm_channel import NMChannel
from pyneuromatic.core.nm_manager import NMManager


@pytest.fixture
def series():
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=3)
    for data in series.channels["A"].data:
        data.yscale.label = "Vmem"
    return series


def _command():
    return nmch.get_command_history().buffer[-1]["command"]


def test_by_default_its_arrays_y_label(series):
    a, b = series.channels["A"], series.channels["B"]
    assert a.label == "Vmem" and a.own_label == "" and a.title == "A Vmem"
    assert b.label == "" and b.title == "B"  # no y label
    b.data[0].yscale.label = "Im"
    b.data[1].yscale.label = "Icmd"
    assert b.label == ""  # they differ: none


def test_set_label(series):
    a = series.channels["A"]
    a.set_label("  Vm  ")
    assert a.label == a.own_label == "Vm" and a.title == "A Vm"
    assert _command() == ("nm.folders['Demo'].dataseries['Record'].channels['A']"
                          ".set_label('Vm')")
    assert a.parameters["label"] == "Vm"
    a.label = ""  # back to the default
    assert a.own_label == "" and a.label == "Vmem"
    assert _command().endswith(".set_label('')")
    with pytest.raises(TypeError):
        a.set_label(3)


def test_a_locked_series_channels_too(series):
    """A label doesn't change the arrays."""
    series.locked = True
    series.channels["B"].set_label("Im")
    assert series.channels["B"].label == "Im"


def test_equality_and_deepcopy(series):
    a = series.channels["A"]
    a.set_label("Vm")
    other = copy.deepcopy(a)
    assert other.own_label == "Vm"
    assert NMChannel(name="A", label="Vm").own_label == "Vm"
    assert NMChannel(name="A", label="Vm") != NMChannel(name="A", label="Im")


def test_kept_by_a_copy_and_a_move(series):
    folder = series._parent
    series.channels["B"].set_label("Im")
    copied = folder.copy_dataseries("Record", "Copy")
    assert copied.channels["B"].own_label == "Im"
    other = folder._parent.folders.new("Other", select=False)
    moved = folder.move_dataseries("Copy", other)
    assert moved.channels["B"].own_label == "Im"


def test_a_note_without_a_manager():
    channel = NMChannel(name="A")
    channel.set_label("Vm")  # no command to record: a history note, no error
    assert channel.label == "Vm"


def test_new_dataseries_a_y_label_for_each_channel():
    """#709: y_label and y_units, one for all or a list (one per channel);
    each channel's then its label; the command records the lists."""
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=3,
                                   y_label=["Vm", "Im"], y_units=["mV", "pA"])
    assert [c.title for c in series.channels.values()] == ["A Vm", "B Im"]
    assert [d.yscale.units for d in series.channels["B"].data] == ["pA", "pA"]
    assert "y_label=['Vm', 'Im'], y_units=['mV', 'pA']" in _command()
    same = folder.new_dataseries("Same", n_channels=2, y_label="Vm")
    assert [c.label for c in same.channels.values()] == ["Vm", "Vm"]
    with pytest.raises(ValueError):
        folder.new_dataseries("Bad", n_channels=2, y_label=["Vm"])
