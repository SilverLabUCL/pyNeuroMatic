"""A channel's plot settings (#467): its trace style and axis ranges, each
overriding Settings › Plot's default; on the channel, as commands."""

import copy

import pytest

import pyneuromatic.core.nm_command_history as nmch
from pyneuromatic.core.nm_channel import NMChannel, check_plot_style
from pyneuromatic.core.nm_manager import NMManager


@pytest.fixture
def series():
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new("Demo", select=False)
    return folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=3)


def _command():
    return nmch.get_command_history().buffer[-1]["command"]


def test_set_and_clear(series):
    a = series.channels["A"]
    assert a.plot_style == {}
    a.set_plot_style(plot_trace_color="#c62828", plot_trace_width=3, plot_yrange=(-90, 40))
    assert a.plot_style == {"plot_trace_color": "#c62828", "plot_trace_width": 3.0,
                            "plot_yrange": (-90.0, 40.0)}
    assert _command() == ("nm.folders['Demo'].dataseries['Record'].channels['A']"
                          ".set_plot_style(plot_trace_color='#c62828', plot_trace_width=3.0, "
                          "plot_yrange=(-90.0, 40.0))")
    a.set_plot_style(plot_yrange=None)  # back to auto
    assert "plot_yrange" not in a.plot_style
    a.clear_plot_style()
    assert a.plot_style == {}
    assert series.channels["B"].plot_style == {}  # each channel its own


def test_bad_values_refused():
    with pytest.raises(KeyError):
        check_plot_style({"plot_colour": "#000000"})
    with pytest.raises(ValueError):
        check_plot_style({"plot_trace_line": "wavy"})
    with pytest.raises(ValueError):
        check_plot_style({"plot_trace_width": 50.0})
    with pytest.raises(ValueError):
        check_plot_style({"plot_xrange": (5, 1)})
    with pytest.raises(TypeError):
        check_plot_style({"plot_yrange": "auto"})


def test_a_locked_series_too(series):
    series.locked = True
    series.channels["A"].set_plot_style(plot_trace_color="#000000")
    assert series.channels["A"].plot_style == {"plot_trace_color": "#000000"}


def test_parameters_equality_copies(series):
    a = series.channels["A"]
    a.set_plot_style(plot_overlay_width=2.0)
    assert a.parameters["plot_style"] == {"plot_overlay_width": 2.0}
    assert copy.deepcopy(a).plot_style == a.plot_style
    assert NMChannel(name="A") != copy.deepcopy(a)
    folder = series._parent
    copied = folder.copy_dataseries("Record", "Copy")
    assert copied.channels["A"].plot_style == {"plot_overlay_width": 2.0}
    other = folder._parent.folders.new("Other", select=False)
    moved = folder.move_dataseries("Copy", other)
    assert moved.channels["A"].plot_style == {"plot_overlay_width": 2.0}
