"""A tool's plot style (#467): its plot's trace style (e.g. Stats2's),
overriding the plot's own look; on the tool, as commands. Ranges aren't
the tool's: a tool plot keeps them for each column, for the session."""

import pytest

import pyneuromatic.core.nm_command_history as nmch
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_tool_spike import NMToolSpike
from pyneuromatic.tools.nm_tool_stats import NMToolStats


@pytest.fixture(autouse=True)
def history():
    NMManager(quiet=True, command_history=True)


def _command():
    return nmch.get_command_history().buffer[-1]["command"]


def test_set_and_clear():
    stats = NMToolStats()
    assert stats.plot_style == {}
    stats.set_plot_style(plot_trace_color="#c62828", plot_trace_width=3)
    assert stats.plot_style == {"plot_trace_color": "#c62828", "plot_trace_width": 3.0}
    assert _command() == ("nm.stats.set_plot_style(plot_trace_color='#c62828', "
                          "plot_trace_width=3.0)")
    stats.set_plot_style(plot_trace_width=None)  # back to the plot's own look
    assert stats.plot_style == {"plot_trace_color": "#c62828"}
    stats.clear_plot_style()
    assert stats.plot_style == {}
    assert NMToolSpike().plot_style == {}  # each tool its own


def test_a_copy():
    stats = NMToolStats()
    stats.plot_style["plot_trace_color"] = "#c62828"
    assert stats.plot_style == {}


def test_bad_values_and_ranges_refused():
    stats = NMToolStats()
    with pytest.raises(KeyError):
        stats.set_plot_style(plot_yrange=(0.0, 1.0))  # a column's, for the session
    with pytest.raises(KeyError):
        stats.set_plot_style(plot_colour="#000000")
    with pytest.raises(ValueError):
        stats.set_plot_style(plot_trace_line="wavy")
    assert stats.plot_style == {}
