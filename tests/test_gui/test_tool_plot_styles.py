"""Tool plots' trace style (#467): Stats2, Spike2, Event2 and Fit2's plots
draw with their own look (e.g. blue points) where their tool sets none; a
tool's style (nm.stats.set_plot_style, a command) on top, set with the ⋯
menu's Plot Settings.... Main2: a channel's own trace style draws its
epochs."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
from PyQt6 import QtGui, QtWidgets  # noqa: E402

import pyneuromatic.core.nm_command_history as nmch  # noqa: E402
from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.context_views import VALUES_STYLE, ValuesPlot  # noqa: E402
from pyneuromatic.gui.main_tab import ChannelArrays, PlotOptions, Selected, SelectionPlot  # noqa: E402
from pyneuromatic.gui.plot_settings_dialog import PlotSettingsDialog  # noqa: E402
from pyneuromatic.tools.nm_tool_stats import NMToolStats  # noqa: E402

pytestmark = pytest.mark.gui

AMP = ("Stats: ST_amp", np.array([1.0, 3.0, 2.0, 5.0]), None, "epoch", "ST_amp (mV)")


@pytest.fixture
def stats():
    NMManager(quiet=True, command_history=True)
    return NMToolStats()


@pytest.fixture
def plot(qtbot, stats):
    widget = ValuesPlot()
    qtbot.addWidget(widget)
    widget.set_style_owner(stats, "Stats2")
    return widget


def _item(plot):
    return plot.plot_widget.getPlotItem().listDataItems()[0]


def _brush(item):
    return QtGui.QBrush(item.opts["symbolBrush"]).color().name()


def test_their_own_look_where_the_tool_sets_none(plot):
    plot.show_values(*AMP)
    item = _item(plot)
    assert _brush(item) == VALUES_STYLE["plot_trace_color"]  # blue points
    assert item.opts["pen"].color().name() == VALUES_STYLE["plot_overlay_color"]  # joined, grey
    assert item.opts["symbol"] == "o"


def test_the_tools_style_on_top(plot, stats):
    plot.show_values(*AMP)
    stats.set_plot_style(plot_trace_color="#c62828", plot_trace_symbol="square")
    plot.redraw()
    item = _item(plot)
    assert _brush(item) == "#c62828" and item.opts["symbol"] == "s"
    plot.show_values("Stats: ST_amp", np.array([2.0, 1.0]), np.array([0.0, 1.0, 2.0]),
                     "ST_amp (mV)", "Count", "histogram")
    assert _item(plot).opts["pen"].color().name() == "#c62828"  # every kind: the tool's


def test_plot_settings_sets_the_tools_style_and_the_columns_range(plot, stats):
    plot.show_values(*AMP)
    assert plot.plot_settings_action is plot.graph_menu.actions()[0]
    asked = []

    def ask(owner, defaults, overrides, shown):
        asked.append((owner, defaults, overrides))
        values = {key: None for key in VALUES_STYLE}
        values.update(plot_trace_width=3.0, plot_xrange=None, plot_yrange=(0.0, 8.0))
        return values

    plot._ask_plot_settings = ask
    plot.plot_settings_action.trigger()
    owner, defaults, overrides = asked[0]
    assert owner == "Points: ST_amp (mV) vs epoch"
    assert defaults == VALUES_STYLE and overrides == {}
    assert stats.plot_style == {"plot_trace_width": 3.0}  # the tool's: a command
    assert (nmch.get_command_history().buffer[-1]["command"]
            == "nm.stats.set_plot_style(plot_trace_width=3.0)")
    assert plot.kept_ranges() == (None, (0.0, 8.0))  # the column's, for the session


def test_the_dialog_for_a_tool_plot(qtbot):
    dialog = PlotSettingsDialog("Points: ST_amp (mV) vs epoch", VALUES_STYLE, {},
                                ((0.0, 3.0), (1.0, 5.0)),
                                defaults_name="Stats2 plot's own look",
                                overlay_title="Lines joining points, traces behind")
    qtbot.addWidget(dialog)
    texts = [w.text() for w in dialog.findChildren(QtWidgets.QLabel)]
    assert "Default: Stats2 plot's own look" in texts
    assert dialog.default_boxes["plot_trace_color"].toolTip() == "Stats2 plot's own look"
    titles = [box.title() for box in dialog.findChildren(QtWidgets.QGroupBox)]
    assert "Lines joining points, traces behind" in titles
    assert dialog.defaults_button is None  # no Settings › Plot...
    assert dialog.values()["plot_trace_color"] is None


def test_each_tool_tab_its_tools_style(qtbot):
    from pyneuromatic.gui.event_tab import EventToolTab
    from pyneuromatic.gui.fit_tab import FitToolTab
    from pyneuromatic.gui.spike_tab import SpikeToolTab
    from pyneuromatic.gui.stats_tab import StatsToolTab

    manager = NMManager(quiet=True)
    for tab_class in (StatsToolTab, SpikeToolTab, EventToolTab, FitToolTab):
        tab = tab_class(manager)
        qtbot.addWidget(tab)
        plot = getattr(tab.plot_view, "values_plot", tab.plot_view)  # Fit2's: in its view
        assert plot._style_owner is tab._tool


# --- Main2 -------------------------------------------------------------------------

@pytest.fixture
def series():
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=10)
    for i, data in enumerate(series.channels["A"].data):
        data.nparray = np.arange(10.0) + i
    for data in series.channels["B"].data:
        data.nparray = np.arange(10.0)
    return series


def _main2(qtbot, series, options):
    widget = SelectionPlot()
    qtbot.addWidget(widget)
    groups = [ChannelArrays(name, list(series.channels[name].data), series.channels[name])
              for name in ("A", "B")]
    widget.show_selected(Selected("Record · A, B", groups), options)
    return [plot.listDataItems()[0] for plot in widget.plots]


def test_main2_a_channels_style(qtbot, series):
    series.channels["A"].set_plot_style(plot_trace_color="#c62828", plot_trace_width=3)
    a, b = _main2(qtbot, series, PlotOptions(color="#000000", rainbow=False))
    assert a.opts["pen"].color().name() == "#c62828" and a.opts["pen"].widthF() == 3
    assert b.opts["pen"].color().name() == "#000000" and b.opts["pen"].widthF() == 1


def test_main2_a_rainbow_keeps_its_colours(qtbot, series):
    series.channels["A"].set_plot_style(plot_trace_color="#c62828", plot_trace_width=3)
    a, _b = _main2(qtbot, series, PlotOptions(rainbow=True))
    assert a.opts["pen"].color().name() != "#c62828"  # the rainbow's
    assert a.opts["pen"].widthF() == 3  # the channel's width
