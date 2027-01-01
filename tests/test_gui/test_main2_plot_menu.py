"""Main2's plot's ⋯ menu (#467), shared with the tool plots (PlotMenu):
Plot Settings... (a channel's, as the Plot's), Rescale, Auto Range, Keep This Range, Set Range..., Grid, Export...; no
pyqtgraph "A" button or axis menu. A channel's row uses the channel's kept
range (its plot settings, as the main Plot's); a row without a channel (an
output, Data) keeps its own for the session. X is shared by the rows."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
from PyQt6 import QtCore, QtWidgets  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.main_tab import ChannelArrays, Selected, SelectionPlot  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def series():
    """Record: A (around -70) and B (around 0, larger) x 2 epochs, 10 points."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=10)
    for i, data in enumerate(series.channels["A"].data):
        data.nparray = -70.0 + np.arange(10.0) + i
    for i, data in enumerate(series.channels["B"].data):
        data.nparray = np.arange(10.0) * 50 + i
    return series


@pytest.fixture
def plot(qtbot):
    widget = SelectionPlot()
    qtbot.addWidget(widget)
    widget.resize(600, 500)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _show(plot, series, with_channels=True):
    groups = [ChannelArrays(name, list(series.channels[name].data),
                            series.channels[name] if with_channels else None)
              for name in ("A", "B")]
    plot.show_selected(Selected("Record · A, B", groups))
    QtWidgets.QApplication.processEvents()


def _y(plot, row):
    QtWidgets.QApplication.processEvents()  # auto-range is fitted lazily
    return tuple(round(v, 3) for v in plot.plots[row].getViewBox().viewRange()[1])


def _right_click(plot, row):
    """The menu as right-clicking row *row* gives it."""
    shown = []
    plot.plot_menu.popup = lambda menu, pos: shown.append(menu)

    class Click:
        def screenPos(self):
            return QtCore.QPointF(10, 10)

    plot.plots[row].getViewBox().raiseContextMenu(Click())
    assert shown == [plot.graph_menu]


def test_the_menu_and_no_pyqtgraph_controls(plot, series):
    texts = [a.text() for a in plot.graph_menu.actions() if a.text()]
    assert texts == ["Plot Settings...", "Rescale", "Auto Range", "Keep This Range",
                     "Set Range...", "Grid", "Export..."]
    assert plot.graph_button.menu() is plot.graph_menu
    plot.graph_menu.aboutToShow.emit()
    assert not plot.plot_menu.keep_range_action.isEnabled()  # nothing plotted
    _show(plot, series)
    for item in plot.plots:
        assert item.buttonsHidden
    plot.graph_menu.aboutToShow.emit()
    assert plot.plot_menu.keep_range_action.isEnabled()
    assert plot.plot_menu.auto_range_action.isChecked()


def test_a_row_uses_its_channels_kept_range(plot, series):
    """The channel's plot settings: kept on the channel (a command), shared
    with the main Plot; shown again when Main2 plots it."""
    series.channels["A"].set_plot_style(plot_yrange=(-90.0, 40.0))
    _show(plot, series)
    assert _y(plot, 0) == (-90.0, 40.0)
    low, high = _y(plot, 1)  # B: fitted
    assert low <= 1.0 and high >= 450.0
    _right_click(plot, 1)  # Set Range... on B's row only
    plot.plot_menu.ask_ranges = lambda kept, shown, owner: (None, (0.0, 100.0))
    plot.plot_menu.set_range_action.trigger()
    assert series.channels["B"].plot_style == {"plot_yrange": (0.0, 100.0)}
    assert series.channels["A"].plot_style == {"plot_yrange": (-90.0, 40.0)}
    assert _y(plot, 1) == (0.0, 100.0)


def test_keep_and_auto_from_the_button_act_on_every_row(plot, series):
    _show(plot, series)
    plot.plots[0].getViewBox().setYRange(-75, -55, padding=0)
    plot.plot_menu.keep_range_action.trigger()  # ⋯: every row, its own range
    a, b = series.channels["A"].plot_style, series.channels["B"].plot_style
    assert a["plot_yrange"] == pytest.approx((-75, -55))
    assert b["plot_yrange"] is not None and b["plot_xrange"] == a["plot_xrange"]
    assert not plot.plot_menu.auto_range_action.isChecked()
    assert "Channel A" in plot.plot_menu.auto_range_action.toolTip()
    plot.plot_menu.auto_range_action.trigger()  # tick: every row forgotten
    assert series.channels["A"].plot_style == {} == series.channels["B"].plot_style
    assert plot.plot_menu.auto_range_action.isChecked()


def test_rescale_back_to_the_kept_range(plot, series):
    series.channels["A"].set_plot_style(plot_yrange=(-90.0, 40.0))
    _show(plot, series)
    plot.plots[0].getViewBox().setYRange(0, 1, padding=0)  # a zoom of your own
    plot.plot_menu.rescale_action.trigger()
    assert _y(plot, 0) == (-90.0, 40.0)


def test_x_is_shared(plot, series):
    series.channels["B"].set_plot_style(plot_xrange=(2.0, 5.0))
    _show(plot, series)
    QtWidgets.QApplication.processEvents()
    top, below = (item.getViewBox().viewRange()[0] for item in plot.plots)
    assert tuple(round(v, 3) for v in top) == (2.0, 5.0)  # B's X, on the top row
    assert below == pytest.approx((2.0, 5.0), abs=0.2)  # linked (aligned by pixel)


def test_rows_without_a_channel_keep_their_own_for_the_session(plot, series):
    _show(plot, series, with_channels=False)  # e.g. Main2's outputs
    _right_click(plot, 0)
    plot.plot_menu.ask_ranges = lambda kept, shown, owner: (None, (-80.0, -60.0))
    plot.plot_menu.set_range_action.trigger()
    assert series.channels["A"].plot_style == {}  # not the channel's
    assert _y(plot, 0) == (-80.0, -60.0)
    plot.clear()
    _show(plot, series, with_channels=False)  # plotted again: still kept
    assert _y(plot, 0) == (-80.0, -60.0)


def test_grid_on_every_row_and_kept_when_replotted(plot, series):
    _show(plot, series)
    plot.plot_menu.grid_action.trigger()
    assert all(item.ctrl.xGridCheck.isChecked() for item in plot.plots)
    _show(plot, series)
    assert all(item.ctrl.xGridCheck.isChecked() for item in plot.plots)


def test_plot_settings_a_channels_as_the_plots(plot, series):
    """Right-click B's row: B's settings (Settings › Plot's defaults), one
    command; its style and range drawn."""
    series.channels["B"].set_plot_style(plot_trace_width=2.0)
    _show(plot, series)
    asked = []

    def ask(owner, defaults, overrides, shown, style_shown):
        asked.append((owner, defaults, overrides, style_shown))
        return {"plot_trace_color": "#c62828", "plot_trace_width": 2.0,
                "plot_xrange": None, "plot_yrange": (0.0, 100.0)}

    plot._ask_plot_settings = ask
    _right_click(plot, 1)
    plot.plot_settings_action.trigger()
    owner, defaults, overrides, style_shown = asked[0]
    assert owner == "Channel B" and style_shown
    assert defaults["plot_trace_color"] == "#000000"  # Settings › Plot's
    assert overrides == {"plot_trace_width": 2.0}
    assert series.channels["B"].plot_style == {
        "plot_trace_color": "#c62828", "plot_trace_width": 2.0, "plot_yrange": (0.0, 100.0)}
    assert series.channels["A"].plot_style == {}  # B's row only
    assert _y(plot, 1) == (0.0, 100.0)
    pen = plot.plots[1].listDataItems()[0].opts["pen"]
    assert pen.widthF() == 2.0  # its width (its colour: the rainbow's, Plot...'s default)


def test_plot_settings_from_the_button_each_row_cancel_stops(plot, series):
    _show(plot, series)
    owners = []

    def ask(owner, defaults, overrides, shown, style_shown):
        owners.append(owner)
        return None  # cancelled

    plot._ask_plot_settings = ask
    plot.plot_settings_action.trigger()
    assert owners == ["Channel A"]  # Cancel: not B's
    assert series.channels["A"].plot_style == {} == series.channels["B"].plot_style


def test_plot_settings_a_row_without_a_channel_its_ranges(plot, series):
    _show(plot, series, with_channels=False)
    asked = []

    def ask(owner, defaults, overrides, shown, style_shown):
        asked.append((owner, style_shown))
        return {"plot_xrange": None, "plot_yrange": (-80.0, -60.0)}

    plot._ask_plot_settings = ask
    _right_click(plot, 0)
    plot.plot_settings_action.trigger()
    assert asked == [("A", False)]  # no trace style: ranges alone
    assert _y(plot, 0) == (-80.0, -60.0)
    assert series.channels["A"].plot_style == {}


def test_the_dialog_with_ranges_alone(qtbot):
    from pyneuromatic.gui.plot_settings_dialog import PlotSettingsDialog

    dialog = PlotSettingsDialog("Avg_RecordA", {}, {}, ((0.0, 1.0), (0.0, 1.0)),
                                style_shown=False)
    qtbot.addWidget(dialog)
    assert [b.title() for b in dialog.findChildren(QtWidgets.QGroupBox)] == ["Axes"]
    assert dialog.values() == {"plot_xrange": None, "plot_yrange": None}
