"""The Plot's settings for each channel (#467): its trace style and axis
ranges, over Settings › Plot's defaults; the Data plot's, one for all
arrays outside a series."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
from PyQt6 import QtWidgets  # noqa: E402

import pyneuromatic.core.nm_command_history as nmch  # noqa: E402
from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.range_dialog import RangeDialog  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    """Record: A (around -70) and B (around 0, larger) x 3 epochs; Single,
    an array outside the series."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=3, n_points=10)
    for i, data in enumerate(series.channels["A"].data):
        data.nparray = -70.0 + np.arange(10.0) + i
    for i, data in enumerate(series.channels["B"].data):
        data.nparray = np.arange(10.0) * 50 + i
    folder.data.new("Single", nparray=np.arange(5.0))
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.resize(1000, 700)
    window.show()
    qtbot.waitExposed(window)
    window.series, window.folder, window.manager = series, folder, manager
    return window


def _view(app):
    return app.plot_widget.plot_widget.getPlotItem().getViewBox()


def _pen(app):
    return app.plot_widget.plot_widget.getPlotItem().listDataItems()[-1].opts["pen"]


def _channel(app, name):
    app.selection_model.update(channel=app.series.channels[name])


def _epoch(app, name):
    app.selection_model.update(epoch=app.series.epochs[name])


def test_each_channel_its_own_style(app):
    plot = app.plot_widget
    plot.set_plot_style({"plot_trace_color": "#c62828"})
    assert app.series.channels["A"].plot_style == {"plot_trace_color": "#c62828"}
    assert nmch.get_command_history().buffer[-1]["command"].endswith(
        "channels['A'].set_plot_style(plot_trace_color='#c62828')")
    assert _pen(app).color().name() == "#c62828"
    _channel(app, "B")
    assert plot.plot_owner_text() == "Channel B"
    assert _pen(app).color().name() == "#000000"  # Settings › Plot's
    _channel(app, "A")
    assert _pen(app).color().name() == "#c62828"


def test_a_kept_range_stays_while_stepping(app):
    plot = app.plot_widget
    plot.set_plot_style({"plot_yrange": (-90.0, 40.0)})
    assert _view(app).viewRange()[1] == pytest.approx([-90.0, 40.0])
    _epoch(app, "E2")
    assert _view(app).viewRange()[1] == pytest.approx([-90.0, 40.0])
    # B: none kept, auto (its data, ~0 to 450)
    _channel(app, "B")
    assert _view(app).autoRangeEnabled() == [True, True]
    QtWidgets.QApplication.processEvents()  # pyqtgraph fits the range lazily
    y0, y1 = _view(app).viewRange()[1]
    assert y0 < 10 and y1 > 400
    _channel(app, "A")
    assert _view(app).viewRange()[1] == pytest.approx([-90.0, 40.0])
    # Rescale: back to the kept range, after a zoom
    _view(app).setYRange(-75, -65, padding=0)
    plot.rescale()
    assert _view(app).viewRange()[1] == pytest.approx([-90.0, 40.0])


def test_a_zoom_of_your_own_stays_while_stepping(app):
    _view(app).setYRange(-72, -60, padding=0)
    _epoch(app, "E1")
    assert _view(app).viewRange()[1] == pytest.approx([-72, -60])


def test_keep_set_and_auto_range(app, monkeypatch):
    plot = app.plot_widget
    auto = plot.auto_range_action
    assert auto.isCheckable() and auto.isChecked()  # by default: the data fitted
    menu = plot.graph_menu.actions()
    assert [a.text() for a in menu[:5]] == ["Rescale", "Auto Range", "Keep This Range",
                                           "Set Range...", ""]  # then a divider
    assert menu[4].isSeparator()
    _view(app).setRange(xRange=(2, 6), yRange=(-68, -62), padding=0)
    plot.keep_range_action.trigger()
    x_range, y_range = plot.kept_ranges()
    assert x_range == pytest.approx((2, 6)) and y_range == pytest.approx((-68, -62))
    assert not auto.isChecked() and "Y kept: -68 to -62" in auto.toolTip()
    # Set Range...: X typed, Y auto
    asked = []

    def ask(kept, shown, owner):
        asked.append((kept, owner))
        return (0.0, 5.0), None

    monkeypatch.setattr(plot, "_ask_ranges", ask)
    plot.set_range_action.trigger()
    assert asked[0][1] == "Channel A" and asked[0][0][1] == pytest.approx((-68, -62))
    assert plot.kept_ranges() == ((0.0, 5.0), None)
    assert _view(app).viewRange()[0] == pytest.approx([0.0, 5.0])
    assert not auto.isChecked() and "X kept: 0 to 5" in auto.toolTip()  # Y auto: still unticked
    auto.trigger()  # ticked: the kept ranges forgotten
    assert auto.isChecked() and plot.kept_ranges() == (None, None)
    assert app.series.channels["A"].plot_style == {}
    # Unticked: the range shown kept
    _view(app).setRange(xRange=(1, 3), yRange=(-69, -66), padding=0)
    auto.trigger()
    assert not auto.isChecked()
    assert plot.kept_ranges()[0] == pytest.approx((1, 3))
    # Another channel: its own (none kept: ticked)
    _channel(app, "B")
    assert auto.isChecked()


def test_the_data_plot(app):
    """An array outside a series: the Data plot's settings, one for all
    arrays (the session's), not a channel's."""
    plot = app.plot_widget
    app.selection_model.update(data=app.folder.data["Single"], source="data")
    assert plot.plot_channel() is None and plot.plot_owner_text() == "Data"
    plot.set_plot_style({"plot_trace_width": 4.0})
    assert _pen(app).widthF() == 4.0
    assert app.series.channels["A"].plot_style == {}
    assert plot.plot_overrides() == {"plot_trace_width": 4.0}


def test_the_range_dialog(qtbot):
    dialog = RangeDialog(((0.0, 5.0), None), ((0.0, 5.0), (-1.0, 1.0)), "Channel A")
    qtbot.addWidget(dialog)
    x_auto, x_low, x_high = dialog.rows["X"]
    y_auto, y_low, _y_high = dialog.rows["Y"]
    assert not x_auto.isChecked() and y_auto.isChecked() and not y_low.isEnabled()
    assert dialog.ranges() == ((0.0, 5.0), None)
    x_low.setText("9")
    dialog.accept()
    assert "Min must be less than Max" in dialog.error_label.text()
    x_low.setText("abc")
    dialog.accept()
    assert "must be numbers" in dialog.error_label.text()


def test_no_pyqtgraph_auto_range_button(app):
    """Its "A" (shown while not auto-ranging) is hidden: Rescale and Auto
    Range do that, keeping a channel's range."""
    plot_item = app.plot_widget.plot_widget.getPlotItem()
    app.plot_widget.set_plot_style({"plot_yrange": (-90.0, 40.0)})
    QtWidgets.QApplication.processEvents()
    assert plot_item.buttonsHidden
    assert not plot_item.autoBtn.isVisible()
