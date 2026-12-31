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
    assert [a.text() for a in menu[:7]] == ["Plot Settings...", "", "Rescale", "Auto Range",
                                           "Keep This Range", "Set Range...", ""]
    assert menu[1].isSeparator() and menu[6].isSeparator()  # dividers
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


# --- Plot Settings... (#467) ----------------------------------------------------

from pyneuromatic.core.nm_channel import PLOT_KEYS  # noqa: E402
from pyneuromatic.core.nm_settings import NMSettings  # noqa: E402
from pyneuromatic.gui.plot_settings_dialog import PlotSettingsDialog  # noqa: E402

DEFAULTS = {k: NMSettings._schema[k]["default"] for k in (
    "plot_trace_color", "plot_trace_width", "plot_trace_line", "plot_trace_symbol",
    "plot_trace_symbol_size", "plot_overlay_color", "plot_overlay_width")}
SHOWN = ((0.0, 9.0), (-70.0, -60.0))


def _dialog(qtbot, overrides, **kwargs):
    dialog = PlotSettingsDialog("Channel A", DEFAULTS, overrides, SHOWN, **kwargs)
    qtbot.addWidget(dialog)
    return dialog


def test_the_dialog_shows_own_and_default(qtbot):
    dialog = _dialog(qtbot, {"plot_trace_color": "#c62828", "plot_yrange": (-90.0, 40.0)})
    # its own: unticked, editable
    assert not dialog.default_boxes["plot_trace_color"].isChecked()
    assert dialog.controls["plot_trace_color"].isEnabled()
    assert dialog.controls["plot_trace_color"].text() == "#c62828"
    # a default: ticked, Settings › Plot's value, greyed
    width = dialog.controls["plot_trace_width"]
    assert dialog.default_boxes["plot_trace_width"].isChecked()
    assert not width.isEnabled() and width.value() == 2.0
    # ranges: Y kept, X auto (the range shown, greyed)
    low, high = dialog.range_edits["plot_yrange"]
    assert (low.text(), high.text()) == ("-90", "40") and low.isEnabled()
    assert dialog.default_boxes["plot_xrange"].isChecked()
    assert dialog.range_edits["plot_xrange"][1].text() == "9"
    values = dialog.values()
    assert set(values) == set(PLOT_KEYS)
    assert values["plot_trace_color"] == "#c62828" and values["plot_trace_width"] is None
    assert values["plot_yrange"] == (-90.0, 40.0) and values["plot_xrange"] is None


def test_the_dialog_edits(qtbot):
    dialog = _dialog(qtbot, {"plot_trace_color": "#c62828"})
    dialog.default_boxes["plot_trace_width"].setChecked(False)
    dialog.controls["plot_trace_width"].setValue(4.0)
    dialog.default_boxes["plot_trace_symbol"].setChecked(False)
    symbol = dialog.controls["plot_trace_symbol"]
    symbol.setCurrentIndex(symbol.findData("circle"))
    dialog._choose_color = lambda initial: "#1565c0"
    dialog.default_boxes["plot_overlay_color"].setChecked(False)
    dialog.controls["plot_overlay_color"].click()
    dialog.default_boxes["plot_trace_color"].setChecked(True)  # back to the default
    assert dialog.controls["plot_trace_color"].text() == "#000000"
    values = dialog.values()
    assert values["plot_trace_width"] == 4.0 and values["plot_trace_symbol"] == "circle"
    assert values["plot_overlay_color"] == "#1565c0" and values["plot_trace_color"] is None
    # ticked again then unticked: its own value kept meanwhile
    dialog.default_boxes["plot_trace_width"].setChecked(True)
    dialog.default_boxes["plot_trace_width"].setChecked(False)
    assert dialog.values()["plot_trace_width"] == 4.0
    dialog.use_all_defaults()
    assert all(v is None for v in dialog.values().values())


def test_the_dialog_checks_ranges(qtbot):
    dialog = _dialog(qtbot, {})
    dialog.default_boxes["plot_yrange"].setChecked(False)
    low, high = dialog.range_edits["plot_yrange"]
    low.setText("5")
    high.setText("1")
    dialog.accept()
    assert dialog.error_label.text() == "Y: Min must be less than Max"
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted
    high.setText("abc")
    with pytest.raises(ValueError, match="Y: Min and Max must be numbers"):
        dialog.values()


def test_the_dialog_settings_plot_button(qtbot):
    changed = dict(DEFAULTS, plot_trace_width=5.0)
    dialog = _dialog(qtbot, {}, open_defaults=lambda: changed)
    dialog.defaults_button.click()
    assert dialog.controls["plot_trace_width"].value() == 5.0  # the new default
    assert _dialog(qtbot, {}).defaults_button is None


def test_plot_settings_sets_what_changed(app, monkeypatch):
    """OK: the settings changed, for this channel, as one command."""
    panel = app.plot_widget
    panel.set_plot_style({"plot_trace_color": "#c62828"})
    asked = []

    def ask(owner, defaults, overrides, shown):
        asked.append((owner, overrides))
        values = {k: overrides.get(k) for k in PLOT_KEYS}
        values.update(plot_trace_width=3.0, plot_yrange=(-90.0, 40.0))
        return values

    monkeypatch.setattr(panel, "_ask_plot_settings", ask)
    calls = []
    channel = app.series.channels["A"]
    original = channel.set_plot_style
    monkeypatch.setattr(channel, "set_plot_style",
                        lambda **values: (calls.append(values), original(**values)))
    panel.plot_settings_action.trigger()
    assert asked == [("Channel A", {"plot_trace_color": "#c62828"})]
    assert calls == [{"plot_trace_width": 3.0, "plot_yrange": (-90.0, 40.0)}]  # one call
    assert channel.plot_style == {"plot_trace_color": "#c62828", "plot_trace_width": 3.0,
                                  "plot_yrange": (-90.0, 40.0)}
    assert _pen(app).widthF() == 3.0
    QtWidgets.QApplication.processEvents()
    assert tuple(round(v, 3) for v in _view(app).viewRange()[1]) == (-90.0, 40.0)


def test_plot_settings_cancel_or_unchanged(app, monkeypatch):
    panel = app.plot_widget
    channel = app.series.channels["A"]
    calls = []
    monkeypatch.setattr(channel, "set_plot_style", lambda **values: calls.append(values))
    monkeypatch.setattr(panel, "_ask_plot_settings", lambda *args: None)
    panel.edit_plot_settings()
    monkeypatch.setattr(panel, "_ask_plot_settings",
                        lambda owner, defaults, overrides, shown: {k: None for k in PLOT_KEYS})
    panel.edit_plot_settings()  # all defaults, as they were
    assert calls == []


def test_plot_settings_back_to_defaults(app, monkeypatch):
    panel = app.plot_widget
    panel.set_plot_style({"plot_trace_color": "#c62828", "plot_xrange": (0.0, 5.0)})
    monkeypatch.setattr(panel, "_ask_plot_settings",
                        lambda owner, defaults, overrides, shown: {k: None for k in PLOT_KEYS})
    panel.edit_plot_settings()
    assert app.series.channels["A"].plot_style == {}
    assert panel.auto_range_action.isChecked()


def test_plot_settings_for_the_data_plot(app, monkeypatch):
    app.selection_model.update(data=app.folder.data["Single"])
    panel = app.plot_widget
    seen = []

    def ask(owner, defaults, overrides, shown):
        seen.append(owner)
        return dict({k: None for k in PLOT_KEYS}, plot_trace_color="#2e7d32")

    monkeypatch.setattr(panel, "_ask_plot_settings", ask)
    panel.edit_plot_settings()
    assert seen == ["Data"]
    assert panel.plot_overrides() == {"plot_trace_color": "#2e7d32"}
    assert app.series.channels["A"].plot_style == {}


