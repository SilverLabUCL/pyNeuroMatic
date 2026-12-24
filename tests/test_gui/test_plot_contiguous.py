"""The Plot's contiguous epochs (#691): with epochs whose x scales run on (a
recording saved in chunks), the previous and next epochs drawn either side
of the trace shown, in the overlay style, to view only."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.core.nm_transform import NMTransformInvert  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    """Record: A x 3 epochs of 1000 points (100 ms), x continuous; E1
    shown. Each epoch's values its number (E2's 2.0), E2's first point
    -50 (an event's peak just past E1's end)."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=1000)
    for i, data in enumerate(series.epoch_data_map("A").values()):
        data.nparray = np.full(1000, float(i))
        data.xscale.delta = 0.1
    series.epoch_data_map("A")["E2"].nparray[0] = -50.0
    series.set_xstart_continuous()
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E1"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.series = series
    return window


def _names(app):
    return [data.name for data in app.plot_widget.contiguous_traces]


def _select(app, epoch):
    app.selection_model.update(epoch=app.series.epochs[epoch])


def _view(app):
    return app.plot_widget.plot_widget.getPlotItem().getViewBox()


def test_either_side(app):
    assert _names(app) == ["RecordA0", "RecordA2"]
    assert app.plot_widget.shown_trace.name == "RecordA1"
    _select(app, "E0")  # the first: only the next
    assert _names(app) == ["RecordA1"]
    _select(app, "E2")
    assert _names(app) == ["RecordA1"]


def test_the_current_drawn_last_and_on_top(app):
    curves = app.plot_widget.plot_widget.getPlotItem().listDataItems()
    assert len(curves) == 3
    current = curves[-1]
    assert current.yData[0] == 1.0  # E1's
    assert all(c.zValue() < current.zValue() for c in curves[:-1])
    # In the overlay's colour, opaque (overlays' are see-through)
    overlay = app.plot_widget._overlay_style()["pen"].color()
    assert overlay.alpha() < 255
    for curve in curves[:-1]:
        color = curve.opts["pen"].color()
        assert color.name() == overlay.name() and color.alpha() == 255


def test_epochs_from_zero_or_a_gap_not_drawn(app):
    app.series.set_xstart_continuous(gap=5.0)
    app.plot_widget._render_current_traces()
    assert _names(app) == []
    for data in app.series.epoch_data_map("A").values():
        data.xscale.start = 0.0
    app.plot_widget._render_current_traces()
    assert _names(app) == []


def test_rescale_fits_the_current_trace(app):
    """The neighbours are left out of the axes' fit: the same as without
    them (E1's, 100 to 199.9, and the curve's click padding)."""
    (x0, x1), _y = _view(app).childrenBounds()
    assert 90 < x0 <= 100 and 199.9 <= x1 < 210
    app._manager.settings.plot_contiguous = False
    app.plot_widget.set_trace_style(app._manager.settings)
    assert _names(app) == []
    assert _view(app).childrenBounds()[0] == pytest.approx((x0, x1))


def test_view_around_an_edge_fits_the_neighbour_too(app):
    """Event1's view (show_x_view) across E1's end: y down to E2's -50."""
    app.plot_widget.show_x_view(195.0, 205.0)
    (x0, x1), (y0, y1) = _view(app).viewRange()
    assert (x0, x1) == (195.0, 205.0)
    assert y0 < -50 and y1 > 2


def test_the_setting_turns_it_off(app):
    settings = app._manager.settings
    dialog = app.settings_dialog()
    assert dialog.contiguous_checkbox.isChecked()
    dialog.contiguous_checkbox.setChecked(False)
    assert settings.plot_contiguous is False
    assert _names(app) == []
    dialog.contiguous_checkbox.setChecked(True)
    assert _names(app) == ["RecordA0", "RecordA2"]


def test_not_with_overlay(app):
    """Overlay on: its traces drawn instead (side by side, with x
    continuous)."""
    app.plot_widget.overlay_count.setValue(2)
    assert _names(app) == []
    app.plot_widget.overlay_count.setValue(0)
    assert _names(app) == ["RecordA0", "RecordA2"]


def test_the_channels_transforms_too(app):
    app.series.channels["A"].transform = [NMTransformInvert()]
    app.plot_widget._render_current_traces()
    values = [float(d.nparray[-1]) for d in app.plot_widget.contiguous_traces]
    assert values == [-0.0, -2.0]
