"""Tool plots' ⋯ menu (#467): Stats2, Spike2, Event2 and Fit2's plot of
values, with Plot Settings... (test_tool_plot_styles), Rescale, Auto Range, Keep This Range, Set Range..., Grid and
Export..., as the main Plot's. A range is kept for each column plotted
(its kind and axis labels), for the session; no pyqtgraph "A" button or
axis menu."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
from PyQt6 import QtWidgets  # noqa: E402

from pyneuromatic.gui.context_views import ValuesPlot  # noqa: E402

pytestmark = pytest.mark.gui

AMP = ("Event_0: EV_amp", np.array([1.0, 3.0, 2.0, 5.0]), None, "event", "EV_amp (mV)")
RISE = ("Event_0: EV_rise", np.array([100.0, 300.0, 200.0]), None, "event", "EV_rise (ms)")


@pytest.fixture
def plot(qtbot):
    widget = ValuesPlot()
    qtbot.addWidget(widget)
    widget.resize(500, 400)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _view(plot):
    return plot.plot_widget.getPlotItem().getViewBox()


def _y_shown(plot):
    QtWidgets.QApplication.processEvents()  # auto-range is fitted lazily
    return tuple(round(v, 3) for v in _view(plot).viewRange()[1])


def _texts(menu):
    return [a.text() for a in menu.actions() if a.text()]


def test_the_menu(plot):
    assert _texts(plot.graph_menu) == ["Plot Settings...", "Rescale", "Auto Range",
                                       "Keep This Range", "Set Range...", "Grid", "Export..."]
    assert plot.graph_button.menu() is plot.graph_menu
    # nothing plotted: no range to keep
    assert not plot.keep_range_action.isEnabled()
    plot.show_values(*AMP)
    plot.graph_menu.aboutToShow.emit()
    assert plot.keep_range_action.isEnabled() and plot.auto_range_action.isChecked()
    assert plot.owner_text() == "Points: EV_amp (mV) vs event"


def test_no_pyqtgraph_range_controls(plot):
    plot.show_values(*AMP)
    _view(plot).setYRange(0, 50)  # not auto: pyqtgraph would show its "A"
    QtWidgets.QApplication.processEvents()
    plot_item = plot.plot_widget.getPlotItem()
    assert plot_item.buttonsHidden and not plot_item.autoBtn.isVisible()
    shown = []
    plot._popup = lambda menu, pos: shown.append(menu)

    class Click:
        def screenPos(self):
            from PyQt6 import QtCore
            return QtCore.QPointF(10, 10)

    _view(plot).raiseContextMenu(Click())
    assert shown == [plot.graph_menu]  # not pyqtgraph's View All / X axis menu


def test_a_range_kept_for_each_column(plot):
    plot.show_values(*AMP)
    _view(plot).setYRange(-10, 10, padding=0)
    plot.keep_range()
    assert plot.kept_ranges()[1] == (-10.0, 10.0)
    assert not plot.auto_range_action.isChecked()
    assert "Y kept: -10 to 10" in plot.auto_range_action.toolTip()
    plot.show_values(*RISE)  # another column: fitted, not amp's range
    assert plot.kept_ranges() == (None, None) and plot.auto_range_action.isChecked()
    low, high = _y_shown(plot)
    assert low <= 100.0 and high >= 300.0 and high < 1000.0
    plot.show_values("Event_1: EV_amp", *AMP[1:])  # amp again (another subfolder)
    assert _y_shown(plot) == (-10.0, 10.0)
    plot.show_values("Event_0: EV_amp", np.array([2, 1]), np.array([0.0, 2.0, 4.0]),
                     "EV_amp (mV)", "Count", "histogram")
    assert plot.kept_ranges() == (None, None)  # a histogram's own


def test_rescale_set_and_auto_range(plot):
    plot.show_values(*AMP)
    plot._ask_ranges = lambda kept, shown, owner: (None, (0.0, 8.0))
    plot.set_range()
    assert plot.kept_ranges() == (None, (0.0, 8.0))
    assert _y_shown(plot) == (0.0, 8.0)
    _view(plot).setYRange(100, 200, padding=0)  # a zoom of your own
    plot.rescale()
    assert _y_shown(plot) == (0.0, 8.0)  # back to the kept range
    plot.auto_range_action.trigger()  # tick: forgotten
    assert plot.kept_ranges() == (None, None) and plot.auto_range_action.isChecked()
    low, high = _y_shown(plot)
    assert low <= 1.0 and high >= 5.0 and high < 8.0
    plot.auto_range_action.trigger()  # untick: the range shown kept
    assert plot.kept_ranges()[1] is not None


def test_a_new_column_fits_after_a_zoom(plot):
    """With nothing kept, a zoom doesn't carry over to the next array."""
    plot.show_values(*AMP)
    _view(plot).setYRange(100, 200, padding=0)
    plot.show_values(*RISE)
    low, high = _y_shown(plot)
    assert low <= 100.0 and high >= 300.0


def test_cleared(plot):
    plot.show_values(*AMP)
    plot.keep_range()
    plot.clear()
    plot.graph_menu.aboutToShow.emit()
    assert not plot.set_range_action.isEnabled() and plot.owner_text() == ""
    plot.show_values(*AMP)
    assert plot.kept_ranges()[1] is not None  # still kept, for the session


def test_grid(plot):
    plot.grid_action.trigger()
    assert plot.plot_widget.getPlotItem().ctrl.xGridCheck.isChecked()
