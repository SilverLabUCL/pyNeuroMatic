"""The channel Plot's ± Stdv and ± SEM bands (#571): the current trace with
a band of its spread, the Stdv_ (or SEM_) array named after it."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow
from pyneuromatic.gui.context_views import spread_of

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    """Series Record, channel A x 2 epochs; Stdv_RecordA0 and Var_RecordA1
    in the folder (no SEM_ arrays)."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=4)
    for number, data in enumerate(series.channels["A"].data):
        data.nparray = np.arange(4.0) + 10 * number
    folder.data.new("Stdv_RecordA0", nparray=np.full(4, 0.5))
    folder.data.new("Var_RecordA1", nparray=np.full(4, 4.0))
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.series = series
    return window


def test_spread_of_follows_the_rule(app):
    folder = app.series.get_data("A", "E0")._parent
    assert np.allclose(spread_of(folder, "RecordA0", "stdv"), 0.5)
    assert np.allclose(spread_of(folder, "RecordA1", "stdv"), 2.0)  # √ its Var_
    assert spread_of(folder, "RecordA0", "sem") is None
    assert spread_of(None, "RecordA0", "stdv") is None


def test_the_band_around_the_current_trace(app):
    plot = app.plot_widget
    stdv, sem = plot.spread_actions["stdv"], plot.spread_actions["sem"]
    assert [a.text() for a in (stdv, sem)] == ["Plot ± Stdv", "Plot ± SEM"]
    assert stdv.isEnabled() and not sem.isEnabled()  # E0 has a Stdv_, no SEM_
    assert plot.spread_drawn is None  # not chosen
    stdv.setChecked(True)
    lower, upper = plot.spread_drawn
    assert np.allclose(lower, np.arange(4.0) - 0.5)
    assert np.allclose(upper, np.arange(4.0) + 0.5)
    # Stepping: E1's from its Var_ (± 2)
    app.selection_model.update(epoch=app.series.epochs["E1"])
    lower, upper = plot.spread_drawn
    assert np.allclose(upper - lower, 4.0)
    # One band at a time; SEM_: none, so none drawn
    sem.setChecked(True)
    assert not stdv.isChecked() and plot.spread_drawn is None
    sem.setChecked(False)
    assert plot.spread_kind() is None
