"""The Data table's cells, editable or not (#698): a column's lock found
once, not for each of its rows (selecting a column of a long array asked
for each row's flags, each searching the folder's data series)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6 import QtCore, QtWidgets  # noqa: E402

from pyneuromatic.core.nm_data import NMDataContainer  # noqa: E402
from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.context_views import ChannelTableModel  # noqa: E402

pytestmark = pytest.mark.gui

Flag = QtCore.Qt.ItemFlag


@pytest.fixture
def model(qtbot):
    """Series Record: A x 2 epochs of 5 points, and Short (3 points), not
    in a series."""
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=5)
    for data in series.channels["A"].data:
        data.nparray = np.arange(5.0)
    folder.data.new("Short", nparray=np.arange(3.0))
    model = ChannelTableModel()
    model.set_arrays([folder.data["RecordA0"], folder.data["RecordA1"], folder.data["Short"]])
    model.folder, model.series = folder, series
    return model


def _editable(model, row, column):
    return bool(model.flags(model.index(row, column)) & Flag.ItemIsEditable)


def test_editable_or_not(model):
    assert not _editable(model, 0, 0)  # the x column
    assert _editable(model, 4, 1) and _editable(model, 2, 3)
    assert not _editable(model, 4, 3)  # past Short's end
    flags = model.flags(model.index(0, 1))
    assert flags & Flag.ItemIsSelectable and flags & Flag.ItemIsEnabled
    assert flags & Flag.ItemNeverHasChildren  # as a table model's own
    assert model.flags(QtCore.QModelIndex()) == Flag.NoItemFlags


def test_locking_applies_at_once(model):
    """Locked after the table is shown: its columns read-only, at once."""
    model.series.locked = True
    assert not _editable(model, 0, 1) and not _editable(model, 0, 2)
    assert _editable(model, 0, 3)  # Short: in no series
    model.series.locked = False
    assert _editable(model, 0, 1)


def test_an_x_array_of_a_locked_series(model):
    """Protected as the series' own arrays are."""
    folder = model.folder
    times = folder.data.new("Times", nparray=np.arange(5.0) * 0.1)
    model.series.set_xarray(times)
    model.set_arrays([times])
    assert _editable(model, 0, 1)
    model.series.locked = True
    assert not _editable(model, 0, 1)


def test_transformed_not_editable(model):
    model.set_transform(model.series.channels["A"])
    assert not _editable(model, 0, 1)


def test_a_columns_series_found_once(model, monkeypatch):
    calls = []
    original = NMDataContainer.dataseries_of
    monkeypatch.setattr(NMDataContainer, "dataseries_of",
                        lambda self, name: calls.append(name) or original(self, name))
    for row in range(5):
        model.flags(model.index(row, 1))
    assert calls == ["RecordA0"]
    model.refresh()  # e.g. after an edit: found again
    model.flags(model.index(0, 1))
    assert calls == ["RecordA0", "RecordA0"]


def test_selecting_a_column(qtbot, model):
    view = QtWidgets.QTableView()
    qtbot.addWidget(view)
    view.setModel(model)
    view.selectColumn(2)
    assert view.selectionModel().isColumnSelected(2, QtCore.QModelIndex())
