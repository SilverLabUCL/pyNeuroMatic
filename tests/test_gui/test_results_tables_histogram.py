"""A saved histogram's table, shared by Stats2, Spike2 and Event2 (#670,
#671): a row per bin, named by its left edge (unequal bins: from
H_<name>_edges), one column headed by its y label, counts whole numbers."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.event2_view import EventTables  # noqa: E402
from pyneuromatic.gui.results_tables import histogram_key, histogram_of_key  # noqa: E402
from pyneuromatic.gui.results_view import StatsTables  # noqa: E402
from pyneuromatic.gui.spike2_view import SpikeTables  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def toolfolder():
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo", select=False)
    tf = folder.toolfolders.new("Results_0")
    # Equal bins of 0.5 from -1; and unequal bins, edges 0, 1, 3, 7
    tf.data.new("H_equal", nparray=np.array([2.0, 0.0, 5.0]),
                xscale={"start": -1.0, "delta": 0.5}, yscale={"label": "count"})
    tf.data.new("H_unequal", nparray=np.array([0.25, 0.5, 0.25]),
                yscale={"label": "probability"})
    tf.data.new("H_unequal_edges", nparray=np.array([0.0, 1.0, 3.0, 7.0]))
    return tf


def _rows(tables):
    return [tables.arrays_table.verticalHeaderItem(r).text()
            for r in range(tables.arrays_table.rowCount())]


def _values(tables):
    return [tables.arrays_table.item(r, 0).text() for r in range(tables.arrays_table.rowCount())]


def test_the_key():
    assert histogram_key("H_SP_ISI") == "histogram:H_SP_ISI"
    assert histogram_of_key("histogram:H_SP_ISI") == "H_SP_ISI"
    assert histogram_of_key("w0") is None and histogram_of_key(None) is None


@pytest.mark.parametrize("cls", [StatsTables, SpikeTables, EventTables])
def test_each_tools_tables(qtbot, toolfolder, cls):
    tables = cls()
    qtbot.addWidget(tables)
    tables.show_results(toolfolder, histogram_key("H_equal"))
    assert tables.key == "histogram:H_equal"
    assert tables.title_label.text() == "Results_0  H_equal (a row per bin)"
    assert tables.columns == ["H_equal"]
    assert tables.arrays_table.horizontalHeaderItem(0).text() == "Count"  # capitalised
    assert _rows(tables) == ["-1.000", "-0.500", "0.000"]  # left edges
    assert _values(tables) == ["2", "0", "5"]  # whole numbers
    assert tables.summary_table.item(0, 0).text() == "2.333"  # the mean, below
    # Unequal bins: rows from the edges; a probability as it is
    tables.show_results(toolfolder, histogram_key("H_unequal"))
    assert tables.arrays_table.horizontalHeaderItem(0).text() == "Probability"
    assert _rows(tables) == ["0.000", "1.000", "3.000"]
    assert _values(tables) == ["0.250", "0.500", "0.250"]


def test_a_missing_histogram_is_empty(qtbot, toolfolder):
    tables = SpikeTables()
    qtbot.addWidget(tables)
    tables.show_results(toolfolder, histogram_key("H_gone"))
    assert tables.columns == [] and tables.arrays_table.rowCount() == 0
