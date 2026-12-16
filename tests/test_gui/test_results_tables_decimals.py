"""Results tables' decimals: each table's own, set from its window's
Settings, not its class's, so one window's (or test's) don't change
another's (#626)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow
from pyneuromatic.gui.fit2_view import FitTables
from pyneuromatic.gui.results_tables import ResultsTables, value_text
from pyneuromatic.gui.results_view import StatsTables
from pyneuromatic.gui.spike2_view import SpikeTables

pytestmark = pytest.mark.gui


def _window(qtbot):
    manager = NMManager(quiet=True)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    return window


@pytest.mark.parametrize("tool, attribute", [("Spike", "spike2"), ("Stats", "stats2")])
def test_two_windows_each_their_own(qtbot, tool, attribute):
    one, two = _window(qtbot), _window(qtbot)
    one.tool_tabs[tool].set_config_option("decimals", 1)
    tables_one = getattr(one.tool_tabs[tool], attribute).tables
    tables_two = getattr(two.tool_tabs[tool], attribute).tables
    assert tables_one.decimals == 1
    assert tables_two.decimals == 3  # the other window's: as it was
    assert tables_one._value_text(2.0) == "2.0"
    assert tables_two._value_text(2.0) == "2.000"
    # A window made later starts at the default, not the last one set
    three = _window(qtbot)
    assert getattr(three.tool_tabs[tool], attribute).tables.decimals == 3


def test_the_classes_keep_their_defaults(qtbot):
    window = _window(qtbot)
    window.tool_tabs["Spike"].set_config_option("decimals", 0)
    window.tool_tabs["Stats"].set_config_option("decimals", 0)
    assert (ResultsTables.DEFAULT_DECIMALS, SpikeTables.DEFAULT_DECIMALS,
            StatsTables.DEFAULT_DECIMALS) == (3, 3, 3)
    assert FitTables.DEFAULT_DECIMALS is None  # significant digits
    for cls in (SpikeTables, StatsTables, FitTables):
        tables = cls()
        qtbot.addWidget(tables)
        assert tables.decimals == cls.DEFAULT_DECIMALS
        assert "decimals" not in vars(cls)  # never set on the class


def test_value_text():
    assert value_text(2.5, 3) == "2.500"
    assert value_text(2.5, 0) == "2"
    assert value_text(np.int64(41), 3) == "41"  # a count, as it is
    assert value_text(np.nan, 3) == "NaN"
    assert value_text(-np.inf, 3) == "-inf"
    assert value_text("RecordA0", 3) == "RecordA0"
    assert value_text(1.23456789e-11, None) == "1.23457e-11"  # Fit2's: 6 digits
    assert value_text(1250.0, None) == "1250"
