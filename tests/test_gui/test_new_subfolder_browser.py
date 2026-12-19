"""A subfolder made by a tool's New Subfolder… (Event1, Spike1, Fit1) shows
in the Browser at once, as a run's does (#662)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from PyQt6 import QtCore  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.tools.nm_tool_folder import NMToolFolder  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=100)
    for data in series.channels["A"].data:
        data.nparray = np.sin(np.arange(100) / 5.0)
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(epoch_set="All")
    window.manager = manager
    return window


def _subfolders_in_browser(app) -> set[str]:
    """The names of the subfolders in the Browser's tree."""
    model = app.browser_widget.tree.model()
    names, todo = set(), [QtCore.QModelIndex()]
    while todo:
        parent = todo.pop()
        if model.canFetchMore(parent):
            model.fetchMore(parent)
        for row in range(model.rowCount(parent)):
            index = model.index(row, 0, parent)
            obj = index.internalPointer()
            if isinstance(obj, NMToolFolder):
                names.add(obj.name)
            todo.append(index)
    return names


@pytest.mark.parametrize("tool", ["Event", "Spike", "Fit"])
def test_new_subfolder_shows_in_the_browser(app, tool):
    tab = app.tool_tabs[tool]
    tab._confirm = lambda *_a: True
    if tool == "Fit":
        app.manager.fit.func_name = "exp"  # Fit's needs a function
        tab.refresh()
    before = _subfolders_in_browser(app)
    name = tab.new_subfolder(ask=False)
    assert name is not None
    assert _subfolders_in_browser(app) - before == {name}
