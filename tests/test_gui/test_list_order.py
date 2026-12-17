"""Settings › General › List order (#619): the lists of folders, subfolders,
arrays and data series in the order added, by name, or newest first;
display only."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui import list_order  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.settings_dialog import SettingsDialog  # noqa: E402
from pyneuromatic.tools.nm_main_op import NMMainOpAverage, NMMainOpInequality  # noqa: E402

pytestmark = pytest.mark.gui

NAMES = ["RecordA10", "avg", "RecordA2", "Beta", "RecordA1"]  # in the order added


@pytest.fixture(autouse=True)
def _order_added():
    yield
    list_order.set_order(list_order.ADDED)  # the module's, for other tests


def test_ordered():
    assert list_order.ordered(NAMES, how="added") == NAMES
    assert list_order.ordered(NAMES, how="name") == [
        "avg", "Beta", "RecordA1", "RecordA2", "RecordA10"]  # any case; 2 before 10
    assert list_order.ordered(NAMES, how="newest") == NAMES[::-1]
    assert list_order.ordered(NAMES, how="name_reverse") == [
        "RecordA10", "RecordA2", "RecordA1", "Beta", "avg"]
    pairs = [(n, i) for i, n in enumerate(NAMES)]
    assert [p[1] for p in list_order.ordered(pairs, lambda p: p[0], how="name")] == [
        1, 3, 4, 2, 0]
    assert list_order.name_key("Set2_x") < list_order.name_key("set10")
    # A first run (no number) before the next runs' (#622): Fit_, Fit1_, Fit2_...
    runs = ["Fit10_RecordA0", "Fit1_RecordA0", "Fit_RecordA1", "Fit2_RecordA0",
            "Fit_RecordA0", "SPK1_A0", "SPK_A0", "Record1", "Record"]
    assert list_order.ordered(runs, how="name") == [
        "Fit_RecordA0", "Fit_RecordA1", "Fit1_RecordA0", "Fit2_RecordA0",
        "Fit10_RecordA0", "Record", "Record1", "SPK_A0", "SPK1_A0"]
    with pytest.raises(ValueError):
        list_order.set_order("random")


@pytest.fixture
def app(qtbot):
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=True)
    for name in NAMES:
        folder.data.new(name, nparray=np.arange(3.0))
    series = folder.new_dataseries("Zeta", n_channels=1, n_epochs=2, n_points=3)
    folder.new_dataseries("alpha", n_channels=1, n_epochs=2, n_points=3)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update({"folder": folder, "dataseries": series})
    window.folder, window.series = folder, series
    return window


def _strip(app, key):
    combo = app.selection_strip.combo(key)
    return [combo.itemData(i) for i in range(combo.count()) if combo.itemData(i) is not None]


def _browser(app, kind):
    model = app.browser_widget._model
    node = model._group_node(kind, kind, app.folder)
    return [child.name for child in model._children_of(node)
            if hasattr(child, "name")]  # not its Sets row


def _set_order(app, order):
    app._manager.settings.list_order = order
    app._apply_settings()


def test_the_strip_and_browser_lists(app):
    folder = app.folder
    added = list(folder.data.keys())
    assert _strip(app, "data") == added  # the default: as now
    assert _strip(app, "dataseries") == ["Zeta", "alpha"]
    assert _browser(app, "data") == added
    commands = len(app._manager.command_history.buffer)
    _set_order(app, "name")
    by_name = sorted(added, key=list_order.name_key)
    assert by_name[:4] == ["alphaA0", "alphaA1", "avg", "Beta"]
    assert _strip(app, "data") == by_name
    assert _strip(app, "dataseries") == ["alpha", "Zeta"]
    assert _browser(app, "data") == by_name
    assert _browser(app, "dataseries") == ["alpha", "Zeta"]
    _set_order(app, "newest")
    assert _strip(app, "data") == added[::-1]
    assert _browser(app, "data") == added[::-1]
    _set_order(app, "name_reverse")
    assert _strip(app, "data") == by_name[::-1]
    assert _strip(app, "dataseries") == ["Zeta", "alpha"]
    assert _browser(app, "data") == by_name[::-1]
    _set_order(app, "newest")
    # Display only: the folder's own order, and no commands
    assert list(folder.data.keys()) == added
    assert len(app._manager.command_history.buffer) == commands
    # A new array: last as added; first, newest first
    folder.data.new("New", nparray=np.arange(3.0))
    app.selection_strip.refresh_options()
    assert _strip(app, "data")[0] == "New"


def test_subfolders_and_main2(app):
    """The strip's Subfolder list and Main2's Series list; Main2 still
    shows the newest output by default, wherever it is listed."""
    folder, series = app.folder, app.series
    nm = app._manager
    nm.main.op = NMMainOpInequality(op=">", a=0.5)
    nm.main.run_selection(series, channel="A", epochs="all")
    nm.main.op = NMMainOpAverage()
    nm.main.run_selection(series, channel="A", epochs="all")  # Avg_Zeta_All_
    nm.tool_add("stats")
    nm.stats.windows["w0"].func = "max"
    nm.stats.run_selection(folder, data="RecordA2")
    nm.stats.run_selection(series, channel="A", epochs="all")
    _set_order(app, "name")
    assert _strip(app, "toolfolder") == ["Stats_Data_0", "Stats_Zeta_A_All_0"]
    main2 = app.tool_tabs["Main"].main2
    main2.refresh()
    combo = main2.folder_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["Avg_Zeta_All_", "IQ_Zeta"]
    assert combo.currentData() == "Avg_Zeta_All_"  # the newest
    _set_order(app, "added")
    assert [combo.itemData(i) for i in range(combo.count())] == ["IQ_Zeta", "Avg_Zeta_All_"]


def test_in_settings(qtbot):
    manager = NMManager(quiet=True)
    assert manager.settings.list_order == "added"  # the default
    dialog = SettingsDialog(manager.settings)
    qtbot.addWidget(dialog)
    combo = dialog.list_order_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Order added (old to new)", "Order added (new to old)",
        "Name (A to Z)", "Name (Z to A)"]
    combo.setCurrentIndex(combo.findData("name"))
    assert manager.settings.list_order == "name"
    with pytest.raises(ValueError):
        manager.settings.list_order = "size"


def test_kept_between_sessions(tmp_path):
    path = tmp_path / "settings.toml"
    manager = NMManager(quiet=True)
    manager.settings.load_user(path)
    manager.settings.list_order = "newest"
    manager.settings.save_user()
    again = NMManager(quiet=True)
    again.settings.load_user(path)
    assert again.settings.list_order == "newest"
