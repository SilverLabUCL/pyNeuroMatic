"""Channel labels in the GUI (#413): shown beside the channel's name ("A
Vm") on the channel tabs, in the strip, the Browser and the Info panel;
set with the Channel ⋯ menu's Label…."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
from PyQt6 import QtCore  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.core.nm_transform import NMTransformInvert  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.transform_dialog import MARK  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    """Series Record: channels A (y label Vmem) and B (none) x 2 epochs."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=2, n_points=4)
    for data in series.channels["A"].data:
        data.yscale.label = "Vmem"
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.manager, window.folder, window.series = manager, folder, series
    return window


def _tabs(app):
    tabs = app.plot_widget.view_tabs
    return [tabs.tabText(i) for i in range(tabs.count())
            if tabs.tabData(i)[0] == "channel"]


def _strip_channels(app):
    combo = app.selection_strip._combos["channel"]
    return [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())
            if combo.itemData(i) is not None]


def _label(app, channel, label, monkeypatch):
    """Label… with *label* typed for *channel*."""
    actions = app.channel_actions
    asked = []

    def choose(title, **options):
        asked.append(options)
        return (channel, label)

    monkeypatch.setattr(actions, "_choose", choose)
    actions.label_action.trigger()
    return asked[0]


def test_shown_beside_the_name(app):
    """By default, the arrays' y label (A's Vmem; B has none)."""
    assert _tabs(app) == ["A Vmem"]  # the Plot's tab: the channel plotted
    assert _strip_channels(app)[1:] == [("A Vmem", "A"), ("B", "B")]  # after All
    combo = app.selection_strip._combos["channel"]
    assert combo.width() > 66  # wider for the label
    menu = app.channel_actions.channel_menu(app)  # kept while read
    texts = [a.text() for a in menu.actions()]
    assert texts.index("Label…") == texts.index("New…") + 1


def test_label_from_the_channel_menu(app, monkeypatch):
    options = _label(app, "B", "Im", monkeypatch)
    assert options["current"] == "A" and options["name_label"] == "Label"
    assert options["default_name"]("A") == "Vmem"  # its default, to edit
    series = app.series
    assert series.channels["B"].label == "Im"
    assert app.manager.command_history.buffer[-1]["command"] == (
        "nm.folders['Demo'].dataseries['Record'].channels['B'].set_label('Im')")
    assert ("B Im", "B") in _strip_channels(app)
    app.selection_model.update(channel=series.channels["B"])
    assert _tabs(app) == ["B Im"]
    # Empty: back to the default (none for B)
    _label(app, "B", "", monkeypatch)
    assert series.channels["B"].label == "" and _tabs(app) == ["B"]
    # The default typed in: kept as the default, not set
    _label(app, "A", "Vmem", monkeypatch)
    assert series.channels["A"].own_label == ""


def test_a_label_and_filters(app):
    """With filters or transforms on: "A Vmem ƒ"."""
    series = app.series
    series.channels["A"].transform = [NMTransformInvert()]
    app.selection_model.update(channel=series.channels["B"])  # the tabs drawn again
    app.selection_model.update(channel=series.channels["A"])
    assert _tabs(app) == [f"A Vmem {MARK}"]


def test_the_browser_and_info(app):
    app.series.channels["B"].set_label("Im")
    browser = app.browser_widget
    browser.show_object(app.series.channels["B"])
    panel = browser.info_panel
    assert panel.row_text("Label") == "Im"
    browser.show_object(app.series.channels["A"])
    assert panel.row_text("Label") == "Vmem (its arrays' y label)"
    # The tree's rows: "A Vmem", "B Im"
    model, names = browser._model, []

    def walk(parent):
        for row in range(model.rowCount(parent)):
            index = model.index(row, 0, parent)
            names.append(model.data(index, QtCore.Qt.ItemDataRole.DisplayRole))
            walk(index)
    walk(QtCore.QModelIndex())
    assert "A Vmem" in names and "B Im" in names


def test_the_channel_lists_width(app):
    """No labels: narrow (66); short labels: the Epoch Set list's width;
    long: as wide as the style needs for the longest, up to 250."""
    strip = app.selection_strip
    combo, epoch_set = strip._combos["channel"], strip._combos["epoch_set"]
    assert combo.width() == max(combo.sizeHint().width(), epoch_set.sizeHint().width())
    assert combo.width() >= epoch_set.width()  # "A Vmem" not cut short
    series = app.series

    def redrawn():  # the strip's lists made again (as after an edit)
        app.selection_model.update(channel=series.channels["B"])
        app.selection_model.update(channel=series.channels["A"])

    for data in series.channels["A"].data:
        data.yscale.label = ""
    redrawn()
    assert combo.width() == 66  # "A", "B", "All"
    series.channels["B"].set_label("A rather long label for a channel, to be cut short")
    redrawn()
    assert combo.width() == 250


def test_a_long_label_cut_short_on_its_tab(app):
    """The tab no wider than CHANNEL_TAB_WIDTH; the whole title in its
    tooltip; not red (no filters)."""
    from PyQt6 import QtGui

    long = "A very long label for this channel, longer than any tab should be"
    app.series.channels["A"].set_label(long)
    app.selection_model.update(channel=app.series.channels["B"])
    app.selection_model.update(channel=app.series.channels["A"])
    tabs = app.plot_widget.view_tabs
    index = next(i for i in range(tabs.count()) if tabs.tabData(i) == ("channel", "A"))
    text = tabs.tabText(index)
    assert text.startswith("A A very") and text.endswith("…")
    assert tabs.fontMetrics().horizontalAdvance(text) <= tabs.CHANNEL_TAB_WIDTH
    assert tabs.tabToolTip(index) == f"A {long}"
    assert tabs.tabTextColor(index) == QtGui.QColor()  # not red
    # A short one: as it is, no tooltip
    app.series.channels["A"].set_label("Vm")
    app.selection_model.update(channel=app.series.channels["B"])
    app.selection_model.update(channel=app.series.channels["A"])
    assert tabs.tabText(index) == "A Vm" and tabs.tabToolTip(index) == ""
