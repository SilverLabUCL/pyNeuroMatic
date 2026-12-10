"""Spike1's Edit mode (#602): a Spike subfolder's spikes, trace by trace;
saved spikes filled green, those not saved hollow red."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.spike_tab import SpikeToolTab  # noqa: E402

pytestmark = pytest.mark.gui

RED, GREEN = SpikeToolTab.MARK_COLOR, SpikeToolTab.SAVED_COLOR


@pytest.fixture
def app(qtbot):
    """Demo data (A: Vm with spikes, 3 epochs), Spike run at -20 mV, Spike chosen."""
    manager = NMManager(quiet=True, command_history=True)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.folder_actions.open_demo()
    folder = manager.folders["Demo"]
    manager.spike.ylevel = -20.0
    manager.spike.run_selection(folder.dataseries["Record"], channel="A", epochs="all")
    window.tool_rail.select_tool("Spike")
    tab = window.tool_tabs["Spike"]
    tab.refresh()
    tab.mode_tabs.setCurrentIndex(0)  # Spike1
    window.tab, window.tool, window.demo = tab, manager.spike, folder
    window.toolfolder = manager.spike.toolfolder
    return window


def _marks(tab):
    data = tab._trace
    return [(m.color, m.filled, len(m.x)) for m in tab.plot_marks(data)]


def _saved(app):
    return app.tool.saved_spikes(app.toolfolder, app.demo.data[app.tab._trace.name])


def test_edit_off_crossings_red_hollow(app):
    tab = app.tab
    assert not tab.review_box.isChecked() and tab.reviewed() is None
    assert tab.detect_button.isHidden() and tab.save_spikes_button.isHidden()
    [(color, filled, n)] = _marks(tab)
    assert (color, filled) == (RED, False) and n > 0


def test_edit_on_saved_spikes_green_filled(app):
    tab = app.tab
    tab.review_box.setChecked(True)
    assert not tab.detect_button.isHidden()  # Edit's buttons
    assert tab.reviewed() is app.toolfolder  # the newest subfolder
    assert tab.subfolder_kind_label.text() == "Run"
    [(color, filled, n)] = _marks(tab)
    assert (color, filled) == (GREEN, True) and n == len(_saved(app))
    assert tab.edit_info_label.text() == f"{tab._trace.name}: {n} spikes saved"
    assert not tab.save_spikes_button.isEnabled() and tab.clear_spikes_button.isEnabled()


def test_detect_then_save(app):
    tab = app.tab
    tab.review_box.setChecked(True)
    data = tab._trace
    n = len(_saved(app))
    app.tool.clear_spikes(app.toolfolder, app.demo.data[data.name])
    tab._after_save()
    assert _marks(tab) == []
    tab.detect_button.click()
    assert _marks(tab) == [(RED, False, n)]  # detected, not saved
    assert tab.save_spikes_button.isEnabled()
    steps = []
    tab.trace_step_requested.connect(steps.append)
    tab.save_spikes_button.click()
    assert _marks(tab) == [(GREEN, True, n)]
    assert not tab.save_spikes_button.isEnabled()
    assert steps == []  # Auto advance off
    assert app._manager.command_history.buffer[-1]["command"].startswith(
        "nm.spike.save_spikes(")


def test_auto_advance_after_save(app):
    tab = app.tab
    app.tool.auto_advance = True
    tab.review_box.setChecked(True)
    tab.detect_button.click()
    steps = []
    tab.trace_step_requested.connect(steps.append)
    tab.save_spikes_button.click()
    assert steps == ["next"]


def test_click_and_delete_key(app):
    tab = app.tab
    tab.review_box.setChecked(True)
    saved = _saved(app)
    tab.mark_clicked("saved", [float(saved[0])], add=False)
    tab.mark_clicked("saved", [float(saved[1])], add=True)  # Shift: added
    marks = tab.plot_marks(tab._trace)
    selected = [m for m in marks if m.outline]
    assert len(selected) == 1 and len(selected[0].x) == 2 and selected[0].size > 9
    assert "2 selected" in tab.edit_info_label.text()
    app.plot_widget.delete_shortcuts[0].activated.emit()  # the Delete key
    assert np.allclose(_saved(app), saved[2:])
    assert not tab._selected


def test_box_selects_then_right_click_deletes(app):
    tab = app.tab
    tab.review_box.setChecked(True)
    saved = _saved(app)
    ys = tab._y_at(tab._trace, saved)
    # A box around the first spike's mark only
    app.plot_widget.select_box(saved[0] - 0.1, saved[0] + 0.1, ys[0] - 1, ys[0] + 1)
    assert tab._selected == {float(saved[0])}
    actions = {a.text(): a for a in tab.plot_menu_actions(100.0, 0.0, 0.1, 0.1)}
    assert "Delete 1 Selected Spike" in actions and "Add Spike Here" in actions
    actions["Delete 1 Selected Spike"].trigger()
    assert np.allclose(_saved(app), saved[1:])


def test_right_click_on_a_spike_deletes_it_and_add_puts_it_back(app):
    tab = app.tab
    tab.review_box.setChecked(True)
    saved = _saved(app)
    y = tab._y_at(tab._trace, [saved[0]])[0]
    actions = {a.text(): a for a in tab.plot_menu_actions(saved[0], y, 0.05, 0.5)}
    delete = next(a for t, a in actions.items() if t.startswith("Delete Spike at"))
    delete.trigger()
    assert len(_saved(app)) == len(saved) - 1
    actions = {a.text(): a for a in tab.plot_menu_actions(saved[0] + 0.3, 0.0, 0.05, 0.5)}
    actions["Add Spike Here"].trigger()  # snapped to the crossing
    assert np.allclose(_saved(app), saved)


def test_clear_asks_and_stays_cleared(app, monkeypatch):
    tab = app.tab
    app.tool.auto_detect = True
    tab.review_box.setChecked(True)
    asked = []
    monkeypatch.setattr(tab, "_confirm", lambda title, text: asked.append(title) or True)
    tab.clear_spikes_button.click()
    assert asked == ["Clear Spikes"] and len(_saved(app)) == 0
    assert _marks(tab) == []  # Auto detect leaves a cleared trace
    assert "0 spikes saved (edited)" in tab.edit_info_label.text()


def test_new_subfolder_to_mark_by_hand(app, monkeypatch):
    tab = app.tab
    monkeypatch.setattr(tab, "_confirm", lambda title, text: True)
    name = tab.new_subfolder(ask=True)
    assert name == "Spike_Record_A_All_1"
    assert tab.review_box.isChecked() and tab.reviewed().name == name
    assert tab.subfolder_kind_label.text() == "Manual"
    assert tab.edit_info_label.text() == f"{tab._trace.name}: not marked yet"
    assert _marks(tab) == []
    app.tool.auto_detect = True  # Settings › Spike: the crossings, to Save
    tab._auto = None
    tab._after_edit_change()
    [(color, filled, n)] = _marks(tab)
    assert (color, filled) == (RED, False) and n > 0
    tab.save_spikes_button.click()
    assert _marks(tab) == [(GREEN, True, n)]


def test_the_subfolders_settings_are_used(app):
    tab = app.tab
    app.tool.ylevel = 5.0  # changed since the run
    tab.review_box.setChecked(True)
    assert app.tool.ylevel == -20.0 and tab.ylevel_edit.text() == "-20"


def test_no_box_selection_with_edit_off(app):
    tab = app.tab
    assert not app.plot_widget._tool_edits()
    app.plot_widget.select_box(0, 200, -100, 100)
    assert not tab._selected
    assert tab.plot_menu_actions(10.0, 0.0, 0.1, 0.1) == []


class _Point:
    def __init__(self, x, y):
        from PyQt6 import QtCore
        self._pos = QtCore.QPointF(x, y)

    def pos(self):
        return self._pos


class _Event:
    """A pyqtgraph mouse event, as the Plot's handlers read it."""

    def __init__(self, start=None, end=None, finish=True, modifiers=None):
        from PyQt6 import QtCore
        self._start, self._end, self._finish = start, end, finish
        self._modifiers = modifiers or QtCore.Qt.KeyboardModifier.NoModifier
        self.accepted = False

    def button(self):
        from PyQt6 import QtCore
        return QtCore.Qt.MouseButton.LeftButton

    def buttonDownPos(self):
        return self._start

    def pos(self):
        return self._end

    def isFinish(self):
        return self._finish

    def modifiers(self):
        return self._modifiers

    def accept(self):
        self.accepted = True


def test_clicking_a_saved_mark_on_the_plot_selects_it(app, qtbot):
    tab = app.tab
    tab.review_box.setChecked(True)
    overlay = app.plot_widget.mark_overlay
    saved = _saved(app)
    index = next(i for i, m in enumerate(overlay.marks) if m.key == "saved")
    item = overlay.items[index]
    item.sigPointsClicked.emit(item, [_Point(saved[1], 0.0)], _Event())
    from PyQt6 import QtWidgets
    QtWidgets.QApplication.processEvents()  # told once the click is done
    assert tab._selected == {float(saved[1])}
    assert any(m.outline for m in overlay.marks)  # drawn selected


def test_dragging_a_box_on_the_plot(app, qtbot):
    tab = app.tab
    app.resize(1200, 800)
    app.show()  # the view box has a size: points map to the plot's units
    qtbot.waitExposed(app)
    tab.review_box.setChecked(True)
    saved = _saved(app)
    ys = tab._y_at(tab._trace, saved)
    view_box = app.plot_widget.plot_widget.getPlotItem().getViewBox()
    from PyQt6 import QtCore
    start = view_box.mapFromView(QtCore.QPointF(saved[0] - 0.2, ys[0] + 2))
    end = view_box.mapFromView(QtCore.QPointF(saved[1] + 0.2, ys[1] - 2))
    app.plot_widget._on_view_drag(_Event(start, end, finish=False), None, None)
    assert app.plot_widget._box_item is not None  # drawn while dragging
    event = _Event(start, end, finish=True)
    app.plot_widget._on_view_drag(event, None, None)
    assert event.accepted and app.plot_widget._box_item is None
    assert tab._selected == {float(saved[0]), float(saved[1])}


def _drag(widget, start, end, steps=6):
    """Drag the mouse over *widget* (a pyqtgraph view) from *start* to *end*."""
    from PyQt6 import QtCore, QtGui, QtWidgets
    left = QtCore.Qt.MouseButton.LeftButton
    none = QtCore.Qt.KeyboardModifier.NoModifier
    viewport = widget.viewport()

    def send(kind, pos, buttons):
        point = QtCore.QPointF(pos)
        event = QtGui.QMouseEvent(kind, point, viewport.mapToGlobal(point),
                                  left, buttons, none)
        QtWidgets.QApplication.sendEvent(viewport, event)

    send(QtCore.QEvent.Type.MouseButtonPress, start, left)
    for i in range(1, steps + 1):
        f = i / steps
        send(QtCore.QEvent.Type.MouseMove, QtCore.QPointF(
            start.x() + (end.x() - start.x()) * f, start.y() + (end.y() - start.y()) * f), left)
    send(QtCore.QEvent.Type.MouseButtonRelease, end, QtCore.Qt.MouseButton.NoButton)


def test_lines_locked_while_editing(app):
    tab, plot = app.tab, app.plot_widget
    regions = list(plot.range_overlay._items.values())
    lines = list(plot.level_overlay._items.values())
    assert regions[0][0].movable and lines[0][0].movable  # Edit off: draggable
    tab.review_box.setChecked(True)
    assert not regions[0][0].movable and not lines[0][0].movable  # locked
    assert tab.plot_lines_locked()
    tab.review_box.setChecked(False)
    assert regions[0][0].movable and lines[0][0].movable


def test_a_real_drag_from_the_threshold_line_selects_spikes(app, qtbot):
    """With Edit on, the threshold line (through every saved spike's mark)
    and the X range are locked, so a drag starting on them selects spikes
    rather than moving them (#602)."""
    from PyQt6 import QtCore
    tab = app.tab
    app.resize(1200, 800)
    app.show()
    qtbot.waitExposed(app)
    tab.review_box.setChecked(True)
    qtbot.wait(50)
    saved = _saved(app)
    xbgn, xend = app.tool.xbgn, app.tool.xend
    ys = tab._y_at(tab._trace, saved)
    view = app.plot_widget.plot_widget
    view_box = view.getPlotItem().getViewBox()
    # A fixed range: no auto-range after the window shows, moving the
    # points mapped below before the mouse gets there
    view_box.disableAutoRange()
    view_box.setRange(xRange=(0.0, 200.0), yRange=(-90.0, 40.0), padding=0)
    qtbot.wait(50)

    def at(x, y):  # plot units → the view's pixels
        return view.mapFromScene(view_box.mapViewToScene(QtCore.QPointF(x, y)))

    # From on the threshold line (-20 mV, through every saved spike's mark;
    # a pixel is ~0.35 mV here, so -19.6 is on it and the box takes in -20)
    _drag(view, at(saved[0] - 0.3, -19.6), at(saved[1] + 0.3, -24.0))
    assert tab._selected == {float(saved[0]), float(saved[1])}
    assert (app.tool.xbgn, app.tool.xend) == (xbgn, xend)  # the range didn't move
    assert app.tool.ylevel == -20.0  # nor the threshold


def test_edit_in_spike1_from_spike2(app, monkeypatch):
    """Spike2's Folder ⋯ › Edit in Spike1… (#602), as Fit2's: that subfolder,
    Edit on, Spike1 shown."""
    tab = app.tab
    monkeypatch.setattr(tab, "_confirm", lambda title, text: True)
    first = app.toolfolder.name
    tab.new_subfolder()  # a second (newer) subfolder
    tab.review_box.setChecked(False)
    spike2 = tab.spike2
    tab.mode_tabs.setCurrentWidget(spike2)
    texts = [a.text() for a in spike2.folder_menu.actions() if a.text()]
    assert texts[0] == "Edit in Spike1…"
    spike2.show_toolfolder(app.demo.toolfolders[first])
    assert spike2.review_action.isEnabled()
    spike2.review_action.trigger()
    assert tab.review_box.isChecked() and tab.reviewed().name == first
    assert tab.mode_tabs.currentWidget() is tab.spike1_page
    assert app.view_tabs.current_view()[0] == "channel"  # its trace, with spikes


def test_run_is_greyed_out_while_editing(app):
    """Run acts on the strip's selection (a new subfolder, or with Overwrite
    results the …_0 one, maybe the one edited); Edit, on one trace of the
    subfolder chosen: one or the other."""
    tab = app.tab
    assert tab.run_button.isEnabled()
    tab.review_box.setChecked(True)
    assert not tab.run_button.isEnabled()
    assert tab.run_button.toolTip() == "Turn Edit off to Run"
    # Grey, as the style greys a button that can't be pressed (not green)
    from pyneuromatic.gui.tool_tab import disabled_text_color
    grey = disabled_text_color(tab.run_button)
    assert grey.startswith("rgba(")  # its transparency kept: grey, not black
    assert f"QPushButton:disabled {{ color: {grey}; }}" in tab.run_button.styleSheet()
    n = len(app.demo.toolfolders)
    tab._on_run_clicked()  # e.g. called directly: refused, nothing made
    assert len(app.demo.toolfolders) == n
    tab.review_box.setChecked(False)
    assert tab.run_button.isEnabled() and tab.run_button.toolTip() == tab.RUN_TIP
    tab.run_button.click()  # runs again
    assert len(app.demo.toolfolders) == n + 1


def test_deselecting(app):
    """A spike selected by accident can be deselected: click it again (the
    rest stay), right-click › Deselect All, Esc, or a click on the trace."""
    tab = app.tab
    tab.review_box.setChecked(True)
    saved = [float(t) for t in _saved(app)]
    tab.mark_clicked("saved", [saved[0]], add=False)
    tab.mark_clicked("saved", [saved[1]], add=True)
    tab.mark_clicked("saved", [saved[0]], add=False)  # clicked again: deselected
    assert tab._selected == {saved[1]}
    tab.mark_clicked("saved", [saved[1]], add=True)  # Shift-clicked again, too
    assert not tab._selected
    tab.mark_clicked("saved", [saved[2]], add=False)
    actions = {a.text(): a for a in tab.plot_menu_actions(100.0, 0.0, 0.1, 0.1)}
    actions["Deselect All"].trigger()
    assert not tab._selected
    assert "Deselect All" not in {a.text() for a in tab.plot_menu_actions(100.0, 0.0, 0.1, 0.1)}
    tab.mark_clicked("saved", [saved[2]], add=False)
    app.plot_widget.deselect_shortcut.activated.emit()  # Esc
    assert not tab._selected
    tab.mark_clicked("saved", [saved[2]], add=False)
    curve = app.plot_widget._drawn_curves[0][0]
    curve.sigClicked.emit(curve, None)  # a click on the trace
    assert not tab._selected


def _click(widget, pos):
    from PyQt6 import QtCore, QtGui, QtWidgets
    left, none = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier
    viewport = widget.viewport()
    point = QtCore.QPointF(pos)
    for kind, buttons in ((QtCore.QEvent.Type.MouseButtonPress, left),
                          (QtCore.QEvent.Type.MouseButtonRelease,
                           QtCore.Qt.MouseButton.NoButton)):
        QtWidgets.QApplication.sendEvent(viewport, QtGui.QMouseEvent(
            kind, point, viewport.mapToGlobal(point), left, buttons, none))


def test_real_clicks_select_and_deselect(app, qtbot):
    """With the mouse: a click on a saved spike selects it, a second click
    deselects it; a click off the spikes deselects all."""
    from PyQt6 import QtCore
    tab = app.tab
    app.resize(1200, 800)
    app.show()
    qtbot.waitExposed(app)
    tab.review_box.setChecked(True)
    view = app.plot_widget.plot_widget
    view_box = view.getPlotItem().getViewBox()
    view_box.disableAutoRange()
    view_box.setRange(xRange=(0.0, 200.0), yRange=(-90.0, 40.0), padding=0)
    qtbot.wait(50)
    saved = [float(t) for t in _saved(app)]
    ys = tab._y_at(tab._trace, saved)

    def at(x, y):
        return view.mapFromScene(view_box.mapViewToScene(QtCore.QPointF(x, y)))

    _click(view, at(saved[0], ys[0]))
    qtbot.waitUntil(lambda: tab._selected == {saved[0]}, timeout=1000)
    _click(view, at(saved[0], ys[0]))  # again: deselected
    qtbot.waitUntil(lambda: not tab._selected, timeout=1000)
    _click(view, at(saved[0], ys[0]))
    qtbot.waitUntil(lambda: tab._selected == {saved[0]}, timeout=1000)
    _click(view, at(60.0, 30.0))  # off the spikes and the trace
    assert not tab._selected


def _answer(app, asked, new):
    """The strip's prompts (Rename, Copy, Delete Subfolder): the subfolder
    they start on, and *new* (its new name; None: OK; False: cancelled)."""
    def choose(title, **options):
        asked.append((title, options["current"]))
        return (options["current"], new) if new is not False else None
    app.tab.spike2._folder_actions._choose = choose


def test_the_subfolder_menu_matches_fit1s(app, monkeypatch):
    """Edit's ⋯: New Subfolder…, and Spike2's subfolder actions, for the
    subfolder edited, as Fit1's (#583)."""
    tab, spike2 = app.tab, app.tab.spike2
    texts = [a.text() for a in tab.subfolder_menu.actions()]
    assert texts == ["New Subfolder…", "", "Rename…", "Copy…", "Notes…", "Delete…",
                     "", "Show in Spike2", "Show in Browser"]
    fit_texts = [a.text().replace("Fit2", "Spike2")
                 for a in app.tool_tabs["Fit"].subfolder_menu.actions()]
    assert texts == fit_texts  # the same items, in the same order
    monkeypatch.setattr(tab, "_confirm", lambda title, text: True)
    tab.new_subfolder()  # Spike_Record_A_All_1, now edited
    combo = tab.review_combo
    combo.setCurrentIndex(combo.findData("Spike_Record_A_All_0"))
    edited = tab.reviewed()
    tab._update_subfolder_actions()
    for action in (tab.rename_subfolder_action, tab.copy_subfolder_action,
                   tab.notes_subfolder_action, tab.delete_subfolder_action,
                   tab.spike2_subfolder_action, tab.browse_subfolder_action):
        assert action.isEnabled()
    asked = []

    # Rename…: still edited, by its new name
    _answer(app, asked, "Spike_Control")
    tab.rename_subfolder_action.trigger()
    assert asked[-1] == ("Rename Subfolder", "Spike_Record_A_All_0")
    assert tab.reviewed() is edited and edited.name == "Spike_Control"
    assert combo.currentText() == "Spike_Control" and tab.review_box.isChecked()

    # Copy…: the original still edited
    _answer(app, asked, "Spike_Control_copy")
    tab.copy_subfolder_action.trigger()
    assert asked[-1] == ("Copy Subfolder", "Spike_Control")
    assert "Spike_Control_copy" in app.demo.toolfolders
    assert tab.reviewed() is edited

    # Notes…, Show in Browser, Show in Spike2
    opened = []
    spike2._open_notes = lambda notes, owner, choices=None: opened.append(choices.current)
    tab.notes_subfolder_action.trigger()
    assert opened == ["Spike_Control"]
    shown = []
    spike2._folder_actions.browse_requested.connect(shown.append)
    tab.browse_subfolder_action.trigger()
    assert shown == [edited]
    tab.spike2_subfolder_action.trigger()
    assert spike2.toolfolder() is edited and tab.mode_tabs.currentWidget() is spike2
    tab.mode_tabs.setCurrentWidget(tab.spike1_page)

    # Delete… cancelled: still edited; deleted: Edit off
    _answer(app, asked, False)
    tab.delete_subfolder_action.trigger()
    assert tab.reviewed() is edited
    _answer(app, asked, None)
    tab.delete_subfolder_action.trigger()
    assert asked[-1] == ("Delete Subfolder", "Spike_Control")
    assert "Spike_Control" not in app.demo.toolfolders
    assert not tab.review_box.isChecked() and tab.reviewed() is None
    assert not combo.isEnabled() and not tab.subfolder_menu_button.isEnabled()
