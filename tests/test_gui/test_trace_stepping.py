"""Tests for the trace navigator's jump buttons, step size and Selection only."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6 import QtWidgets

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.gui.app_window import NMAppWindow

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot):
    """Series Record of 10 epochs; Set1 = [E1, E3, E7]; groups 0/1 cyclic."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    series = folder.new_dataseries("Record", n_epochs=10, n_points=3)
    epochs = series.epochs
    epochs.sets.add("Set1", [epochs["E1"], epochs["E3"], epochs["E7"]])
    epochs.groups.assign_cyclic(list(epochs.keys()), n_groups=2)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(dataseries=series)
    window.series = series
    return window


def _at(panel):
    return panel.current_item().name


def _enabled(panel):
    return [button.isEnabled() for button in (
        panel.trace_first_button, panel.trace_previous_button,
        panel.trace_next_button, panel.trace_last_button,
    )]


def test_jump_to_first_and_last(app):
    panel = app.plot_widget
    assert _at(panel) == "E0"
    assert _enabled(panel) == [False, False, True, True]
    panel.trace_last_button.click()
    assert _at(panel) == "E9"
    assert _enabled(panel) == [True, True, False, False]
    panel.trace_first_button.click()
    assert _at(panel) == "E0"


def test_step_size(app):
    panel = app.plot_widget
    panel.step_size.setValue(3)
    panel.trace_next_button.click()
    assert _at(panel) == "E3"
    panel.trace_next_button.click()
    panel.trace_next_button.click()
    assert _at(panel) == "E9"  # 6 + 3
    panel.trace_previous_button.click()
    assert _at(panel) == "E6"
    panel.step_size.setValue(5)
    panel.trace_next_button.click()  # past the end: goes to the last
    assert _at(panel) == "E9"
    panel.trace_index.setValue(2)
    panel.trace_previous_button.click()  # past the start: goes to the first
    assert _at(panel) == "E0"


def test_selection_only_steps_through_the_epoch_set(app):
    panel = app.plot_widget
    assert panel.selection_only_action.isEnabled()  # a series starts on All
    assert panel.selection_scope_label.text() == ""  # shown only while stepping it
    panel.selection_only_action.setChecked(True)
    assert panel.selection_scope_label.text() == "(All: 10)"
    app.selection_model.update(epoch_set="Set1")
    assert panel.selection_scope_label.text() == "(Set1: 3)"

    panel.trace_next_button.click()
    assert _at(panel) == "E1"
    panel.trace_next_button.click()
    assert _at(panel) == "E3"
    panel.trace_last_button.click()
    assert _at(panel) == "E7"
    assert _enabled(panel) == [True, True, False, False]
    panel.trace_first_button.click()
    assert _at(panel) == "E1"

    panel.step_size.setValue(2)
    panel.trace_next_button.click()
    assert _at(panel) == "E7"  # every other Set1 epoch

    # From an epoch outside the set, the nearest set epoch in that direction
    panel.step_size.setValue(1)
    panel.trace_index.setValue(5)
    panel.trace_previous_button.click()
    assert _at(panel) == "E3"
    panel.trace_index.setValue(5)
    panel.trace_next_button.click()
    assert _at(panel) == "E7"


def test_selection_only_with_a_group_and_and(app):
    panel = app.plot_widget
    app.selection_model.update(epoch_set=None, group=1)
    panel.selection_only_action.setChecked(True)
    assert panel.selection_scope_label.text() == "(Group1: 5)"
    panel.trace_last_button.click()
    assert _at(panel) == "E9"
    panel.trace_previous_button.click()
    assert _at(panel) == "E7"

    # Set1 AND Group1 = E1, E3, E7 (all odd)
    app.selection_model.update(epoch_set="Set1", group=1, group_operator="AND")
    assert panel.selection_scope_label.text() == "(Set1 AND Group1: 3)"


def test_selection_only_skips_setx(app):
    panel, epochs = app.plot_widget, app.series.epochs
    epochs.sets.add("SetX", [epochs["E1"], epochs["E2"]])
    app.selection_model.refresh()
    app.plot_widget.update_selection(app.selection_model.selection)
    assert app.selection_model.selection["epoch_set"] == "All"
    panel.selection_only_action.setChecked(True)
    assert panel.selection_scope_label.text() == "(All: 8)"
    panel.trace_next_button.click()
    assert _at(panel) == "E3"  # E1, E2 excluded


def test_no_selection_to_step_through(app):
    panel = app.plot_widget
    app.selection_model.update(epoch_set="Current Epoch")
    assert not panel.selection_only_action.isEnabled()
    panel.selection_only_action.setChecked(True)  # ignored: steps every epoch
    assert panel.selection_scope_label.text() == ""
    panel.trace_next_button.click()
    assert _at(panel) == "E1"

    # A Set and a Group with no AND/OR chosen yet
    app.selection_model.update(epoch_set="Set1", group=0)
    assert not panel.selection_only_action.isEnabled()


def test_unticking_the_current_epoch_while_stepping_the_set(app):
    panel, epochs = app.plot_widget, app.series.epochs
    app.selection_model.update(epoch_set="Set1")
    panel.selection_only_action.setChecked(True)
    panel.trace_next_button.click()
    panel.trace_next_button.click()
    assert _at(panel) == "E3"
    panel.set_checkboxes["Set1"].setChecked(False)  # E3 out of Set1
    assert _at(panel) == "E3"  # still shown
    assert panel.selection_scope_label.text() == "(Set1: 2)"
    panel.trace_next_button.click()
    assert _at(panel) == "E7"
    panel.trace_previous_button.click()
    assert _at(panel) == "E1"


def test_selection_only_for_data_arrays(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    for index in range(6):
        folder.data.new(f"A{index}", nparray=np.array([1.0, 2.0]))
    folder.data.sets.add("Mine", [folder.data["A2"], folder.data["A5"]])
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(data=folder.data["A0"], source="data")
    panel = window.plot_widget
    assert not panel.selection_only_action.isEnabled()  # no Data Set chosen

    window.selection_model.update(data_set="Mine")
    assert panel.step_menu_title.text() == "Data"  # data arrays
    # Notes…: the current data array's (#505)
    notes, owner = panel.notes_target()
    assert notes is panel._current_item.notes
    assert owner == f"{panel._current_item.name} ({folder.name})"  # its folder
    assert panel.selection_only_action.text() == "Selected Only"
    panel.selection_only_action.setChecked(True)
    assert panel.selection_scope_label.text() == "(Mine: 2)"
    panel.trace_next_button.click()
    assert _at(panel) == "A2"
    panel.trace_next_button.click()
    assert _at(panel) == "A5"
    assert not panel.trace_next_button.isEnabled()


def test_stepping_options_are_in_a_menu_beside_the_buttons(app):
    panel = app.plot_widget
    assert panel.step_button.menu() is panel.step_menu
    texts = [a.text() for a in panel.step_menu.actions() if a.text()]
    assert texts == ["Epoch", "Selected Only", "Notes…"]
    # Titled, then a divider
    actions = panel.step_menu.actions()
    assert actions[0] is panel.step_menu_title and not actions[0].isEnabled()
    assert actions[1].isSeparator()
    assert panel.step_size.window() is panel.step_menu
    # Overlay after a divider (#483), not in the Plot menu; then Notes…
    # after its own divider (#505)
    actions = panel.step_menu.actions()
    assert actions[-4].isSeparator()
    assert actions[-3].defaultWidget().isAncestorOf(panel.overlay_count)
    assert actions[-2].isSeparator() and actions[-1] is panel.notes_action
    assert panel.overlay_count.window() is panel.step_menu
    # Turning Selection only off hides the reminder
    panel.selection_only_action.setChecked(True)
    assert panel.selection_scope_label.text() == "(All: 10)"
    panel.selection_only_action.setChecked(False)
    assert panel.selection_scope_label.text() == ""


def test_stepping_adds_no_repeated_selection_entries(app):
    """< > in All Epochs: the Selection entry would read the same each step,
    so it is written once (#441)."""
    def entries():
        QtWidgets.QApplication.processEvents()
        app.history_panel.flush()
        return [e.text for e in app.history_panel.model.entries if e.kind == "selection"]

    app.selection_model.update(epoch_set="Set1")
    app.selection_model.update(epoch_set="All")
    before = entries()
    assert before[-2:] == ["Selection: Demo / Record / A / Epoch Set1",
                           "Selection: Demo / Record / A / All Epochs"]
    for _ in range(3):
        app.plot_widget.trace_next_button.click()
    assert _at(app.plot_widget) == "E3"
    assert entries() == before  # stepping: no new, identical entries
    app.selection_model.update(epoch_set="Set1")
    assert entries()[-1] == "Selection: Demo / Record / A / Epoch Set1"



def test_notes_of_the_current_epoch(app):
    """Notes… (epoch ⋯ menu, #505): the current epoch's notes, across its
    channels; the current data array's for a Data Set."""
    panel = app.plot_widget
    opened = []
    panel._open_notes = lambda notes, owner, choices=None: opened.append((notes, owner))
    assert panel.notes_action.isEnabled()
    panel.notes_action.trigger()
    epoch = panel._current_item
    series = panel._plot_dataseries
    assert opened == [(epoch.notes, f"{epoch.name} ({series._folder.name} / {series.name})")]
    panel.trace_next_button.click()
    panel.notes_action.trigger()
    assert opened[-1][0] is panel._current_item.notes and panel._current_item is not epoch


# --- the slider (#567) --------------------------------------------------------

def test_slider_follows_and_moves_the_epoch(app):
    """A notch per epoch: dragging shows that epoch; < > and the box move it."""
    panel = app.plot_widget
    slider = panel.trace_slider
    assert slider.isEnabled() and (slider.minimum(), slider.maximum()) == (0, 9)
    slider.setValue(6)  # dragged (or keys)
    assert _at(panel) == "E6" and panel.trace_index.value() == 6
    panel.trace_next_button.click()
    assert slider.value() == 7
    panel.trace_index.setValue(2)
    assert slider.value() == 2
    panel.step_size.setValue(3)
    assert slider.pageStep() == 3  # Page Up / Down move by Step
    slider.triggerAction(QtWidgets.QAbstractSlider.SliderAction.SliderPageStepAdd)
    assert _at(panel) == "E5"


def test_slider_with_selected_only(app):
    """Selected Only: a notch per Set1 epoch (E1, E3, E7), as < > visit."""
    panel = app.plot_widget
    slider = panel.trace_slider
    panel.selection_only_action.setChecked(True)
    app.selection_model.update(epoch_set="Set1")
    assert (slider.minimum(), slider.maximum()) == (0, 2)
    slider.setValue(2)
    assert _at(panel) == "E7"
    slider.setValue(1)
    assert _at(panel) == "E3"
    panel.trace_index.setValue(5)  # outside the set: the notch before
    assert slider.value() == 1
    panel.selection_only_action.setChecked(False)
    assert slider.maximum() == 9 and slider.value() == 5


def test_slider_tip_names_the_epoch(app, monkeypatch):
    panel = app.plot_widget
    shown = []
    monkeypatch.setattr(QtWidgets.QToolTip, "showText",
                        lambda pos, text, widget=None: shown.append(text))
    panel._show_slider_tip(4)
    assert shown == ["E4"]


def test_slider_off_with_one_trace(qtbot):
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    series = folder.new_dataseries("Record", n_epochs=1, n_points=3)
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(dataseries=series)
    assert not window.plot_widget.trace_slider.isEnabled()


def test_slider_gives_up_its_room_first(app):
    """It adds nothing to the panel's minimum width; too short to drag,
    it isn't drawn."""
    slider = app.plot_widget.trace_slider
    assert slider.sizePolicy().horizontalPolicy() == QtWidgets.QSizePolicy.Policy.Ignored
    slider.resize(14, slider.height())
    assert not slider.usable()
    slider.resize(200, slider.height())
    assert slider.usable()


def test_stepping_skips_epochs_with_no_array(qtbot):
    """Histograms of Set1 (E1, E3, E7): H_Record's other epochs have no
    array; ◀ ▶ |◀ ▶| go from one histogram to the next."""
    from pyneuromatic.tools.nm_main_op import NMMainOpHistogram
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    series = folder.new_dataseries("Record", n_epochs=10, n_points=3)
    epochs = series.epochs
    epochs.sets.add("Set1", [epochs["E1"], epochs["E3"], epochs["E7"]])
    manager.main.op = NMMainOpHistogram(bins=2)
    manager.main.run_selection(series, channel="A", epochs="Set1")
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(dataseries=folder.dataseries["H_Record"])
    panel = window.plot_widget
    assert _at(panel) == "E1"  # the first with a histogram (#616)
    assert _enabled(panel) == [False, False, True, True]
    panel.trace_next_button.click()
    assert _at(panel) == "E3"
    panel.trace_last_button.click()
    assert _at(panel) == "E7"
    panel.trace_previous_button.click()
    assert _at(panel) == "E3"
    panel.trace_first_button.click()
    assert _at(panel) == "E1"
    assert len(panel._trace_entries) == 8  # E0-E7: the empty epochs still listed
