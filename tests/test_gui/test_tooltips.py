"""Settings › General › Show tooltips (#594): hover tips on or off."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui import tooltips  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.settings_dialog import SettingsDialog  # noqa: E402

pytestmark = pytest.mark.gui


class _Recorder(QtCore.QObject):
    """On a widget: sees its tooltip events the app's filter lets through."""

    def __init__(self, widget):
        super().__init__(widget)
        self.count = 0
        widget.installEventFilter(self)

    def eventFilter(self, _obj, event):  # noqa: N802 (Qt)
        if event.type() == QtCore.QEvent.Type.ToolTip:
            self.count += 1
        return False


def _tip_shown(widget) -> bool:
    """True if resting the mouse on *widget* gets its tip to it."""
    recorder = _Recorder(widget)
    centre = widget.rect().center()
    event = QtGui.QHelpEvent(QtCore.QEvent.Type.ToolTip, centre, widget.mapToGlobal(centre))
    QtWidgets.QApplication.sendEvent(widget, event)
    widget.removeEventFilter(recorder)
    QtWidgets.QToolTip.hideText()
    return recorder.count == 1


def _field(panel, label):
    """The Browser's info panel: the value widget of row *label*."""
    form = panel._form
    for row in range(form.rowCount()):
        item = form.itemAt(row, QtWidgets.QFormLayout.ItemRole.LabelRole)
        if item is not None and item.widget().text() == label:
            return form.itemAt(row, QtWidgets.QFormLayout.ItemRole.FieldRole).widget()
    raise KeyError(label)


@pytest.fixture
def button(qtbot):
    widget = QtWidgets.QPushButton("Run")
    widget.setToolTip("Run the tool")
    qtbot.addWidget(widget)
    return widget


def test_on_and_off(button):
    assert tooltips.shown()  # the default
    assert _tip_shown(button)
    tooltips.set_shown(False)
    assert not tooltips.shown()
    assert not _tip_shown(button)
    tooltips.set_shown(True)
    assert _tip_shown(button)


def test_always_shown_tips(qtbot, button):
    """A tip holding what isn't shown elsewhere is shown with tips off too,
    as are its children's (e.g. an item view's viewport)."""
    box = QtWidgets.QWidget()
    qtbot.addWidget(box)
    inner = QtWidgets.QLabel("/Users/…/fixtures", box)
    inner.setToolTip("/Users/me/data/fixtures")
    tooltips.always_show(box)
    tooltips.set_shown(False)
    assert _tip_shown(inner)
    assert not _tip_shown(button)  # not marked


def test_the_setting(qtbot):
    manager = NMManager(quiet=True)
    assert manager.settings.show_tooltips  # on by default
    manager.settings.show_tooltips = False
    window = NMAppWindow(manager)  # as saved: off from the start
    qtbot.addWidget(window)
    assert not tooltips.shown()
    dialog = SettingsDialog(manager.settings)
    qtbot.addWidget(dialog)
    dialog.settings_changed.connect(window._apply_settings)
    assert not dialog.tooltips_checkbox.isChecked()
    dialog.tooltips_checkbox.setChecked(True)  # at once, no restart
    assert manager.settings.show_tooltips and tooltips.shown()


def test_tips_kept_in_the_app(qtbot):
    """Tips off: why a transform wasn't applied, a path shortened to fit
    and an array's source file still show theirs; the rest don't."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    data = folder.data.new("Single", nparray=np.zeros(3))
    path = "/Users/me/Data/2004/July/cell.pxp"
    folder.file_source = {"file": "cell.pxp", "path": path}
    data.file_source = {"file": "cell.pxp", "path": path, "channel": "B", "epoch": 3}
    manager.settings.show_tooltips = False
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    assert _tip_shown(window.plot_widget.overlay_status_label)
    browser = window.browser_widget
    panel = browser.info_panel
    browser.show_object(folder)
    assert _tip_shown(_field(panel, "File Path"))  # its whole path
    assert not _tip_shown(_field(panel, "File"))  # File Path shows it
    browser.show_object(data)
    assert _tip_shown(_field(panel, "Source"))  # its whole path
    assert not _tip_shown(window.home_panel.open_button)
