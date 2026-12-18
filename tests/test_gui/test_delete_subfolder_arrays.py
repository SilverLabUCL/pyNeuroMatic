"""Delete Subfolder's "Also delete its arrays in the folder": on by default
(#652) for a Fit or Spike subfolder with arrays in the folder; greyed and
off for one without (e.g. Stats'); the note says whether they'll go."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6 import QtWidgets  # noqa: E402

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.tier_actions import ChooseItemDialog  # noqa: E402

pytestmark = pytest.mark.gui

X = np.arange(100) * 0.25


@pytest.fixture
def app(qtbot):
    """Demo: D0..D2 fitted (Exp: curves Fit_, residuals Res_) and measured
    (Stats: no arrays in the folder)."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=True)
    for i in range(3):
        folder.data.new("D%d" % i, nparray=(5.0 + i) * np.exp(-X / 5.0),
                        xscale={"delta": 0.25})
    folder.data.sets.add("Set0", ["D0", "D1", "D2"])
    manager.fit.func_name = "exp"
    manager.fit.results_residuals = True
    manager.fit.curves_to = "folder"  # the box: for arrays in the folder (#654)
    manager.fit.run_selection(folder, data="Set0")
    manager.tool_add("stats")
    manager.stats.windows["w0"].func = "max"
    manager.stats.run_selection(folder, data="Set0")
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.folder = folder
    return window


def _delete(app, monkeypatch, name, look=None, untick=False):
    """Delete subfolder *name* with the real prompt: *look(dialog)* first;
    *untick* the box; then OK."""
    def exec_(dialog):
        if look is not None:
            look(dialog)
        if untick:
            dialog.extra_widgets[0].setChecked(False)
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(ChooseItemDialog, "exec", exec_)
    fit2 = app.tool_tabs["Fit"].fit2
    fit2._folder_actions.delete_subfolder(app.folder.toolfolders[name])


def test_on_by_default_and_the_note(app, monkeypatch):
    seen = {}

    def look(dialog):
        box = dialog.extra_widgets[0]
        seen["checked"], seen["enabled"] = box.isChecked(), box.isEnabled()
        seen["note"] = dialog.message_label.text()
        box.setChecked(False)  # unticked: the note says they'll be kept
        seen["kept"] = dialog.message_label.text()
        box.setChecked(True)

    _delete(app, monkeypatch, "Fit_Exp_Data_S0_0", look)
    assert seen["checked"] and seen["enabled"]
    assert seen["note"] == ("The subfolder and all its data will be deleted. Its fit "
                            "curves and residuals will be deleted too (data series "
                            "Fit_, Res_).")
    assert seen["kept"].endswith("are in the folder (data series Fit_, Res_): "
                                 "they'll be kept.")
    folder = app.folder
    assert "Fit_Exp_Data_S0_0" not in folder.toolfolders
    assert not [n for n in folder.data.keys() if n.startswith(("Fit_", "Res_"))]


def test_unticked_keeps_them(app, monkeypatch):
    _delete(app, monkeypatch, "Fit_Exp_Data_S0_0", untick=True)
    assert "Fit_Exp_Data_S0_0" not in app.folder.toolfolders
    assert "Fit_D0" in app.folder.data and "Res_D0" in app.folder.data


def test_a_subfolder_without_arrays_and_back(app, monkeypatch):
    """Stats': greyed and off; a Fit subfolder chosen again: on again."""
    seen = []

    def look(dialog):
        box = dialog.extra_widgets[0]
        seen.append((box.isChecked(), box.isEnabled()))
        dialog.item_combo.setCurrentText("Fit_Exp_Data_S0_0")
        seen.append((box.isChecked(), box.isEnabled()))
        dialog.item_combo.setCurrentText("Stats_Data_S0_0")  # delete the Stats one

    _delete(app, monkeypatch, "Stats_Data_S0_0", look)
    assert seen == [(False, False), (True, True)]
    assert "Stats_Data_S0_0" not in app.folder.toolfolders
    assert "Fit_D0" in app.folder.data  # the Fit subfolder's: untouched
