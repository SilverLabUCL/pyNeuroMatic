"""Plot x: another results array, rows paired by epoch (#613): e.g. an IV
relation (Stats: mean current in A against mean voltage in B) or an FI
relation (Spike: rate in A against mean current in B)."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.results_panel import pair_by_epoch, x_arrays  # noqa: E402

pytestmark = pytest.mark.gui


def _results(folder, name, prefix, epochs, arrays, units):
    """A results subfolder: a row per epoch (*epochs*), *arrays* by name."""
    toolfolder = folder.toolfolders.new(name)
    toolfolder.data.new(f"{prefix}_data_names", nparray=np.array(
        [f"Record{name.split('_')[2]}{e}" for e in epochs], dtype=object))
    toolfolder.data.new(f"{prefix}_epoch_num", nparray=np.array(epochs, dtype=int))
    for array, values in arrays.items():
        toolfolder.data.new(array, nparray=np.array(values, dtype=float),
                            yscale={"units": units.get(array, "")})
    return toolfolder


@pytest.fixture
def app(qtbot):
    """Stats subfolders of channel A (current, pA, epochs 0-4) and B
    (voltage, mV, epochs 0-3); a Spike subfolder of A (rate, epochs 1-4)."""
    manager = NMManager(quiet=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=5, n_points=10)
    _results(folder, "Stats_Record_A_All_0", "ST", [0, 1, 2, 3, 4],
             {"ST_w0_avg_y": [-200.0, -100.0, 0.0, 100.0, 250.0]}, {"ST_w0_avg_y": "pA"})
    _results(folder, "Stats_Record_B_All_0", "ST", [3, 2, 1, 0],
             {"ST_w0_avg_y": [10.0, -10.0, -30.0, -50.0], "ST_w0_max_y": [1, 2, 3, 4]},
             {"ST_w0_avg_y": "mV"})
    _results(folder, "Spike_Record_A_All_0", "SP", [1, 2, 3, 4],
             {"SP_count": [0, 1, 3, 6], "SP_rate": [0.0, 5.0, 15.0, 30.0]},
             {"SP_rate": "Hz"})
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.folder = folder
    return window


def _stats2(app, subfolder="Stats_Record_A_All_0", array="ST_w0_avg_y"):
    app.tool_rail.select_tool("Stats")
    panel = app.tool_tabs["Stats"].stats2
    panel.show_toolfolder(app.folder.toolfolders[subfolder])
    panel.select_array(array)
    return panel


def _spike2(app, array="SP_rate"):
    app.tool_rail.select_tool("Spike")
    panel = app.tool_tabs["Spike"].spike2
    panel.show_toolfolder(app.folder.toolfolders["Spike_Record_A_All_0"])
    panel.select_array(array)
    return panel


def test_pair_by_epoch():
    ys, xs, only_y, only_x, nans = pair_by_epoch(
        [1.0, 2.0, np.nan, 4.0], [0, 1, 2, 3], [30.0, 10.0, 20.0, 99.0], [2, 1, 0, 7])
    assert list(xs) == [10.0, 20.0] and list(ys) == [2.0, 1.0]  # in x order
    assert (only_y, only_x, nans) == (1, 1, 1)  # epoch 3; epoch 7; epoch 2's NaN
    with pytest.raises(ValueError, match="epoch 1 more than once"):
        pair_by_epoch([1.0, 2.0], [1, 1], [3.0], [1])


def test_the_arrays_listed(app):
    """A value per epoch row: not the epochs, the names, a raster."""
    assert x_arrays(app.folder.toolfolders["Stats_Record_B_All_0"]) == [
        "ST_w0_avg_y", "ST_w0_max_y"]
    spike = app.folder.toolfolders["Spike_Record_A_All_0"]
    spike.data.new("SP_RX", nparray=np.arange(4.0))  # as many, but spike times
    assert x_arrays(spike) == ["SP_count", "SP_rate"]


def test_the_plot_x_menu(app):
    panel = _stats2(app)
    menu = panel.plot_x_menu
    assert [a.text() for a in panel.plot_menu.actions() if a.text()][:2] == ["Plot", "Plot x"]
    panel.fill_plot_x_menu()
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert texts == ["epoch", "row index", "Stats_Record_A_All_0",
                     "Stats_Record_B_All_0", "Spike_Record_A_All_0"]
    assert panel.epoch_x_action.isChecked() and not panel.index_x_action.isChecked()
    stats_b = next(a for a in menu.actions() if a.text() == "Stats_Record_B_All_0").menu()
    assert [a.text() for a in stats_b.actions()] == ["ST_w0_avg_y", "ST_w0_max_y"]
    stats_b.actions()[0].trigger()  # chosen: checked, epoch and row index not
    assert panel.plot_x() == ("Stats_Record_B_All_0", "ST_w0_avg_y")
    assert not panel.epoch_x_action.isChecked() and not panel.index_x_action.isChecked()
    panel.fill_plot_x_menu()
    stats_b = next(a for a in menu.actions() if a.text() == "Stats_Record_B_All_0").menu()
    assert stats_b.actions()[0].isChecked()
    panel.index_x_action.trigger()
    assert panel.plot_x() == "index"


def test_iv(app):
    """Current (A) against voltage (B): epochs 0-3 paired, in voltage order."""
    panel = _stats2(app)
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    title, y, x, xlabel, ylabel, style = panel.selected_plot()
    assert list(x) == [-50.0, -30.0, -10.0, 10.0]
    assert list(y) == [-200.0, -100.0, 0.0, 100.0]  # epochs 0, 1, 2, 3
    assert (xlabel, ylabel, style) == ("ST_w0_avg_y (mV)", "ST_w0_avg_y (pA)", "points")
    assert title == "Stats_Record_A_All_0: ST_w0_avg_y vs Stats_Record_B_All_0/ST_w0_avg_y"
    assert panel.message_label.text() == "4 epochs paired; 1 only in Stats_Record_A_All_0"
    assert panel.message_label.isVisibleTo(panel)


def test_fi(app):
    """Spike rate (A) against current (Stats, A)."""
    panel = _spike2(app)
    panel.set_plot_x(("Stats_Record_A_All_0", "ST_w0_avg_y"))
    title, y, x, xlabel, ylabel, _style = panel.selected_plot()
    assert list(x) == [-100.0, 0.0, 100.0, 250.0] and list(y) == [0.0, 5.0, 15.0, 30.0]
    assert (xlabel, ylabel) == ("ST_w0_avg_y (pA)", "SP_rate (Hz)")
    assert title.endswith("SP_rate vs Stats_Record_A_All_0/ST_w0_avg_y")
    assert panel.message_label.text() == "4 epochs paired; 1 only in Stats_Record_A_All_0"
    panel.plot_selected()  # drawn: points, joined in x order
    items = app.tool_tabs["Spike"].plot_view.plot_widget.listDataItems()
    assert list(items[0].getData()[0]) == [-100.0, 0.0, 100.0, 250.0]


def test_nan_rows_left_out(app):
    app.folder.toolfolders["Stats_Record_B_All_0"].data["ST_w0_avg_y"].nparray[0] = np.nan
    panel = _stats2(app)
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    _title, y, x, *_rest = panel.selected_plot()
    assert list(x) == [-50.0, -30.0, -10.0]  # epoch 3's x is NaN
    assert panel.message_label.text() == (
        "4 epochs paired; 1 only in Stats_Record_A_All_0; 1 with NaN left out")


def test_a_repeated_epoch_refused(app):
    app.folder.toolfolders["Stats_Record_B_All_0"].data["ST_epoch_num"].nparray[1] = 3
    panel = _stats2(app)
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    _title, y, x, *_rest = panel.selected_plot()
    assert len(x) == len(y) == 0
    assert panel.message_label.text() == (
        "Can't pair by epoch: Stats_Record_B_All_0 has epoch 3 more than once")


def test_the_choice_is_kept_and_reset(app):
    """Kept for another array (or subfolder); epoch again once it's deleted."""
    panel = _stats2(app)
    panel.set_plot_x(("Spike_Record_A_All_0", "SP_rate"))
    panel.show_toolfolder(app.folder.toolfolders["Stats_Record_B_All_0"])
    panel.select_array("ST_w0_max_y")
    title, *_rest = panel.selected_plot()
    assert title.endswith("ST_w0_max_y vs Spike_Record_A_All_0/SP_rate")
    app.folder.toolfolders.pop("Spike_Record_A_All_0")
    _title, y, x, xlabel, *_rest = panel.selected_plot()
    assert panel.plot_x() == "epoch" and xlabel == "epoch" and list(x) == [3, 2, 1, 0]
    assert panel.epoch_x_action.isChecked()
    assert not panel.message_label.isVisibleTo(panel)


def test_epoch_and_row_index_as_before(app):
    panel = _stats2(app, "Stats_Record_B_All_0")
    _title, y, x, xlabel, *_rest = panel.selected_plot()
    assert (list(x), xlabel) == ([3, 2, 1, 0], "epoch")
    panel.epoch_x_action.setChecked(False)  # off: the row index (#476)
    _title, y, x, xlabel, *_rest = panel.selected_plot()
    assert (x, xlabel) == (None, "data index")
    assert panel.index_x_action.isChecked()


def test_no_plot_x_for_a_histogram(app):
    panel = _spike2(app)
    panel.set_plot_x(("Stats_Record_A_All_0", "ST_w0_avg_y"))
    spike = app.folder.toolfolders["Spike_Record_A_All_0"]
    spike.data.new("H_SP_rate", nparray=np.array([1.0, 2.0]))
    panel.refresh()
    panel.select_array("H_SP_rate")
    *_rest, style = panel.selected_plot()
    assert style == "histogram"
    assert not panel.plot_x_menu.menuAction().isEnabled()


def test_fit2(app):
    """Fit2's FT_ arrays too, e.g. a decay's Tau against a Stats mean."""
    _results(app.folder, "Fit_Exp_Record_A_All_0", "FT", [0, 1, 2],
             {"FT_Tau": [5.0, 4.0, 3.0]}, {"FT_Tau": "ms"})
    app.tool_rail.select_tool("Fit")
    panel = app.tool_tabs["Fit"].fit2
    panel.show_toolfolder(app.folder.toolfolders["Fit_Exp_Record_A_All_0"])
    panel.select_array("FT_Tau")
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    title, y, x, xlabel, ylabel, _style = panel.selected_plot()
    assert list(x) == [-50.0, -30.0, -10.0] and list(y) == [5.0, 4.0, 3.0]
    assert title.endswith("vs Stats_Record_B_All_0/ST_w0_avg_y")
    assert "Fit_Exp_Record_A_All_0" in [t.name for t in panel.x_toolfolders()]


def test_window_and_count_arrays_follow_the_preferences(app):
    """Plot x lists them as Stats2 and Fit2 do: Settings › Stats' and Fit's
    "Show window and count ... arrays" (Stats' off by default, Fit's on)."""
    stats = app.folder.toolfolders["Stats_Record_B_All_0"]
    for name in ("ST_w0_avg_i0", "ST_w0_avg_n", "ST_w0_avg_nans"):
        stats.data.new(name, nparray=np.zeros(4))
    _results(app.folder, "Fit_Exp_Record_A_All_0", "FT", [0, 1, 2],
             {"FT_Tau": [5.0, 4.0, 3.0], "FT_n": [9, 9, 9], "FT_xbgn": [0, 0, 0]}, {})
    panel = _stats2(app)
    fit = app.folder.toolfolders["Fit_Exp_Record_A_All_0"]
    assert panel.listed_x_arrays(stats) == ["ST_w0_avg_y", "ST_w0_max_y"]
    assert panel.listed_x_arrays(fit) == ["FT_Tau", "FT_n", "FT_xbgn"]
    stats_tab, fit_tab = app.tool_tabs["Stats"], app.tool_tabs["Fit"]
    stats_tab.set_config_option("detail_arrays", True)
    fit_tab.set_config_option("show_window_arrays", False)
    assert panel.listed_x_arrays(stats) == [
        "ST_w0_avg_y", "ST_w0_max_y", "ST_w0_avg_i0", "ST_w0_avg_n", "ST_w0_avg_nans"]
    assert panel.listed_x_arrays(fit) == ["FT_Tau"]
    panel.fill_plot_x_menu()
    stats_b = next(a for a in panel.plot_x_menu.actions()
                   if a.text() == "Stats_Record_B_All_0").menu()
    assert "ST_w0_avg_n" in [a.text() for a in stats_b.actions()]
    # A chosen array no longer listed: epoch again
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_n"))
    stats_tab.set_config_option("detail_arrays", False)
    panel.selected_plot()
    assert panel.plot_x() == "epoch"


def test_the_plotted_array_is_greyed(app):
    """Not y against itself: greyed in Plot x; if already chosen, kept for
    other arrays and the plotted one is against epoch."""
    panel = _stats2(app)
    panel.fill_plot_x_menu()
    submenus = {a.text(): a.menu() for a in panel.plot_x_menu.actions() if a.menu()}
    own = submenus["Stats_Record_A_All_0"].actions()[0]
    assert own.text() == "ST_w0_avg_y" and not own.isEnabled()
    other = submenus["Stats_Record_B_All_0"].actions()[0]  # same name, another array
    assert other.text() == "ST_w0_avg_y" and other.isEnabled()
    panel.show_toolfolder(app.folder.toolfolders["Stats_Record_B_All_0"])
    panel.select_array("ST_w0_max_y")
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    _title, y, x, xlabel, *_ = panel.selected_plot()
    assert list(x) == [-50.0, -30.0, -10.0, 10.0] and xlabel == "ST_w0_avg_y (mV)"
    panel.select_array("ST_w0_avg_y")  # now the plotted array: against epoch
    title, y, x, xlabel, *_ = panel.selected_plot()
    assert list(x) == [3, 2, 1, 0] and xlabel == "epoch" and " vs " not in title
    assert panel.message_label.text() == "Plot x is the plotted array: plotted against epoch"
    assert panel.plot_x() == ("Stats_Record_B_All_0", "ST_w0_avg_y")  # kept
    panel.select_array("ST_w0_max_y")
    assert panel.selected_plot()[3] == "ST_w0_avg_y (mV)"


# --- Make Relation... (#614) --------------------------------------------------

def test_make_relation_is_on_with_a_plot_x_array(app):
    panel = _stats2(app)
    panel.update_relation_action()
    assert panel.relation_action.text() == "Make Relation..."
    assert not panel.relation_action.isEnabled()  # Plot x: epoch
    panel.set_plot_x(("Stats_Record_A_All_0", "ST_w0_avg_y"))  # itself
    panel.update_relation_action()
    assert not panel.relation_action.isEnabled()
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    panel.update_relation_action()
    assert panel.relation_action.isEnabled()
    assert panel.relation_paths() == ("Stats_Record_A_All_0/ST_w0_avg_y",
                                      "Stats_Record_B_All_0/ST_w0_avg_y")


def test_make_relation_saves_a_data_series(app, monkeypatch):
    panel = _stats2(app)
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    asked = []
    monkeypatch.setattr(panel, "_ask_relation",
                        lambda y, x, pairing: asked.append(pairing) or "IV_")
    changed = []
    app.folder_actions.content_changed.connect(lambda: changed.append(True))
    panel.relation_action.trigger()
    assert asked == ["4 epochs paired; 1 only in Stats_Record_A_All_0"]
    y = app.folder.data["IV_A0"]
    assert list(y.xarray) == [-50.0, -30.0, -10.0, 10.0]
    assert "IV_" in app.folder.dataseries and changed
    assert panel.message_label.text().startswith("Made IV_A0")
    assert app.folder.relation_prefix(*panel.relation_paths()) == "IV_"  # pA vs mV
    panel.relation_action.trigger()
    assert "IV_A1" in app.folder.data


def test_make_relation_refused(app, monkeypatch):
    """Can't pair: said, and the dialog isn't shown."""
    app.folder.toolfolders["Stats_Record_B_All_0"].data["ST_w0_avg_y"].nparray[:] = 1.0
    panel = _stats2(app)
    panel.set_plot_x(("Stats_Record_B_All_0", "ST_w0_avg_y"))
    monkeypatch.setattr(panel, "_ask_relation", lambda *args: pytest.fail("asked"))
    panel.make_relation_dialog()
    assert panel.message_label.text().startswith("No relation: x has 1 more than once")


def test_the_relation_dialog(app):
    from pyneuromatic.gui.relation_dialog import RelationDialog
    folder = app.folder
    y, x = "Spike_Record_A_All_0/SP_rate", "Stats_Record_A_All_0/ST_w0_avg_y"
    assert folder.relation_prefix(y, x) == "FI_"  # Hz against pA
    dialog = RelationDialog(y, x, "4 epochs paired", folder.relation_prefix(y, x),
                            lambda prefix: folder.relation_names(y, x, prefix)[:2])
    ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    assert dialog.saves_label.text() == "Saves FI_A0, its x values x_FI_A0"
    assert ok.isEnabled() and dialog.prefix() == "FI_"
    dialog.prefix_edit.setText("F I")
    assert not ok.isEnabled() and dialog.saves_label.text().startswith("Can't use it: prefix")
    dialog.prefix_edit.setText("Record")  # the recordings: refused
    assert not ok.isEnabled()
    assert dialog.saves_label.text() == (
        "Can't use it: Record is not a Make Relation data series (RecordA0): "
        "use another prefix")
