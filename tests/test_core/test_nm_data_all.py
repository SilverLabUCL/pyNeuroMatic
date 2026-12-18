"""Data Set "All" (#644): every array of numbers of a folder or subfolder,
leaving out text arrays and a results subfolder's row bookkeeping; the
name "All" reserved (any case)."""

import numpy as np
import pytest

from pyneuromatic.core.nm_data import ALL_DATA, ROW_ARRAYS, is_all_data
from pyneuromatic.core.nm_manager import NMManager

X = np.arange(100) * 0.25


def _demo(command_history=False):
    """Demo: D0, D1, D2 (A·exp(−x/5), A = 5, 6, 7) and a text array Notes."""
    nm = NMManager(quiet=True, command_history=command_history)
    folder = nm.folders.new("Demo")
    for i in range(3):
        folder.data.new("D%d" % i, nparray=(5.0 + i) * np.exp(-X / 5.0),
                        xscale={"delta": 0.25})
    folder.data.new("Notes", nparray=np.array(["a", "b"], dtype=object))
    return nm, folder


def test_all_names():
    nm, folder = _demo()
    folder.data.new("ST_epoch_num", nparray=np.array([0, 1]))  # bookkeeping
    assert folder.data.all_names() == ["D0", "D1", "D2"]
    for name in ("All", "all", "ALL"):
        assert is_all_data(name)
        assert folder.data.set_names(name) == ["D0", "D1", "D2"]
    assert not is_all_data("Set0") and not is_all_data(None)
    assert set(ROW_ARRAYS) >= {"ST_data_names", "ST_epoch_num", "SP_data_names",
                               "SP_epoch_num", "FT_data_names", "FT_epoch_num"}


def test_a_sets_names_in_the_folders_order():
    nm, folder = _demo()
    folder.data.sets.add("Set0", ["D2", "D0"])
    assert folder.data.set_names("Set0") == ["D0", "D2"]
    assert folder.data.set_names("Nothing") == []


@pytest.mark.parametrize("name", ["All", "all", "ALL"])
def test_the_name_is_reserved(name):
    nm, folder = _demo()
    sets = folder.data.sets
    with pytest.raises(ValueError, match="reserved"):
        sets.new(name)
    with pytest.raises(ValueError, match="reserved"):
        sets.add(name, ["D0"])
    sets.add("Set0", ["D0"])
    with pytest.raises(ValueError, match="reserved"):
        sets.rename("Set0", name)
    with pytest.raises(ValueError, match="reserved"):
        sets.duplicate("Set0", name)
    assert list(sets.keys()) == ["Set0"]


def test_epoch_sets_unchanged():
    """Only Data Sets reserve All (an epoch set's All is the strip's own)."""
    nm, folder = _demo()
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=5)
    assert series.epochs.sets.reserved == ()


def test_a_run_on_all():
    nm, folder = _demo(command_history=True)
    nm.fit.func_name = "exp"
    nm.fit.run_selection(folder, data="All")
    sub = folder.toolfolders["Fit_Exp_Data_All_0"]
    rows = [str(p).rsplit(".", 1)[-1] for p in sub.data["FT_data_names"].nparray]
    assert rows == ["D0", "D1", "D2"]  # not Notes (text)
    assert nm.command_history.buffer[-1]["command"] == (
        "nm.fit.run_selection(nm.folders['Demo'], data='All')")


def test_a_run_on_a_subfolders_results():
    """Stats' results, fitted: All leaves out ST_data_names (text) and
    ST_epoch_num (bookkeeping)."""
    nm, folder = _demo()
    nm.tool_add("stats")
    nm.stats.windows["w0"].func = "max"
    folder.data.sets.add("Set0", ["D0", "D1", "D2"])
    nm.stats.run_selection(folder, data="Set0")
    stats = folder.toolfolders["Stats_Data_S0_0"]
    assert "ST_data_names" in stats.data
    names = stats.data.all_names()
    assert names == ["ST_w0_max_y", "ST_w0_max_x"]  # no detail arrays: preference off
    assert not set(names) & set(ROW_ARRAYS)
    nm.settings.stats_detail_arrays = True  # Settings › Stats: shown, so in All
    detail = stats.data.all_names()
    assert "ST_w0_max_i0" in detail and "ST_w0_max_n" in detail
    assert stats.data.all_names(stats_detail=False) == names
    nm.settings.stats_detail_arrays = False
    nm.fit.func_name = "line"
    nm.fit.run_selection(stats, data="all")
    fit = folder.toolfolders["Fit_Line_Data_All_0"]
    rows = [str(p).rsplit(".", 1)[-1] for p in fit.data["FT_data_names"].nparray]
    assert rows == names


def test_recorded_commands_run_again():
    nm, folder = _demo(command_history=True)
    nm.command_history.clear()
    nm.fit.func_name = "exp"
    nm.fit.run_selection(folder, data="All")
    commands = [e["command"] for e in nm.command_history.buffer]
    other, other_folder = _demo()
    for command in commands:
        exec(command, {"nm": other})
    sub = other_folder.toolfolders["Fit_Exp_Data_All_0"]
    np.testing.assert_allclose(sub.data["FT_A"].nparray,
                               folder.toolfolders["Fit_Exp_Data_All_0"].data["FT_A"].nparray)
    assert ALL_DATA == "All"


def test_a_results_subfolder_opens_on_its_first_result():
    """Its first array (ST_data_names, text) isn't the one chosen: the first
    result is (#644), so the strip's Data shows it."""
    nm, folder = _demo()
    assert folder.data.selected_name == "D0"  # a folder: its first array, as before
    nm.tool_add("stats")
    nm.stats.windows["w0"].func = "max"
    folder.data.sets.add("Set0", ["D0", "D1", "D2"])
    nm.stats.run_selection(folder, data="Set0")
    stats = folder.toolfolders["Stats_Data_S0_0"]
    assert list(stats.data.keys())[0] == "ST_data_names"
    assert stats.data.selected_name == "ST_w0_max_y"
    sub = folder.toolfolders.new("Mine")
    sub.data.new("Words", nparray=np.array(["a"], dtype=object))
    assert sub.data.selected_name == "Words"  # nothing better yet
    sub.data.new("Values", nparray=np.arange(3.0))
    assert sub.data.selected_name == "Values"
    sub.data.new("More", nparray=np.arange(3.0))
    assert sub.data.selected_name == "Values"  # a result chosen: kept


def test_fit_window_arrays_with_fits_preference():
    """A Fit subfolder's window and count arrays (FT_xbgn, FT_xend, FT_n,
    FT_nans) are in All while Fit's "Show window and count FT_ arrays" is
    on (the default), as Fit2 lists them."""
    nm, folder = _demo()
    nm.fit.func_name = "exp"
    nm.fit.run_selection(folder, data="All")
    fit = folder.toolfolders["Fit_Exp_Data_All_0"]
    window = ["FT_xbgn", "FT_xend", "FT_n", "FT_nans"]
    assert nm.fit.show_window_arrays is True
    assert set(window) <= set(fit.data.all_names())
    assert "FT_A" in fit.data.all_names()
    nm.fit.show_window_arrays = False
    names = fit.data.all_names()
    assert not set(window) & set(names) and "FT_A" in names
    assert set(window) <= set(fit.data.all_names(fit_window=True))
    nm.fit.show_window_arrays = True
