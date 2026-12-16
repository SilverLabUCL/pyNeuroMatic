"""Data runs' names: "Data" where a data series' name goes, e.g.
Stats_Data_0 (arrays) and Stats_Data_S0_0 (Data Set0), as Main's
Avg_Data_ (#628)."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_main_op import NMMainOpAverage, NMMainOpInequality
from pyneuromatic.tools.nm_tool import data_set_code, selection_code
from pyneuromatic.tools.nm_tool_main import main_key


def _demo(command_history=False, series_name="Record"):
    """*series_name*: channels A and B x 4 epochs of 100 points, an
    exponential decay with a spike (0 to 1) at 20 and 60; Data Set0 =
    its channel A's E0, E1."""
    nm = NMManager(quiet=True, command_history=command_history)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries(series_name, n_channels=2, n_epochs=4, n_points=100)
    x = np.arange(100.0)
    for channel in "AB":
        for e, data in enumerate(series.channels[channel].data):
            y = (e + 1) * np.exp(-x / 20.0)
            y[20:25] = y[60:65] = 1.0 + e
            data.nparray = y
    a = "%sA" % series_name
    folder.data.sets.add("Set0", [a + "0", a + "1"])
    nm.spike.ylevel = 0.5
    nm.fit.func_name = "exp"
    nm.tool_add("stats")  # not loaded by default
    nm.stats.windows["w0"].func = "max"
    nm.stats.results_to_numpy = True
    return nm, folder, series


@pytest.mark.parametrize("tool, stem", [("stats", "Stats"), ("spike", "Spike"),
                                        ("fit", "Fit_Exp")])
def test_data_runs(tool, stem):
    nm, folder, series = _demo()
    run = getattr(nm, tool).run_selection
    run(folder, data="RecordA0")
    run(folder, data=["RecordA1", "RecordA2"])
    run(folder, data="Set0")
    names = list(folder.toolfolders.keys())
    assert names == [f"{stem}_Data_0", f"{stem}_Data_1", f"{stem}_Data_S0_0"]


@pytest.mark.parametrize("tool, stem", [("stats", "Stats"), ("spike", "Spike"),
                                        ("fit", "Fit_Exp")])
def test_data_series_runs_unchanged(tool, stem):
    nm, folder, series = _demo()
    getattr(nm, tool).run_selection(series, channel="A", epochs="all")
    getattr(nm, tool).run_selection(series, channel="A", epochs=["E0", "E2"])
    assert list(folder.toolfolders.keys()) == [
        f"{stem}_Record_A_All_0", f"{stem}_Record_A_0"]


def test_data_set_codes():
    assert data_set_code("Set0") == "S0"
    assert data_set_code("SetX") == "SX"
    assert data_set_code("Good") == "Good"
    # Could be read as a channel letter (any case: names are case-blind)
    assert data_set_code("A") == "SetA"
    assert data_set_code("b") == "Setb"
    assert data_set_code("A_x") == "SetA_x"
    assert data_set_code("AB") == "AB"


def test_a_set_named_like_a_channel_letter():
    nm, folder, series = _demo()
    folder.data.sets.add("A", ["RecordA0", "RecordA1"])
    keys = {"data": "A"}
    assert selection_code(keys, None, folder) == "SetA"
    nm.stats.run_selection(folder, data="A")
    assert "Stats_Data_SetA_0" in folder.toolfolders
    # The epochs of a data series keep set_code: a series set "A" is "A"
    series.epochs.sets.add("A", ["E0", "E1"])
    assert selection_code({"epoch": "A"}, series, folder) == "A"


def test_no_clash_with_a_data_series_named_data():
    """Data series Data, channel A, epochs picked by hand (no code):
    Stats_Data_A_0; Data Set "A": Stats_Data_SetA_0. With Overwrite on,
    neither run clears the other's subfolder."""
    nm, folder, series = _demo(series_name="Data")
    folder.data.sets.add("A", ["DataA0", "DataA1"])
    nm.stats.overwrite = True
    nm.stats.run_selection(series, channel="A", epochs=["E0", "E2"])
    first = folder.toolfolders["Stats_Data_A_0"]
    nm.stats.run_selection(folder, data="A")
    assert "Stats_Data_SetA_0" in folder.toolfolders
    assert folder.toolfolders["Stats_Data_A_0"] is first
    assert first.notes[0]["note"].startswith("NMStats: Data, channel A")


def test_main_data_runs():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpAverage()
    nm.main.run_selection(folder, data=["RecordA0", "RecordA1"])
    assert nm.main.outputs == ["Avg_Data_A0"]  # no "Sel" (#628)
    key = main_key(folder.data["Avg_Data_A0"])
    assert key.endswith("; from Data, selection arrays")  # an Average's, for Main2
    nm.main.run_selection(folder, data="Set0")
    assert nm.main.outputs == ["Avg_Data_S0_A0"]
    # A data series without a code: Sel, as before
    nm.main.run_selection(series, channel="A", epochs=["E0", "E2"])
    assert nm.main.outputs == ["Avg_Record_Sel_A0"]
    # An output per array: its source's name, as before
    nm.main.op = NMMainOpInequality(op=">", a=0.5)
    nm.main.run_selection(folder, data="RecordA3")
    assert nm.main.outputs == ["IQ_RecordA3"]


def test_recorded_commands_run_again():
    nm, folder, series = _demo(command_history=True)
    nm.command_history.clear()
    nm.stats.run_selection(folder, data="Set0")
    nm.spike.run_selection(folder, data=["RecordA1", "RecordA2"])
    nm.fit.run_selection(folder, data="RecordA0")
    nm.main.op = NMMainOpAverage()
    nm.main.run_selection(folder, data=["RecordA0", "RecordA1"])
    commands = [e["command"] for e in nm.command_history.buffer]
    other, other_folder, _series = _demo()
    for command in commands:
        if command.startswith("nm."):
            exec(command, {"nm": other, "NMMainOpAverage": NMMainOpAverage})
    assert list(other_folder.toolfolders.keys()) == list(folder.toolfolders.keys()) == [
        "Stats_Data_S0_0", "Spike_Data_0", "Fit_Exp_Data_0"]
    assert "Avg_Data_A0" in other_folder.data
