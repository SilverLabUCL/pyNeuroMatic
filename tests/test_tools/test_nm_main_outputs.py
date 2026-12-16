"""Main's outputs: data series of the folder, named by data series and
selection, not in a Main subfolder (#616)."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_main_op import (
    NMMainOpAverage, NMMainOpHistogram, NMMainOpInequality, NMMainOpMax)
from pyneuromatic.tools.nm_tool_main import OutputClash


def _demo(command_history=False):
    """Record: channels A and B, 6 epochs (A: each epoch's number); Set0 =
    E0-E2, Set1 = E3-E5, Set2 = E0, E5."""
    nm = NMManager(quiet=True, command_history=command_history)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=6, n_points=4)
    for e in range(6):
        series.get_data("A", "E%d" % e).nparray = np.full(4, float(e))
        series.get_data("B", "E%d" % e).nparray = np.full(4, 10.0 * e)
    series.epochs.sets.add("Set0", ["E0", "E1", "E2"])
    series.epochs.sets.add("Set1", ["E3", "E4", "E5"])
    series.epochs.sets.add("Set2", ["E0", "E5"])
    return nm, folder, series


def _average(nm, series, epochs, channel="A", **kwargs):
    nm.main.op = NMMainOpAverage(**kwargs)
    nm.main.run_selection(series, channel=channel, epochs=epochs)
    return nm.main.outputs


def test_all_set1_and_set2_each_their_own_series():
    nm, folder, series = _demo()
    assert _average(nm, series, "all") == ["Avg_Record_All_A0"]
    assert _average(nm, series, "Set1") == ["Avg_Record_S1_A0"]
    assert _average(nm, series, "Set2") == ["Avg_Record_S2_A0"]
    for name, mean in (("Avg_Record_All_A0", 2.5), ("Avg_Record_S1_A0", 4.0),
                       ("Avg_Record_S2_A0", 2.5)):
        assert np.allclose(folder.data[name].nparray, mean)
    assert [n for n in folder.dataseries.keys() if n != "Record"] == [
        "Avg_Record_All_", "Avg_Record_S1_", "Avg_Record_S2_"]
    assert folder.dataseries["Avg_Record_S1_"].get_data("A", "E0") is \
        folder.data["Avg_Record_S1_A0"]
    assert len(folder.toolfolders) == 0  # no Main subfolder


def test_overwrite_replaces_only_its_selections_last():
    nm, folder, series = _demo()
    _average(nm, series, "all")
    _average(nm, series, "Set1")
    assert _average(nm, series, "Set1") == ["Avg_Record_S1_A1"]  # off: the next epoch
    nm.main.overwrite = True
    series.get_data("A", "E5").nparray = np.full(4, 50.0)
    assert _average(nm, series, "Set1") == ["Avg_Record_S1_A1"]  # the last, replaced
    assert np.allclose(folder.data["Avg_Record_S1_A1"].nparray, (3 + 4 + 50) / 3)
    assert np.allclose(folder.data["Avg_Record_S1_A0"].nparray, 4.0)  # kept
    assert np.allclose(folder.data["Avg_Record_All_A0"].nparray, 2.5)  # All's: kept


def test_epochs_numbered_across_channels():
    """All on A and B, then on A alone: epoch 1 for both; nothing at B1."""
    nm, folder, series = _demo()
    assert _average(nm, series, "all", channel="all") == [
        "Avg_Record_All_A0", "Avg_Record_All_B0"]
    assert _average(nm, series, "all", channel="A") == ["Avg_Record_All_A1"]
    assert _average(nm, series, "all", channel="B") == ["Avg_Record_All_B2"]
    avg = folder.dataseries["Avg_Record_All_"]
    assert list(avg.epochs.keys()) == ["E0", "E1", "E2"]
    assert avg.get_data("B", "E1") is None
    assert avg.get_data("B", "E2") is folder.data["Avg_Record_All_B2"]


def test_a_channel_and_epochs_by_their_numbers():
    """Channel B alone first: the data series' channel B (A made, empty)."""
    nm, folder, series = _demo()
    _average(nm, series, "Set1", channel="B")
    avg = folder.dataseries["Avg_Record_S1_"]
    assert list(avg.channels.keys()) == ["A", "B"]
    assert avg.get_data("B", "E0") is folder.data["Avg_Record_S1_B0"]


def test_selected_epochs_and_a_data_set():
    nm, folder, series = _demo()
    assert _average(nm, series, ["E1", "E2"]) == ["Avg_Record_Sel_A0"]  # several: Sel
    with pytest.raises(ValueError, match="Average needs 2 or more arrays"):
        _average(nm, series, "E4")  # one: refused (#630)
    assert "Avg_Record_E4_" not in folder.dataseries
    folder.data.sets.add("Set2", ["RecordA0", "RecordA1"])
    nm.main.op = NMMainOpAverage()
    nm.main.run_selection(folder, data="Set2")
    assert nm.main.outputs == ["Avg_Data_S2_A0"]  # no data series: Data
    assert np.allclose(folder.data["Avg_Data_S2_A0"].nparray, 0.5)


def test_companions_named_alike():
    nm, folder, series = _demo()
    assert _average(nm, series, "Set1", compute_stdv=True, compute_sem=True) == [
        "Avg_Record_S1_A0", "Stdv_Avg_Record_S1_A0", "SEM_Avg_Record_S1_A0"]
    assert "SEM_Avg_Record_S1_" in folder.dataseries
    # Their boxes don't make another kind of average: the next epoch
    assert _average(nm, series, "Set1") == ["Avg_Record_S1_A1"]
    assert "Stdv_Avg_Record_S1_A1" not in folder.data


def test_notes_and_sources_on_each_output():
    nm, folder, series = _demo()
    _average(nm, series, "Set1", compute_sem=True)
    note = folder.data["Avg_Record_S1_A0"].notes[-1]["note"]
    assert note.startswith("NMMain: Average(ignore_nans=True); from Record, selection S1; "
                           "Record, channel A, epochs Set1 (n=3)")
    assert note.endswith("compute_sem=True")
    assert [d.name for d in folder.sources["Avg_Record_S1_A0"]] == [
        "RecordA3", "RecordA4", "RecordA5"]


def test_inequality_joins_or_takes_a_run_number():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpInequality(op=">", a=3.5)
    nm.main.run_selection(series, channel="A", epochs="Set1")
    assert nm.main.outputs == ["IQ_RecordA3", "IQ_RecordA4", "IQ_RecordA5"]
    nm.main.run_selection(series, channel="A", epochs="Set0")  # same condition: joined
    assert nm.main.outputs == ["IQ_RecordA0", "IQ_RecordA1", "IQ_RecordA2"]
    iq = folder.dataseries["IQ_Record"]
    assert [iq.get_data("A", "E%d" % e).name for e in range(6)] == [
        "IQ_RecordA%d" % e for e in range(6)]  # each in its source's epoch
    nm.main.op = NMMainOpInequality(op="<", a=3.5)  # another condition
    nm.main.run_selection(series, channel="A", epochs="Set0")
    assert nm.main.outputs == ["IQ_Record_R1_A0", "IQ_Record_R1_A1", "IQ_Record_R1_A2"]
    nm.main.run_selection(series, channel="A", epochs="Set0")  # names taken: the next
    assert nm.main.outputs[0] == "IQ_Record_R2_A0"
    nm.main.overwrite = True  # replaced
    nm.main.op = NMMainOpInequality(op="<", a=0.5)
    nm.main.run_selection(series, channel="A", epochs="Set0")
    assert nm.main.outputs == ["IQ_RecordA0", "IQ_RecordA1", "IQ_RecordA2"]
    assert list(folder.data["IQ_RecordA1"].nparray) == [0.0] * 4  # 1 < 0.5: false


def test_histogram_alike():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpHistogram(bins=2)
    nm.main.run_selection(series, channel="A", epochs="Set1")
    assert nm.main.outputs == ["H_RecordA3", "H_RecordA4", "H_RecordA5"]
    nm.main.op = NMMainOpHistogram(bins=3)
    nm.main.run_selection(series, channel="A", epochs="Set1")
    assert nm.main.outputs[0] == "H_Record_R1_A3"
    nm.main.op = NMMainOpHistogram(combine="all", bins=2)  # of them all: as Average
    nm.main.run_selection(series, channel="A", epochs="Set1")
    assert nm.main.outputs == ["H_Record_S1_A0"]


def test_an_own_prefix():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpAverage()
    nm.main.output_prefix = "Control_"
    nm.main.run_selection(series, channel="A", epochs="Set0")
    assert nm.main.outputs == ["Control_A0"]
    assert nm.main.output_prefix is None  # one run's
    nm.main.run_selection(series, channel="A", epochs="Set0")
    assert nm.main.outputs == ["Avg_Record_S0_A0"]  # suggested again
    with pytest.raises(ValueError, match="output prefix"):
        nm.main.output_prefix = "no good"


@pytest.mark.parametrize("prefix, message", [
    ("Record", "Record is not a Main output data series \\(RecordA0\\)"),
    ("Avg_Record_S1_", "Avg_Record_S1_ holds outputs made another way "
                       "\\(Average\\(ignore_nans=True\\) from Record, selection S1\\)"),
])
def test_a_clashing_prefix_refused_nothing_made(prefix, message):
    nm, folder, series = _demo()
    _average(nm, series, "Set1")
    before = list(folder.data.keys())
    nm.main.op = NMMainOpMax()
    nm.main.output_prefix = prefix
    with pytest.raises(OutputClash, match=message) as error:
        nm.main.run_selection(series, channel="A", epochs="Set1")
    assert error.value.suggested == "Max_Record_S1_"
    assert list(folder.data.keys()) == before
    assert len(series.epochs) == 6  # the recordings untouched


def test_overwrite_allows_other_outputs_but_never_other_data():
    nm, folder, series = _demo()
    _average(nm, series, "Set1")
    nm.main.overwrite = True
    nm.main.op = NMMainOpMax()
    nm.main.output_prefix = "Avg_Record_S1_"  # Main's: replaced
    nm.main.run_selection(series, channel="A", epochs="Set1")
    assert nm.main.outputs == ["Avg_Record_S1_A0"]
    assert np.allclose(folder.data["Avg_Record_S1_A0"].nparray, 5.0)  # the max
    nm.main.output_prefix = "Record"  # the recordings: never
    with pytest.raises(OutputClash, match="not a Main output"):
        nm.main.run_selection(series, channel="A", epochs="Set1")


def test_suggested_prefix_before_a_run():
    nm, folder, series = _demo()
    targets, keys = nm.main._run_selection_targets(series, "A", "Set1", None, None, None)
    assert nm.main.suggested_prefix(targets, keys, NMMainOpAverage()) == "Avg_Record_S1_"
    plan = nm.main.output_plan(targets, keys, None, NMMainOpAverage())
    assert plan["names"] == ["Avg_Record_S1_A0"]


def test_stats_on_an_output_series():
    nm, folder, series = _demo()
    _average(nm, series, "Set1", channel="all")
    nm.tool_add("stats")
    nm.stats.windows["w0"].func = "max"
    nm.stats.results_to_numpy = True
    nm.stats.run_selection(folder.dataseries["Avg_Record_S1_"], channel="A", epochs="all")
    assert "Stats_Avg_Record_S1_A_All_0" in folder.toolfolders


def test_recorded_commands_run_again():
    nm, folder, series = _demo(command_history=True)
    nm.command_history.clear()
    _average(nm, series, "all", channel="all", compute_sem=True)
    nm.main.output_prefix = "Late_"
    _average(nm, series, "Set1")
    nm.main.op = NMMainOpInequality(op=">", a=3.5)
    nm.main.run_selection(series, channel="A", epochs="Set1")
    commands = [e["command"] for e in nm.command_history.buffer]
    assert "nm.main.output_prefix = 'Late_'" in commands
    other, other_folder, _series = _demo()
    names = {"nm": other, "NMMainOpAverage": NMMainOpAverage,
             "NMMainOpInequality": NMMainOpInequality}
    for command in commands:
        if command.startswith("nm."):
            exec(command, names)
    made = sorted(n for n in folder.data.keys() if not n.startswith("Record"))
    assert made == sorted(n for n in other_folder.data.keys() if not n.startswith("Record"))
    assert "Late_A0" in made
    for name in made:
        assert np.allclose(folder.data[name].nparray, other_folder.data[name].nparray)
