"""Main's Copy (#631): a copy of each selected array, C_ + its name, data
series of the folder, e.g. to keep arrays before an operation changes them."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_main_op import NMMainOpBaseline, NMMainOpCopy, op_from_name


def _demo(command_history=False):
    """Record: channels A and B x 3 epochs of 4 points (A: 0..3 + epoch;
    x: 0.5 ms apart from 2); Data Set0 = RecordA0, RecordA1; Epoch Set1 =
    E1, E2."""
    nm = NMManager(quiet=True, command_history=command_history)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=3, n_points=4)
    for channel in "AB":
        for e, data in enumerate(series.channels[channel].data):
            data.nparray = np.arange(4.0) + e + (100 if channel == "B" else 0)
            data.xscale.start = 2.0
            data.xscale.delta = 0.5
            data.xscale.units = "ms"
            data.yscale.units = "pA"
    folder.data.sets.add("Set0", ["RecordA0", "RecordA1"])
    series.epochs.sets.add("Set1", [series.epochs["E1"], series.epochs["E2"]])
    nm.main.op = NMMainOpCopy()
    return nm, folder, series


def test_registered_and_runs_on_one_array():
    assert isinstance(op_from_name("copy"), NMMainOpCopy)
    nm, folder, series = _demo()
    assert nm.main.too_few([{"data": folder.data["RecordA1"]}]) is None  # (#630)
    nm.main.run_selection(folder, data="RecordA1")
    assert nm.main.outputs == ["C_RecordA1"]
    copy, source = folder.data["C_RecordA1"], folder.data["RecordA1"]
    assert np.array_equal(copy.nparray, source.nparray)
    assert copy.nparray is not source.nparray
    assert (copy.xscale.start, copy.xscale.delta, copy.xscale.units) == (2.0, 0.5, "ms")
    assert copy.yscale.units == "pA"
    notes = [n["note"] for n in copy.notes]
    assert "NMCopy(source=RecordA1)" in notes
    assert any(n.startswith("NMMain: Copy()") for n in notes)


def test_a_data_set_and_an_epoch_set():
    nm, folder, series = _demo()
    nm.main.run_selection(folder, data="Set0")
    assert nm.main.outputs == ["C_RecordA0", "C_RecordA1"]
    nm.main.run_selection(series, channel="all", epochs="Set1")
    assert nm.main.outputs == ["C1_RecordA1", "C1_RecordA2",
                               "C1_RecordB1", "C1_RecordB2"]
    copies = folder.dataseries["C1_Record"]
    assert list(copies.channels.keys()) == ["A", "B"]
    assert np.array_equal(folder.data["C1_RecordB2"].nparray,
                          folder.data["RecordB2"].nparray)


def test_the_copies_are_a_data_series():
    nm, folder, series = _demo()
    nm.main.run_selection(series, channel="A", epochs="all")
    assert nm.main.outputs == ["C_RecordA0", "C_RecordA1", "C_RecordA2"]
    copies = folder.dataseries["C_Record"]
    assert list(copies.channels.keys()) == ["A"] and len(copies.epochs) == 3


def test_changing_a_copy_leaves_its_source():
    nm, folder, series = _demo()
    nm.main.run_selection(series, channel="A", epochs="all")
    before = folder.data["RecordA1"].nparray.copy()
    nm.main.op = NMMainOpBaseline(xbgn=2.0, xend=2.5)
    nm.main.run_selection(folder.dataseries["C_Record"], channel="A", epochs="all")
    assert np.allclose(folder.data["C_RecordA1"].nparray, [-0.5, 0.5, 1.5, 2.5])  # less 1.5
    assert np.array_equal(folder.data["RecordA1"].nparray, before)


def test_overwrite_and_run_numbers():
    nm, folder, series = _demo()
    nm.main.overwrite = True
    nm.main.run_selection(series, channel="A", epochs="all")
    first = folder.data["C_RecordA0"]
    series.get_data("A", "E0").nparray = np.full(4, 7.0)
    nm.main.run_selection(series, channel="A", epochs="all")
    assert nm.main.outputs == ["C_RecordA0", "C_RecordA1", "C_RecordA2"]  # replaced
    assert folder.data["C_RecordA0"] is first
    assert np.array_equal(first.nparray, np.full(4, 7.0))
    nm.main.overwrite = False
    nm.main.run_selection(series, channel="A", epochs="all")
    assert nm.main.outputs == ["C1_RecordA0", "C1_RecordA1", "C1_RecordA2"]


def test_a_clashing_prefix_refused():
    nm, folder, series = _demo()
    nm.main.output_prefix = "Record"  # the recordings themselves
    with pytest.raises(ValueError):
        nm.main.run_selection(series, channel="A", epochs="all")
    assert not [n for n in folder.data.keys() if n.startswith("C_")]
    nm.main.output_prefix = "Keep_"
    nm.main.run_selection(series, channel="A", epochs="all")
    assert nm.main.outputs == ["Keep_A0", "Keep_A1", "Keep_A2"]


def test_x_arrays():
    """An x array: the copy uses the same one; x values set directly: its
    own copy of them. A copy replaced (Overwrite) loses an x array it had."""
    nm, folder, series = _demo()
    nm.main.overwrite = True
    times = folder.data.new("Times", nparray=np.array([0.0, 1.0, 3.0, 7.0]))
    folder.data["RecordA0"].set_xarray_from(times)
    folder.data["RecordA1"].xarray = np.array([0.0, 2.0, 4.0, 8.0])
    nm.main.run_selection(series, channel="A", epochs=["E0", "E1"])
    assert folder.data["C_RecordA0"].xarray_source is times
    copied = folder.data["C_RecordA1"]
    assert copied.xarray_source is None
    assert np.array_equal(copied.xarray, [0.0, 2.0, 4.0, 8.0])
    assert copied.xarray is not folder.data["RecordA1"].xarray
    folder.data["RecordA0"].set_xarray_from(None)
    nm.main.run_selection(series, channel="A", epochs=["E0", "E1"])
    assert folder.data["C_RecordA0"].xarray is None


def test_recorded_commands_run_again():
    nm, folder, series = _demo(command_history=True)
    nm.command_history.clear()
    nm.main.op = NMMainOpCopy()
    nm.main.run_selection(series, channel="A", epochs="Set1")
    commands = [e["command"] for e in nm.command_history.buffer]
    assert commands[0] == "nm.main.op = NMMainOpCopy()"
    other, other_folder, _series = _demo()
    for command in commands:
        exec(command, {"nm": other, "NMMainOpCopy": NMMainOpCopy})
    assert other.main.outputs == nm.main.outputs == ["C_RecordA1", "C_RecordA2"]
    assert np.array_equal(other_folder.data["C_RecordA2"].nparray,
                          folder.data["C_RecordA2"].nparray)


def test_alone_in_the_source_folder():
    nm, folder, series = _demo()
    op = NMMainOpCopy()
    op.run_all([(folder.data["RecordA0"], "A")], folder)
    assert op.output_names == ["C_RecordA0"]
    assert op.results == {"C_RecordA0": "RecordA0"}


def test_run_numbers_after_the_function_prefix():
    """A later run: C1_RecordA0, as Spike's SPK1_ (not C_Record_R1_A0)."""
    from pyneuromatic.tools.nm_tool_main import numbered_prefix
    assert numbered_prefix("C_", 0) == "C_"
    assert numbered_prefix("C_", 1) == "C1_"
    assert numbered_prefix("IQ_", 12) == "IQ12_"
    assert numbered_prefix("Keep", 2) == "Keep2"  # no "_": at the end
    nm, folder, series = _demo()
    nm.main.run_selection(series, channel="A", epochs="all")
    targets = [{"folder": folder, "dataseries": series, "channel": series.channels["A"],
                "epoch": series.epochs[e], "data": series.get_data("A", e)}
               for e in ("E0", "E1")]
    assert nm.main.output_plan(targets)["suggested"] == "C1_Record"
