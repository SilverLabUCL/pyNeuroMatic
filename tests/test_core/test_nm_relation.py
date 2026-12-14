"""Make Relation (#614): two results arrays, paired by epoch, saved in the
folder as a data series to fit (e.g. an IV or FI relation)."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core.nm_relation import (
    epochs_text, pair_rows, repeated_x, suggest_prefix, unit_letter)

IV_Y = "Stats_Record_A_All_0/ST_w0_avg_y"  # current, pA, epochs 0-4
IV_X = "Stats_Record_B_All_0/ST_w0_avg_y"  # voltage, mV, epochs 3-0


def _results(folder, name, prefix, channel, epochs, arrays, units):
    toolfolder = folder.toolfolders.new(name)
    toolfolder.data.new(f"{prefix}_data_names", nparray=np.array(
        [f"Demo.Record{channel}{e}" for e in epochs], dtype=object))
    toolfolder.data.new(f"{prefix}_epoch_num", nparray=np.array(epochs, dtype=int))
    for array, values in arrays.items():
        toolfolder.data.new(array, nparray=np.array(values, dtype=float),
                            yscale={"units": units.get(array, "")})
    return toolfolder


def _folder(command_history=False):
    nm = NMManager(quiet=True, command_history=command_history)
    folder = nm.folders.new("Demo")
    _results(folder, "Stats_Record_A_All_0", "ST", "A", [0, 1, 2, 3, 4],
             {"ST_w0_avg_y": [-200.0, -100.0, 0.0, 100.0, 250.0]}, {"ST_w0_avg_y": "pA"})
    _results(folder, "Stats_Record_B_All_0", "ST", "B", [3, 2, 1, 0],
             {"ST_w0_avg_y": [10.0, -10.0, -30.0, -50.0], "ST_w0_max_y": [1, 1, 2, 3]},
             {"ST_w0_avg_y": "mV"})
    _results(folder, "Spike_Record_A_All_0", "SP", "A", [1, 2, 3, 4],
             {"SP_rate": [0.0, 5.0, 15.0, 30.0]}, {"SP_rate": "Hz"})
    return nm, folder


def test_helpers():
    paired = pair_rows([1.0, 2.0, np.nan], [0, 1, 2], [20.0, 10.0, 5.0], [0, 1, 2])
    assert list(paired["x"]) == [10.0, 20.0] and paired["epochs"] == [1, 0]
    assert epochs_text([5, 0, 1, 2, 3]) == "0-3, 5"
    assert repeated_x([-60.0, -60.0, -40.0], [7, 3, 1]) == \
        "x has -60 more than once (epochs 3 and 7)"
    assert repeated_x([1.0, 2.0], [0, 1]) is None


def test_iv():
    """Current (A) against voltage (B): saved in the folder, in x order."""
    _nm, folder = _folder()
    y = folder.make_relation(IV_Y, IV_X, prefix="IV_")
    assert y is folder.data["IV_A0"]
    assert list(y.nparray) == [-200.0, -100.0, 0.0, 100.0]  # epochs 0-3
    x = folder.data["x_IV_A0"]
    assert list(x.nparray) == [-50.0, -30.0, -10.0, 10.0]
    assert y.xarray_source is x and list(y.xarray) == list(x.nparray)
    assert (y.yscale.units, y.xscale.units, y.xscale.label) == ("pA", "mV", "ST_w0_avg_y")
    assert x.yscale.units == "mV"
    series = folder.dataseries["IV_"]
    assert series.get_data("A", "E0") is y
    assert y.notes[-1]["note"] == (
        f"Make Relation: y={IV_Y}, x={IV_X}, epochs=0-3 "
        "(4 epochs paired; 1 only in Stats_Record_A_All_0)")
    assert "x of IV_A0" in x.notes[-1]["note"]
    assert "x_IV_" not in folder.dataseries  # x arrays: not a data series


def test_fi():
    """Spike rate against current: epochs 1-4."""
    _nm, folder = _folder()
    y = folder.make_relation("Spike_Record_A_All_0/SP_rate", IV_Y, prefix="FI_")
    assert y.name == "FI_A0"
    assert list(y.xarray) == [-100.0, 0.0, 100.0, 250.0]
    assert list(y.nparray) == [0.0, 5.0, 15.0, 30.0]
    assert (y.yscale.units, y.xscale.units) == ("Hz", "pA")


def test_next_epoch_and_overwrite():
    _nm, folder = _folder()
    folder.make_relation(IV_Y, IV_X, prefix="IV_")
    second = folder.make_relation(IV_Y, IV_X, prefix="IV_")
    assert second.name == "IV_A1" and folder.data["x_IV_A1"] is second.xarray_source
    assert list(folder.dataseries["IV_"].epochs.keys()) == ["E0", "E1"]
    with pytest.raises(ValueError, match="IV_A0 and x_IV_A0 already exist"):
        folder.make_relation(IV_Y, IV_X, prefix="IV_", epoch=0)
    folder.data["IV_A0"].nparray[0] = 99.0
    again = folder.make_relation(IV_Y, IV_X, prefix="IV_", epoch=0, overwrite=True)
    assert again is folder.data["IV_A0"] and again.nparray[0] == -200.0
    assert again.xarray_source is folder.data["x_IV_A0"]
    with pytest.raises(ValueError, match="epoch 5: 0 to 2"):
        folder.make_relation(IV_Y, IV_X, prefix="IV_", epoch=5)


@pytest.mark.parametrize("y, x, prefix, message", [
    ("Stats_Record_A_All_0/nope", IV_X, "IV_", "'nope' not found"),
    ("Nope/ST_w0_avg_y", IV_X, "IV_", "subfolder 'Nope' not found"),
    ("ST_w0_avg_y", IV_X, "IV_", "not 'subfolder/array'"),
    (IV_Y, "Stats_Record_B_All_0/ST_w0_max_y", "IV_",
     "x has 1 more than once \\(epochs 2 and 3\\)"),
    (IV_Y, IV_X, "I V", "prefix"),
])
def test_refused_with_nothing_made(y, x, prefix, message):
    _nm, folder = _folder()
    before = list(folder.data.keys())
    with pytest.raises(ValueError, match=message):
        folder.make_relation(y, x, prefix=prefix)
    assert list(folder.data.keys()) == before and "IV_" not in folder.dataseries


def test_no_epochs_in_common_and_repeated_epochs_refused():
    _nm, folder = _folder()
    folder.toolfolders["Stats_Record_B_All_0"].data["ST_epoch_num"].nparray[:] = [7, 8, 9, 10]
    with pytest.raises(ValueError, match="no epochs in common"):
        folder.make_relation(IV_Y, IV_X)
    folder.toolfolders["Stats_Record_B_All_0"].data["ST_epoch_num"].nparray[:] = [1, 1, 2, 3]
    with pytest.raises(ValueError, match="Stats_Record_B_All_0 has epoch 1 more than once"):
        folder.make_relation(IV_Y, IV_X)
    assert not [n for n in folder.data.keys() if n.startswith(("Rel_", "x_"))]


def test_one_command_that_runs_again():
    nm, folder = _folder(command_history=True)
    nm.command_history.clear()
    folder.make_relation(IV_Y, IV_X, prefix="IV_")
    commands = [e["command"] for e in nm.command_history.buffer]
    assert commands == [f"nm.folders['Demo'].make_relation({IV_Y!r}, {IV_X!r}, "
                        "prefix='IV_', epoch=0)"]
    other, other_folder = _folder()
    exec(commands[0], {"nm": other})
    for name in ("IV_A0", "x_IV_A0"):
        assert list(other_folder.data[name].nparray) == list(folder.data[name].nparray)
    assert other_folder.data["IV_A0"].xarray_source is other_folder.data["x_IV_A0"]


def test_fit_a_line_through_an_iv():
    """Fit1's line through IV_: the reversal potential at the x-intercept."""
    nm, folder = _folder()
    stats = folder.toolfolders["Stats_Record_A_All_0"].data["ST_w0_avg_y"]
    voltage = folder.toolfolders["Stats_Record_B_All_0"].data["ST_w0_avg_y"]
    stats.nparray[:4] = 5.0 * (voltage.nparray[::-1] - 12.0)  # G 5, Erev 12 mV
    folder.make_relation(IV_Y, IV_X, prefix="IV_")
    nm.fit.func_name = "line"
    nm.fit.run_selection(folder.dataseries["IV_"], channel="A", epochs="all")
    fit = next(folder.toolfolders[n] for n in folder.toolfolders.keys() if n.startswith("Fit_"))
    slope = float(fit.data["FT_M"].nparray[0])
    intercept = float(fit.data["FT_B"].nparray[0])
    assert slope == pytest.approx(5.0) and -intercept / slope == pytest.approx(12.0)


@pytest.mark.parametrize("y_units, x_units, prefix", [
    ("pA", "mV", "IV_"), ("Hz", "pA", "FI_"), ("nS", "mV", "GV_"), ("nA", "V", "IV_"),
    ("ms", "mV", "TV_"), ("mS", "mV", "GV_"), ("", "mV", "Rel_"), ("pA", "cm", "Rel_"),
])
def test_suggested_prefix_from_units(y_units, x_units, prefix):
    assert suggest_prefix(y_units, x_units) == prefix


def test_unit_letters():
    assert [unit_letter(u) for u in ("pA", "µA", "mV", "kHz", "nS", "s", "Ohm", "")] == [
        "I", "I", "V", "F", "G", "T", None, None]


def test_the_folder_suggests_a_prefix():
    _nm, folder = _folder()
    assert folder.relation_prefix(IV_Y, IV_X) == "IV_"
    assert folder.relation_prefix("Spike_Record_A_All_0/SP_rate", IV_Y) == "FI_"


def test_other_units_refused():
    """An FI in an IV's data series: refused, nothing made (fix 1)."""
    _nm, folder = _folder()
    folder.make_relation(IV_Y, IV_X, prefix="IV_")
    with pytest.raises(ValueError, match="IV_ holds pA against mV, not Hz against pA: "
                                         "use another prefix"):
        folder.make_relation("Spike_Record_A_All_0/SP_rate", IV_Y, prefix="IV_")
    assert "IV_A1" not in folder.data
    other_set = folder.toolfolders.new("Stats_Record_A_Set1_0")  # same kind: an epoch
    for name in ("ST_data_names", "ST_epoch_num", "ST_w0_avg_y"):
        source = folder.toolfolders["Stats_Record_A_All_0"].data[name]
        other_set.data.new(name, nparray=source.nparray.copy(),
                           yscale={"units": source.yscale.units})
    assert folder.make_relation("Stats_Record_A_Set1_0/ST_w0_avg_y", IV_X,
                                prefix="IV_").name == "IV_A1"


def test_a_data_series_not_made_by_make_relation_refused():
    """E.g. the recordings, Record (fix 2): not added to, nor relabelled."""
    _nm, folder = _folder()
    folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=5)
    channel = folder.dataseries["Record"].channels["A"]
    with pytest.raises(ValueError, match="Record is not a Make Relation data series "
                                         "\\(RecordA0\\)"):
        folder.make_relation(IV_Y, IV_X, prefix="Record")
    assert list(folder.dataseries["Record"].epochs.keys()) == ["E0", "E1"]
    assert (channel.yscale.units, channel.xscale.units) == ("", "")
    folder.data.new("OwnA0", nparray=np.zeros(3))  # arrays without a data series too
    with pytest.raises(ValueError, match="Own is not a Make Relation data series"):
        folder.make_relation(IV_Y, IV_X, prefix="Own")


def test_the_prefix_in_any_case():
    """iv_ after IV_: IV_A1, as the data series spells it (fix 3)."""
    _nm, folder = _folder()
    folder.make_relation(IV_Y, IV_X, prefix="IV_")
    assert folder.make_relation(IV_Y, IV_X, prefix="iv_").name == "IV_A1"
    assert list(folder.dataseries["IV_"].epochs.keys()) == ["E0", "E1"]


def test_always_channel_a():
    """y from channel B: still IV_A0 (fix 4); a relation is often of two
    channels."""
    _nm, folder = _folder()
    y = folder.make_relation(IV_X, IV_Y, prefix="VI_")  # voltage (B) against current
    assert y.name == "VI_A0" and list(folder.dataseries["VI_"].channels.keys()) == ["A"]
