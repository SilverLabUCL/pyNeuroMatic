"""Spike's waveforms in the folder (waveforms_to "folder"): a data series
of the folder (SPK_, SPK1_...), not in the Spike subfolder, whose note
names its prefix (#617)."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_tool_spike import made_by_spike, waveform_data, waveform_prefix


def _demo(command_history=False):
    """Record: channels A and B, 4 epochs of 100 points, a spike (0 to 1)
    at 20 and 60 in each; Set0 = E0, E1."""
    nm = NMManager(quiet=True, command_history=command_history)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=4, n_points=100)
    for channel in "AB":
        for data in series.channels[channel].data:
            y = np.zeros(100)
            y[20:25] = y[60:65] = 1.0
            data.nparray = y
    series.epochs.sets.add("Set0", ["E0", "E1"])
    nm.spike.ylevel = 0.5
    nm.spike.waveforms_to = "folder"  # these test the folder (#617); #654's default: the subfolder
    return nm, folder, series


def _run(nm, series, channel="A", epochs="all"):
    """Spike's run, and its subfolder."""
    nm.spike.run_selection(series, channel=channel, epochs=epochs)
    return nm.spike.toolfolder


def _waveforms(nm, toolfolder=None, **kwargs):
    return nm.spike.extract_spike_waveforms(3, 5, toolfolder=toolfolder, **kwargs)


def _names(folder, prefix):
    return [n for n in folder.data.keys() if n.startswith(prefix)]


def test_in_the_folder_not_the_subfolder():
    nm, folder, series = _demo()
    sub = _run(nm, series)
    made = _waveforms(nm)
    assert [d.name for d in made] == ["SPK_A%d" % i for i in range(8)]
    assert all(folder.data.get(d.name) is d for d in made)
    assert [n for n in sub.data.keys() if n.startswith("SPK")] == []
    assert list(sub.dataseries.keys()) == []
    assert "SPK_" in folder.dataseries
    spk = folder.dataseries["SPK_"]
    assert list(spk.channels.keys()) == ["A"]
    assert len(spk.epochs) == 8
    assert waveform_prefix(sub) == "SPK_"
    assert waveform_data(sub) == made
    note = made[0].notes[-1]["note"]
    assert note.startswith("NMSpike.extract_spike_waveforms(source=RecordA0, spike_x=")
    assert note.endswith("subfolder=%s)" % sub.name)
    assert made_by_spike(made[0])


def test_overwrite_off_the_next_free_prefix():
    nm, folder, series = _demo()
    nm.spike.overwrite = False
    first = _run(nm, series)
    _waveforms(nm)
    second = _run(nm, series, channel="B")
    made = _waveforms(nm)
    assert [d.name for d in made][:2] == ["SPK1_B0", "SPK1_B1"]
    assert waveform_prefix(second) == "SPK1_"
    assert waveform_prefix(first) == "SPK_"  # kept
    assert len(_names(folder, "SPK_")) == 8
    third = _run(nm, series, epochs="Set0")
    _waveforms(nm)
    assert waveform_prefix(third) == "SPK2_"


def test_overwrite_on_the_same_prefix_replaced():
    nm, folder, series = _demo()
    nm.spike.overwrite = True
    first = _run(nm, series)
    _waveforms(nm)
    second = _run(nm, series, channel="B", epochs="Set0")
    made = _waveforms(nm)
    assert [d.name for d in made] == ["SPK_B0", "SPK_B1", "SPK_B2", "SPK_B3"]
    assert _names(folder, "SPK") == ["SPK_B0", "SPK_B1", "SPK_B2", "SPK_B3"]
    spk = folder.dataseries["SPK_"]  # in channel B (A empty), as Main's (#616)
    assert [d.name for d in spk.channels["B"].data] == _names(folder, "SPK_")
    assert not any(spk.channels["A"].data)
    assert waveform_prefix(second) == "SPK_"
    # The first subfolder's are gone: noted, so Spike2 shows none
    assert waveform_prefix(first) is None
    assert first.notes[-1]["note"] == "Waveforms: none (SPK_ replaced by %s)" % second.name
    assert waveform_data(first) == []


def test_again_replaces_only_its_own():
    nm, folder, series = _demo()
    nm.spike.overwrite = False
    first = _run(nm, series)
    _waveforms(nm)
    second = _run(nm, series, channel="B")
    _waveforms(nm)
    again = _waveforms(nm, toolfolder=second, spikes=(0, 1))
    assert [d.name for d in again] == ["SPK1_B0", "SPK1_B1"]
    assert _names(folder, "SPK1_") == ["SPK1_B0", "SPK1_B1"]
    assert len(folder.dataseries["SPK1_"].epochs) == 2
    assert len(_names(folder, "SPK_")) == 8  # the first's, as they were
    assert waveform_prefix(first) == "SPK_"
    # From its subfolder too: its own prefix
    assert [d.name for d in _waveforms(nm, toolfolder=first)][0] == "SPK_A0"
    assert len(_names(folder, "SPK1_")) == 2


def test_none_fits_nothing_changed():
    nm, folder, series = _demo()
    sub = _run(nm, series)
    made = _waveforms(nm)
    assert nm.spike.extract_spike_waveforms(500, 500) == []
    assert _names(folder, "SPK_") == [d.name for d in made]
    assert waveform_data(sub) == made


def test_never_over_arrays_spike_did_not_make():
    nm, folder, series = _demo()
    nm.spike.overwrite = True
    mine = folder.data.new("SPK_A0", nparray=np.zeros(3))
    sub = _run(nm, series)
    made = _waveforms(nm)  # Overwrite on: the next prefix not someone else's
    assert made[0].name == "SPK1_A0"
    assert folder.data.get("SPK_A0") is mine
    with pytest.raises(ValueError, match="SPK_A0 wasn't made by Spike's Waveforms"):
        _waveforms(nm, toolfolder=sub, prefix="SPK_")
    with pytest.raises(ValueError, match="wasn't made by Spike's Waveforms"):
        _waveforms(nm, toolfolder=sub, prefix="spk_")  # any case
    assert folder.data.get("SPK_A0") is mine
    # Nor a data series holding others
    folder.new_dataseries("Wave_", n_channels=1, n_epochs=1, n_points=4)
    with pytest.raises(ValueError):
        _waveforms(nm, toolfolder=sub, prefix="Wave_")


def test_another_subfolders_needs_overwrite():
    nm, folder, series = _demo()
    nm.spike.overwrite = False
    first = _run(nm, series)
    _waveforms(nm)
    second = _run(nm, series, channel="B")
    with pytest.raises(ValueError, match="turn Overwrite on"):
        _waveforms(nm, toolfolder=second, prefix="SPK_")
    nm.spike.overwrite = True
    _waveforms(nm, toolfolder=second, prefix="SPK_")
    assert waveform_prefix(second) == "SPK_"
    assert waveform_prefix(first) is None


def test_a_prefix_given():
    nm, folder, series = _demo()
    sub = _run(nm, series)
    made = _waveforms(nm, prefix="Snip_")
    assert made[0].name == "Snip_A0"
    assert "Snip_" in folder.dataseries
    assert waveform_prefix(sub) == "Snip_"
    for bad in ("", "  ", "1_", "SPK A", "_SPK"):
        with pytest.raises(ValueError):
            _waveforms(nm, prefix=bad)
    with pytest.raises(TypeError):
        _waveforms(nm, prefix=5)


def test_group_by_epoch_on_the_folders_series():
    nm, folder, series = _demo()
    _run(nm, series, epochs="Set0")
    _waveforms(nm, group_by_epoch=True)
    groups = folder.dataseries["SPK_"].epochs.groups
    assert groups.get_items(0) == ["E0", "E1"]
    assert groups.get_items(1) == ["E2", "E3"]


def test_deleting_the_subfolder_keeps_them():
    nm, folder, series = _demo()
    sub = _run(nm, series)
    made = _waveforms(nm)
    folder.toolfolders.pop(sub.name, quiet=True)
    assert _names(folder, "SPK_") == [d.name for d in made]
    assert "SPK_" in folder.dataseries


def test_delete_waveforms():
    """A subfolder's waveforms deleted, and their data series (Spike2's
    Delete… with its box ticked); another's kept."""
    from pyneuromatic.tools.nm_tool_spike import delete_waveforms
    nm, folder, series = _demo()
    first = _run(nm, series)
    _waveforms(nm)  # SPK_
    second = _run(nm, series)
    _waveforms(nm)  # SPK1_
    deleted = delete_waveforms(first)
    assert deleted and all(n.startswith("SPK_") for n in deleted)
    assert not _names(folder, "SPK_") and "SPK_" not in folder.dataseries
    assert waveform_prefix(first) is None  # noted: none
    assert delete_waveforms(first) == []
    assert waveform_prefix(second) == "SPK1_" and _names(folder, "SPK1_")


def test_stats_on_spk_and_spk1():
    nm, folder, series = _demo()
    nm.spike.overwrite = False
    _run(nm, series)
    _waveforms(nm)
    _run(nm, series, channel="B")
    _waveforms(nm)
    nm.tool_add("stats")
    nm.stats.windows["w0"].func = "max"
    nm.stats.results_to_numpy = True
    nm.stats.run_selection(folder.dataseries["SPK_"], channel="A", epochs="all")
    assert "Stats_SPK_A_All_0" in folder.toolfolders
    nm.stats.run_selection(folder.dataseries["SPK1_"], channel="B", epochs="all")
    assert "Stats_SPK1_B_All_0" in folder.toolfolders


def test_recorded_commands_run_again():
    nm, folder, series = _demo(command_history=True)
    nm.command_history.clear()
    nm.spike.overwrite = False
    _run(nm, series)
    _waveforms(nm)
    sub = _run(nm, series, channel="B")
    _waveforms(nm, toolfolder=sub, group_by_epoch=True)
    commands = [e["command"] for e in nm.command_history.buffer]
    assert any("prefix='SPK1_'" in c for c in commands)
    other, other_folder, _series = _demo()
    for command in commands:
        if command.startswith("nm."):
            exec(command, {"nm": other})
    made = _names(folder, "SPK")
    assert made == _names(other_folder, "SPK")
    for name in made:
        assert np.array_equal(folder.data[name].nparray, other_folder.data[name].nparray)
    for name, sub in folder.toolfolders.items():
        assert waveform_prefix(other_folder.toolfolders[name]) == waveform_prefix(sub)


def test_delete_waveforms_is_one_command():
    """nm.spike.delete_waveforms: one command, not one per waveform (#639);
    the commands, re-run on a fresh manager, give the same result."""
    nm, folder, series = _demo(command_history=True)
    sub = _run(nm, series)
    made = _waveforms(nm)
    assert len(made) > 2
    nm.command_history.clear()
    deleted = nm.spike.delete_waveforms(sub)
    folder.toolfolders.pop(sub.name)
    commands = [e["command"] for e in nm.command_history.buffer]
    assert commands == [
        "nm.spike.delete_waveforms(nm.folders['Demo'].toolfolders['%s'])" % sub.name,
        "nm.folders['Demo'].toolfolders.pop('%s')" % sub.name]
    assert sorted(deleted) == sorted(d.name for d in made)
    other, other_folder, other_series = _demo()
    _run(other, other_series)
    _waveforms(other)
    for command in commands:
        exec(command, {"nm": other})
    assert not _names(other_folder, "SPK_") and "SPK_" not in other_folder.dataseries
    assert sub.name not in other_folder.toolfolders


# --- Where the waveforms are saved (#654) -------------------------------------

def _demo_subfolder(command_history=False):
    """As _demo, with the default: waveforms in the run's subfolder."""
    nm, folder, series = _demo(command_history)
    nm.spike.waveforms_to = "subfolder"
    return nm, folder, series


def test_the_default_the_subfolder():
    from pyneuromatic.tools.nm_tool_spike import (
        NMToolSpikeConfig, waveform_home, waveforms_in_subfolder)
    assert NMToolSpikeConfig().waveforms_to == "subfolder"
    assert NMManager(quiet=True).spike.waveforms_to == "subfolder"
    nm, folder, series = _demo_subfolder()
    sub = _run(nm, series)
    made = _waveforms(nm)
    assert made and all(d.name.startswith("SPK_") for d in made)
    assert [d.name for d in made] == _names(sub, "SPK_")
    assert "SPK_" in sub.dataseries and not _names(folder, "SPK_")
    assert "SPK_" not in folder.dataseries
    assert waveforms_in_subfolder(sub) and waveform_home(sub) is sub
    assert waveform_data(sub) == made
    assert "Waveforms: SPK_ (in the subfolder)" in [str(n["note"]) for n in sub.notes]
    # Another run: its own subfolder, SPK_ again (no run numbers)
    other = _run(nm, series)
    _waveforms(nm)
    assert waveform_prefix(other) == "SPK_" and _names(other, "SPK_")


def test_extracting_again_replaces_its_own():
    nm, folder, series = _demo_subfolder()
    sub = _run(nm, series)
    _waveforms(nm)
    before = len(_names(sub, "SPK_"))
    nm.spike.waveforms_to = "folder"  # changed since: they stay in the subfolder
    _waveforms(nm, toolfolder=sub)
    assert len(_names(sub, "SPK_")) == before and not _names(folder, "SPK_")


def test_never_over_arrays_spike_did_not_make_in_the_subfolder():
    nm, folder, series = _demo_subfolder()
    sub = _run(nm, series)
    sub.data.new("Mine_A0", nparray=np.zeros(3))
    with pytest.raises(ValueError):
        nm.spike.waveforms_prefix(sub, "Mine_")
    assert nm.spike.waveforms_prefix(sub) == "SPK_"
    assert nm.spike.waveforms_prefix(sub, to="folder") == "SPK_"  # checked, nothing changed


def test_delete_has_nothing_in_the_folder():
    from pyneuromatic.tools.nm_tool_spike import delete_waveforms
    nm, folder, series = _demo_subfolder()
    sub = _run(nm, series)
    _waveforms(nm)
    assert delete_waveforms(sub) == []  # they go with the subfolder
    assert _names(sub, "SPK_")


def test_the_setting_recorded_and_run_again():
    nm, folder, series = _demo_subfolder(command_history=True)
    nm.command_history.clear()
    nm.spike.waveforms_to = "subfolder"
    sub = _run(nm, series)
    _waveforms(nm)
    commands = [e["command"] for e in nm.command_history.buffer]
    assert commands[0] == "nm.spike.waveforms_to = 'subfolder'"
    with pytest.raises(ValueError):
        nm.spike.waveforms_to = "elsewhere"
    other, other_folder, _series = _demo()  # the folder: the command sets it back
    for command in commands:
        exec(command, {"nm": other})
    assert _names(other_folder.toolfolders[sub.name], "SPK_") == _names(sub, "SPK_")
