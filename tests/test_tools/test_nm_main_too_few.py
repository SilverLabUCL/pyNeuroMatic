"""Main's functions combining arrays (Average, Sum, SumSqr, Min, Max,
Concatenate) refuse one array per channel: of one, a copy (#630)."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_main_op import (
    NMMainOpAverage, NMMainOpConcatenate, NMMainOpHistogram, NMMainOpInequality,
    NMMainOpMax, NMMainOpMin, NMMainOpSum, NMMainOpSumSqr)

COMBINING = (NMMainOpAverage, NMMainOpSum, NMMainOpSumSqr, NMMainOpMin, NMMainOpMax,
             NMMainOpConcatenate)


def _demo():
    """Record: channels A and B x 3 epochs of 4 points (A: 0..3 + epoch);
    Data Set0 = RecordA0, RecordA1; Set1 = RecordA1 alone."""
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=2, n_epochs=3, n_points=4)
    for channel in "AB":
        for e, data in enumerate(series.channels[channel].data):
            data.nparray = np.arange(4.0) + e
    folder.data.sets.add("Set0", ["RecordA0", "RecordA1"])
    folder.data.sets.add("Set1", ["RecordA1"])
    nm.command_history.clear()
    return nm, folder, series


def _made(folder):
    return [n for n in folder.data.keys() if not n.startswith("Record")]


def _commands(nm):
    return [e["command"] for e in nm.command_history.buffer]


CHOOSE = "choose a Data Set or an Epoch Set"


@pytest.mark.parametrize("cls", COMBINING)
@pytest.mark.parametrize("selection, advice", [
    ({"data": "RecordA1"}, CHOOSE),  # Data without a Data Set
    ({"data": "Set1"}, "add arrays to Set1, or choose another Data Set"),
    ({"channel": "A", "epochs": ["E2"]}, CHOOSE),  # a data series' one epoch
    ({"channel": "A", "epochs": "ESet"}, "add epochs to ESet, or choose another Epoch Set"),
])
def test_one_array_refused(cls, selection, advice):
    nm, folder, series = _demo()
    series.epochs.sets.add("ESet", [series.epochs["E2"]])
    nm.main.op = cls()
    nm.command_history.clear()
    source = series if "channel" in selection else folder
    title = cls.__name__.replace("NMMainOp", "")
    with pytest.raises(ValueError, match="^%s needs 2 or more arrays; the selection has 1 "
                       r"\(RecordA[12]\): %s$" % (title, advice)):
        nm.main.run_selection(source, **selection)
    assert _made(folder) == []  # nothing written
    assert _commands(nm) == []  # nor recorded
    assert cls.MIN_ARRAYS == 2


@pytest.mark.parametrize("cls", COMBINING)
def test_two_arrays_as_before(cls):
    nm, folder, series = _demo()
    nm.main.op = cls()
    nm.main.run_selection(folder, data="Set0")
    assert len(nm.main.outputs) == 1 and _made(folder) == nm.main.outputs
    assert len(_commands(nm)) == 2  # the op, then the run


def test_average_sem_of_two_not_nan():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpAverage(compute_sem=True)
    nm.main.run_selection(series, channel="A", epochs=["E0", "E1"])
    sem = folder.data["SEM_" + nm.main.outputs[0]].nparray
    assert np.all(np.isfinite(sem))


def test_each_channel_checked():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpAverage()
    with pytest.raises(ValueError, match=r"each channel has 1 \(RecordA2, RecordB2\)"):
        nm.main.run_selection(series, channel="all", epochs=["E2"])
    # One channel short: named
    targets = [{"folder": folder, "dataseries": series, "channel": series.channels[c],
                "epoch": series.epochs[e], "data": series.get_data(c, e)}
               for c, e in (("A", "E0"), ("A", "E1"), ("B", "E0"))]
    assert nm.main.too_few(targets) == (
        "Average needs 2 or more arrays; channel B has 1 (RecordB0): choose a Data "
        "Set or an Epoch Set")
    assert nm.main.too_few(targets[:2]) is None
    assert nm.main.too_few([]) is None  # nothing to say


def test_advice_for_a_group_and_all_epochs():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpAverage()
    targets = [{"dataseries": series, "data": series.get_data("A", "E0")}]
    assert nm.main.too_few(targets, run_keys={"epoch": None, "group": 1}).endswith(
        ": choose another Group or Epoch Set")
    # All of a data series' epochs, one: nothing to choose
    assert nm.main.too_few(targets, run_keys={"epoch": "all"}) == (
        "Average needs 2 or more arrays; the selection has 1 (RecordA0)")
    # An epoch's name, not a set: choose one
    assert nm.main.too_few(targets, run_keys={"epoch": "E0"}).endswith(": " + CHOOSE)


def test_run_all_refuses_too():
    nm, folder, series = _demo()
    nm.main.op = NMMainOpSum()
    target = {"folder": folder, "dataseries": None, "channel": None, "epoch": None,
              "data": folder.data["RecordA0"]}
    with pytest.raises(ValueError, match="Sum needs 2 or more arrays"):
        nm.main.run_all([target])
    assert _made(folder) == []


@pytest.mark.parametrize("op", [NMMainOpHistogram(bins=2), NMMainOpInequality(op=">", a=1.5)])
def test_others_on_one_array_as_before(op):
    nm, folder, series = _demo()
    nm.main.op = op
    assert nm.main.too_few([{"data": folder.data["RecordA1"]}]) is None
    nm.main.run_selection(folder, data="RecordA1")
    assert nm.main.outputs and _made(folder)
