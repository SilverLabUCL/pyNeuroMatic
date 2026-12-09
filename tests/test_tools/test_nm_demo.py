"""Demo data (#598): an IAF granule cell (A, with spikes) driven by AMPA
conductances (B)."""

import numpy as np
import pytest

from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_demo import (
    demo_rates,
    simulated_ampa,
    simulated_iaf,
)


def _spikes(v):
    """Spikes in membrane potential *v* (each one point at the IAF's peak)."""
    return int(np.sum(v > 0.0))


@pytest.fixture
def demo():
    nm = NMManager(quiet=True, command_history=True)
    return nm, nm.folders.new_demo()


def test_the_folder(demo):
    _nm, folder = demo
    assert folder.name == "Demo"
    assert list(folder.dataseries.keys()) == ["Record"]
    series = folder.dataseries["Record"]
    assert list(series.channels.keys()) == ["A", "B"]
    assert list(series.epochs.keys()) == ["E%d" % i for i in range(10)]
    assert len(folder.data) == 20 and not series.locked  # free to change
    for name, label, units in (("RecordA9", "Membrane potential", "mV"),  # spikes first
                               ("RecordB0", "AMPA conductance", "nS")):
        data = folder.data[name]
        assert len(data.nparray) == 4000  # 200 ms
        assert (data.xscale.start, data.xscale.delta) == (0.0, 0.05)
        assert (data.xscale.label, data.xscale.units) == ("Time", "ms")
        assert (data.yscale.label, data.yscale.units) == (label, units)
    assert "integrate-and-fire" in folder.notes[0]["note"]


def test_a_is_driven_by_b(demo):
    """A rests near the leak's -80 mV, depolarises with B's events and
    fires; the input rate rises across the epochs, and so does firing."""
    _nm, folder = demo
    assert list(demo_rates()) == pytest.approx(np.linspace(100, 250, 10))
    a, b = folder.data["RecordA0"].nparray, folder.data["RecordB0"].nparray
    assert a[0] == pytest.approx(-80.0, abs=2.0)  # rest, plus noise
    assert 0.5 < np.percentile(b, 99.9) < 5  # nS: events of about 1 nS
    spikes = [_spikes(folder.data["RecordA%d" % i].nparray) for i in range(10)]
    assert all(n >= 1 for n in spikes)  # every epoch has spikes to detect
    assert sum(spikes[5:]) > sum(spikes[:5])  # more at higher input rates
    # Recording noise on A (about 0.3 mV): the quiet start isn't flat
    quiet = a[:80]  # the first 4 ms: before any event
    assert 0.1 < np.std(quiet) < 0.6


def test_the_command_and_replay(demo):
    nm, folder = demo
    assert nm.command_history.buffer[-1]["command"] == "nm.folders.new_demo()"
    nm.folders.new_demo(name="Mine", n_epochs=2, seed=3)
    assert nm.command_history.buffer[-1]["command"] == (
        "nm.folders.new_demo(name='Mine', n_epochs=2, seed=3)")
    assert len(nm.folders["Mine"].data) == 4
    other = NMManager(quiet=True)
    exec("nm.folders.new_demo()", {"nm": other})  # the same seed: the same data
    copy = other.folders["Demo"]
    assert all(np.array_equal(copy.data[k].nparray, folder.data[k].nparray)
               for k in folder.data.keys())


def test_again_makes_another_folder(demo):
    nm, folder = demo
    again = nm.folders.new_demo(seed=1)
    assert again.name == "Demo_1" and folder.name == "Demo"
    assert not np.array_equal(again.data["RecordA0"].nparray,
                              folder.data["RecordA0"].nparray)  # another seed


@pytest.mark.parametrize("bad", [{"n_epochs": 0}, {"n_epochs": 2.5}, {"seed": -1},
                                 {"seed": True}])
def test_bad_arguments_leave_nothing(bad):
    nm = NMManager(quiet=True)
    with pytest.raises(ValueError):
        nm.folders.new_demo(**bad)
    assert len(nm.folders) == 0


def test_simulated_ampa():
    x, g = simulated_ampa(seed=1)
    assert len(x) == len(g) == 4000 and x[1] - x[0] == pytest.approx(0.05)
    assert np.std(g[x < 5]) == pytest.approx(0.015, rel=0.5)  # noise before the first
    assert 0.2 < g.max() < 3  # events of about 0.5 nS (peaks can sum)
    assert np.array_equal(g, simulated_ampa(seed=1)[1])  # a seed: the same
    _x, bigger = simulated_ampa(seed=1, peak=1.0)
    assert bigger.max() > g.max()


def test_simulated_iaf():
    rest = simulated_iaf(np.zeros(2000), noise=0.0)
    assert np.allclose(rest, -80.0)  # no input: rest at the leak's reversal
    driven = simulated_iaf(np.full(2000, 5.0), noise=0.0)  # 5 nS: well above leak
    assert _spikes(driven) > 5
    negative = simulated_iaf(np.full(2000, -1.0), noise=0.0)  # taken as 0
    assert np.allclose(negative, -80.0)
