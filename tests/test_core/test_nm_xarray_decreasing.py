"""X arrays that decrease (#415): x arrays may run either way, increasing
or decreasing (e.g. depth from a surface), with repeated values; an x
range ("x 2 to 5") selects the same x values whichever way x runs, so the
same data with x reversed gives the same Stats, Baseline, dF/F and
Normalize results. Arrays that go up and down are still refused."""

import math

import numpy as np
import pytest

from pyneuromatic.core import nm_math
from pyneuromatic.core.nm_data import NMData, check_xarray, x_direction
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core.nm_transform import (NMTransformBaseline, NMTransformDFOF,
                                            NMTransformNormalize)
from pyneuromatic.gui.plot_ranges import snap
from pyneuromatic.tools.nm_stat_utilities import stat

X = np.arange(10.0)  # 0..9
Y = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0])


@pytest.fixture
def folder():
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo", select=False)
    up = folder.data.new("Up", nparray=Y.copy())
    up.set_xarray_from(folder.data.new("XUp", nparray=X.copy()))
    down = folder.data.new("Down", nparray=Y[::-1].copy())  # the same, x reversed
    down.set_xarray_from(folder.data.new("XDown", nparray=X[::-1].copy()))
    return folder


def test_direction():
    assert x_direction([0, 1, 1, 2]) == 1  # repeats: one way
    assert x_direction([5, 3, 3, 0]) == -1
    assert x_direction([0, 2, 1]) == 0
    assert x_direction([4.0]) == 1 and x_direction([2, 2]) == 1


def test_check_accepts_either_way_and_repeats(folder):
    data = folder.data["Up"]
    for values in (X[::-1], np.array([0, 1, 1, 2, 3, 3, 3, 4, 5, 6.0]), X[::-1] * 0.5):
        assert check_xarray(NMData(name="x", nparray=values), data) is not None
    with pytest.raises(ValueError, match=r"'Ramp' goes up and down; x arrays must run in "
                                         r"one direction \(increasing or decreasing\)"):
        check_xarray(NMData(name="Ramp", nparray=np.r_[0:5.0, 5:0:-1.0]), data)


def test_get_xindex_mirrors(folder):
    up, down = folder.data["Up"], folder.data["Down"]
    for x in (0.0, 2.0, 2.5, 9.0):
        i = up.get_xindex(x)
        assert down.get_xindex(x) == 9 - i  # the same x value
    assert down.get_xindex(-math.inf) == 9 and down.get_xindex(math.inf) == 0
    assert up.get_xindex(20.0) is None and down.get_xindex(20.0) is None


@pytest.mark.parametrize("name", ["max", "min", "mean", "std", "sum", "median", "slope"])
def test_stats_the_same_reversed(folder, name):
    up = stat(folder.data["Up"], {"name": name}, xbgn=2.0, xend=6.0)
    down = stat(folder.data["Down"], {"name": name}, xbgn=2.0, xend=6.0)
    assert "error" not in up and "error" not in down
    assert down["s"] == pytest.approx(up["s"])
    if name in ("max", "min"):
        assert down["x"] == up["x"]  # at the same x


def test_window_slice_by_x_value(folder):
    down = folder.data["Down"]
    sl = nm_math.xscale_window_to_slice(down.nparray, down.x_window_dict(), 2.0, 5.0)
    assert sorted(down.xarray[sl]) == [2.0, 3.0, 4.0, 5.0]
    assert nm_math.xscale_window_to_slice(down.nparray, down.x_window_dict(), 20, 30) \
        == slice(0, 0)


@pytest.mark.parametrize("transform", [
    NMTransformBaseline(xbgn=2.0, xend=5.0),
    NMTransformDFOF(xbgn=2.0, xend=5.0),
    NMTransformNormalize(min_xbgn=0.0, min_xend=3.0, max_xbgn=4.0, max_xend=6.0),
])
def test_transforms_the_same_reversed(folder, transform):
    """By x value (the x array), not by position: x reversed, the same
    result reversed."""
    series = folder.new_dataseries("Rec", n_channels=1, n_epochs=1, n_points=10)
    channel = series.channels["A"]
    channel.transform = [transform]
    up = channel.transformed(folder.data["Up"]).nparray
    down = channel.transformed(folder.data["Down"]).nparray
    assert np.allclose(down[::-1], up)
    if isinstance(transform, NMTransformBaseline):  # x 2 to 5: 4, 1, 5, 9
        assert np.allclose(up, Y - np.mean([4.0, 1.0, 5.0, 9.0]))


def test_level_crossings_decreasing():
    y = np.array([0.0, 0.0, 1.0, 2.0, 3.0])
    x = np.array([10.0, 8.0, 6.0, 4.0, 2.0])
    _i, xs = nm_math.find_level_crossings(y, 1.5, xarray=x, xbgn=2.0, xend=10.0)
    assert list(np.round(xs, 6)) == [5.0]  # between 6 (y 1) and 4 (y 2)
    _i, xs = nm_math.find_level_crossings(y, 1.5, xarray=x, xbgn=7.0, xend=10.0)
    assert len(xs) == 0  # outside the window


def test_snap_either_way():
    assert snap(np.array([0.0, 1.0, 2.0]), 1.4) == 1.0
    assert snap(np.array([2.0, 1.0, 0.0]), 1.6) == 2.0
