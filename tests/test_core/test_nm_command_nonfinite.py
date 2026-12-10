"""NaN and inf in recorded commands (#607): written float('nan'),
float('inf'), float('-inf'), so a command runs again; notes keep nan."""

import math

import numpy as np
import pytest

from pyneuromatic.core.nm_command_history import runnable_numbers
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_main_op import (
    NMMainOpHistogram,
    NMMainOpInsertPoints,
    NMMainOpRedimension,
    NMMainOpReplaceValues,
)


@pytest.mark.parametrize("command, runnable", [
    ("NMMainOpReplaceValues(old_value=nan, new_value=-inf)",
     "NMMainOpReplaceValues(old_value=float('nan'), new_value=float('-inf'))"),
    ("NMMainOpHistogram(bins=10, xbgn=-inf, xend=inf)",
     "NMMainOpHistogram(bins=10, xbgn=float('-inf'), xend=float('inf'))"),
    ("f([inf, -inf], {'a': nan}, x=(-inf, inf))",
     "f([float('inf'), float('-inf')], {'a': float('nan')}, "
     "x=(float('-inf'), float('inf')))"),
    ("y = a - inf", "y = a - float('inf')"),  # a minus, not a sign
])
def test_bare_nan_and_inf_are_written_as_float(command, runnable):
    assert runnable_numbers(command) == runnable


@pytest.mark.parametrize("command", [
    "nm.folders['nan'].data['inf']",  # in quotes
    "f(numpy.nan, math.inf)",  # attributes
    "f(fill=float('nan'))",  # already runnable
    "f(information=1, nancy=2)",  # other names
    "f(",  # not Python: left as it is
])
def test_other_text_is_left_as_it_is(command):
    assert runnable_numbers(command) == command


def _record(n_points=4):
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_epochs=2, n_points=n_points, fill=1.0)
    return nm, folder, series


def _again(nm):
    """The recorded commands, run on a fresh manager."""
    other = NMManager(quiet=True)
    names = {"nm": other, "NMMainOpReplaceValues": NMMainOpReplaceValues,
             "NMMainOpInsertPoints": NMMainOpInsertPoints,
             "NMMainOpRedimension": NMMainOpRedimension,
             "NMMainOpHistogram": NMMainOpHistogram}
    for entry in nm.command_history.buffer:
        if entry["command"].startswith("nm."):
            exec(entry["command"], names)
    return other.folders["Demo"].dataseries["Record"]


@pytest.mark.parametrize("op, written, expected", [
    (NMMainOpReplaceValues(old_value=1.0, new_value=math.nan),
     "NMMainOpReplaceValues(old_value=1.0, new_value=float('nan'))", [math.nan] * 4),
    (NMMainOpReplaceValues(old_value=1.0, new_value=-math.inf),
     "NMMainOpReplaceValues(old_value=1.0, new_value=float('-inf'))", [-math.inf] * 4),
    (NMMainOpInsertPoints(index=1, n_points=2, fill=math.nan),
     "NMMainOpInsertPoints(index=1, n_points=2, fill=float('nan'))",
     [1, math.nan, math.nan, 1, 1, 1]),
    (NMMainOpRedimension(n_points=6, fill=math.nan),
     "NMMainOpRedimension(n_points=6, fill=float('nan'))", [1, 1, 1, 1, math.nan, math.nan]),
])
def test_operations_record_commands_that_run_again(op, written, expected):
    nm, _folder, series = _record()
    nm.main.op = op
    nm.main.run_selection(series, channel="A", epochs="all")
    commands = [e["command"] for e in nm.command_history.buffer]
    assert "nm.main.op = " + written in commands
    for result in (series, _again(nm)):  # the same arrays, run again
        for epoch in ("E0", "E1"):
            assert np.array_equal(result.get_data("A", epoch).nparray, expected,
                                  equal_nan=True)


def test_replace_nan_with_nan_runs_again():
    nm, _folder, series = _record()
    series.get_data("A", "E0").nparray[1] = math.nan
    nm.main.op = NMMainOpReplaceValues(old_value=math.nan, new_value=5.0)
    nm.main.run_selection(series, channel="A", epochs="all")
    assert "old_value=float('nan')" in nm.command_history.buffer[-2]["command"]
    assert series.get_data("A", "E0").nparray[1] == 5.0


def test_notes_keep_nan():
    """Notes are for reading: nan, as before."""
    nm, _folder, series = _record()
    nm.main.op = NMMainOpReplaceValues(old_value=1.0, new_value=math.nan)
    nm.main.run_selection(series, channel="A", epochs="all")
    note = series.get_data("A", "E0").notes[-1]["note"]
    assert "new_value=nan" in note and "float(" not in note


def test_an_x_range_of_all_runs_again():
    """E.g. Histogram's x range, -inf to inf by default."""
    nm, _folder, series = _record()
    nm.main.op = NMMainOpHistogram()
    command = nm.command_history.buffer[-1]["command"]
    assert "xbgn=float('-inf'), xend=float('inf')" in command
    exec(command, {"nm": NMManager(quiet=True), "NMMainOpHistogram": NMMainOpHistogram})
