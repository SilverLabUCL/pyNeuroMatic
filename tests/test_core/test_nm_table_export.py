"""Tables written to a file (#610): export_table on a folder (the Data
table's arrays) and a tool subfolder (a tool's tables), as CSV or
tab-separated text; a command."""

import csv
import math

import numpy as np
import pytest

import pyneuromatic.core.nm_command_history as nmch
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core.nm_table_export import table_format_of, value_text
from pyneuromatic.core.nm_transform import NMTransformInvert


@pytest.fixture
def folder():
    nm = NMManager(quiet=True, command_history=True)
    folder = nm.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=4)
    for i, data in enumerate(series.channels["A"].data):
        data.nparray = np.array([1.5, np.nan, np.inf, -2.0]) + i
        data.xscale.delta, data.xscale.units = 0.5, "ms"
    return folder


def _read(path, delimiter=","):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.reader(file, delimiter=delimiter))


def _command():
    return nmch.get_command_history().buffer[-1]["command"]


def test_value_text():
    assert value_text(0.1) == "0.1" and value_text(np.float32(0.1)) == "0.1"
    assert value_text(1 / 3) == repr(1 / 3)  # full precision
    assert value_text(math.nan) == "NaN"
    assert (value_text(math.inf), value_text(-np.inf)) == ("inf", "-inf")
    assert value_text(np.int64(7)) == "7" and value_text(None) == ""
    assert value_text("RecordA0") == "RecordA0"


def test_format_by_suffix():
    assert table_format_of("t.csv") == "csv"
    assert table_format_of("t.TSV") == table_format_of("t.txt") == "tsv"
    assert table_format_of("t.dat") == "csv"
    assert table_format_of("t.csv", "tsv") == "tsv"
    with pytest.raises(ValueError):
        table_format_of("t.csv", "xlsx")


def test_a_folders_arrays_as_csv(folder, tmp_path):
    path = tmp_path / "Record.csv"
    assert folder.export_table(str(path), ["RecordA0", "RecordA1"]) == (2, 4)
    assert _read(path) == [["x (ms)", "RecordA0", "RecordA1"],
                           ["0.0", "1.5", "2.5"],
                           ["0.5", "NaN", "NaN"],
                           ["1.0", "inf", "inf"],
                           ["1.5", "-2.0", "-1.0"]]
    assert _command() == (f"nm.folders['Demo'].export_table({str(path)!r}, "
                          "['RecordA0', 'RecordA1'])")
    # numpy reads it back, NaN and inf too
    back = np.genfromtxt(path, delimiter=",", skip_header=1)
    assert np.array_equal(back[:, 1], folder.data["RecordA0"].nparray, equal_nan=True)


def test_tab_separated(folder, tmp_path):
    path = tmp_path / "Record.txt"
    folder.export_table(str(path), ["RecordA0"], rows=None)
    assert path.read_text().splitlines() == ["RecordA0", "1.5", "NaN", "inf", "-2.0"]
    assert _command().endswith("['RecordA0'], rows=None)")


def test_transformed(folder, tmp_path):
    """The Data table's Show Transformed: the channel's values."""
    folder.dataseries["Record"].channels["A"].transform = [NMTransformInvert()]
    path = tmp_path / "t.csv"
    folder.export_table(str(path), ["RecordA0"], transform=("Record", "A"))
    assert [r[1] for r in _read(path)[1:]] == ["-1.5", "NaN", "-inf", "2.0"]
    assert "transform=('Record', 'A')" in _command()
    with pytest.raises(ValueError):
        folder.export_table(str(path), ["RecordA0"], transform=("Record", "B"))


def test_ragged_columns(folder, tmp_path):
    folder.data.new("Short", nparray=np.array([9.0]))
    path = tmp_path / "t.csv"
    folder.export_table(str(path), ["RecordA0", "Short"])
    assert _read(path)[2] == ["0.5", "NaN", ""]  # past its end: empty


def test_a_tool_subfolder_with_row_names(folder, tmp_path):
    """Rows named by an array: data paths as names; a blank (an epoch not
    analysed) as its epoch, E1; a value with a comma or quote quoted."""
    tf = folder.toolfolders.new("Stats_0")
    tf.data.new("ST_data_names", nparray=np.array(["nm.Demo.RecordA0", "", 'Odd, "one"'],
                                                  dtype=object))
    tf.data.new("ST_epoch_num", nparray=np.array([0.0, 1.0, 2.0]))
    tf.data.new("ST_w0_max_y", nparray=np.array([-50.0, np.nan, -45.25]))
    path = tmp_path / "stats.csv"
    assert tf.export_table(str(path), ["ST_w0_max_y"], rows="ST_data_names") == (1, 3)
    text = path.read_text()
    assert '"Odd, ""one"""' in text  # quoted as CSV
    assert _read(path) == [["ST_data_names", "ST_w0_max_y"],
                           ["RecordA0", "-50.0"], ["E1", "NaN"], ['Odd, "one"', "-45.25"]]
    assert _command() == (f"nm.folders['Demo'].toolfolders['Stats_0'].export_table("
                          f"{str(path)!r}, ['ST_w0_max_y'], rows='ST_data_names')")


def test_a_histogram_by_its_edges(folder, tmp_path):
    tf = folder.toolfolders.new("Stats_0")
    tf.data.new("H_x", nparray=np.array([2.0, 5.0]))
    tf.data.new("H_x_edges", nparray=np.array([0.0, 1.0, 3.0]))
    path = tmp_path / "h.csv"
    tf.export_table(str(path), ["H_x"], rows="H_x_edges")
    assert _read(path) == [["H_x_edges", "H_x"], ["0.0", "2.0"], ["1.0", "5.0"]]


def test_a_subfolders_arrays_in_its_folder(folder, tmp_path):
    """E.g. Spike's waveforms, in the folder (#617)."""
    tf = folder.toolfolders.new("Spike_0")
    path = tmp_path / "w.csv"
    tf.export_table(str(path), ["RecordA1"], rows="x")
    assert _read(path)[1] == ["0.0", "2.5"]


def test_errors(folder, tmp_path):
    path = tmp_path / "t.csv"
    with pytest.raises(ValueError):
        folder.export_table(str(path), ["Nope"])
    with pytest.raises(ValueError):
        folder.export_table(str(path), [])
    with pytest.raises(ValueError):
        folder.export_table(str(path), ["RecordA0"], rows="Nope")
