"""The Table's ⋯ › Export… (#610): the whole table shown, to a CSV or
tab-separated file, a command; for the Data table (Show Transformed: as
shown) and a tool's tables (the results, rows named)."""

import csv

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

import pyneuromatic.core.nm_command_history as nmch  # noqa: E402
from pyneuromatic.core.nm_manager import NMManager  # noqa: E402
from pyneuromatic.core.nm_transform import NMTransformInvert  # noqa: E402
from pyneuromatic.gui.app_window import NMAppWindow  # noqa: E402
from pyneuromatic.gui.context_views import TablePanel  # noqa: E402
from tests.test_gui.test_results_view import _stats_window  # noqa: E402

pytestmark = pytest.mark.gui


def _window(qtbot, values):
    """Series Record: channel A, an epoch per *values* (x in 1 ms steps)."""
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("Demo", select=False)
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=len(values),
                                   n_points=len(values[0]))
    for data, y in zip(series.channels["A"].data, values):
        data.nparray = np.asarray(y, dtype=float)
        data.xscale.units = "ms"
    manager.select_keys = {"folder": folder.name, "dataseries": series.name,
                           "channel": "A", "epoch": "E0"}
    window = NMAppWindow(manager)
    qtbot.addWidget(window)
    window.selection_model.update(epoch_set="All")
    window.manager, window.folder, window.series = manager, folder, series
    return window


def _export(panel, path, monkeypatch):
    asked = []
    monkeypatch.setattr(panel, "_ask_export_path",
                        lambda suggested: asked.append(suggested) or str(path))
    assert panel.export() == str(path)
    return asked[0]


def _read(path, delimiter=","):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.reader(file, delimiter=delimiter))


def test_the_data_table(qtbot, tmp_path, monkeypatch):
    app = _window(qtbot, [[1.0, np.nan, 3.25], [4.0, 5.0, np.inf]])
    panel = app.table_panel
    panel.channel_table.view.selectColumn(1)  # a selection: still the whole table
    path = tmp_path / "Record.csv"
    _export(panel, path, monkeypatch)
    assert _read(path) == [["x (ms)", "RecordA0", "RecordA1"], ["0.0", "1.0", "4.0"],
                           ["1.0", "NaN", "5.0"], ["2.0", "3.25", "inf"]]
    assert panel.status_label.text() == "Exported 2 columns × 3 rows to Record.csv"
    assert panel.status_label.toolTip() == str(path)
    command = nmch.get_command_history().buffer[-1]["command"]
    assert command == (f"nm.folders['Demo'].export_table({str(path)!r}, "
                       "['RecordA0', 'RecordA1'])")


def test_the_data_table_transformed_as_tab_separated(qtbot, tmp_path, monkeypatch):
    app = _window(qtbot, [[1.0, 2.0], [3.0, 4.0]])
    app.series.channels["A"].transform = [NMTransformInvert()]
    panel = app.table_panel
    panel.transformed_action.setChecked(True)
    path = tmp_path / "Record.tsv"
    _export(panel, path, monkeypatch)
    assert _read(path, "\t")[1] == ["0.0", "-1.0", "-3.0"]  # as shown


def test_stats2(qtbot, tmp_path, monkeypatch):
    """The results (a row per epoch, named), not the summary."""
    _manager, _folder, window = _stats_window(qtbot)
    window.tool_tabs["Stats"].run_button.click()
    panel = window.table_panel
    panel.show_tool("Stats")
    tables = window.tool_tabs["Stats"].stats2.tables
    path = tmp_path / "stats.csv"
    suggested = _export(panel, path, monkeypatch)
    assert suggested.endswith(f"{tables.toolfolder.name}_w0.csv")  # from the title
    rows = _read(path)
    assert rows[0] == ["ST_data_names"] + tables.columns
    assert [r[0] for r in rows[1:]] == ["RecordA0", "RecordA1", "RecordA2", "RecordA3"]
    max_y = tables.toolfolder.data["ST_w0_max_y"].nparray
    column = rows[0].index("ST_w0_max_y")
    assert [float(r[column]) for r in rows[1:]] == list(max_y)  # full precision


def test_spike2(qtbot, tmp_path, monkeypatch):
    app = _window(qtbot, [[0, 0, 1, 1, 0, 0, 1, 1, 0], [0, 1, 1, 0, 0, 0, 0, 0, 0]])
    tool = app.manager.spike
    tool.ylevel = 0.5
    tool.run_selection(app.series, channel="A", epochs="all")
    spike2 = app.tool_tabs["Spike"].spike2
    spike2.show_toolfolder(tool.toolfolder)
    spike2.select_array("SP_count")
    app.tool_rail.select_tool("Spike")  # its tables listed in the Table panel
    app.table_panel.show_tool("Spike")
    path = tmp_path / "spike.txt"
    _export(app.table_panel, path, monkeypatch)
    rows = _read(path, "\t")
    assert rows[0][0] == "SP_data_names" and "SP_count" in rows[0]
    column = rows[0].index("SP_count")
    assert [(r[0], r[column]) for r in rows[1:]] == [("RecordA0", "2.0"), ("RecordA1", "1.0")]


def test_fit2(qtbot, tmp_path, monkeypatch):
    x = np.arange(100) * 0.25
    app = _window(qtbot, [10 * np.exp(-x / 5) - 70, 12 * np.exp(-x / 5) - 70])
    app.tool_rail.select_tool("Fit")  # its tables listed in the Table panel
    tab = app.tool_tabs["Fit"]
    tab.function_combo.setCurrentIndex(tab.function_combo.findData("exp"))
    tab.run_button.click()
    assert tab.status_label.text() == "Complete"
    fit2 = tab.fit2
    fit2.select_array(next(n for n in fit2._array_names() if n.startswith("FT_")))
    app.table_panel.show_tool("Fit")
    path = tmp_path / "fit.csv"
    _export(app.table_panel, path, monkeypatch)
    rows = _read(path)
    assert rows[0][0] == "FT_data_names"
    assert [r[0] for r in rows[1:]] == ["RecordA0", "RecordA1"]
    assert all(name.startswith("FT_") for name in rows[0][1:])
    # Its curves' table: rows by their x
    fit2.select_array(next(n for n in fit2._array_names() if n.startswith("Fit")))
    _export(app.table_panel, path, monkeypatch)
    assert _read(path)[0][0] == "x (ms)"


def test_cancel(qtbot, tmp_path, monkeypatch):
    app = _window(qtbot, [[1.0, 2.0]])
    panel = app.table_panel
    shown = []
    monkeypatch.setattr(panel, "_show_message", lambda *a: shown.append(a))
    monkeypatch.setattr(panel, "_ask_export_path", lambda suggested: "")
    before = len(nmch.get_command_history().buffer)
    assert panel.export() is None
    assert shown == [] and panel.status_label.text() == ""
    assert len(nmch.get_command_history().buffer) == before
    assert list(tmp_path.iterdir()) == []


def test_a_file_that_cant_be_written(qtbot, tmp_path, monkeypatch):
    app = _window(qtbot, [[1.0, 2.0]])
    panel = app.table_panel
    shown = []
    monkeypatch.setattr(panel, "_show_message", lambda *a: shown.append(a))
    monkeypatch.setattr(panel, "_ask_export_path",
                        lambda suggested: str(tmp_path / "missing" / "t.csv"))
    assert panel.export() is None
    assert shown and shown[0][1].startswith("Not exported:")


@pytest.mark.parametrize("title, name", [
    ("Fit_Exp_Record_A_All_0  FT_Tau", "Fit_Exp_Record_A_All_0_FT_Tau"),
    ("Stats_0  H_ST_w0_max_y (a row per bin)", "Stats_0_H_ST_w0_max_y"),
    ("Record  channel A: 3 epochs", "Record_channel_A"),
    ("", "table"),
])
def test_the_file_name_from_the_title(title, name):
    assert TablePanel.export_file_name(title) == name
