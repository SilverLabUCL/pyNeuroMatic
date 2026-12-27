"""Information about one object, for the browser's second column.

A folder, data array, data series, channel, epoch or results folder is shown
as a short form (created date, sizes, scales, which sets it is in...) with
its notes, if it keeps any, to add, edit and delete (the notes editor, #505).
"""
from __future__ import annotations

import os

import numpy

from PyQt6 import QtCore, QtWidgets

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover - optional GUI dependency
    pg = None

from pyneuromatic.core.nm_channel import NMChannel
from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_dataseries import NMDataSeries
from pyneuromatic.core.nm_epoch import NMEpoch
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.core.nm_math import array_stats
from pyneuromatic.core.nm_object import NMObject
from pyneuromatic.tools.nm_tool_folder import NMToolFolder
from pyneuromatic.gui import tooltips
from pyneuromatic.gui.notes_view import NotesEditor, notes_owner
from pyneuromatic.gui.transform_dialog import MARK_COLOR, MENU_TEXT, step_text
from pyneuromatic.core.nm_group import group_name

LOCKED_COLOR = MARK_COLOR  # the app's red (as SetX and the ƒ mark)

# The objects that get an info panel (group rows keep the list instead)
INFO_TYPES = (NMFolder, NMToolFolder, NMData, NMDataSeries, NMChannel, NMEpoch)

_KIND = {
    NMFolder: "Folder",
    NMToolFolder: "Results Folder",
    NMData: "Data Array",
    NMDataSeries: "Data Series",
    NMChannel: "Channel",
    NMEpoch: "Epoch",
}


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'s' * (n != 1)}"


def _names(names, limit: int = 8) -> str:
    """e.g. "Set1, Set2" or "E0, E1, ... (12)"; "—" for none."""
    names = list(names)
    if not names:
        return "—"
    if len(names) > limit:
        return ", ".join(names[:limit]) + f", ... ({len(names)})"
    return ", ".join(names)


def _text(value) -> str:
    """A label or units, or "—" when empty."""
    return str(value) if value else "—"


def _type_text(dtype: numpy.dtype) -> str:
    """e.g. "float64 (double)", "int16 (16-bit integer)", "text"."""
    if dtype.kind in "OUS":
        return "text"
    if dtype.kind == "b":
        return "bool (true/false)"
    bits = dtype.itemsize * 8
    if dtype.kind == "f":
        precision = {32: "single", 64: "double"}.get(bits, f"{bits}-bit float")
        return f"{dtype.name} ({precision})"
    if dtype.kind == "c":
        precision = {64: "single", 128: "double"}.get(bits, f"{bits}-bit")
        return f"{dtype.name} (complex, {precision})"
    if dtype.kind in "iu":
        signed = "" if dtype.kind == "i" else "unsigned "
        return f"{dtype.name} ({bits}-bit {signed}integer)"
    return dtype.name


def _common_text(values, number: bool) -> str:
    """The value all *values* share, "(mixed)" if they differ, "—" if empty."""
    distinct = set(values)
    if len(distinct) > 1:
        return "(mixed)"
    value = distinct.pop() if distinct else None
    if number and value is not None:
        return f"{value:g}"
    return _text(value)


def _value_text(value: float, units: str) -> str:
    """e.g. "-61.2 mV"; "—" for NaN (e.g. the SD of one point)."""
    if value != value:
        return "—"
    return f"{value:g}{units}"


def _sets_of(container, name: str) -> list[str]:
    sets = getattr(container, "sets", None)
    if sets is None:
        return []
    return [set_name for set_name in sets.keys() if sets.contains(set_name, name)]


class _ElidedLabel(QtWidgets.QLabel):
    """One line, shortened in the middle ("/Users/…/fixtures") to fit its
    width, the whole text in its tooltip: a long path never wraps (a wrapped
    label in a form can lose a line), #543."""

    def __init__(self, text: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.full_text = text
        self.setToolTip(text)
        tooltips.always_show(self)  # the whole of it, with tips off too (#594)

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt)
        hint = super().minimumSizeHint()
        return QtCore.QSize(min(hint.width(), 60), hint.height())

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt)
        hint = super().sizeHint()
        return QtCore.QSize(self.fontMetrics().horizontalAdvance(self.full_text) + 4,
                            hint.height())

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt)
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(
            self.full_text, QtCore.Qt.TextElideMode.ElideMiddle, self.width()))


def _size_text(size: int) -> str:
    """e.g. "8.7 MB" (#543)."""
    value = float(size)
    for unit in ("bytes", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{size} bytes" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} bytes"


class InfoPanel(QtWidgets.QScrollArea):
    """Shows one object: a title, a form of its properties and its notes."""

    # A note was added to the object shown
    notes_changed = QtCore.pyqtSignal()
    # Edit Scales... was clicked for this data array, channel or data series
    edit_scales_requested = QtCore.pyqtSignal(object)
    # Filter & Transform... was clicked for this channel
    edit_transforms_requested = QtCore.pyqtSignal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._object: NMObject | None = None
        self._body = QtWidgets.QWidget(self)
        self.setWidget(self._body)
        layout = QtWidgets.QVBoxLayout(self._body)
        layout.setContentsMargins(8, 6, 8, 6)

        self.title_label = QtWidgets.QLabel("", self._body)
        self.title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.title_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        # Data arrays: their details, or basic statistics
        self.details_button = QtWidgets.QToolButton(self._body)
        self.details_button.setText("Details")
        self.details_button.setToolTip("Points, type, scales, data series and sets")
        self.stats_button = QtWidgets.QToolButton(self._body)
        self.stats_button.setText("Stats")
        self.stats_button.setToolTip("Mean, median, SD, SEM, RMS, min and max")
        self.plot_button = QtWidgets.QToolButton(self._body)
        self.plot_button.setText("Plot")
        self.plot_button.setToolTip("A preview of the array as stored (zoom and pan "
                                    "with the mouse; no filters or transforms)")
        self._view_group = QtWidgets.QButtonGroup(self)
        for button in (self.details_button, self.stats_button, self.plot_button):
            button.setCheckable(True)
            self._view_group.addButton(button)
        self.details_button.setChecked(True)  # kept while clicking through arrays
        self._view_group.buttonClicked.connect(lambda _button: self.show_object(self._object))
        layout.addWidget(self.title_label)
        # On its own row, so a narrow column never has to scroll sideways
        view_row = QtWidgets.QHBoxLayout()
        view_row.setSpacing(0)
        view_row.addWidget(self.details_button)
        view_row.addWidget(self.stats_button)
        view_row.addWidget(self.plot_button)
        view_row.addStretch(1)
        # Copy: every row shown, "label<tab>value" a line (e.g. into a
        # spreadsheet); a value highlighted is copied with Edit › Copy
        self.copy_button = QtWidgets.QToolButton(self._body)
        self.copy_button.setText("Copy")
        self.copy_button.setToolTip("Copy these rows: a label and its value a line, "
                                    "tab-separated (to paste into a spreadsheet)")
        self.copy_button.clicked.connect(self.copy_rows)
        view_row.addWidget(self.copy_button)
        layout.addLayout(view_row)

        self._form = QtWidgets.QFormLayout()
        self._form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        layout.addLayout(self._form)

        # Plot: the array as stored, to look at, not edit (#541): no menu,
        # no tool marks or ranges; zoom and pan with the mouse
        self.preview = None
        if pg is not None:
            self.preview = pg.PlotWidget(self._body)
            self.preview.setBackground("w")
            self.preview.setMenuEnabled(False)
            for axis in ("left", "bottom"):  # units as they are: msec, not "kmsec"
                self.preview.getAxis(axis).enableAutoSIPrefix(False)
            self.preview.setMinimumHeight(220)
            self.preview.hide()
            layout.addWidget(self.preview, stretch=1)

        # Changes go through a dialog, as in NeuroMatic (data arrays, channels)
        self.edit_scales_button = QtWidgets.QPushButton("Edit Scales...", self._body)
        self.edit_scales_button.setToolTip("Change the X start, delta, label and units, "
                                           "and the Y label and units")
        self.edit_scales_button.clicked.connect(
            lambda: self.edit_scales_requested.emit(self._object)
        )
        # A channel's filters and transforms (they don't change its arrays,
        # so also for a locked data series)
        self.transforms_button = QtWidgets.QPushButton(MENU_TEXT, self._body)
        self.transforms_button.setToolTip(
            "The channel's filters and transforms, as plotted and analysed")
        self.transforms_button.clicked.connect(
            lambda: self.edit_transforms_requested.emit(self._object)
        )
        edit_row = QtWidgets.QHBoxLayout()
        edit_row.addWidget(self.edit_scales_button)
        edit_row.addWidget(self.transforms_button)
        edit_row.addStretch(1)
        layout.addLayout(edit_row)

        # Imported metadata (folders), collapsed to one row per source folder
        self.metadata_tree = QtWidgets.QTreeWidget(self._body)
        self.metadata_tree.setHeaderLabels(["Imported Metadata", "Value"])
        self.metadata_tree.setMinimumHeight(80)
        self.metadata_tree.setMaximumHeight(160)
        layout.addWidget(self.metadata_tree)

        self.notes_view = NotesEditor(self._body)  # add, edit, delete (#505)
        self.notes_view.notes_changed.connect(self.notes_changed)
        layout.addWidget(self.notes_view)
        layout.addStretch(1)

    @property
    def shown_object(self) -> NMObject | None:
        return self._object

    @property
    def showing_stats(self) -> bool:
        """True when data arrays show statistics rather than their details."""
        return self.stats_button.isChecked()

    @property
    def showing_plot(self) -> bool:
        """True when data arrays show a preview plot (#541)."""
        return self.plot_button.isChecked()

    # --- showing an object --------------------------------------------------

    def show_object(self, obj: NMObject | None) -> None:
        self._object = obj
        while self._form.rowCount():
            self._form.removeRow(0)
        is_data = isinstance(obj, NMData)
        self.details_button.setVisible(is_data)
        self.stats_button.setVisible(is_data)
        self.plot_button.setVisible(is_data)
        if not (is_data and self.showing_plot):
            self._show_preview(None)
        if obj is None:
            self.title_label.setText("")
            self.edit_scales_button.hide()
            self.transforms_button.hide()
            self._show_metadata({})
            self._show_notes(None)
            self.copy_button.hide()
            return
        kind = next((label for cls, label in _KIND.items() if isinstance(obj, cls)), "")
        self.title_label.setText(f"{obj.name}  ·  {kind}" if kind else obj.name)
        self._add_row("Created", str(obj.parameters.get("created") or "—"))
        copy_of = obj.parameters.get("copy of")
        if copy_of:
            self._add_row("Copy of", str(copy_of))
        if isinstance(obj, NMFolder):
            self._show_folder(obj)
        elif isinstance(obj, NMToolFolder):
            self._show_tool_folder(obj)
        elif isinstance(obj, NMData):
            if self.showing_stats:
                self._show_data_stats(obj)
            elif self.showing_plot:
                self._show_preview(obj)
            else:
                self._show_data(obj)
        elif isinstance(obj, NMDataSeries):
            self._show_dataseries(obj)
        elif isinstance(obj, NMChannel):
            self._show_channel(obj)
        elif isinstance(obj, NMEpoch):
            self._show_epoch(obj)
        can_edit = (
            (is_data and not self.showing_stats and not self.showing_plot
             and self._locked_series(obj) is None)
            or (isinstance(obj, (NMChannel, NMDataSeries))
                and not (obj._parent.locked if isinstance(obj, NMChannel) else obj.locked))
        )
        self.edit_scales_button.setVisible(can_edit)
        self.transforms_button.setVisible(isinstance(obj, NMChannel))
        self._show_metadata(getattr(obj, "metadata", {}) if isinstance(obj, NMFolder) else {})
        self._show_notes(getattr(obj, "notes", None))
        self.copy_button.setVisible(self._form.rowCount() > 0)

    def row_text(self, label: str) -> str | None:
        """The value shown for *label* (e.g. "Points"), or None."""
        for row in range(self._form.rowCount()):
            label_item = self._form.itemAt(row, QtWidgets.QFormLayout.ItemRole.LabelRole)
            field_item = self._form.itemAt(row, QtWidgets.QFormLayout.ItemRole.FieldRole)
            if label_item is not None and label_item.widget().text() == label:
                field = field_item.widget()
                return getattr(field, "full_text", field.text())  # not shortened
        return None

    def rows_text(self) -> str:
        """The rows shown, "label<tab>value" a line, values in full."""
        return "\n".join(f"{label}\t{self.row_text(label)}" for label in self.row_labels())

    def copy_rows(self) -> None:
        """Copy the rows shown to the clipboard (#543)."""
        QtWidgets.QApplication.clipboard().setText(self.rows_text())

    def row_labels(self) -> list[str]:
        labels = []
        for row in range(self._form.rowCount()):
            item = self._form.itemAt(row, QtWidgets.QFormLayout.ItemRole.LabelRole)
            if item is not None:
                labels.append(item.widget().text())
        return labels

    def _add_row(self, label: str, value: str, color: str | None = None,
                 tip: str = "", elide: bool = False, always_tip: bool = False) -> None:
        if elide:  # one line, shortened to fit (e.g. a path)
            field = _ElidedLabel(value, self._body)
            field.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self._form.addRow(QtWidgets.QLabel(label, self._body), field)
            return
        field = QtWidgets.QLabel(value, self._body)
        field.setToolTip(tip)
        if always_tip:  # shown nowhere else: with tips off too (#594)
            tooltips.always_show(field)
        if color is not None:  # e.g. red: a locked data series
            field.setStyleSheet(f"color: {color};")
        # Only long values (e.g. lists of names) wrap: a wrapped label in a
        # form can lose its second line
        field.setWordWrap(len(value) > 40)
        field.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        # A label of its own: addRow(text) would take "&" as a shortcut key
        self._form.addRow(QtWidgets.QLabel(label, self._body), field)

    def _add_scale_rows(self, xscale, yscale) -> None:
        """One row each, in the Edit Scales dialog's order, so a long label
        (e.g. "time after peak") is never squeezed."""
        self._add_row("X Start", f"{xscale.start:g}")
        self._add_row("X Delta", f"{xscale.delta:g}")
        self._add_row("X Label", _text(xscale.label))
        self._add_row("X Units", _text(xscale.units))
        self._add_row("Y Label", _text(yscale.label))
        self._add_row("Y Units", _text(yscale.units))

    # --- per object type ---------------------------------------------------

    def _show_folder(self, folder: NMFolder) -> None:
        self._add_row("Data", _count(len(folder.data), "array"))
        self._add_row("Data Series", _names(folder.dataseries.keys()))
        self._add_row("Subfolders", _names(folder.toolfolders.keys()))
        self._add_row("Data Sets", _names(folder.data.sets.keys()))
        self._add_file_rows(folder.file_source)

    def _add_file_rows(self, source: dict | None) -> None:
        """The file a folder was read from (#543): its name, where it is,
        its size and date, and when it was imported."""
        if not source:
            return
        path = str(source.get("path") or "")
        self._add_row("File", str(source.get("file") or "—"), tip=path)
        if path:
            self._add_row("File Path", os.path.dirname(path) or path, elide=True)
        if source.get("size") is not None:
            self._add_row("File Size", _size_text(int(source["size"])))
        if source.get("modified"):
            self._add_row("File Date", str(source["modified"]))
        if source.get("imported"):
            self._add_row("Imported", str(source["imported"]))

    def _show_tool_folder(self, folder: NMToolFolder) -> None:
        self._add_row("Data", _count(len(folder.data), "array"))
        self._add_row("Results", _names(folder.data.keys()))
        if len(folder.dataseries):
            self._add_row("Data Series", _names(folder.dataseries.keys()))

    def _show_data(self, data: NMData) -> None:
        array = data.nparray
        if array is None:
            self._add_row("Points", "—")
        else:
            self._add_row("Points", " × ".join(str(n) for n in array.shape))
            self._add_row("Type", _type_text(array.dtype))
            real = (numpy.issubdtype(array.dtype, numpy.integer)
                    or numpy.issubdtype(array.dtype, numpy.floating))
            # No Range when every point is NaN (nanmin would warn)
            if array.size and real and not numpy.isnan(array.astype(float)).all():
                low, high = numpy.nanmin(array), numpy.nanmax(array)
                if numpy.isfinite(low) or numpy.isfinite(high):
                    self._add_row("Range", f"{low:g} to {high:g}")
        self._add_scale_rows(data.xscale, data.yscale)
        self._add_x_array_row([data])
        container = data._container
        if container is not None and hasattr(container, "dataseries_of"):
            places = []
            for series in container.dataseries_of(data.name):
                channel = next((c.name for c in series.channels.values()
                                if any(d is data for d in c.data)), None)
                epoch = next((e.name for e in series.epochs.values()
                              if any(d is data for d in e.data)), None)
                places.append(" / ".join(p for p in (series.name, channel, epoch) if p))
            # Series whose x values are this array's (why it can't be deleted)
            if hasattr(container, "xarray_series"):
                places += [f"{series.name} (x array)"
                           for series in container.xarray_series(data.name)]
            self._add_row("Data Series", _names(places))
        self._add_row("Sets", _names(_sets_of(container, data.name)))
        source = data.file_source
        if source:  # the file it was read from, and where in it (#543)
            parts = [str(source.get("file") or "—")]
            if source.get("channel") is not None:
                parts.append(f"channel {source['channel']}")
            if source.get("epoch") is not None:
                parts.append(f"epoch {source['epoch']}")
            self._add_row("Source", ", ".join(parts), tip=str(source.get("path") or ""),
                          always_tip=True)  # its whole path
        locked = self._locked_series(data)
        if locked is not None:
            self._add_row("Locked", f"Yes, with data series '{locked.name}'", LOCKED_COLOR)

    def _add_x_array_row(self, arrays) -> None:
        """"X Array": the array whose values are the x values, when they
        don't come from start and delta ("mixed" if the arrays differ), and
        why, if it no longer fits (start and delta are used meanwhile)."""
        names = {d.xarray_name or ("(x values)" if d.xarray is not None else "")
                 for d in arrays}
        if names == {""} or not names:
            return
        if len(names) > 1:
            self._add_row("X Array", "(mixed)")
            return
        problem = next((d.xarray_problem() for d in arrays if d.xarray_problem()), None)
        if problem:  # e.g. its points changed: start and delta meanwhile
            self._add_row("X Array", f"{names.pop()}: doesn't fit ({problem}); "
                          "using start and delta", LOCKED_COLOR)
        else:
            self._add_row("X Array", names.pop())

    def _show_preview(self, data: NMData | None) -> None:
        """Plot *data* as stored, with its x values and its scales' labels
        and units; None: hidden. What can't be plotted is said in a row."""
        if self.preview is None:
            if data is not None:
                self._add_row("Plot", "Needs pyqtgraph")
            return
        self.preview.clear()
        message = self._preview_problem(data) if data is not None else None
        self.preview.setVisible(data is not None and message is None)
        if data is None:
            return
        if message is not None:
            self._add_row("Plot", message)
            return
        values = data.nparray.astype(float)
        self.preview.plot(self._preview_x(data), values, pen=pg.mkPen("k", width=1))
        for axis, scale in (("bottom", data.xscale), ("left", data.yscale)):
            self.preview.setLabel(axis, scale.label or "", units=scale.units or None)
        self.preview.enableAutoRange()

    @staticmethod
    def _preview_problem(data: NMData) -> str | None:
        """Why *data* can't be plotted (e.g. text), or None."""
        array = data.nparray
        if array is None or array.size == 0:
            return "No data"
        if array.dtype.kind not in "iuf":
            kind = "text" if array.dtype.kind in "OUS" else _type_text(array.dtype).split()[0]
            return f"No plot for {kind} data"
        if array.ndim != 1:
            return f"No plot for {array.ndim}-D data"
        if numpy.isnan(array.astype(float)).all():
            return "Every point is NaN"
        return None

    @staticmethod
    def _preview_x(data: NMData) -> numpy.ndarray:
        """The x values: the x array if it fits, else from start and delta."""
        n = data.nparray.size
        xarray = data.xarray
        if xarray is not None and not data.xarray_problem() and len(xarray) == n:
            return numpy.asarray(xarray, dtype=float)
        return data.xscale.start + data.xscale.delta * numpy.arange(n)

    def _show_data_stats(self, data: NMData) -> None:
        """Basic statistics (NaNs ignored)."""
        array = data.nparray
        if array is None or array.size == 0:
            self._add_row("Stats", "No data")
            return
        if array.dtype.kind not in "iuf":
            kind = "text" if array.dtype.kind in "OUS" else _type_text(array.dtype).split()[0]
            self._add_row("Stats", f"No statistics for {kind} data")
            return
        values = array.astype(float).ravel()
        stats = array_stats(values, ignore_nans=True)
        yunits = f" {data.yscale.units}" if data.yscale.units else ""
        self._add_row("Points", f"{array.size}  (NaNs {stats['NaNs']}, INFs {stats['INFs']})")
        if stats["N"] == 0:
            self._add_row("Stats", "Every point is NaN")
            return
        with numpy.errstate(all="ignore"):
            median = float(numpy.nanmedian(values))
        for label, value in (("Mean", stats["mean"]), ("Median", median),
                             ("SD", stats["std"]), ("SEM", stats["sem"]),
                             ("RMS", stats["rms"])):
            self._add_row(label, _value_text(value, yunits))
        for label, value, find in (("Min", stats["min"], numpy.nanargmin),
                                   ("Max", stats["max"], numpy.nanargmax)):
            text = _value_text(value, yunits)
            if array.ndim == 1:  # where it is
                text += f" at {self._x_at(data, int(find(values)))}"
            self._add_row(label, text)

    @staticmethod
    def _x_at(data: NMData, index: int) -> str:
        """The x value of point *index* (from the x array, or the x scale)."""
        xarray = data.xarray
        if xarray is not None and len(xarray) > index:
            x = float(xarray[index])
        else:
            x = data.xscale.start + index * data.xscale.delta
        units = f" {data.xscale.units}" if data.xscale.units else ""
        return f"{x:g}{units}"

    @staticmethod
    def _locked_series(data: NMData):
        """The locked data series holding *data* (its scales can't change)."""
        container = data._container
        if container is None or not hasattr(container, "dataseries_of"):
            return None
        return next((ds for ds in container.dataseries_of(data.name) if ds.locked), None)

    def _show_dataseries(self, series: NMDataSeries) -> None:
        self._add_row("Channels", _names(series.channels.keys()))
        self._add_row("Epochs", str(len(series.epochs)))
        lengths = {len(d.nparray) for c in series.channels.values() for d in c.data
                   if d.nparray is not None}
        if lengths:
            low, high = min(lengths), max(lengths)
            self._add_row("Points", str(low) if low == high else f"{low} to {high}")
        self._add_x_array_row([d for c in series.channels.values() for d in c.data])
        if series.locked:
            self._add_row("Locked", "Yes", LOCKED_COLOR)
        else:
            self._add_row("Locked", "No")
        self._add_row("Filter & Transform", _names(
            name for name, channel in series.channels.items() if channel.transform_on))
        self._add_row("Epoch Sets", _names(series.epochs.sets.keys()))
        self._add_row("Groups", _names(str(n) for n in series.epochs.groups.group_numbers))

    def _show_channel(self, channel: NMChannel) -> None:
        # Its label (#413): set, or its arrays' y label
        label = channel.label
        self._add_row("Label", (label if channel.own_label or not label
                                else f"{label} (its arrays' y label)") or "—")
        self._add_row("Data", _count(len(channel.data), "array"))
        if not channel.data:
            self._add_scale_rows(channel.xscale, channel.yscale)
        else:  # what its arrays have (the channel's own scale is a template)
            arrays = channel.data
            for label, values, number in (
                ("X Start", [d.xscale.start for d in arrays], True),
                ("X Delta", [d.xscale.delta for d in arrays], True),
                ("X Label", [d.xscale.label for d in arrays], False),
                ("X Units", [d.xscale.units for d in arrays], False),
                ("Y Label", [d.yscale.label for d in arrays], False),
                ("Y Units", [d.yscale.units for d in arrays], False),
            ):
                self._add_row(label, _common_text(values, number))
        self._add_x_array_row(channel.data)
        steps = [step_text(t) for t in channel.transform if t.on]
        self._add_row("Filter & Transform", "\n".join(
            f"{i}. {s}" for i, s in enumerate(steps, 1)) if steps else "—")
        series = channel._parent
        if isinstance(series, NMDataSeries) and series.locked:
            self._add_row("Locked", f"Yes, with data series '{series.name}'", LOCKED_COLOR)

    def _show_epoch(self, epoch: NMEpoch) -> None:
        series = epoch._parent
        arrays = []
        for data in epoch.data:
            channel = None
            if isinstance(series, NMDataSeries):
                channel = next((c.name for c in series.channels.values()
                                if any(d is data for d in c.data)), None)
            arrays.append(f"{channel}: {data.name}" if channel else data.name)
        self._add_row("Data", _names(arrays))
        container = epoch._container
        self._add_row("Sets", _names(_sets_of(container, epoch.name)))
        groups = getattr(container, "groups", None)
        group = groups.get_group(epoch.name) if groups is not None else None
        self._add_row("Group", "—" if group is None else group_name(group))

    # --- metadata and notes ------------------------------------------------

    def _show_metadata(self, metadata: dict) -> None:
        self.metadata_tree.clear()
        self.metadata_tree.setVisible(bool(metadata))

        def add(parent, key, value):
            if isinstance(value, dict):
                item = QtWidgets.QTreeWidgetItem(parent, [str(key), f"({len(value)})"])
                for child_key, child_value in value.items():
                    add(item, child_key, child_value)
            else:
                QtWidgets.QTreeWidgetItem(parent, [str(key), str(value)])

        for key, value in metadata.items():
            add(self.metadata_tree, key, value)
        self.metadata_tree.collapseAll()
        self.metadata_tree.resizeColumnToContents(0)

    def _show_notes(self, notes) -> None:
        self.notes_view.setVisible(notes is not None)
        self.notes_view.set_notes(notes, notes_owner(self._object) if self._object else "")

    # The notes widgets, by their old names
    @property
    def notes_table(self) -> QtWidgets.QTableWidget:
        return self.notes_view.table

    @property
    def add_note_button(self) -> QtWidgets.QPushButton:
        return self.notes_view.add_button

    def add_note(self) -> None:
        self.notes_view.add_note()


__all__ = ["INFO_TYPES", "InfoPanel"]
