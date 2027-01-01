"""The Plot Settings... dialog (#467): a channel's (or the Data plot's, or a
tool plot's) settings in one place: its current and overlay trace style and
its X and Y ranges. Each row is its own, or ticked "Default" ("Auto" for a
range): Settings › Plot's value (a tool plot's: its own look), shown greyed."""
from __future__ import annotations

import math
from typing import Callable

from PyQt6 import QtGui, QtWidgets

from pyneuromatic.core.nm_channel import PLOT_RANGE_KEYS, PLOT_STYLE_KEYS
from pyneuromatic.core.nm_settings import TRACE_LINES, TRACE_SYMBOLS, NMSettings
from pyneuromatic.gui.settings_dialog import LINE_LABELS

DEFAULTS_NAME = "Settings › Plot"  # where the defaults come from (a tool plot's: its own look)
SYMBOL_LABELS = {name: name.capitalize() for name in TRACE_SYMBOLS}

# (group title, [(key, row label)]) as Settings › Plot's page
STYLE_GROUPS = (
    ("Current trace", [("plot_trace_color", "Colour"), ("plot_trace_width", "Line width"),
                       ("plot_trace_line", "Line"), ("plot_trace_symbol", "Symbol"),
                       ("plot_trace_symbol_size", "Symbol size")]),
    ("Overlay traces", [("plot_overlay_color", "Colour"),
                        ("plot_overlay_width", "Line width")]),
)


def _swatch(button: QtWidgets.QPushButton, color: str) -> None:
    pixmap = QtGui.QPixmap(28, 14)
    pixmap.fill(QtGui.QColor(color))
    button.setIcon(QtGui.QIcon(pixmap))
    button.setIconSize(pixmap.size())
    button.setText(color)


class PlotSettingsDialog(QtWidgets.QDialog):
    """Plot settings for *owner* (e.g. "Channel A Vm", or "Data").

    *defaults*: Settings › Plot's trace style; *overrides*: the owner's own
    settings (style keys and "plot_xrange"/"plot_yrange"); *shown*: the
    ranges on the axes now ((x0, x1), (y0, y1)), filling an auto range's
    fields. *open_defaults*, if given: opens Settings › Plot and returns its
    trace style after (the greyed defaults shown again).

    A tool plot's (#467): *defaults_name*, where its defaults come from (e.g.
    "Stats2 plot's own look"); *overlay_title*, what its overlay style draws;
    *style_shown* False: its ranges alone (no trace style to set)."""

    def __init__(self, owner: str, defaults: dict, overrides: dict, shown,
                 open_defaults: Callable[[], dict] | None = None,
                 parent: QtWidgets.QWidget | None = None,
                 defaults_name: str = DEFAULTS_NAME,
                 overlay_title: str = "Overlay traces",
                 style_shown: bool = True) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plot Settings")
        self._defaults = dict(defaults)
        self._values = {k: overrides.get(k, self._defaults.get(k)) for k in PLOT_STYLE_KEYS}
        self._open_defaults = open_defaults
        self.controls: dict[str, QtWidgets.QWidget] = {}
        self.default_boxes: dict[str, QtWidgets.QCheckBox] = {}
        self.range_edits: dict[str, tuple] = {}
        layout = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel(owner, self)
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        if style_shown:  # its ranges alone: no defaults to say where from
            layout.addWidget(QtWidgets.QLabel(
                "Set defaults via Settings › Plot" if defaults_name == DEFAULTS_NAME
                else f"Default: {defaults_name}", self))

        schema = NMSettings._schema
        self._style_keys = PLOT_STYLE_KEYS if style_shown else ()
        groups = STYLE_GROUPS if style_shown else ()
        for group_title, rows in groups:
            if group_title == STYLE_GROUPS[1][0]:
                group_title = overlay_title
            box = QtWidgets.QGroupBox(group_title, self)
            form = QtWidgets.QFormLayout(box)
            for key, label in rows:
                control = self._control(key, schema[key], box)
                default = QtWidgets.QCheckBox("Default", box)
                default.setToolTip(defaults_name)
                default.setChecked(key not in overrides)
                default.toggled.connect(lambda _on, k=key: self._show(k))
                row = QtWidgets.QHBoxLayout()
                row.addWidget(control, stretch=1)
                row.addSpacing(16)
                row.addWidget(default)
                form.addRow(label, row)
                self.controls[key], self.default_boxes[key] = control, default
                self._show(key)
            layout.addWidget(box)

        axes = QtWidgets.QGroupBox("Axes", self)
        form = QtWidgets.QFormLayout(axes)
        for key, axis, shown_range in zip(PLOT_RANGE_KEYS, "XY", shown):
            kept = overrides.get(key)
            values = kept if kept is not None else shown_range
            low, high = QtWidgets.QLineEdit(axes), QtWidgets.QLineEdit(axes)
            low.setText(f"{values[0]:.6g}")
            high.setText(f"{values[1]:.6g}")
            auto = QtWidgets.QCheckBox("Auto", axes)
            auto.setToolTip("Total data range")
            auto.setChecked(kept is None)
            row = QtWidgets.QHBoxLayout()
            for text, edit in (("Min", low), ("Max", high)):
                row.addWidget(QtWidgets.QLabel(text, axes))
                row.addWidget(edit)
            row.addSpacing(16)
            row.addWidget(auto)

            def enable(on, low=low, high=high):
                low.setEnabled(not on)
                high.setEnabled(not on)

            auto.toggled.connect(enable)
            enable(auto.isChecked())
            form.addRow(axis, row)
            self.range_edits[key] = (low, high)
            self.default_boxes[key] = auto
        layout.addWidget(axes)

        self.error_label = QtWidgets.QLabel("", self)
        self.error_label.setStyleSheet("color: #b91c1c;")
        self.error_label.hide()
        layout.addWidget(self.error_label)

        buttons_row = QtWidgets.QHBoxLayout()
        self.all_defaults_button = QtWidgets.QPushButton("Use All Defaults", self)
        self.all_defaults_button.setAutoDefault(False)
        self.all_defaults_button.setToolTip(
            f"Use defaults ({defaults_name}) and auto ranges" if style_shown
            else "Auto ranges")
        self.all_defaults_button.clicked.connect(self.use_all_defaults)
        buttons_row.addWidget(self.all_defaults_button)
        self.defaults_button = None
        if open_defaults is not None:
            self.defaults_button = QtWidgets.QPushButton("Settings › Plot...", self)
            self.defaults_button.setAutoDefault(False)
            self.defaults_button.setToolTip("Change default plot settings")
            self.defaults_button.clicked.connect(self.edit_defaults)
            buttons_row.addWidget(self.defaults_button)
        buttons_row.addStretch(1)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons_row.addWidget(buttons)
        layout.addLayout(buttons_row)

    # --- the controls ----------------------------------------------------------

    def _control(self, key: str, spec: dict, parent) -> QtWidgets.QWidget:
        if key.endswith("_color"):
            button = QtWidgets.QPushButton(parent)
            button.setAutoDefault(False)
            button.setToolTip("Choose a colour")
            button.clicked.connect(lambda: self._pick_color(key))
            return button
        if "choices" in spec:
            box = QtWidgets.QComboBox(parent)
            labels = LINE_LABELS if key == "plot_trace_line" else SYMBOL_LABELS
            for name in (TRACE_LINES if key == "plot_trace_line" else TRACE_SYMBOLS):
                box.addItem(labels[name], name)
            box.currentIndexChanged.connect(
                lambda _i: self._values.__setitem__(key, box.currentData()))
            return box
        box = QtWidgets.QDoubleSpinBox(parent)
        box.setRange(spec["min"], spec["max"])
        box.setSingleStep(0.5)
        box.setDecimals(1)
        box.valueChanged.connect(lambda v: self._values.__setitem__(key, float(v)))
        return box

    def _show(self, key: str) -> None:
        """A row's control: its own value, or (Default) Settings › Plot's, greyed."""
        control = self.controls[key]
        default = self.default_boxes[key].isChecked()
        value = self._defaults.get(key) if default else self._values[key]
        control.setEnabled(not default)
        control.blockSignals(True)
        if isinstance(control, QtWidgets.QPushButton):
            _swatch(control, value)
        elif isinstance(control, QtWidgets.QDoubleSpinBox):
            control.setValue(value)
        else:
            control.setCurrentIndex(control.findData(value))
        control.blockSignals(False)

    def _choose_color(self, initial: str) -> str | None:
        """A colour from the colour picker, or None if cancelled (replaced in tests)."""
        color = QtWidgets.QColorDialog.getColor(QtGui.QColor(initial), self, "Trace colour")
        return color.name() if color.isValid() else None

    def _pick_color(self, key: str) -> None:
        color = self._choose_color(self._values[key])
        if color is not None:
            self._values[key] = color
            self._show(key)

    def use_all_defaults(self) -> None:
        """Every row ticked: Settings › Plot's style, ranges auto."""
        for box in self.default_boxes.values():
            box.setChecked(True)

    def edit_defaults(self) -> None:
        """Settings › Plot..., then its (maybe changed) defaults shown."""
        if self._open_defaults is None:
            return
        self._defaults = dict(self._open_defaults())
        for key in self._style_keys:
            self._show(key)

    # --- the answer --------------------------------------------------------------

    def values(self) -> dict:
        """Every setting: its value, or None for a default (or auto) one.

        Raises:
            ValueError: A range's min or max that isn't a number, or min >= max.
        """
        result = {}
        for key in self._style_keys:
            result[key] = None if self.default_boxes[key].isChecked() else self._values[key]
        for key, axis in zip(PLOT_RANGE_KEYS, "XY"):
            if self.default_boxes[key].isChecked():
                result[key] = None
                continue
            low, high = self.range_edits[key]
            try:
                lo, hi = float(low.text()), float(high.text())
            except ValueError:
                raise ValueError(f"{axis}: Min and Max must be numbers") from None
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"{axis}: Min must be less than Max")
            result[key] = (lo, hi)
        return result

    def accept(self) -> None:
        try:
            self.values()
        except ValueError as error:
            self.error_label.setText(str(error))
            self.error_label.show()
            return
        super().accept()


__all__ = ["PlotSettingsDialog"]
