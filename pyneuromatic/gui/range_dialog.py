"""The Plot's Set Range... dialog (#467): a channel's X and Y ranges, each
kept (min, max) or auto."""
from __future__ import annotations

import math

from PyQt6 import QtWidgets


class RangeDialog(QtWidgets.QDialog):
    """X and Y ranges for *owner* (e.g. "Channel A Vm"): each Auto, or a
    min and max. *kept*: (x range, y range) kept now, each (min, max) or
    None; *shown*: the ranges on the axes, filling the fields of one that's
    auto."""

    def __init__(self, kept, shown, owner: str,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Set Range")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(owner, self))
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)
        self.rows: dict[str, tuple] = {}
        for axis, kept_range, shown_range in zip("XY", kept, shown):
            auto = QtWidgets.QCheckBox("Auto", self)
            low, high = QtWidgets.QLineEdit(self), QtWidgets.QLineEdit(self)
            values = kept_range if kept_range is not None else shown_range
            low.setText(f"{values[0]:.6g}")
            high.setText(f"{values[1]:.6g}")
            auto.setChecked(kept_range is None)
            # Min and Max, then Auto, apart (not read as "Auto Min")
            row = QtWidgets.QHBoxLayout()
            for text, edit in (("Min", low), ("Max", high)):
                row.addWidget(QtWidgets.QLabel(text, self))
                row.addWidget(edit)
            row.addSpacing(16)
            row.addWidget(auto)

            def enable(on, low=low, high=high):
                low.setEnabled(not on)
                high.setEnabled(not on)

            auto.toggled.connect(enable)
            enable(auto.isChecked())
            form.addRow(axis, row)
            self.rows[axis] = (auto, low, high)
        self.error_label = QtWidgets.QLabel("", self)
        self.error_label.setStyleSheet("color: #b91c1c;")
        self.error_label.hide()
        layout.addWidget(self.error_label)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def ranges(self) -> tuple:
        """(x range, y range): each (min, max), or None for auto.

        Raises:
            ValueError: A min or max that isn't a number, or min >= max.
        """
        result = []
        for axis in "XY":
            auto, low, high = self.rows[axis]
            if auto.isChecked():
                result.append(None)
                continue
            try:
                lo, hi = float(low.text()), float(high.text())
            except ValueError:
                raise ValueError(f"{axis}: Min and Max must be numbers") from None
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"{axis}: Min must be less than Max")
            result.append((lo, hi))
        return tuple(result)

    def accept(self) -> None:
        try:
            self.ranges()
        except ValueError as error:
            self.error_label.setText(str(error))
            self.error_label.show()
            return
        super().accept()


__all__ = ["RangeDialog"]
