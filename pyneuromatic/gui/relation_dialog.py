"""The Make Relation... dialog (Array ⋯ of Stats2, Spike2 and Fit2, #614):
the chosen array (y) and Plot x's array (x), paired by epoch, saved in the
folder as a data series to fit, e.g. an IV or FI relation.
"""
from __future__ import annotations

from typing import Callable

from PyQt6 import QtWidgets


class RelationDialog(QtWidgets.QDialog):
    """Choose the data series' prefix for relation *y* against *x*
    ("subfolder/array"), paired as *pairing* says (e.g. "4 epochs paired").

    *names(prefix)* gives the arrays to save, (y array, x array), or raises
    ValueError for a prefix that can't be used.
    """

    def __init__(
        self,
        y: str,
        x: str,
        pairing: str,
        prefix: str,
        names: Callable[[str], tuple[str, str]],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Make Relation")
        self._names = names

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        form.addRow("y", QtWidgets.QLabel(y, self))
        form.addRow("x", QtWidgets.QLabel(x, self))
        self.pairing_label = QtWidgets.QLabel(pairing, self)
        form.addRow("", self.pairing_label)
        self.prefix_edit = QtWidgets.QLineEdit(prefix, self)
        self.prefix_edit.setToolTip(
            "The data series the relation is saved in, suggested from the units "
            "(e.g. IV_: current against voltage; FI_: rate against current); each "
            "relation made with it is its next epoch")
        form.addRow("Prefix", self.prefix_edit)
        layout.addLayout(form)
        self.saves_label = QtWidgets.QLabel(self)
        layout.addWidget(self.saves_label)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel, self)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.prefix_edit.textChanged.connect(self._update)
        self._update()

    def prefix(self) -> str:
        return self.prefix_edit.text().strip()

    def _update(self, *_args) -> None:
        """Say what is saved, or why the prefix can't be used (OK off)."""
        try:
            y_name, x_name = self._names(self.prefix())
        except ValueError as error:  # e.g. another kind of relation's prefix
            text, ok = f"Can't use it: {error}", False
        else:
            text, ok = f"Saves {y_name}, its x values {x_name}", True
        self.saves_label.setText(text)
        self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setEnabled(ok)
