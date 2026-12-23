"""Event1's template dialogs (#673), from the Template row's ⋯ menu: Make
from function... (``nm.event.set_template_function``) and Use data array...
(``nm.event.template_data`` and ``template_baseline``), as iNM's
MatchTemplateSelect.
"""
from __future__ import annotations

import math

from PyQt6 import QtWidgets

from pyneuromatic.core import nm_math
from pyneuromatic.gui.spike2_dialogs import _AnalysisDialog, _number, _text

FUNCTION_LABELS = {"2-exp": "2-exp: (1 − e^(−t/τ1))·e^(−t/τ2)", "alpha": "Alpha: t·e^(−t/τ1)"}


class TemplateFunctionDialog(_AnalysisDialog):
    """Make from function...: a 2-exp or alpha function as the template,
    after a baseline of zeros, as iNM's."""

    def __init__(self, current: dict, units: str = "",
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Template Function", "Use a function as the event template", parent)
        self.function_combo = QtWidgets.QComboBox(self)
        for key in nm_math.TEMPLATE_FUNCTIONS:
            self.function_combo.addItem(FUNCTION_LABELS[key], key)
        self.function_combo.setCurrentIndex(
            max(0, self.function_combo.findData(current.get("function", "2-exp"))))
        self.function_combo.setToolTip(
            "The event's shape: a 2-exp (a rise and a decay) or an alpha function")
        self.form.addRow("Function", self.function_combo)
        self.edits = {}
        for key, label, tip in (
                ("tau1", "τ1", "The rise time constant (the alpha function's τ)"),
                ("tau2", "τ2", "The decay time constant (2-exp)"),
                ("baseline", "Baseline", "The zeros before the event: part of the match "
                                         "(e.g. the baseline window's width); an event's "
                                         "onset is the criterion's peak + this"),
                ("duration", "Duration", "How long the event is, after the baseline")):
            row = QtWidgets.QHBoxLayout()
            edit = QtWidgets.QLineEdit(_text(float(current.get(key, 0.0))), self)
            edit.setToolTip(tip)
            row.addWidget(edit)
            row.addWidget(QtWidgets.QLabel(units, self))
            self.form.addRow(label, row)
            self.edits[key] = edit
        self.function_combo.currentIndexChanged.connect(self._enable)
        self._enable()
        self._finish()

    def _enable(self) -> None:
        self.edits["tau2"].setEnabled(self.function_combo.currentData() == "2-exp")

    def kwargs(self) -> dict:
        function = self.function_combo.currentData()
        values = {key: _number(edit, label) for (key, edit), label in zip(
            self.edits.items(), ("τ1", "τ2", "The baseline", "The duration"))}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("The values must be numbers.")
        if values["tau1"] <= 0 or (function == "2-exp" and values["tau2"] <= 0):
            raise ValueError("The time constants must be more than 0.")
        if values["baseline"] < 0:
            raise ValueError("The baseline can't be less than 0.")
        if values["duration"] <= 0:
            raise ValueError("The duration must be more than 0.")
        return {"function": function, **values}


class TemplateDataDialog(_AnalysisDialog):
    """Use data array...: a data array of the folder as the template (e.g.
    the average of a run's event waveforms), at the trace's sample interval,
    with its baseline (the time before its event): from its x (e.g.
    Waveforms...' Before: x from −before), which can be changed."""

    def __init__(self, arrays: list, current=None, baseline: float = 0.0,
                 units: str = "", parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Template Data", "Use a data array as the event template", parent)
        self._arrays = list(arrays)
        self.array_combo = QtWidgets.QComboBox(self)
        for data in self._arrays:
            self.array_combo.addItem(data.name, data.name)
        self.array_combo.setToolTip(
            "The folder's arrays at the trace's sample interval: e.g. the average "
            "(Main › Average) of a Threshold run's event waveforms (Event2 › "
            "Waveforms..., aligned on the onset), or a fit of it")
        self.form.addRow("Array", self.array_combo)
        row = QtWidgets.QHBoxLayout()
        self.baseline_edit = QtWidgets.QLineEdit(_text(baseline), self)
        self.baseline_edit.setToolTip(
            "The time before the event at the array's start: part of the match, its "
            "mean the template's 0; an event's onset is the criterion's peak + this. "
            "From the array's x if it starts before 0 (e.g. Waveforms...' Before)")
        row.addWidget(self.baseline_edit)
        row.addWidget(QtWidgets.QLabel(units, self))
        self.form.addRow("Baseline", row)
        self.note = QtWidgets.QLabel("", self)  # e.g. "240 points, 12 ms"
        self.note.setWordWrap(True)
        self.form.addRow("", self.note)
        if current is not None and current in self._arrays:
            self.array_combo.setCurrentIndex(self._arrays.index(current))
        else:
            self._suggest_baseline()
        self.array_combo.currentIndexChanged.connect(self._suggest_baseline)
        self.array_combo.currentIndexChanged.connect(self._update_note)
        self._update_note()
        self._finish()

    def data(self):
        index = self.array_combo.currentIndex()
        return self._arrays[index] if 0 <= index < len(self._arrays) else None

    def _suggest_baseline(self) -> None:
        """The array's time before 0, if its x starts before 0."""
        data = self.data()
        start = data.xscale.start if data is not None else None
        if start is not None and start < 0:
            self.baseline_edit.setText(_text(-float(start)))

    def _update_note(self) -> None:
        data = self.data()
        if data is None:
            self.note.setText("The folder has no array at the trace's sample interval.")
            return
        n, delta = len(data.nparray), float(data.xscale.delta or 0.0)
        units = data.xscale.units or ""
        self.note.setText(f"{n} points, {_text(n * delta)} {units}".strip())

    def kwargs(self) -> dict:
        data = self.data()
        if data is None:
            raise ValueError("Choose an array.")
        baseline = _number(self.baseline_edit, "The baseline")
        if not math.isfinite(baseline) or baseline < 0:
            raise ValueError("The baseline can't be less than 0.")
        length = len(data.nparray) * float(data.xscale.delta or 0.0)
        if baseline >= length:
            raise ValueError("The baseline must be shorter than the array.")
        return {"data": data, "baseline": baseline}


__all__ = ["TemplateDataDialog", "TemplateFunctionDialog"]
