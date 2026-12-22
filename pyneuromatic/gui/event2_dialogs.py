"""Event2's analysis dialogs (#670), from its Array ⋯ menu: Waveforms...,
Interval histogram... and Time histogram..., for ``nm.event.waveforms``,
``nm.event.intervals_histogram`` and ``nm.event.time_histogram``.

It shows its last settings again (see *previous*), so two subfolders'
waveforms can be made with the same window and compared.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from PyQt6 import QtWidgets

from pyneuromatic.gui.spike2_dialogs import _AnalysisDialog, _number, _span, _text
from pyneuromatic.tools.nm_tool_event import WAVEFORM_ALIGNS


class EventWaveformsDialog(_AnalysisDialog):
    """Waveforms...: each event's waveform, a window of its recording
    aligned on its crossing (or onset, peak) at 0 (``nm.event.waveforms``),
    saved as a data series (EVT_; the rejected events' as xEVT_) in the
    subfolder or the folder, to measure in Stats (#668)."""

    # The window's default, in the event times' units: before, after
    DEFAULT_WINDOW = {"s": (0.002, 0.02)}
    EDGE_LABELS = {"skip": "Skip the event", "pad": "Pad with NaN"}
    X_LABELS = {"event": "Event at 0", "start": "Start at 0", "recording": "As recorded"}

    def __init__(self, name: str, units: str = "", previous: dict | None = None,
                 parent: QtWidgets.QWidget | None = None,
                 destination: Callable[..., tuple[str, str]] | None = None,
                 save_to: str = "subfolder", n_events: int = 0,
                 n_rejected: int = 0,
                 found: dict[str, tuple[int, int]] | None = None) -> None:
        super().__init__("Waveforms", f"Copy event waveforms from {name}", parent)
        # (where, prefix) the waveforms (rejected: the rejected events') would
        # be saved for a Save to choice and a prefix typed (None: blank), or
        # ValueError (nm.event.waveforms_destination)
        # How many events (and rejected events) have each time to align on,
        # e.g. {"x": (191, 3), "onset": (182, 0), "peak": (191, 1)}: onset
        # and peak are listed only if some have them (searched in the run)
        self._n = (n_events, n_rejected)
        self._found = found or {}
        self._destination = destination
        previous = previous or {}
        before, after = self.DEFAULT_WINDOW.get(units, (2.0, 20.0))
        self.align_combo = QtWidgets.QComboBox(self)
        for key, label in WAVEFORM_ALIGNS.items():
            if key == "x" or found is None or sum(self._found.get(key, (0, 0))):
                self.align_combo.addItem(label, key)
        self.align_combo.setCurrentIndex(
            max(0, self.align_combo.findData(previous.get("align", "x"))))
        self.align_combo.setToolTip(
            "What each waveform is aligned on, at x = 0. The threshold crossing is "
            "always found, but a fixed threshold is crossed earlier in a larger "
            "event's rise, so larger events sit left of smaller ones: fine to look "
            "at or measure one by one, but it slows and shrinks an average. The "
            "onset aligns each event where it starts (better for averaging and "
            "rise times); the peak, at its peak (for decays). Onset and peak are "
            "listed if the run found them; an event without one is left out")
        self.form.addRow("Align on", self.align_combo)
        window_row = QtWidgets.QHBoxLayout()
        self.before_edit = QtWidgets.QLineEdit(_text(previous.get("before", before)), self)
        self.after_edit = QtWidgets.QLineEdit(_text(previous.get("after", after)), self)
        for widget in (self.before_edit, QtWidgets.QLabel("before,", self),
                       self.after_edit, QtWidgets.QLabel(f"{units} after".strip(), self)):
            window_row.addWidget(widget)
        self.before_edit.setToolTip("Time before the time aligned on (e.g. for a baseline)")
        self.after_edit.setToolTip("Time after it (e.g. to the event's decay)")
        self.form.addRow("Window", window_row)
        self.edge_combo = QtWidgets.QComboBox(self)
        for key, label in self.EDGE_LABELS.items():
            self.edge_combo.addItem(label, key)
        self.edge_combo.setCurrentIndex(
            max(0, self.edge_combo.findData(previous.get("edge", "skip"))))
        self.edge_combo.setToolTip(
            "An event whose window runs past the recording's start or end: left "
            "out, or its waveform padded with NaN")
        self.form.addRow("At an edge", self.edge_combo)
        self.x_combo = QtWidgets.QComboBox(self)
        for key, label in self.X_LABELS.items():
            self.x_combo.addItem(label, key)
        self.x_combo.setCurrentIndex(
            max(0, self.x_combo.findData(previous.get("x_origin", "event"))))
        self.x_combo.setToolTip(
            "Each waveform's x: 0 at the event (the time aligned on: −before to "
            "+after), starting at 0, or its times in the recording")
        self.form.addRow("X", self.x_combo)
        self.clip_checkbox = QtWidgets.QCheckBox("Clip at the next event", self)
        self.clip_checkbox.setChecked(bool(previous.get("clip_to_next", False)))
        self.clip_checkbox.setToolTip(
            "NaN after the next event's crossing (accepted or rejected), so a "
            "waveform doesn't show the next event")
        self.form.addRow("", self.clip_checkbox)
        self.rejected_checkbox = QtWidgets.QCheckBox(
            f"Also the rejected events ({n_rejected}), as their own data series", self)
        self.rejected_checkbox.setChecked(bool(previous.get("rejected", False)))
        self.rejected_checkbox.setEnabled(n_rejected > 0)
        self.rejected_checkbox.setToolTip(
            "The rejected events' waveforms too, as xEVT_ (the events' are EVT_)")
        self.form.addRow("", self.rejected_checkbox)
        self.save_to_combo = QtWidgets.QComboBox(self)
        self.save_to_combo.addItem("Subfolder", "subfolder")
        self.save_to_combo.addItem("Folder", "folder")
        self.save_to_combo.setCurrentIndex(
            max(0, self.save_to_combo.findData(previous.get("to", save_to))))
        self.save_to_combo.setToolTip(
            "The subfolder (with its events), or the folder, as a data series to "
            "analyse with its data (as Settings › Event › Save waveforms to)")
        self.form.addRow("Save to", self.save_to_combo)
        # Prefix (#670): the data series; blank for the one suggested
        self.prefix_edit = QtWidgets.QLineEdit(self)
        self.prefix_edit.setToolTip(
            "The data series the waveforms are saved as (e.g. PSC_: PSC_A0, "
            "PSC_A1...; the rejected events' xPSC_); blank: EVT_, or the next free "
            "one in the folder (EVT1_...)")
        self.form.addRow("Prefix", self.prefix_edit)
        self.where_note = QtWidgets.QLabel("", self)
        self.where_note.setWordWrap(True)
        self.form.addRow("", self.where_note)
        self.count_note = QtWidgets.QLabel("", self)  # e.g. "182 of 191 have an onset"
        self.count_note.setWordWrap(True)
        self.form.addRow("Events", self.count_note)
        self.align_combo.currentIndexChanged.connect(self._update_count)
        self.rejected_checkbox.toggled.connect(self._update_count)
        self._update_count()
        self.save_to_combo.currentIndexChanged.connect(self._update_note)
        self.rejected_checkbox.toggled.connect(self._update_note)
        self.prefix_edit.textChanged.connect(self._update_note)
        self._update_note()
        self._finish()

    def save_to(self) -> str:
        return self.save_to_combo.currentData()

    def _counts(self) -> tuple[int, int]:
        """(the events chosen, how many have the time aligned on)."""
        align = self.align_combo.currentData()
        rejected = self.rejected_checkbox.isChecked()
        total = self._n[0] + (self._n[1] if rejected else 0)
        have = self._found.get(align, self._n)
        return total, have[0] + (have[1] if rejected else 0)

    def _update_count(self, *_args) -> None:
        """e.g. "191 events", or "182 of 191 events have an onset (9 left
        out)" (#670)."""
        total, n = self._counts()
        noun = f"event{'s' * (total != 1)}"
        align = self.align_combo.currentData()
        if align == "x" or n == total:
            self.count_note.setText(f"{total} {noun}")
            return
        what = WAVEFORM_ALIGNS[align]
        article = "an" if align == "onset" else "a"
        self.count_note.setText(f"{n} of {total} {noun} have {article} {what} "
                                f"({total - n} left out)")

    def prefix(self) -> str | None:
        """The prefix typed; None if blank (the one suggested)."""
        return self.prefix_edit.text().strip() or None

    def _update_note(self, *_args) -> None:
        """Where they'll be saved, e.g. "Saved in the subfolder as data
        series EVT_ (rejected: xEVT_)"; or why a prefix typed can't be."""
        if self._destination is None:
            self.where_note.setText("")
            return
        where, typed = self.save_to(), self.prefix()
        try:
            suggested = self._destination(False, where, None)[1]
            self.prefix_edit.setPlaceholderText(suggested)
            prefixes = [self._destination(False, where, typed)[1]]
            if self.rejected_checkbox.isChecked():
                prefixes.append(self._destination(True, where, typed)[1])
        except (ValueError, TypeError) as error:
            self.where_note.setText(f"⚠ {error}")
            self.where_note.setStyleSheet("color: #b45309;")
            return
        self.where_note.setStyleSheet("")
        text = f"Saved in the {where} as data series {prefixes[0]}"
        if len(prefixes) > 1:
            text += f" (rejected: {prefixes[1]})"
        self.where_note.setText(text + "; again: replaced")

    def kwargs(self) -> dict:
        before = _number(self.before_edit, "The time before")
        after = _number(self.after_edit, "The time after")
        if not (before > 0 and after > 0):
            raise ValueError("The times before and after must be more than 0.")
        kwargs = {"before": before, "after": after, "align": self.align_combo.currentData(),
                  "rejected": self.rejected_checkbox.isChecked(), "to": self.save_to(),
                  "edge": self.edge_combo.currentData(),
                  "clip_to_next": self.clip_checkbox.isChecked(), "prefix": self.prefix(),
                  "x_origin": self.x_combo.currentData()}
        total, n = self._counts()
        if total and not n:  # e.g. onsets only among the rejected, not chosen
            what = WAVEFORM_ALIGNS[kwargs["align"]]
            raise ValueError(f"None of the events chosen has {'an' if what == 'onset' else 'a'} "
                             f"{what}.")
        if self._destination is not None:  # a prefix that can't be used: said
            try:
                for rejected in ((False, True) if kwargs["rejected"] else (False,)):
                    self._destination(rejected, kwargs["to"], kwargs["prefix"])
            except (ValueError, TypeError) as error:
                raise ValueError(str(error)) from None
        return kwargs

    def settings(self) -> dict:
        """What to show again next time: as :meth:`kwargs`, without the
        prefix (another subfolder's own may differ)."""
        settings = super().settings()
        settings.pop("prefix", None)
        return settings


class EventIntervalsDialog(_AnalysisDialog):
    """Interval histogram...: a histogram of the intervals between events,
    within each epoch, pooled (``nm.event.intervals_histogram``), saved as
    H_EV_intervals; as Spike2's ISI..."""

    OUTPUT_LABELS = {"count": "Count", "probability": "Probability"}

    def __init__(self, name: str, times: np.ndarray, intervals: np.ndarray,
                 units: str = "", previous: dict | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Interval histogram",
                         f"Inter-event interval histogram of {name}", parent)
        previous = previous or {}
        self.width_edit = self._width_edit(
            intervals, units, previous,
            "Bins of this width, from a multiple of it (or the interval range's start)")
        times, intervals = _span(times), _span(intervals)
        self.times_checkbox, self.xbgn_edit, self.xend_edit = self._range_row(
            "Event times", "Only the events in this range of times (the intervals "
            "between them)",
            (previous.get("xbgn", times[0]), previous.get("xend", times[1])),
            "xbgn" in previous, units)
        self.interval_checkbox, self.min_edit, self.max_edit = self._range_row(
            "Interval range", "Bins over this range of intervals (otherwise the "
            "shortest to longest)",
            (previous.get("min_interval", intervals[0]),
             previous.get("max_interval", intervals[1])),
            "min_interval" in previous, units)
        self.output_combo = self._output_combo(
            self.OUTPUT_LABELS,
            "Count: intervals per bin. Probability: count ÷ intervals (heights add "
            "up to 1).", previous)
        self._finish()

    def kwargs(self) -> dict:
        kwargs: dict = {"binwidth": self._binwidth()}
        times = self._range(self.times_checkbox, self.xbgn_edit, self.xend_edit,
                            "The event times")
        if times is not None:
            kwargs["xbgn"], kwargs["xend"] = times
        intervals = self._range(self.interval_checkbox, self.min_edit, self.max_edit,
                                "The interval range")
        if intervals is not None:
            kwargs["min_interval"], kwargs["max_interval"] = intervals
        kwargs["output_mode"] = self.output_combo.currentData()
        return kwargs


class EventTimeHistogramDialog(_AnalysisDialog):
    """Time histogram...: a histogram of the event times, pooled over the
    epochs (``nm.event.time_histogram``), saved as H_EV_time; as Spike2's
    PST..."""

    OUTPUT_LABELS = {"count": "Count", "rate": "Rate", "probability": "Probability"}

    def __init__(self, name: str, times: np.ndarray, xrange: tuple[float, float],
                 n_epochs: int, units: str = "", previous: dict | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Time histogram", f"Event time histogram of {name}", parent)
        previous = previous or {}
        self.width_edit = self._width_edit(
            np.asarray(xrange, dtype=float), units, previous,
            "Bins of this width, from the x range's start")
        self.range_checkbox, self.xbgn_edit, self.xend_edit = self._range_row(
            "X range", "Bins over this range of times (otherwise the range "
            "searched, or the first to last event); events outside it are left out",
            (previous.get("xbgn", xrange[0]), previous.get("xend", xrange[1])),
            "xbgn" in previous, units)
        self.output_combo = self._output_combo(
            self.OUTPUT_LABELS,
            f"Count: events per bin. Rate: count ÷ ({n_epochs} epochs × bin width). "
            f"Probability: count ÷ {n_epochs} epochs. The epochs are those "
            "analysed, with or without events.", previous)
        self._finish()

    def kwargs(self) -> dict:
        kwargs: dict = {"binwidth": self._binwidth()}
        xrange = self._range(self.range_checkbox, self.xbgn_edit, self.xend_edit,
                             "The x range")
        if xrange is not None:
            kwargs["xbgn"], kwargs["xend"] = xrange
        kwargs["output_mode"] = self.output_combo.currentData()
        return kwargs


__all__ = ["EventIntervalsDialog", "EventTimeHistogramDialog", "EventWaveformsDialog"]
