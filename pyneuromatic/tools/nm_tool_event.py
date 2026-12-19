# -*- coding: utf-8 -*-
"""
NMToolEvent: spontaneous event detection tool.

Part of pyNeuroMatic, a Python implementation of NeuroMatic for analyzing,
acquiring and simulating electrophysiology data.

If you use this software in your research, please cite:
Rothman JS and Silver RA (2018) NeuroMatic: An Integrated Open-Source
Software Toolkit for Acquisition, Analysis and Simulation of
Electrophysiological Data. Front. Neuroinform. 12:14.
doi: 10.3389/fninf.2018.00014

Copyright (c) 2026 The Silver Lab, University College London.
Licensed under MIT License - see LICENSE file for details.

Original NeuroMatic: https://github.com/SilverLabUCL/NeuroMatic
Website: https://github.com/SilverLabUCL/pyNeuroMatic
Paper: https://doi.org/10.3389/fninf.2018.00014
"""
from __future__ import annotations

import math
import re

import numpy as np

from pyneuromatic.tools.nm_tool import NMTool
from pyneuromatic.tools.nm_tool_config import NMToolConfig
from pyneuromatic.tools.nm_tool_folder import NMToolFolder
from pyneuromatic.core.nm_data import NMData, nm_ref
from pyneuromatic.core.nm_folder import NMFolder
import pyneuromatic.core.nm_command_history as nmch
import pyneuromatic.core.nm_configurations as nmc
import pyneuromatic.core.nm_history as nmh
import pyneuromatic.core.nm_utilities as nmu
from pyneuromatic.tools.nm_tool_utilities import find_events_nmdata
import pyneuromatic.core.nm_math as nm_math

_VALID_ALGORITHMS: frozenset[str] = frozenset(
    {"threshold", "nstdv", "level", "template"}  # level: #656
)
_VALID_POLARITIES: frozenset[str] = frozenset({"negative", "positive"})


def _nan(value) -> float:
    """*value* as a float, NaN for None."""
    return math.nan if value is None else float(value)


def _none(value):
    """*value*, None for NaN (a time not found)."""
    return None if value is None or not math.isfinite(value) else value


def _y_at(data: NMData, x: float) -> float:
    """*data*'s value at *x*, between its points interpolated (#658: a
    threshold crossing falls between samples); NaN outside it."""
    array = data.nparray
    if array is None or array.size == 0 or x is None or not math.isfinite(x):
        return math.nan
    y = np.asarray(array, dtype=float)
    if data.xarray is not None:
        xs = np.asarray(data.xarray, dtype=float)
        if xs.size != y.size or not xs[0] <= x <= xs[-1]:
            return math.nan
        return float(np.interp(x, xs, y))
    start = float(data.xscale.start or 0.0)
    delta = float(data.xscale.delta or 1.0)
    position = (x - start) / delta
    if not -1e-9 <= position <= y.size - 1 + 1e-9:
        return math.nan
    i = min(max(int(math.floor(position)), 0), y.size - 1)
    j = min(i + 1, y.size - 1)
    fraction = position - i
    return float(y[i] + (y[j] - y[i]) * fraction)


def _with_y(data: NMData, event: dict) -> dict:
    """*event* with the data's values at its crossing, onset and peak (#658),
    NaN where a time isn't known."""
    return dict(event, y=_y_at(data, event["x"]),
                onset_y=_y_at(data, event["onset"]), peak_y=_y_at(data, event["peak"]))


def event_baseline(data: NMData, x: float, avg: float, dt: float) -> float:
    """The baseline of an event at *x* (#656): *data*'s average over a
    window *avg* wide centred *dt* before *x* (the point there, if *avg* is
    0), NaNs left out; NaN if none."""
    array = data.nparray
    if array is None or array.size == 0:
        return math.nan
    if avg <= 0:
        return _y_at(data, x - dt)
    window = _baseline_window(data, x, avg, dt)
    return float(window.mean()) if window.size else math.nan


def _baseline_window(data: NMData, x: float, avg: float, dt: float) -> np.ndarray:
    """*data*'s finite values in the baseline window of an event at *x*:
    *avg* wide, centred *dt* before it."""
    array = data.nparray
    start = data.xscale.start or 0.0
    delta = data.xscale.delta or 1.0
    t0 = x - dt
    i0 = max(int(math.ceil((t0 - avg / 2 - start) / delta - 1e-9)), 0)
    i1 = min(int(math.floor((t0 + avg / 2 - start) / delta + 1e-9)), array.size - 1)
    if i1 < i0:
        return np.array([], dtype=float)
    window = np.asarray(array[i0:i1 + 1], dtype=float)
    return window[np.isfinite(window)]


def _values_in(data: NMData, xbgn: float, xend: float) -> np.ndarray:
    """*data*'s finite values from *xbgn* to *xend*."""
    y = getattr(data, "nparray", None)
    if y is None or not isinstance(y, np.ndarray) or y.size == 0:
        return np.array([], dtype=float)
    y = np.asarray(y, dtype=float)
    if xbgn > -math.inf or xend < math.inf:
        if data.xarray is not None:
            x = np.asarray(data.xarray, dtype=float)[:y.size]
        else:
            x = (data.xscale.start or 0.0) + (data.xscale.delta or 1.0) * np.arange(y.size)
        y = y[:x.size][(x >= min(xbgn, xend)) & (x <= max(xbgn, xend))]
    return y[np.isfinite(y)]


def trace_noise(data: NMData, xbgn: float = -math.inf, xend: float = math.inf) -> float:
    """*data*'s noise SD from *xbgn* to *xend*, for a suggested level
    (#659): the median absolute deviation from the median / 0.6745 (the SD
    of Gaussian noise; brief events barely move it). NaN if no values."""
    y = _values_in(data, xbgn, xend)
    if y.size == 0:
        return math.nan
    return float(np.median(np.abs(y - np.median(y)))) / 0.6745


def _rate_units(xunits: str | None) -> tuple[float, str | None]:
    """(factor, units) of a rate of events per *xunits*: Hz for s or ms."""
    if xunits == "s":
        return 1.0, "Hz"
    if xunits == "ms":
        return 1000.0, "Hz"
    return 1.0, ("1/%s" % xunits if xunits else None)


_COLUMN_LABELS = {"x": "Time", "y": "Crossing", "onset": "Onset", "onset_y": "Onset",
                  "peak": "Peak", "peak_y": "Peak", "base": "Baseline",
                  "amp": "Amplitude", "epoch": "Epoch"}


def _write_table(folder, prefix: str, columns, rows: list[dict], xunits: str,
                 yunits: str) -> None:
    """Table *prefix* (EV_, EVR_) of *rows* in *folder*: an array per column,
    a row each; times in *xunits*, the baseline and amplitude in *yunits*."""
    for column in columns:
        units = (xunits if column in ("x", "onset", "peak") else
                 yunits if column in ("y", "onset_y", "peak_y", "base", "amp") else None)
        values = np.array([row[column] for row in rows], dtype=float)
        array = folder.data.get(prefix + column)
        if array is None:
            folder.data.new(prefix + column, nparray=values,
                            yscale={"label": _COLUMN_LABELS[column], "units": units})
        else:
            array.nparray = values


class NMToolEventConfig(NMToolConfig):
    """Configuration for NMToolEvent.

    Parameters:
        algorithm: Detection algorithm — ``"threshold"`` (sliding baseline,
            fixed amplitude, default), ``"nstdv"`` (sliding baseline,
            N×stdv), ``"level"`` (a level crossing on the event's slope,
            #656), or ``"template"`` (Clements & Bekkers 1997).
        level: The y level of ``"level"`` detection (signed). Default 0.0;
            Event1 suggests one from the trace until one is given (#659).
        level_given: A level was set (by a script, typed, dragged or
            suggested), so Event1 doesn't suggest one (#659). Default False.
        polarity: ``"positive"`` (upward deflections, default) or
            ``"negative"`` (downward deflections).
        threshold: Threshold amplitude above baseline (algorithm="threshold").
            Default 1.0 (#666; was 10).
        nstdv: N×stdv above baseline (algorithm="nstdv"). Default 4.0.
        baseline_avg: Baseline averaging window (x-units, threshold/nstdv).
            Default 4.0.
        baseline_dt: Detection window after t0 (x-units, threshold/nstdv).
            Default 2.0.
        criterion_threshold: Criterion threshold for template matching. Default 4.0.
        template_baseline: Baseline window (x-units) prepended to the template as
            zeros before matching. Detected times are shifted forward by this
            amount to recover the true event onset. Default 0.0.
        onset_search: If True, search backward for event onset. Default True.
        onset_avg: Onset window size (x-units). Default 0.5 (iNM, #658).
        onset_nstdv: Onset N×stdv. Default 1.0.
        onset_limit: Max backward onset search (x-units). Default 2.0.
        peak_search: If True, search forward for event peak. Default True.
        peak_avg: Peak window size (x-units). Default 0.5 (iNM, #658).
        peak_nstdv: Peak N×stdv. Default 1.0.
        peak_limit: Max forward peak search (x-units). Default 3.0 (iNM, #658).
        refractory: Minimum inter-event interval (x-units). Default 0.0.
        xbgn: Search start (x-units). Default ``-inf``.
        xend: Search end (x-units). Default ``+inf``.
        max_events: Stop after this many accepted events per epoch. 0 means
            no limit (default). Useful for debugging and GUI use.
        search_slope: Threshold and Nstdv: a crossing counts only on the
            event's slope (iNM SearchSlope, #658). Default True.
        uniqueness_window: An event within this (x units) of one already
            saved is the same event (iNM UniquenessWindow, #658): saving
            replaces it; reject and delete find it. Default 0.02.
        search_skip: After an event, the next search starts this many
            points past its crossing (iNM SearchSkip, #658). Default 5.
        save_rejected: A run keeps the rejection table (iNM SaveRejected,
            #658). Default True.
        view_width: Event1 (#659): the Plot's x view around the event
            shown (iNM DsplyWin; 0: the whole trace). Default 50.
        view_fraction: Event1: where the event sits across the view
            (iNM DsplyFraction). Default 0.5 (centred).
        search_advance: Event1's Find next: at the end of a trace, go on to
            the next one (iNM SearchWaveAdvance). Default True.
        review_advance: Event1's < >: past a trace's first or last event,
            go on to the previous or next trace's (iNM
            ReviewWaveAdvance). Default True.
        find_next_after_saving: Event1's Edit (#662): after Save, Find next
            (iNM FindNextAfterSaving). Default True.
        find_next_after_deleting: Event1's Edit: after Reject or Delete,
            Find next (iNM FindNextAfterDeleting). Default True.
        table_all_columns: Event2's event and rejection tables (#666): every
            column (each time's y, the baseline), else time, onset, peak,
            amplitude and epoch. Default False.
        overwrite: Reuse existing toolfolder instead of creating a new one.
            Default False (#656), as Spike's and Fit's.
        results_all_epochs: For a data series run, the per-epoch rows have a
            row per epoch of the series (NaN where an epoch wasn't
            analysed), as Spike's. Default False.
        results_to_history: Print event counts to history log. Default False.
        results_to_cache: Save results dict to folder.toolresults. Default True.
        results_to_numpy: Write EV_ NMData arrays to a toolfolder. Default True.
    """

    _TOML_TYPE = "event_config"
    _schema = {
        "algorithm":          {"type": str,   "default": "threshold",
                               "choices": ["threshold", "nstdv", "level", "template"]},
        "polarity":           {"type": str,   "default": "positive",
                               "choices": ["negative", "positive"]},
        "threshold":          {"type": float, "default": 1.0,   "min": 0.0},  # #666
        "nstdv":              {"type": float, "default": 4.0,   "min": 0.0},
        "baseline_avg":       {"type": float, "default": 4.0,   "min": 0.0},
        "baseline_dt":        {"type": float, "default": 2.0,   "min": 0.0},
        "criterion_threshold": {"type": float, "default": 4.0,   "min": 0.0},
        "template_baseline":  {"type": float, "default": 0.0,   "min": 0.0},
        "onset_search":       {"type": bool,  "default": True},
        "onset_avg":          {"type": float, "default": 0.5,   "min": 0.0},  # #658
        "onset_nstdv":        {"type": float, "default": 1.0,   "min": 0.0},
        "onset_limit":        {"type": float, "default": 2.0,   "min": 0.0},
        "peak_search":        {"type": bool,  "default": True},
        "peak_avg":           {"type": float, "default": 0.5,   "min": 0.0},  # #658
        "peak_nstdv":         {"type": float, "default": 1.0,   "min": 0.0},
        "peak_limit":         {"type": float, "default": 3.0,   "min": 0.0},  # #658
        "refractory":         {"type": float, "default": 0.0,   "min": 0.0},
        "xbgn":                 {"type": float, "default": -math.inf},
        "xend":                 {"type": float, "default":  math.inf},
        "max_events":         {"type": int,   "default": 0,        "min": 0},
        "level":              {"type": float, "default": 0.0},  # #656
        "level_given":        {"type": bool,  "default": False},  # #659
        "overwrite":          {"type": bool,  "default": False},  # #656 (was True)
        "results_all_epochs": {"type": bool,  "default": False},
        # As iNM Event tab (#658)
        "search_slope":       {"type": bool,  "default": True},
        "uniqueness_window":  {"type": float, "default": 0.02,  "min": 0.0},
        "search_skip":        {"type": int,   "default": 5,     "min": 0},
        "save_rejected":      {"type": bool,  "default": True},
        # Event1's stepping and its view of the Plot (#659), as iNM
        "view_width":         {"type": float, "default": 50.0,  "min": 0.0},
        "view_fraction":      {"type": float, "default": 0.5,   "min": 0.0, "max": 1.0},
        "search_advance":     {"type": bool,  "default": True},
        "review_advance":     {"type": bool,  "default": True},
        # Event1's Edit (#662), as iNM's FindNextAfterSaving / ...Deleting
        "find_next_after_saving":   {"type": bool, "default": True},
        "find_next_after_deleting": {"type": bool, "default": True},
        # Event2's tables (#666): every column, else the shorter set
        "table_all_columns":  {"type": bool,  "default": False},
        "results_to_history": {"type": bool,  "default": False},
        "results_to_cache":   {"type": bool,  "default": True},
        "results_to_numpy":   {"type": bool,  "default": True},
    }


class NMToolEvent(NMTool):
    """Spontaneous event detection tool.

    Detects spontaneous events (e.g. EPSPs, EPSCs) in NMData arrays using
    one of three algorithms, with optional onset and peak refinement based
    on Kudoh & Taguchi (2002) and Clements & Bekkers (1997).

    After a run (``nm.event.run_selection(...)``), the events are saved in a
    new Event subfolder (e.g. ``Event_Record_A_All_0``, #656) as an event
    table, a row per event: ``EV_x`` (the threshold crossing), ``EV_onset``,
    ``EV_peak``, ``EV_base`` (the baseline average), ``EV_amp`` (the peak's
    value less the baseline) and ``EV_epoch``; the events rejected (an
    onset or peak not found) in a rejection table, ``EVR_x``, ``EVR_onset``,
    ``EVR_peak``, ``EVR_epoch``; and a row per epoch analysed: ``EV_count``,
    ``EV_reject_count``, ``EV_rate``, ``EV_epoch_num``, ``EV_data_names``.
    Events are edited one at a time by :meth:`save_event`,
    :meth:`reject_event` and :meth:`delete_event` (each one command), in
    a run's subfolder or one made by :meth:`new_results`.

    For interactive (GUI) use, :meth:`find_next_event` provides a single-event
    primitive that can be driven event-by-event.

    Attributes:
        algorithm: Detection algorithm. ``"threshold"`` (default), ``"nstdv"``,
            ``"level"`` (#656), or ``"template"``.
        level: The y level of ``"level"`` detection. Default 0.0.
        polarity: ``"positive"`` (default) or ``"negative"``.
        threshold: Amplitude threshold above baseline (algorithm="threshold"). Default 1.0.
        nstdv: N×stdv threshold above baseline (algorithm="nstdv"). Default 4.0.
        baseline_avg: Baseline window size (x-units). Default 4.0.
        baseline_dt: Detection window after t0 (x-units). Default 2.0.
        template: User-supplied 1-D numpy template (algorithm="template").
            Should contain only the event shape — the baseline is prepended
            automatically via *template_baseline*. Not TOML-serializable;
            set directly on the instance.
        criterion_threshold: Criterion threshold for template matching. Default 4.0.
        template_baseline: Baseline window (x-units) prepended to the template as
            zeros before matching. Detected times are shifted forward by this
            amount to recover the true event onset. Default 0.0.
        onset_search: Enable onset refinement. Default True.
        onset_avg: Onset window (x-units). Default 0.5.
        onset_nstdv: Onset N×stdv. Default 1.0.
        onset_limit: Max backward onset search (x-units). Default 2.0.
        peak_search: Enable peak refinement. Default True.
        peak_avg: Peak window (x-units). Default 0.5.
        peak_nstdv: Peak N×stdv. Default 1.0.
        peak_limit: Max forward peak search (x-units). Default 3.0.
        search_slope, uniqueness_window, search_skip, save_rejected: as
            iNM Event tab (#658), see :class:`NMToolEventConfig`.
        refractory: Minimum inter-event interval (x-units). Default 0.0.
        xbgn: Search start (x-units). Default ``-inf``.
        xend: Search end (x-units). Default ``+inf``.
        max_events: Stop after this many accepted events per epoch. 0 means
            no limit (default). Useful for debugging and GUI use.
    """

    TOOLFOLDER_PREFIX = "Event_"  # its results subfolders (#656)
    # The event table and the rejection table (#656): their columns
    # Each time with its data value (#658): EV_x, EV_y, EV_onset, EV_onset_y...
    EVENT_COLUMNS = ("x", "y", "onset", "onset_y", "peak", "peak_y", "base", "amp", "epoch")
    REJECT_COLUMNS = ("x", "y", "onset", "onset_y", "peak", "peak_y", "epoch")
    ROW_ARRAYS = ("EV_count", "EV_reject_count", "EV_rate", "EV_epoch_num",
                  "EV_data_names")

    def __init__(self) -> None:
        super().__init__(name="event")
        self._config = NMToolEventConfig()
        self._results_all_epochs: bool = self._config.results_all_epochs
        self._manual = False  # new_results: rows written, nothing detected (#656)

        self._overwrite          = self._config.overwrite
        self._results_to_history = self._config.results_to_history
        self._results_to_cache   = self._config.results_to_cache
        self._results_to_numpy   = self._config.results_to_numpy

        c = self._config  # the defaults, in one place (#658)
        self.__algorithm:     str   = c.algorithm
        self.__polarity:      str   = c.polarity
        self.__threshold:     float = c.threshold
        self.__nstdv:         float = c.nstdv
        self.__baseline_avg:  float = c.baseline_avg
        self.__baseline_dt:   float = c.baseline_dt
        self.__template:          np.ndarray | None = None
        self.__criterion_threshold: float = c.criterion_threshold
        self.__template_baseline:   float = c.template_baseline
        self.__onset_search:  bool  = c.onset_search
        self.__onset_avg:     float = c.onset_avg
        self.__onset_nstdv:   float = c.onset_nstdv
        self.__onset_limit:   float = c.onset_limit
        self.__peak_search:   bool  = c.peak_search
        self.__peak_avg:      float = c.peak_avg
        self.__peak_nstdv:    float = c.peak_nstdv
        self.__peak_limit:    float = c.peak_limit
        self.__refractory:    float = c.refractory
        self.__max_events:    int   = c.max_events
        self.__level:         float = c.level  # #656
        self._level_given = False  # set by a script, typed, dragged or suggested (#659)
        self.__search_slope:  bool  = c.search_slope  # #658
        self.__uniqueness_window: float = c.uniqueness_window
        self.__search_skip:   int   = c.search_skip
        self.__save_rejected: bool  = c.save_rejected

        self._xbgn = self._config.xbgn
        self._xend = self._config.xend

        # Match criterion cache — keyed by (id(data.nparray), template_baseline)
        self._match_criterion_cache_id: tuple | None      = None
        self._match_criterion_cache:    np.ndarray | None = None

        # Internal run state — reset by run_init()
        self._detect_times:    list[list[float]]           = []
        self._onset_times:     list[list[float | None]]    = []
        self._peak_times:      list[list[float | None]]    = []
        self._reject_times:    list[list[float]]           = []
        self._match_criterion: list[np.ndarray | None]     = []
        self._epoch_names:     list[str]                   = []
        self._detected_xunits: str | None                  = None
        self._toolfolder:      NMToolFolder | None         = None

    # ------------------------------------------------------------------
    # Properties

    @property
    def algorithm(self) -> str:
        """Detection algorithm: ``'threshold'``, ``'nstdv'``, or ``'template'``."""
        return self.__algorithm

    @algorithm.setter
    def algorithm(self, value: str) -> None:
        self._algorithm_set(value)

    @nmch.records_command
    def _algorithm_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "algorithm", "string"))
        if value not in _VALID_ALGORITHMS:
            raise ValueError(
                "algorithm must be one of %s, got %r"
                % (sorted(_VALID_ALGORITHMS), value)
            )
        self.__algorithm = value
        nmh.history("set algorithm=%r" % self.__algorithm, quiet=quiet)
        nmch.add_nm_command("%s.algorithm = %r" % (self._name, self.__algorithm))

    @property
    def polarity(self) -> str:
        """Event polarity: ``'negative'`` or ``'positive'``."""
        return self.__polarity

    @polarity.setter
    def polarity(self, value: str) -> None:
        self._polarity_set(value)

    @nmch.records_command
    def _polarity_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "polarity", "string"))
        if value not in _VALID_POLARITIES:
            raise ValueError(
                "polarity must be one of %s, got %r"
                % (sorted(_VALID_POLARITIES), value)
            )
        self.__polarity = value
        nmh.history("set polarity=%r" % self.__polarity, quiet=quiet)
        nmch.add_nm_command("%s.polarity = %r" % (self._name, self.__polarity))

    @property
    def threshold(self) -> float:
        """Amplitude threshold (algorithm='threshold')."""
        return self.__threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold_set(value)

    @nmch.records_command
    def _threshold_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "threshold", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("threshold must be >= 0, got %g" % value)
        self.__threshold = value
        nmh.history("set threshold=%g" % self.__threshold, quiet=quiet)
        nmch.add_nm_command("%s.threshold = %r" % (self._name, self.__threshold))

    @property
    def nstdv(self) -> float:
        """N×stdv threshold (algorithm='nstdv')."""
        return self.__nstdv

    @nstdv.setter
    def nstdv(self, value: float) -> None:
        self._nstdv_set(value)

    @nmch.records_command
    def _nstdv_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "nstdv", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("nstdv must be >= 0, got %g" % value)
        self.__nstdv = value
        nmh.history("set nstdv=%g" % self.__nstdv, quiet=quiet)
        nmch.add_nm_command("%s.nstdv = %r" % (self._name, self.__nstdv))

    @property
    def baseline_avg(self) -> float:
        """Baseline averaging window size (x-units)."""
        return self.__baseline_avg

    @baseline_avg.setter
    def baseline_avg(self, value: float) -> None:
        self._baseline_avg_set(value)

    @nmch.records_command
    def _baseline_avg_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "baseline_avg", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("baseline_avg must be >= 0, got %g" % value)
        self.__baseline_avg = value
        nmh.history("set baseline_avg=%g" % self.__baseline_avg, quiet=quiet)
        nmch.add_nm_command(
            "%s.baseline_avg = %r" % (self._name, self.__baseline_avg)
        )

    @property
    def baseline_dt(self) -> float:
        """Detection window after baseline midpoint (x-units)."""
        return self.__baseline_dt

    @baseline_dt.setter
    def baseline_dt(self, value: float) -> None:
        self._baseline_dt_set(value)

    @nmch.records_command
    def _baseline_dt_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "baseline_dt", "float"))
        value = float(value)
        if value <= 0:
            raise ValueError("baseline_dt must be > 0, got %g" % value)
        self.__baseline_dt = value
        nmh.history("set baseline_dt=%g" % self.__baseline_dt, quiet=quiet)
        nmch.add_nm_command(
            "%s.baseline_dt = %r" % (self._name, self.__baseline_dt)
        )

    @property
    def template(self) -> np.ndarray | None:
        """User-supplied event template (numpy array, algorithm='template')."""
        return self.__template

    @template.setter
    def template(self, value: np.ndarray | None) -> None:
        self._template_set(value)

    @nmch.records_command
    def _template_set(
        self, value: np.ndarray | None, quiet: bool = nmc.QUIET
    ) -> None:
        if value is not None and not isinstance(value, np.ndarray):
            raise TypeError(
                nmu.type_error_str(value, "template", "numpy.ndarray or None")
            )
        if value is not None and value.ndim != 1:
            raise ValueError("template must be 1-D, got shape %s" % str(value.shape))
        self.__template = value
        n = len(value) if value is not None else 0
        nmh.history("set template (n=%d)" % n, quiet=quiet)
        nmch.add_nm_command("%s.template = <array n=%d>" % (self._name, n))

    @property
    def criterion_threshold(self) -> float:
        """Match-criterion detection threshold (algorithm='template'). Default 4.0."""
        return self.__criterion_threshold

    @criterion_threshold.setter
    def criterion_threshold(self, value: float) -> None:
        self._criterion_threshold_set(value)

    @nmch.records_command
    def _criterion_threshold_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "criterion_threshold", "float"))
        value = float(value)
        if value <= 0:
            raise ValueError("criterion_threshold must be > 0, got %g" % value)
        self.__criterion_threshold = value
        nmh.history("set criterion_threshold=%g" % self.__criterion_threshold, quiet=quiet)
        nmch.add_nm_command(
            "%s.criterion_threshold = %r" % (self._name, self.__criterion_threshold)
        )

    @property
    def template_baseline(self) -> float:
        """Baseline window (x-units) prepended to template as zeros before matching.

        The criterion crossing occurs at the start of this baseline window, so
        detected times are shifted forward by *template_baseline* to recover the
        true event onset. Default 0.0 (no baseline prepended).
        """
        return self.__template_baseline

    @template_baseline.setter
    def template_baseline(self, value: float) -> None:
        self._template_baseline_set(value)

    @nmch.records_command
    def _template_baseline_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "template_baseline", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("template_baseline must be >= 0, got %g" % value)
        self.__template_baseline = value
        nmh.history("set template_baseline=%g" % self.__template_baseline, quiet=quiet)
        nmch.add_nm_command(
            "%s.template_baseline = %r" % (self._name, self.__template_baseline)
        )

    @property
    def onset_search(self) -> bool:
        """Enable backward onset search after each detection."""
        return self.__onset_search

    @onset_search.setter
    def onset_search(self, value: bool) -> None:
        self._onset_search_set(value)

    @nmch.records_command
    def _onset_search_set(self, value: bool, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "onset_search", "bool"))
        self.__onset_search = value
        nmh.history("set onset_search=%r" % self.__onset_search, quiet=quiet)
        nmch.add_nm_command(
            "%s.onset_search = %r" % (self._name, self.__onset_search)
        )

    @property
    def onset_avg(self) -> float:
        """Onset sliding window size (x-units)."""
        return self.__onset_avg

    @onset_avg.setter
    def onset_avg(self, value: float) -> None:
        self._onset_avg_set(value)

    @nmch.records_command
    def _onset_avg_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "onset_avg", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("onset_avg must be >= 0, got %g" % value)
        self.__onset_avg = value
        nmh.history("set onset_avg=%g" % self.__onset_avg, quiet=quiet)
        nmch.add_nm_command("%s.onset_avg = %r" % (self._name, self.__onset_avg))

    @property
    def onset_nstdv(self) -> float:
        """Onset N×stdv."""
        return self.__onset_nstdv

    @onset_nstdv.setter
    def onset_nstdv(self, value: float) -> None:
        self._onset_nstdv_set(value)

    @nmch.records_command
    def _onset_nstdv_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "onset_nstdv", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("onset_nstdv must be >= 0, got %g" % value)
        self.__onset_nstdv = value
        nmh.history("set onset_nstdv=%g" % self.__onset_nstdv, quiet=quiet)
        nmch.add_nm_command(
            "%s.onset_nstdv = %r" % (self._name, self.__onset_nstdv)
        )

    @property
    def onset_limit(self) -> float:
        """Max backward onset search distance (x-units)."""
        return self.__onset_limit

    @onset_limit.setter
    def onset_limit(self, value: float) -> None:
        self._onset_limit_set(value)

    @nmch.records_command
    def _onset_limit_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "onset_limit", "float"))
        value = float(value)
        if value <= 0:
            raise ValueError("onset_limit must be > 0, got %g" % value)
        self.__onset_limit = value
        nmh.history("set onset_limit=%g" % self.__onset_limit, quiet=quiet)
        nmch.add_nm_command(
            "%s.onset_limit = %r" % (self._name, self.__onset_limit)
        )

    @property
    def peak_search(self) -> bool:
        """Enable forward peak search after each detection."""
        return self.__peak_search

    @peak_search.setter
    def peak_search(self, value: bool) -> None:
        self._peak_search_set(value)

    @nmch.records_command
    def _peak_search_set(self, value: bool, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "peak_search", "bool"))
        self.__peak_search = value
        nmh.history("set peak_search=%r" % self.__peak_search, quiet=quiet)
        nmch.add_nm_command(
            "%s.peak_search = %r" % (self._name, self.__peak_search)
        )

    @property
    def peak_avg(self) -> float:
        """Peak sliding window size (x-units)."""
        return self.__peak_avg

    @peak_avg.setter
    def peak_avg(self, value: float) -> None:
        self._peak_avg_set(value)

    @nmch.records_command
    def _peak_avg_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "peak_avg", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("peak_avg must be >= 0, got %g" % value)
        self.__peak_avg = value
        nmh.history("set peak_avg=%g" % self.__peak_avg, quiet=quiet)
        nmch.add_nm_command("%s.peak_avg = %r" % (self._name, self.__peak_avg))

    @property
    def peak_nstdv(self) -> float:
        """Peak N×stdv."""
        return self.__peak_nstdv

    @peak_nstdv.setter
    def peak_nstdv(self, value: float) -> None:
        self._peak_nstdv_set(value)

    @nmch.records_command
    def _peak_nstdv_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "peak_nstdv", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("peak_nstdv must be >= 0, got %g" % value)
        self.__peak_nstdv = value
        nmh.history("set peak_nstdv=%g" % self.__peak_nstdv, quiet=quiet)
        nmch.add_nm_command(
            "%s.peak_nstdv = %r" % (self._name, self.__peak_nstdv)
        )

    @property
    def peak_limit(self) -> float:
        """Max forward peak search distance (x-units)."""
        return self.__peak_limit

    @peak_limit.setter
    def peak_limit(self, value: float) -> None:
        self._peak_limit_set(value)

    @nmch.records_command
    def _peak_limit_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "peak_limit", "float"))
        value = float(value)
        if value <= 0:
            raise ValueError("peak_limit must be > 0, got %g" % value)
        self.__peak_limit = value
        nmh.history("set peak_limit=%g" % self.__peak_limit, quiet=quiet)
        nmch.add_nm_command(
            "%s.peak_limit = %r" % (self._name, self.__peak_limit)
        )

    @property
    def refractory(self) -> float:
        """Minimum inter-event interval (x-units)."""
        return self.__refractory

    @refractory.setter
    def refractory(self, value: float) -> None:
        self._refractory_set(value)

    @nmch.records_command
    def _refractory_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "refractory", "float"))
        value = float(value)
        if value < 0:
            raise ValueError("refractory must be >= 0, got %g" % value)
        self.__refractory = value
        nmh.history("set refractory=%g" % self.__refractory, quiet=quiet)
        nmch.add_nm_command(
            "%s.refractory = %r" % (self._name, self.__refractory)
        )

    @property
    def max_events(self) -> int:
        """Max accepted events per epoch (0 = no limit)."""
        return self.__max_events

    @max_events.setter
    def max_events(self, value: int) -> None:
        self._max_events_set(value)

    @nmch.records_command
    def _max_events_set(self, value: int, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(nmu.type_error_str(value, "max_events", "int"))
        if value < 0:
            raise ValueError("max_events must be >= 0, got %d" % value)
        self.__max_events = value
        nmh.history("set max_events=%d" % self.__max_events, quiet=quiet)
        nmch.add_nm_command("%s.max_events = %r" % (self._name, self.__max_events))

    # ------------------------------------------------------------------
    # Helpers

    def _get_match_criterion(self, data: NMData) -> np.ndarray | None:
        """Return the match template criterion array for *data*, using a cache.

        Normalizes ``self.template`` to [0, 1] and calls
        ``nm_math.match_template()`` only when the data array has changed
        since the last call (detected via ``id(data.nparray)``).  Returns
        ``None`` when ``algorithm != "template"`` or ``template`` is unset.
        """
        if self.__algorithm != "template" or self.__template is None:
            return None
        arr = data.nparray
        if arr is None:
            return None
        cache_key = (id(arr), self.__template_baseline)
        if cache_key != self._match_criterion_cache_id:
            tpl = self.__template.astype(float, copy=True)
            tpl_min, tpl_max = tpl.min(), tpl.max()
            if tpl_max != tpl_min:
                tpl = (tpl - tpl_min) / (tpl_max - tpl_min)
            if self.__template_baseline > 0:
                xdelta = data.xscale.delta
                if not xdelta:
                    raise ValueError(
                        "cannot prepend template baseline: xscale.delta is zero or unset"
                    )
                n_base = max(1, round(self.__template_baseline / xdelta))
                tpl = np.concatenate([np.zeros(n_base), tpl])
            self._match_criterion_cache    = nm_math.match_template(arr, tpl)
            self._match_criterion_cache_id = cache_key
        return self._match_criterion_cache

    @property
    def toolfolder(self) -> NMToolFolder | None:
        """The Event subfolder the most recent run wrote, if any (#656)."""
        return self._toolfolder

    @property
    def level(self) -> float:
        """The y level of ``"level"`` detection (#656)."""
        return self.__level

    @level.setter
    def level(self, value: float) -> None:
        self._level_set(value)

    @nmch.records_command
    def _level_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "level", "float"))
        if not math.isfinite(value):
            raise ValueError("level: %r" % value)
        self.__level = float(value)
        self._level_given = True
        nmch.add_nm_command("%s.level = %r" % (self._name, self.__level))

    @property
    def level_given(self) -> bool:
        """A level was set (by a script, typed, dragged or suggested): else
        the default 0, which suits few traces, and Event1 suggests one (#659)."""
        return self._level_given

    # Suggest a level this many noise SDs from the baseline (#659)
    SUGGEST_NOISE_FACTOR = 5.0

    def suggest_level(self, data: NMData, polarity: str | None = None,
                      xbgn: float | None = None, xend: float | None = None) -> float | None:
        """A level for *data*'s events (#659), not set: the baseline (the
        median) + 5 × noise (the median absolute deviation / 0.6745), below
        it for negative events; just outside the noise, so small events are
        found too. Within *xbgn* to *xend* (default: the tool's), rounded to
        3 significant figures of its distance from the baseline. None if
        *data* is flat (or has no values)."""
        polarity = self.__polarity if polarity is None else polarity
        if polarity not in _VALID_POLARITIES:
            raise ValueError("polarity: %r" % polarity)
        lo = self._xbgn if xbgn is None else xbgn
        hi = self._xend if xend is None else xend
        y = _values_in(data, lo, hi)
        if y.size == 0:
            return None
        baseline = float(np.median(y))
        distance = self.SUGGEST_NOISE_FACTOR * trace_noise(data, lo, hi)
        if not distance > 0:
            return None  # flat: no events nor noise
        level = baseline - distance if polarity == "negative" else baseline + distance
        digits = 2 - int(math.floor(math.log10(distance)))
        return float(round(level, digits))

    @property
    def results_all_epochs(self) -> bool:
        """A data series run's per-epoch rows: a row per epoch of the series
        (NaN where not analysed), as Spike's; else a row per epoch analysed."""
        return self._results_all_epochs

    @results_all_epochs.setter
    def results_all_epochs(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "results_all_epochs", "bool"))
        self._results_all_epochs = value

    # As iNM Event tab (#658): each recorded as a command

    def _set_option(self, name: str, value, kind, check=None) -> None:
        if kind is bool:
            ok = isinstance(value, bool)
        elif kind is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not ok:
            raise TypeError(nmu.type_error_str(value, name, kind.__name__))
        value = kind(value)
        if check is not None and not check(value):
            raise ValueError("%s: %r" % (name, value))
        setattr(self, "_NMToolEvent__" + name, value)
        nmch.add_nm_command("%s.%s = %r" % (self._name, name, value))

    @property
    def search_slope(self) -> bool:
        """Threshold and Nstdv: a crossing counts only on the event's slope."""
        return self.__search_slope

    @search_slope.setter
    @nmch.records_command
    def search_slope(self, value: bool) -> None:
        self._set_option("search_slope", value, bool)

    @property
    def uniqueness_window(self) -> float:
        """An event within this (x units) of a saved one is the same event."""
        return self.__uniqueness_window

    @uniqueness_window.setter
    @nmch.records_command
    def uniqueness_window(self, value: float) -> None:
        self._set_option("uniqueness_window", value, float,
                         lambda v: math.isfinite(v) and v >= 0)

    @property
    def search_skip(self) -> int:
        """Points past an event's crossing the next search starts at."""
        return self.__search_skip

    @search_skip.setter
    @nmch.records_command
    def search_skip(self, value: int) -> None:
        self._set_option("search_skip", value, int, lambda v: v >= 0)

    @property
    def save_rejected(self) -> bool:
        """A run keeps the rejection table."""
        return self.__save_rejected

    @save_rejected.setter
    @nmch.records_command
    def save_rejected(self, value: bool) -> None:
        self._set_option("save_rejected", value, bool)

    # What reset() resets: Event1's detection settings (not its Settings ›
    # Event preferences, e.g. refractory, search skip)
    RESET_KEYS = ("algorithm", "polarity", "threshold", "nstdv", "level", "baseline_avg",
                  "baseline_dt", "onset_search", "onset_avg", "onset_nstdv", "onset_limit",
                  "peak_search", "peak_avg", "peak_nstdv", "peak_limit")

    @nmch.records_command
    def reset(self) -> None:
        """Reset the detection settings to their defaults (#666): the
        algorithm, polarity, threshold, nstdv, level (not given, so Event1
        suggests one again), baseline, onset and peak searches, and X
        begin / X end. The preferences (e.g. refractory, search skip,
        uniqueness window) are kept. One command::

            nm.event.reset()
        """
        defaults = NMToolEventConfig()
        for key in self.RESET_KEYS:
            setattr(self, "_NMToolEvent__" + key, getattr(defaults, key))
        self._level_given = False
        self._xbgn, self._xend = defaults.xbgn, defaults.xend
        nmch.add_nm_command("%s.reset()" % self._name)

    def next_search_x(self, data: NMData, event_x: float) -> float:
        """Where the search after an event at *event_x* starts (#658): the
        search skip's points past it (at least one), so Find next doesn't
        find the same event again; or the refractory period past it, if
        that's further (#659), so Find next finds the events a run would."""
        delta = abs(float(data.xscale.delta or 1.0))
        return float(event_x) + max(max(self.__search_skip, 1) * delta,
                                    self.__refractory)

    def _detection_value(self) -> float:
        """Return the active detection value for the current algorithm."""
        if self.__algorithm == "nstdv":
            return self.__nstdv
        if self.__algorithm == "level":
            return self.__level
        return self.__threshold  # "threshold" or "template" (ignored by template path)

    def _add_note(self, data: NMData, text: str) -> None:
        notes = getattr(data, "notes", None)
        if notes is not None:
            notes.add(text, readonly=True)  # a record of what was done (#505)

    # ------------------------------------------------------------------
    # Lifecycle

    def run_init(self) -> bool:
        """Reset internal state and validate template if needed."""
        if (self.__algorithm == "template" and self.__template is None
                and not self._manual):
            raise ValueError(
                "template must be set before running algorithm='template'"
            )
        self._events: list[list[dict]] = []   # each epoch's accepted events
        self._rejects: list[list[dict]] = []  # and rejected ones
        # How many were rejected, kept or not (Save rejected off, #666)
        self._reject_counts: list[int] = []
        self._match_criterion = []
        self._epoch_names = []
        self._epoch_numbers: list[int | None] = []
        self._positions: list[int | None] = []
        self._run_epoch_numbers: list[int] | None = None
        self._durations: list[float] = []
        self._detected_xunits = None
        self._detected_yunits = None
        self._transforms: list[str] = []
        self._toolfolder = None
        return True

    def run(self) -> bool:
        """Find events in the current NMData array, as plotted (its channel's
        filters and transforms, as Spike and Stats): each accepted event's
        x, onset, peak, baseline and amplitude, and the rejected ones (an
        onset or peak not found).

        Returns:
            True on success.
        """
        self._last_added = False  # for discard_last
        source = self.data
        if not isinstance(source, NMData):
            raise RuntimeError("no data selected")
        if source.nparray is None:
            return True
        data = self.transformed_data() or source
        if data is not source and self.channel is not None:
            steps = self.channel.transform_str()
            if steps not in self._transforms:
                self._transforms.append(steps)
        if self._detected_xunits is None:
            self._detected_xunits = data.xscale.units
            self._detected_yunits = data.yscale.units
        if self._manual:  # new_results (#656): a row, no events yet
            events, rejects, criterion = [], [], None
        else:
            events, rejects, criterion = self._detect(data, self._xbgn, self._xend,
                                                      self.__max_events)
        # Counted in EV_reject_count, kept or not (#666): Save rejected off
        # leaves out the rejection table, not the count (iNM SaveRejected, #658)
        self._reject_counts.append(len(rejects))
        if not self.__save_rejected:
            rejects = []
        self._events.append(events)
        self._rejects.append(rejects)
        self._match_criterion.append(criterion)
        self._epoch_names.append(source.name)
        epoch = self.epoch if self.dataseries is not None else None
        self._epoch_numbers.append(epoch.number if epoch is not None else None)
        self._positions.append(self._epoch_position())
        self._durations.append(self._searched(data))
        self._last_added = True
        return True

    def _detect(self, data: NMData, xbgn: float, xend: float,
                max_events: int = 0) -> tuple[list[dict], list[dict], np.ndarray | None]:
        """*data*'s events from *xbgn* to *xend* with the tool's settings:
        (accepted, rejected, match criterion); each event a dict of x,
        onset, peak (NaN if not searched or found), base and amp."""
        res = find_events_nmdata(
            data,
            algorithm=self.__algorithm,
            polarity=self.__polarity,
            value=self._detection_value(),
            baseline_avg=self.__baseline_avg,
            baseline_dt=self.__baseline_dt,
            template=self.__template,
            criterion_threshold=self.__criterion_threshold,
            template_baseline=self.__template_baseline,
            refractory=self.__refractory,
            xbgn=xbgn,
            xend=xend,
            onset_search=self.__onset_search,
            onset_avg=self.__onset_avg,
            onset_nstdv=self.__onset_nstdv,
            onset_limit=self.__onset_limit,
            peak_search=self.__peak_search,
            peak_avg=self.__peak_avg,
            peak_nstdv=self.__peak_nstdv,
            peak_limit=self.__peak_limit,
            max_events=max_events,
            match_criterion=self._get_match_criterion(data),
            search_slope=self.__search_slope,
        )
        events = [self._event(data, x, onset, peak) for x, onset, peak in zip(
            res["detect_times"], res["onset_times"], res["peak_times"])]
        rejects = [_with_y(data, {"x": float(x), "onset": _nan(onset), "peak": _nan(peak)})
                   for x, onset, peak in zip(res["reject_times"],
                                             res["reject_onset_times"],
                                             res["reject_peak_times"])]
        return events, rejects, res["match_criterion"]

    def _event(self, data: NMData, x: float, onset, peak) -> dict:
        """An accepted event at *x*: its onset and peak (NaN if not searched
        or found), its baseline (the average over the baseline window,
        baseline_avg wide, centred baseline_dt before *x*; the point there,
        if 0) and amplitude (the data at its peak less its baseline; NaN
        without a peak), #656."""
        base = event_baseline(data, x, self.__baseline_avg, self.__baseline_dt)
        peak = _nan(peak)
        amp = math.nan
        if math.isfinite(peak) and math.isfinite(base):
            y = _y_at(data, peak)
            amp = y - base if math.isfinite(y) else math.nan
        return _with_y(data, {"x": float(x), "onset": _nan(onset), "peak": peak,
                              "base": base, "amp": amp})

    def discard_last(self) -> None:
        """Drop the events of the data array :meth:`run` just analysed (an
        epoch omitted from the run, #472)."""
        if not getattr(self, "_last_added", False):
            return
        self._last_added = False
        for values in (self._events, self._rejects, self._reject_counts,
                       self._match_criterion,
                       self._epoch_names, self._epoch_numbers, self._positions,
                       self._durations):
            if values:
                values.pop()

    def _epoch_position(self) -> int | None:
        """The current epoch's position in its data series (E0 is 0), or None
        outside a data series; notes the series' epoch numbers."""
        series, epoch = self.dataseries, self.epoch
        if series is None or epoch is None:
            return None
        names = list(series.epochs.keys())
        if epoch.name not in names:
            return None
        self._run_epoch_numbers = [e.number for e in series.epochs.values()]
        return names.index(epoch.name)

    def _all_epoch_rows(self) -> list[int] | None:
        """With results_all_epochs, each row's position among the series'
        epochs, if every row has its own; else None."""
        positions = self._positions
        if (not self._results_all_epochs or not self._run_epoch_numbers
                or len(positions) != len(self._epoch_names)
                or any(p is None for p in positions)
                or len(set(positions)) != len(positions)):
            return None
        return positions  # type: ignore[return-value]

    def _searched(self, data: NMData, xbgn: float | None = None,
                  xend: float | None = None) -> float:
        """The length of *data*'s x range searched (within xbgn to xend), for
        the rate; NaN if unknown."""
        size = data.nparray.size
        if size == 0:
            return math.nan
        first, last = data.get_xvalue(0), data.get_xvalue(size - 1)
        if first is None or last is None:
            return math.nan
        if data.xarray is None:
            interval = abs(float(data.xscale.delta))
        elif size > 1:
            interval = abs(float(last) - float(data.get_xvalue(size - 2)))
        else:
            return math.nan
        lo, hi = sorted((float(first), float(last)))
        hi += interval
        bgn, end = sorted((self._xbgn if xbgn is None else xbgn,
                           self._xend if xend is None else xend))
        return max(min(hi, end) - max(lo, bgn), 0.0)

    def run_finish(self) -> bool:
        """Persist results via the enabled output sinks.

        Returns:
            True on success.
        """
        if not self._epoch_names:
            return True
        if self._manual:  # new_results (#656): its subfolder only
            self._write_results_to_numpy()
            return True
        if self._results_to_history:
            self._write_results_to_history()
        if self._results_to_cache:
            self._write_results_to_cache()
        if self._results_to_numpy:
            self._write_results_to_numpy()
        return True

    # ------------------------------------------------------------------
    # Output sinks

    def _run_note(self) -> str:
        """How the run was made, for its subfolder, e.g. "NMEvent: Record,
        channel A, epochs all (n=3); threshold 10, negative; baseline avg 4,
        dt 2; onset avg 1, nstdv 1, limit 2; peak avg 1, nstdv 1, limit 4;
        x -inf to inf; refractory 0"."""
        alg = self.__algorithm
        value = {"threshold": self.__threshold, "nstdv": self.__nstdv,
                 "level": self.__level, "template": self.__criterion_threshold}[alg]
        parts = ["NMEvent: " + self._run_scope(len(self._epoch_names)),
                 "%s %g, %s" % (alg, value, self.__polarity),
                 "baseline avg %g, dt %g" % (self.__baseline_avg, self.__baseline_dt)]
        if self.__onset_search:
            parts.append("onset avg %g, nstdv %g, limit %g" % (
                self.__onset_avg, self.__onset_nstdv, self.__onset_limit))
        if self.__peak_search:
            parts.append("peak avg %g, nstdv %g, limit %g" % (
                self.__peak_avg, self.__peak_nstdv, self.__peak_limit))
        parts.append("x %g to %g" % (self._xbgn, self._xend))
        parts.append("refractory %g" % self.__refractory)
        if alg == "template":
            parts.append("template baseline %g" % self.__template_baseline)
        if self._manual:
            parts.append("manual")
        if self._transforms:
            parts.append("channel transform: %s" % "; ".join(self._transforms))
        return "; ".join(parts)

    def _row_numbers(self) -> list[int]:
        """Each row's epoch number (EV_epoch_num, EV_epoch): its epoch's in
        the data series, or the row's index when not all rows have one (or
        two rows share one)."""
        numbers = self._epoch_numbers
        if (numbers and all(n is not None for n in numbers)
                and len(set(numbers)) == len(numbers)):
            return [int(n) for n in numbers]
        return list(range(len(self._epoch_names)))

    def _write_results_to_numpy(self) -> NMToolFolder | None:
        """The run's subfolder (``Event_{series}_{channel}_{epochs}_N``,
        #656): its note (how the run was made), the event table (``EV_x``,
        ``EV_onset``, ``EV_peak``, ``EV_base``, ``EV_amp``, ``EV_epoch``:
        a row per event, in epoch then time order), the rejection table
        (``EVR_x``, ``EVR_onset``, ``EVR_peak``, ``EVR_epoch``) and a row per
        epoch analysed: ``EV_count``, ``EV_reject_count``, ``EV_rate``
        (events per second, over the x range searched; per x unit for other
        units), ``EV_epoch_num``, ``EV_data_names``. Template matching: also
        ``EV_template``.

        Returns:
            The subfolder, or None if no folder is set.
        """
        if not isinstance(self.folder, NMFolder):
            return None
        self._toolfolder = self._make_toolfolder(
            self.TOOLFOLDER_PREFIX.rstrip("_"), overwrite=self._overwrite)
        f = self._toolfolder
        f.notes.add(self._run_note(), readonly=True)  # how the results were made
        xunits, yunits = self._detected_xunits or "", self._detected_yunits or ""
        if self.__algorithm == "template" and self.__template is not None:
            tpl = self.__template.astype(float, copy=True)
            tmin, tmax = tpl.min(), tpl.max()
            if tmax != tmin:
                tpl = (tpl - tmin) / (tmax - tmin)
            f.data.new("EV_template", nparray=tpl,
                       yscale={"label": "Normalized template", "units": ""})
        numbers = self._row_numbers()
        events = [dict(e, epoch=float(n)) for es, n in zip(self._events, numbers) for e in es]
        rejects = [dict(r, epoch=float(n)) for rs, n in zip(self._rejects, numbers)
                   for r in rs]
        _write_table(f, "EV_", self.EVENT_COLUMNS, events, xunits, yunits)
        _write_table(f, "EVR_", self.REJECT_COLUMNS, rejects, xunits, yunits)
        factor, rate_units = _rate_units(xunits)
        rows = {
            "EV_count": [float(len(es)) for es in self._events],
            "EV_reject_count": [float(n) for n in self._reject_counts],
            "EV_rate": [len(es) / d * factor if math.isfinite(d) and d > 0 else math.nan
                        for es, d in zip(self._events, self._durations)],
        }
        names = list(self._epoch_names)
        positions = self._all_epoch_rows()
        if positions is not None:  # a row per epoch of the series
            n = len(self._run_epoch_numbers)
            for key, values in rows.items():
                padded = [math.nan] * n
                for position, value in zip(positions, values):
                    padded[position] = value
                rows[key] = padded
            padded_names = [""] * n
            for position, name in zip(positions, names):
                padded_names[position] = name
            names, numbers = padded_names, list(self._run_epoch_numbers)
        yscales = {"EV_count": {"label": "Events"},
                   "EV_reject_count": {"label": "Rejected events"},
                   "EV_rate": {"label": "Rate", "units": rate_units}}
        for name, values in rows.items():
            f.data.new(name, nparray=np.array(values, dtype=float), yscale=yscales[name])
        f.data.new("EV_epoch_num", nparray=np.array(numbers, dtype=int))
        f.data.new("EV_data_names", nparray=np.array(names, dtype=object))
        return f

    def _write_results_to_cache(self) -> None:
        """Save results dict to folder.toolresults."""
        if not isinstance(self.folder, NMFolder):
            return
        results = {name: {"events": es, "rejects": rs}
                   for name, es, rs in zip(self._epoch_names, self._events, self._rejects)}
        self.folder.toolresults_save("event", results)

    def _write_results_to_history(self) -> None:
        """Print event counts to the history log."""
        for name, es, n in zip(self._epoch_names, self._events, self._reject_counts):
            nmh.history("event: %s: %d accepted, %d rejected" % (name, len(es), n))

    # ------------------------------------------------------------------
    # Interactive (GUI) primitive

    def find_next_event(
        self,
        data: NMData,
        start_x: float,
    ) -> dict | None:
        """Find the next single event at or after *start_x*: the first one the
        search reaches, accepted or rejected (an onset or peak not found).

        Uses the same detection parameters as :meth:`run`. The building block
        for event-by-event detection (Event1's Find next) and for
        :meth:`save_event` and :meth:`reject_event`.

        Args:
            data: NMData array to search.
            start_x: X-time to start searching from (x-units).

        Returns:
            Dict with keys ``"t_event"``, ``"t_onset"`` and ``"t_peak"``
            (float or None), ``"base"`` and ``"amp"`` (float, NaN if not
            found; #656), ``"y"``, ``"onset_y"``, ``"peak_y"`` (the data at
            each, NaN if not found; #658), ``"accepted"`` (bool) and ``"match_criterion"``
            (np.ndarray or None for template). None if no event is found.
        """
        if data.nparray is None:
            return None
        events, rejects, criterion = self._detect(data, start_x, self._xend, max_events=1)
        first = None
        if events:
            first = (events[0], True)
        if rejects and (first is None or rejects[0]["x"] < first[0]["x"]):
            first = (rejects[0], False)
        if first is None:
            return None
        event, accepted = first
        if not accepted:  # its baseline and amplitude, as an accepted one's
            event = self._event(data, event["x"], _none(event["onset"]),
                                _none(event["peak"]))
        return {
            "t_event": event["x"],
            "t_onset": _none(event["onset"]),
            "t_peak": _none(event["peak"]),
            "base": event["base"],
            "amp": event["amp"],
            "y": event["y"],  # the data at each (#658), NaN if not found
            "onset_y": event["onset_y"],
            "peak_y": event["peak_y"],
            "accepted": accepted,
            "match_criterion": criterion,
        }

    # ------------------------------------------------------------------
    # Editing a subfolder's events (#656): Event1's Edit

    def as_plotted(self, data: NMData) -> NMData:
        """*data* as it's analysed: with its channel's filters and
        transforms, if it's a channel's (the Plot's view, as a run)."""
        folder = getattr(data, "_parent", None)
        for series in getattr(folder, "dataseries", {}).values():
            for channel in series.channels.values():
                if any(d is data for d in channel.data):
                    return channel.transformed(data)
        return data

    @staticmethod
    def _values(toolfolder: NMToolFolder, name: str) -> np.ndarray | None:
        d = toolfolder.data.get(name)
        return d.nparray if d is not None and d.nparray is not None else None

    @classmethod
    def _row_names(cls, toolfolder: NMToolFolder) -> list[str]:
        names = cls._values(toolfolder, "EV_data_names")
        return [str(n) for n in names] if names is not None else []

    @staticmethod
    def _epoch_number_of(data: NMData) -> int | None:
        folder = getattr(data, "_parent", None)
        for series in getattr(folder, "dataseries", {}).values():
            for channel in series.channels.values():
                for epoch, item in zip(series.epochs.values(), channel.data):
                    if item is data:
                        return epoch.number
        return None

    def row_of(self, toolfolder: NMToolFolder, data: NMData) -> int | None:
        """*data*'s row in *toolfolder*'s per-epoch rows (by its name in
        EV_data_names); with one row per epoch of the series, its epoch's
        row not analysed; None if it has none (not in the run)."""
        names = self._row_names(toolfolder)
        if data.name in names:
            return names.index(data.name)
        numbers = self._values(toolfolder, "EV_epoch_num")
        number = self._epoch_number_of(data)
        if numbers is None or number is None:
            return None
        for row, (name, n) in enumerate(zip(names, numbers)):
            if not name and int(n) == number:
                return row
        return None

    def table(self, toolfolder: NMToolFolder, rejected: bool = False) -> list[dict]:
        """*toolfolder*'s event table (or, *rejected*, its rejection table):
        a dict per event, in order."""
        prefix, columns = (("EVR_", self.REJECT_COLUMNS) if rejected
                           else ("EV_", self.EVENT_COLUMNS))
        arrays = {c: self._values(toolfolder, prefix + c) for c in columns}
        n = len(arrays["x"]) if arrays["x"] is not None else 0
        return [{c: (float(arrays[c][i]) if arrays[c] is not None and i < len(arrays[c])
                     else math.nan) for c in columns} for i in range(n)]

    def events_of(self, toolfolder: NMToolFolder, data: NMData,
                  rejected: bool = False) -> list[dict]:
        """*data*'s events in *toolfolder* (accepted, or *rejected*), in time
        order; [] if it has no row."""
        row = self.row_of(toolfolder, data)
        numbers = self._values(toolfolder, "EV_epoch_num")
        if row is None or numbers is None:
            return []
        number = float(numbers[row])
        return [e for e in self.table(toolfolder, rejected) if e["epoch"] == number]

    _ALGORITHM_VALUE = {"threshold": "threshold", "nstdv": "nstdv", "level": "level",
                        "template": "criterion_threshold"}

    def run_settings(self, toolfolder: NMToolFolder) -> dict:
        """How *toolfolder*'s run was set up (#662), from its note (the last
        "NMEvent: ..."): ``algorithm``, ``polarity``, its value (by the
        tool's name: ``threshold``, ``nstdv``, ``level`` or
        ``criterion_threshold``), ``baseline_avg``, ``baseline_dt``,
        ``onset_search`` (and, if on, ``onset_avg``, ``onset_nstdv``,
        ``onset_limit``), the same for the peak, ``xbgn``, ``xend``,
        ``refractory``, and ``manual`` (made by :meth:`new_results`).
        Values are as the note has them (6 significant figures).

        Raises:
            ValueError: *toolfolder* has no Event run's note.
        """
        notes = [str(n.get("note", "")) for n in toolfolder.notes]
        notes = [n for n in notes if n.startswith("NMEvent:")]
        if not notes:
            raise ValueError("%s has no Event run's note" % toolfolder.name)
        text = notes[-1] + ";"
        number = r"(-?inf|[-+0-9.eE]+)"
        found = re.search(r"; (threshold|nstdv|level|template) %s, (negative|positive);"
                          % number, text)
        if found is None:
            raise ValueError("%s: its note has no algorithm" % toolfolder.name)
        algorithm, value, polarity = found.groups()
        settings: dict = {"algorithm": algorithm, "polarity": polarity,
                          self._ALGORITHM_VALUE[algorithm]: float(value),
                          "manual": "; manual;" in text}
        found = re.search(r"; baseline avg %s, dt %s;" % (number, number), text)
        if found is not None:
            settings["baseline_avg"], settings["baseline_dt"] = map(float, found.groups())
        for key in ("onset", "peak"):
            found = re.search(r"; %s avg %s, nstdv %s, limit %s;"
                              % (key, number, number, number), text)
            settings[key + "_search"] = found is not None
            if found is not None:
                for name, v in zip(("avg", "nstdv", "limit"), found.groups()):
                    settings["%s_%s" % (key, name)] = float(v)
        found = re.search(r"; x %s to %s;" % (number, number), text)
        if found is not None:
            settings["xbgn"], settings["xend"] = map(float, found.groups())
        found = re.search(r"; refractory %s;" % number, text)
        if found is not None:
            settings["refractory"] = float(found.group(1))
        return settings

    def _searched_range(self, toolfolder: NMToolFolder) -> tuple[float, float]:
        """The x range a subfolder's run searched (its note's "x a to b"),
        for its rate; the tool's if it doesn't say."""
        for note in list(toolfolder.notes):
            text = str(note.get("note", ""))
            if text.startswith("NMEvent:"):
                found = re.search(r"; x (\S+) to (\S+);", text)
                if found:
                    try:
                        return float(found.group(1)), float(found.group(2))
                    except ValueError:
                        break
        return self._xbgn, self._xend

    def _store(self, toolfolder: NMToolFolder, data: NMData, events: list[dict],
               rejects: list[dict]) -> None:
        """*data*'s events and rejections in *toolfolder*, in place of those
        it had: the two tables (epoch then time order) and its row's counts
        and rate."""
        row = self.row_of(toolfolder, data)
        if row is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        names = self._row_names(toolfolder)
        if not names[row]:  # its epoch's row (one per epoch): now analysed
            names[row] = data.name
            toolfolder.data["EV_data_names"].nparray = np.array(names, dtype=object)
        number = float(self._values(toolfolder, "EV_epoch_num")[row])
        xunits = data.xscale.units or ""
        yunits = data.yscale.units or ""
        for prefix, columns, mine, rejected in (
                ("EV_", self.EVENT_COLUMNS, events, False),
                ("EVR_", self.REJECT_COLUMNS, rejects, True)):
            others = [e for e in self.table(toolfolder, rejected) if e["epoch"] != number]
            mine = [dict(e, epoch=number) for e in sorted(mine, key=lambda e: e["x"])]
            rows = sorted(others + mine, key=lambda e: (e["epoch"], e["x"]))
            _write_table(toolfolder, prefix, columns, rows, xunits, yunits)
        xbgn, xend = self._searched_range(toolfolder)
        duration = self._searched(data, xbgn, xend)
        factor, _units = _rate_units(xunits)
        values = {"EV_count": float(len(events)), "EV_reject_count": float(len(rejects)),
                  "EV_rate": (len(events) / duration * factor
                              if math.isfinite(duration) and duration > 0 else math.nan)}
        for name, value in values.items():
            array = toolfolder.data.get(name)
            if array is None or array.nparray is None or row >= len(array.nparray):
                continue
            updated = np.array(array.nparray, dtype=float)
            updated[row] = value
            array.nparray = updated

    def _matching(self, events: list[dict], x: float, data: NMData) -> int | None:
        """The index of the event at *x* in *events*: the nearest within the
        uniqueness window (#658; 0: half a sample interval), or None."""
        tolerance = self.__uniqueness_window
        if tolerance <= 0:
            tolerance = abs(float(data.xscale.delta or 1.0)) / 2
        near = [(abs(e["x"] - x), i) for i, e in enumerate(events)
                if abs(e["x"] - x) <= tolerance]
        return min(near)[1] if near else None

    @nmch.records_command
    def new_results(
        self,
        source,
        channel: str | list[str] | None = None,
        epochs: str | list[str] | None = None,
        group: int | None = None,
        group_operator: str | None = None,
        data: str | list[str] | None = None,
    ) -> NMToolFolder | None:
        """An empty Event subfolder, to detect events by hand (#656): what
        :meth:`run_selection` would make for the same selection (its name,
        e.g. Event_Record_A_All_0, and a row per epoch or data array), with
        no events. Events are then added by :meth:`save_event` and
        :meth:`reject_event`. One command, e.g.::

            nm.event.new_results(nm.folders['Demo'].dataseries['Record'],
                                 channel='A', epochs='all')

        Returns:
            The new subfolder.
        """
        progress, self.progress = self.progress, None
        to_numpy, self._results_to_numpy = self._results_to_numpy, True
        self._manual = True
        try:
            self.run_selection(source, channel=channel, epochs=epochs, group=group,
                               group_operator=group_operator, data=data)
        finally:
            self._manual = False
            self._results_to_numpy = to_numpy
            self.progress = progress
        values = {"channel": channel, "epochs": epochs, "group": group,
                  "group_operator": group_operator, "data": data}
        text = {"epochs": nmu.names_repr(epochs)} if isinstance(epochs, list) else None
        call = nmu.kwargs_repr(self.new_results, values, text=text)
        nmch.add_nm_command("%s.new_results(%s%s)" % (self._name, nm_ref(source), call))
        return self._toolfolder

    def _event_from(self, data: NMData, x: float) -> dict | None:
        """The first event whose crossing is at or after *x* (#662), e.g. the
        event Event1 shows, at its crossing. :meth:`find_next_event`'s
        *start_x* is where the search's baseline window starts, its
        crossings baseline_dt later (Threshold, Nstdv), so it starts that
        much before *x*."""
        lead = self.__baseline_dt if self.__algorithm in ("threshold", "nstdv") else 0.0
        return self.find_next_event(data, x - lead)

    # The edits counted in a trace's edit note
    _EDITS = (("save", "save", "saves"), ("reject", "rejection", "rejections"),
              ("delete", "delete", "deletes"))

    def _edit_note(self, toolfolder: NMToolFolder, data: NMData, edit: str) -> None:
        """*data*'s note in *toolfolder* that it was edited by hand (#662):
        one per trace, kept up to date (not one per edit, which would grow
        long; each edit is a command), e.g. "RecordA3 edited: 12 saved, 3
        rejected (5 saves, 2 rejections, 1 delete)"."""
        prefix = "%s edited:" % data.name
        counts = dict.fromkeys((key for key, _one, _many in self._EDITS), 0)
        for note in reversed(list(toolfolder.notes)):
            text = str(note.get("note", ""))
            if note.get("readonly") and text.startswith(prefix):
                for key, one, many in self._EDITS:
                    found = re.search(r"(\d+) (?:%s|%s)\b" % (many, one), text)
                    if found is not None:
                        counts[key] = int(found.group(1))
                break
        counts[edit] += 1
        n_saved = len(self.events_of(toolfolder, data))
        n_rejected = len(self.events_of(toolfolder, data, rejected=True))
        done = ", ".join("%d %s" % (counts[key], one if counts[key] == 1 else many)
                         for key, one, many in self._EDITS if counts[key])
        toolfolder.notes.update("%s %d saved, %d rejected (%s)"
                                % (prefix, n_saved, n_rejected, done), starts_with=prefix)

    def _command(self, name: str, toolfolder: NMToolFolder, data: NMData, x: float) -> None:
        nmch.add_nm_command("%s.%s(%s, %s, %s)" % (self._name, name, nm_ref(toolfolder),
                                                     nm_ref(data), "%.12g" % float(x)))

    @nmch.records_command
    def save_event(self, toolfolder: NMToolFolder, data: NMData, x: float) -> dict:
        """Save an event of *data* in *toolfolder*'s event table (#656): a
        rejected one at *x* is moved there; else the next one the search
        reaches from *x* (:meth:`find_next_event`, the tool's settings, the
        data as plotted), accepted or not; one saved within the uniqueness
        window of it is the same event, replaced (#658). The trace's edit
        note says so (:meth:`_edit_note`, #662). One command, e.g.::

            nm.event.save_event(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'],
                                nm.folders['Demo'].data['RecordA3'], 12.5)

        Returns:
            The event saved.

        Raises:
            ValueError: *data* isn't in *toolfolder*, or no event is found.
        """
        events = self.events_of(toolfolder, data)
        rejects = self.events_of(toolfolder, data, rejected=True)
        if self.row_of(toolfolder, data) is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        plotted = self.as_plotted(data)
        index = self._matching(rejects, x, data)
        if index is not None:  # a rejection: moved
            r = rejects.pop(index)
            event = self._event(plotted, r["x"], _none(r["onset"]), _none(r["peak"]))
        else:
            found = self._event_from(plotted, x)
            if found is None:
                raise ValueError("no event in %s at or after %g" % (data.name, x))
            event = self._event(plotted, found["t_event"], found["t_onset"],
                                found["t_peak"])
            saved = self._matching(events, event["x"], data)
            if saved is not None:  # the same event (#658): replaced
                events.pop(saved)
            reject = self._matching(rejects, event["x"], data)
            if reject is not None:
                rejects.pop(reject)
        events.append(event)
        self._store(toolfolder, data, events, rejects)
        self._edit_note(toolfolder, data, "save")
        self._command("save_event", toolfolder, data, x)
        return event

    @nmch.records_command
    def reject_event(self, toolfolder: NMToolFolder, data: NMData, x: float) -> dict | None:
        """Reject an event of *data* in *toolfolder* (#656): a saved one at
        *x* is moved to the rejection table; a rejected one at *x* is
        deleted (as iNM Reject of a rejection); else the next one the
        search reaches from *x* is added to the rejections. The trace's
        edit note says so (#662). One command.

        Returns:
            The event rejected; None if it was deleted.

        Raises:
            ValueError: *data* isn't in *toolfolder*, or no event is found.
        """
        if self.row_of(toolfolder, data) is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        events = self.events_of(toolfolder, data)
        rejects = self.events_of(toolfolder, data, rejected=True)
        index = self._matching(events, x, data)
        result: dict | None
        if index is not None:  # saved: moved to the rejections
            e = events.pop(index)
            result = {k: e[k] for k in ("x", "y", "onset", "onset_y", "peak", "peak_y")}
            rejects.append(result)
            edit = "reject"
        elif (index := self._matching(rejects, x, data)) is not None:  # deleted
            r = rejects.pop(index)
            result = None
            edit = "delete"
        else:
            found = self._event_from(self.as_plotted(data), x)
            if found is None:
                raise ValueError("no event in %s at or after %g" % (data.name, x))
            result = _with_y(self.as_plotted(data), {
                "x": found["t_event"], "onset": _nan(found["t_onset"]),
                "peak": _nan(found["t_peak"])})
            if self._matching(rejects, result["x"], data) is None:
                saved = self._matching(events, result["x"], data)
                if saved is not None:
                    events.pop(saved)
                rejects.append(result)
            edit = "reject"
        self._store(toolfolder, data, events, rejects)
        self._edit_note(toolfolder, data, edit)
        self._command("reject_event", toolfolder, data, x)
        return result

    @nmch.records_command
    def delete_event(self, toolfolder: NMToolFolder, data: NMData, x: float) -> bool:
        """Delete *data*'s event at *x* from *toolfolder*, from either table
        (#656). The trace's edit note says so (#662). One command.

        Returns:
            True if one was deleted.

        Raises:
            ValueError: *data* isn't in *toolfolder*.
        """
        if self.row_of(toolfolder, data) is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        events = self.events_of(toolfolder, data)
        rejects = self.events_of(toolfolder, data, rejected=True)
        for table in (events, rejects):
            index = self._matching(table, x, data)
            if index is not None:
                e = table.pop(index)
                self._store(toolfolder, data, events, rejects)
                self._edit_note(toolfolder, data, "delete")
                self._command("delete_event", toolfolder, data, x)
                return True
        return False
