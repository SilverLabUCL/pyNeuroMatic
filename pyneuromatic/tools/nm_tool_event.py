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

import ast
import hashlib
import math
import re
from typing import Any

import numpy as np

from pyneuromatic.tools.nm_tool import NMTool
from pyneuromatic.tools.nm_tool_config import NMToolConfig
from pyneuromatic.tools.nm_tool_folder import NMToolFolder
from pyneuromatic.tools.nm_tool_stats import NMToolStats2
from pyneuromatic.core.nm_data import NMData, nm_ref
from pyneuromatic.core.nm_folder import NMFolder
import pyneuromatic.core.nm_command_history as nmch
import pyneuromatic.core.nm_configurations as nmc
import pyneuromatic.core.nm_history as nmh
import pyneuromatic.core.nm_utilities as nmu
from pyneuromatic.tools.nm_tool_utilities import (
    find_events_nmdata, next_event_search_x, template_baseline_points)
import pyneuromatic.core.nm_math as nm_math

_VALID_ALGORITHMS: frozenset[str] = frozenset(
    {"threshold", "nstdv", "level", "template"}  # level: #656
)
_VALID_POLARITIES: frozenset[str] = frozenset({"negative", "positive"})


_PATH_STEP = re.compile(r"\.?(\w+)\[('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")\]")


def data_from_path(manager: Any, path: str) -> NMData | None:
    """The data array *path* names, as a command does (e.g.
    "folders['Demo'].data['Avg_EVT_B']" or "folders['Demo'].toolfolders
    ['Event_Record_B_All_0'].data['EVT_B0']"), from *manager*; None if
    *manager* hasn't it (#673: a template kept in event.toml)."""
    if manager is None or not isinstance(path, str) or not path:
        return None
    obj, at = manager, 0
    while at < len(path):
        step = _PATH_STEP.match(path, at)
        if step is None:
            return None
        attr, key = step.group(1), ast.literal_eval(step.group(2))
        container = getattr(obj, attr, None)
        try:
            obj = container[key] if container is not None else None
        except (KeyError, TypeError, IndexError):
            return None
        if obj is None:
            return None
        at = step.end()
    return obj if isinstance(obj, NMData) else None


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
    if data.xarray is not None:
        y = np.asarray(array, dtype=float)
        xs = np.asarray(data.xarray, dtype=float)
        if xs.size != y.size or not xs[0] <= x <= xs[-1]:
            return math.nan
        return float(np.interp(x, xs, y))
    start = float(data.xscale.start or 0.0)
    delta = float(data.xscale.delta or 1.0)
    position = (x - start) / delta
    if not -1e-9 <= position <= array.size - 1 + 1e-9:
        return math.nan
    i = min(max(int(math.floor(position)), 0), array.size - 1)
    j = min(i + 1, array.size - 1)
    fraction = position - i
    # The two points only, not the whole array as float (#688)
    yi, yj = float(array[i]), float(array[j])
    return yi + (yj - yi) * fraction


def contiguous(first: NMData, second: NMData) -> bool:
    """Whether *second* starts where *first* ends (#686): the same sample
    interval, and *second*'s x start is *first*'s start + its points ×
    delta, within a thousandth of a sample interval (as
    :meth:`NMDataSeries.xstart_gap`'s gap of 0). Not with an x array."""
    if first.nparray is None or second.nparray is None \
            or first.xarray is not None or second.xarray is not None:
        return False
    delta = first.xscale.delta
    if not delta or abs(second.xscale.delta - delta) > abs(delta) * 1e-9:
        return False
    end = first.xscale.start + first.nparray.size * delta
    return abs(second.xscale.start - end) <= abs(delta) * 1e-3


def _channel_arrays(data: NMData) -> tuple[list[NMData], int, Any] | None:
    """The arrays of *data*'s channel (a data series' of its folder), in
    epoch order, *data*'s index among them and the channel; None if it isn't
    a channel's. *data* may be a transformed copy (same name and folder)."""
    folder = getattr(data, "_parent", None)
    for series in getattr(folder, "dataseries", {}).values():
        for name, channel in series.channels.items():
            if not any(d is data or d.name == data.name for d in channel.data):
                continue
            arrays = list(series.epoch_data_map(name).values())
            for index, array in enumerate(arrays):
                if array is data or array.name == data.name:
                    return arrays, index, channel
    return None


def _continues(folder, names: list[str], numbers: list[float]) -> dict[float, float]:
    """Each row epoch that continues the row before (#686): its array starts
    where the one before ends (:func:`contiguous`), so its first event's
    interval is from that epoch's last; as {epoch: the epoch before}."""
    links: dict[float, float] = {}
    data = getattr(folder, "data", None)
    if data is None:
        return links
    for (name0, n0), (name1, n1) in zip(zip(names, numbers), zip(names[1:], numbers[1:])):
        first, second = data.get(name0) if name0 else None, data.get(name1) if name1 else None
        if first is not None and second is not None and contiguous(first, second):
            links[float(n1)] = float(n0)
    return links


def _folder_of(toolfolder) -> NMFolder | None:
    """The folder *toolfolder* (an Event subfolder) is in."""
    obj = getattr(toolfolder, "_parent", None)
    while obj is not None and not isinstance(obj, NMFolder):
        obj = getattr(obj, "_parent", None)
    return obj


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


# Event waveforms (#670): each event's waveform, a window of its recording
# aligned on its crossing (or onset, peak), saved as a data series in its
# subfolder or folder, as Spike's (#617, #654): EVT_ (as SPK_); the rejected
# events' as xEVT_ (EVR_ is the rejection table's)
WAVEFORMS_PREFIX = "EVT_"
REJECTED_WAVEFORMS_PREFIX = "xEVT_"
WAVEFORMS_TO = ("subfolder", "folder")
WAVEFORM_ALIGNS = {"x": "crossing", "onset": "onset", "peak": "peak"}
# Not Spike's "Waveforms: " (its subfolders' notes): an Event subfolder's
# waveforms aren't taken for Spike's
_WAVEFORMS_NOTE = {False: "Event waveforms: ", True: "Rejected event waveforms: "}
_WAVEFORM_NOTE = "NMEvent waveform: "  # each waveform's own note
_IN_SUBFOLDER = " (in the subfolder)"


def _waveforms_text(toolfolder, rejected: bool = False) -> str | None:
    """*toolfolder*'s last "Event waveforms: ..." note (or "Rejected event
    waveforms: ..."), after its label."""
    label = _WAVEFORMS_NOTE[rejected]
    for note in reversed(list(getattr(toolfolder, "notes", None) or [])):
        text = str(note.get("note", ""))
        if text.startswith(label):
            return text[len(label):]
    return None


def waveforms_prefix_of(toolfolder, rejected: bool = False) -> str | None:
    """The prefix of *toolfolder*'s event waveforms (or rejected events'),
    e.g. "EVT_"; None if it has none."""
    text = _waveforms_text(toolfolder, rejected)
    if text is None:
        return None
    words = text.split()
    prefix = words[0].rstrip(":") if words else ""  # "EVT_: 3 events..." (in the folder)
    return None if not prefix or prefix == "none" else prefix


def waveforms_in_subfolder(toolfolder, rejected: bool = False) -> bool:
    """*toolfolder*'s event waveforms are saved in it, not in its folder."""
    text = _waveforms_text(toolfolder, rejected)
    return text is not None and _IN_SUBFOLDER in text


def waveforms_home(toolfolder, rejected: bool = False):
    """Where *toolfolder*'s event waveforms are: itself, or its folder."""
    if waveforms_in_subfolder(toolfolder, rejected):
        return toolfolder
    folder = getattr(toolfolder, "_parent", None)
    return folder if isinstance(folder, NMFolder) else None


def _prefix_arrays(container, prefix: str) -> list[str]:
    """*container*'s arrays of data series *prefix* (any case), in the order made."""
    found = []
    for name in container.data.keys():
        parsed = nmu.parse_data_name(name)
        if parsed is not None and parsed[0].lower() == prefix.lower():
            found.append(name)
    return found


def made_by_event(data) -> bool:
    """*data* is an event waveform (its note says so)."""
    return any(str(note.get("note", "")).startswith(_WAVEFORM_NOTE)
               for note in getattr(data, "notes", None) or [])


def waveforms_of(toolfolder, rejected: bool = False) -> list[NMData]:
    """*toolfolder*'s event waveforms (or rejected events'), in order; []
    if none."""
    prefix, home = waveforms_prefix_of(toolfolder, rejected), waveforms_home(toolfolder, rejected)
    if prefix is None or home is None:
        return []
    return [home.data.get(name) for name in _prefix_arrays(home, prefix)]


def delete_event_waveforms(toolfolder) -> list[str]:
    """Delete *toolfolder*'s event waveforms from its folder (and their
    data series), e.g. with the subfolder; those in the subfolder go with
    it. The subfolder is noted as having none. Returns the names deleted."""
    folder = getattr(toolfolder, "_parent", None)
    deleted: list[str] = []
    if not isinstance(folder, NMFolder):
        return deleted
    for rejected in (False, True):
        prefix = waveforms_prefix_of(toolfolder, rejected)
        if prefix is None or waveforms_in_subfolder(toolfolder, rejected):
            continue
        deleted += [d.name for d in waveforms_of(toolfolder, rejected) if d is not None]
        _clear_waveforms(folder, prefix)
        toolfolder.notes.add("%snone (%s deleted)" % (_WAVEFORMS_NOTE[rejected], prefix),
                             readonly=True)
    return deleted


def _clear_waveforms(container, prefix: str) -> None:
    """Remove *container*'s event waveforms of *prefix* and their data series."""
    for key in [k for k in container.dataseries.keys() if k.lower() == prefix.lower()]:
        container.dataseries.pop(key, quiet=True)
    for name in _prefix_arrays(container, prefix):
        if made_by_event(container.data.get(name)):
            container.data.pop(name, quiet=True)


def _rate_units(xunits: str | None) -> tuple[float, str | None]:
    """(factor, units) of a rate of events per *xunits*: Hz for s or ms."""
    if xunits == "s":
        return 1.0, "Hz"
    if xunits == "ms":
        return 1000.0, "Hz"
    return 1.0, ("1/%s" % xunits if xunits else None)


_COLUMN_LABELS = {"x": "Time", "y": "Crossing", "onset": "Onset", "onset_y": "Onset",
                  "peak": "Peak", "peak_y": "Peak", "base": "Baseline",
                  "epoch": "Epoch", "intervals": "Interval"}


def _intervals(rows: list[dict], continues: dict[float, float] | None = None) -> list[float]:
    """Each row's interval (EV_intervals, #670): its time (x) less the time
    of the event before it in its epoch; NaN for an epoch's first event,
    unless its epoch *continues* one (#686: contiguous epochs, as one
    recording): then from that epoch's last event (or the one before it,
    through epochs with none)."""
    continues = continues or {}
    intervals, previous = [], {}
    for row in rows:
        epoch = row["epoch"]
        before = previous.get(epoch)
        seen = {epoch}
        while before is None and epoch in continues and continues[epoch] not in seen:
            epoch = continues[epoch]
            seen.add(epoch)
            before = previous.get(epoch)
        intervals.append(row["x"] - before if before is not None else math.nan)
        previous[row["epoch"]] = row["x"]
    return intervals


def _write_table(folder, prefix: str, columns, rows: list[dict], xunits: str,
                 yunits: str, continues: dict[float, float] | None = None) -> None:
    """Table *prefix* (EV_, EVR_) of *rows* in *folder*: an array per column,
    a row each; times (and intervals) in *xunits*, the y values and baseline
    in *yunits*. Its intervals (if a column) are worked out from its times,
    across the epochs that *continue* one (#686); *rows* are in epoch then
    time order."""
    for column in columns:
        units = (xunits if column in ("x", "onset", "peak", "intervals") else
                 yunits if column in ("y", "onset_y", "peak_y", "base") else None)
        values = np.array(_intervals(rows, continues) if column == "intervals"
                          else [row[column] for row in rows], dtype=float)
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
        criterion_threshold: Criterion threshold for template matching
            (negative events: its negative). Default 4.0.
        template_source: The template (#673): ``"function"`` (default) or
            ``"data"`` (a data array, *template_data*).
        template_function: ``"2-exp"`` (default) or ``"alpha"``, with
            *template_tau1* (2), *template_tau2* (3, 2-exp only) and
            *template_duration* (8): as iNM's.
        template_baseline: The length (x units) of the template's baseline,
            at its start: a function template's zeros, or a data array's
            time before its event (e.g. Waveforms...' Before). Its mean is
            the template's 0, and an event's onset is the criterion's peak
            + this (#673). Default 4.0 (iNM's).
        template_data: The data array, as a command names it (e.g.
            ``"folders['Demo'].data['Avg_EVT_B']"``); "" for none.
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
            points past its peak (or its crossing, with no peak), as iNM's
            SearchSkip (#658, #674): a run's and Find next's. Default 5.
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
        review_events: Event1's < > |< >| (#683): the events stepped
            through, "all" (default), "accepted" or "rejected" (iNM's Review
            successes or rejections).
        find_next_after_saving: Event1's Edit (#662): after Save, Find next
            (iNM FindNextAfterSaving). Default True.
        find_next_after_deleting: Event1's Edit: after Reject or Delete,
            Find next (iNM FindNextAfterDeleting). Default True.
        table_all_columns: Event2's event and rejection tables (#666): every
            column (each time's y, the baseline), else time, onset, peak and
            epoch. Default False.
        waveforms_to: Event2's Waveforms... (#670): where a subfolder's event
            waveforms are saved, "subfolder" (default) or "folder" (as a data
            series to analyse with its data), as Spike's.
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
        # The template (#673): a function's (iNM's defaults) or a data array's
        "template_source":    {"type": str,   "default": "function",
                               "choices": ["function", "data"]},
        "template_function":  {"type": str,   "default": "2-exp",
                               "choices": list(nm_math.TEMPLATE_FUNCTIONS)},
        "template_tau1":      {"type": float, "default": 2.0,   "min": 0.0},
        "template_tau2":      {"type": float, "default": 3.0,   "min": 0.0},
        "template_duration":  {"type": float, "default": 8.0,   "min": 0.0},
        "template_baseline":  {"type": float, "default": 4.0,   "min": 0.0},
        "template_data":      {"type": str,   "default": ""},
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
        "review_events":      {"type": str,   "default": "all",  # #683
                               "choices": ["all", "accepted", "rejected"]},
        # Event1's Edit (#662), as iNM's FindNextAfterSaving / ...Deleting
        "find_next_after_saving":   {"type": bool, "default": True},
        "find_next_after_deleting": {"type": bool, "default": True},
        # Event2's tables (#666): every column, else the shorter set
        "table_all_columns":  {"type": bool,  "default": False},
        # Event2's Waveforms... (#670): the subfolder (default) or the folder
        "waveforms_to":       {"type": str,   "default": "subfolder",
                               "choices": ["subfolder", "folder"]},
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
    ``EV_peak``, ``EV_base`` (the baseline average), each time's y
    (``EV_y``, ``EV_onset_y``, ``EV_peak_y``), ``EV_epoch`` and
    ``EV_intervals`` (the time since the epoch's event before, NaN for its
    first, #670); no amplitude
    (#668: none is right for every event; measure the events' waveforms in
    Stats); the events rejected (an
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
        template_source: The template (#673): ``"function"`` (made by
            :meth:`set_template_function`, default: iNM's 2-exp), ``"data"``
            (:attr:`template_data`) or ``"array"`` (:attr:`template`, a
            script's numpy array: not replayable or kept).
        template_data: A data array as the template (e.g. the average of a
            run's event waveforms), set by reference.
        template: A numpy array as the template (scripts).
        criterion_threshold: Criterion threshold for template matching. Default 4.0.
        template_baseline: The length (x units) of the template's baseline,
            at its start. Default 4.0.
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
    # No amplitude (#668): no one measure suits every event (a baseline on an
    # earlier event's decay, a noisy onset); the events' waveforms in Stats
    EVENT_COLUMNS = ("x", "y", "onset", "onset_y", "peak", "peak_y", "base", "epoch",
                     "intervals")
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
        # The template (#673): a function's, a data array's or a script's array
        self.__template_source:   str   = c.template_source
        self.__template_function: str   = c.template_function
        self.__template_tau1:     float = c.template_tau1
        self.__template_tau2:     float = c.template_tau2
        self.__template_duration: float = c.template_duration
        self.__template_data:     NMData | None = None
        self._run_template: tuple[np.ndarray, float] | None = None  # EV_template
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
        self.__waveforms_to:  str   = c.waveforms_to  # #670

        self._xbgn = self._config.xbgn
        self._xend = self._config.xend

        # Match criterion cache (#673): keyed on the data's and the template's values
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
        """A numpy array as the template (scripts; template_source "array"),
        its baseline *template_baseline* long; None (the default) for a
        function's or a data array's (#673)."""
        return self.__template if self.__template_source == "array" else None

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
        if value is not None:
            self.__template_source = "array"
        elif self.__template_source == "array":
            self.__template_source = "function"  # back to the function's
        n = len(value) if value is not None else 0
        nmh.history("set template (n=%d)" % n, quiet=quiet)
        # A script's array: not replayable (a data array is, template_data)
        nmch.add_nm_command("%s.template = <array n=%d>" % (self._name, n))

    @property
    def template_source(self) -> str:
        """Where the template comes from (#673): ``"function"`` (default),
        ``"data"`` (:attr:`template_data`) or ``"array"`` (:attr:`template`)."""
        return self.__template_source

    @property
    def template_function(self) -> dict:
        """The function template's settings (#673), as
        :meth:`set_template_function` takes them: ``function``, ``tau1``,
        ``tau2``, ``baseline``, ``duration``."""
        return {"function": self.__template_function, "tau1": self.__template_tau1,
                "tau2": self.__template_tau2, "baseline": self.__template_baseline,
                "duration": self.__template_duration}

    @nmch.records_command
    def set_template_function(
        self,
        function: str = "2-exp",
        tau1: float = 2.0,
        tau2: float = 3.0,
        baseline: float = 4.0,
        duration: float = 8.0,
    ) -> None:
        """Use a function as the template (#673), as iNM's: *baseline* of
        zeros, then ``"2-exp"``, (1 − e^(−t/τ1))·e^(−t/τ2), or ``"alpha"``,
        t·e^(−t/τ1), for *duration* (x units); made at the data's sample
        interval when it's used, normalized to a peak of 1. One command.

        Example::

            nm.event.set_template_function('2-exp', tau1=0.5, tau2=3.0,
                                           baseline=2.0, duration=20.0)
        """
        if function not in nm_math.TEMPLATE_FUNCTIONS:
            raise ValueError("function: %r not in %s" % (function, nm_math.TEMPLATE_FUNCTIONS))
        values = {}
        for name, value in (("tau1", tau1), ("tau2", tau2), ("baseline", baseline),
                            ("duration", duration)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(nmu.type_error_str(value, name, "float"))
            value = float(value)
            positive = name != "baseline" and not (name == "tau2" and function == "alpha")
            if not math.isfinite(value) or value < 0 or (positive and value == 0):
                raise ValueError("%s: %r" % (name, value))
            values[name] = value
        self.__template_function = function
        self.__template_tau1 = values["tau1"]
        self.__template_tau2 = values["tau2"]
        self.__template_baseline = values["baseline"]
        self.__template_duration = values["duration"]
        self.__template_source = "function"
        call = "%r, tau1=%r, tau2=%r, baseline=%r, duration=%r" % (
            function, values["tau1"], values["tau2"], values["baseline"], values["duration"])
        nmh.history("set template function %s" % call, quiet=nmc.QUIET)
        nmch.add_nm_command("%s.set_template_function(%s)" % (self._name, call))

    @property
    def template_data(self) -> NMData | None:
        """A data array as the template (#673), e.g. the average of a run's
        event waveforms, its baseline *template_baseline* long (e.g.
        Waveforms...' Before); None if not set. Set by reference, so the
        command can be run again; None goes back to the function's."""
        return self.__template_data

    @template_data.setter
    def template_data(self, value: NMData | None) -> None:
        self._template_data_set(value)

    @nmch.records_command
    def _template_data_set(self, value: NMData | None, quiet: bool = nmc.QUIET) -> None:
        if value is not None and not isinstance(value, NMData):
            raise TypeError(nmu.type_error_str(value, "template_data", "NMData or None"))
        if value is not None:
            array = value.nparray
            if (not isinstance(array, np.ndarray) or array.ndim != 1 or array.size < 2
                    or not np.issubdtype(array.dtype, np.number)):
                raise ValueError("template_data: %s is not a numeric array of 2 or more "
                                 "points" % value.name)
        self.__template_data = value
        if value is not None:
            self.__template_source = "data"
        elif self.__template_source == "data":
            self.__template_source = "function"
        nmh.history("set template_data=%s" % (value.name if value is not None else None),
                    quiet=quiet)
        nmch.add_nm_command("%s.template_data = %s" % (self._name, nm_ref(value)))

    def template_for(self, data: NMData) -> np.ndarray:
        """The template matched to *data* (#673): the function's, made at
        *data*'s sample interval, or the data array's or script's array
        (its sample interval must be *data*'s), normalized to rise from 0
        (its baseline's mean) to +1 (:func:`nm_math.normalize_template`).

        Raises:
            ValueError: No template (a data array not set), or its sample
                interval isn't *data*'s.
        """
        xdelta = abs(float(data.xscale.delta or 0.0))
        if xdelta <= 0:
            raise ValueError("template matching: %s has no sample interval" % data.name)
        if self.__template_source == "function":
            return nm_math.template_function(
                self.__template_function, self.__template_tau1, self.__template_tau2,
                self.__template_baseline, self.__template_duration, xdelta)
        if self.__template_source == "data":
            source = self.__template_data
            if source is None or not isinstance(source.nparray, np.ndarray):
                raise ValueError("template matching: no template data array")
            tdelta = abs(float(source.xscale.delta or 0.0))
            if tdelta <= 0 or not math.isclose(tdelta, xdelta, rel_tol=1e-3):
                raise ValueError(
                    "template matching: the template %s's sample interval (%g) isn't %s's (%g)"
                    % (source.name, tdelta, data.name, xdelta))
            array = source.nparray
        else:
            array = self.__template
            if array is None:
                raise ValueError("template matching: no template")
        return nm_math.normalize_template(
            array, template_baseline_points(self.__template_baseline, xdelta))

    def template_description(self) -> str:
        """The template in words (#673), e.g. "2-exp tau1 2, tau2 3, duration
        8, baseline 4" or "data folders['Demo'].data['Avg'], baseline 2"."""
        base = "baseline %g" % self.__template_baseline
        if self.__template_source == "function":
            f = self.__template_function
            taus = ("tau1 %g, tau2 %g" % (self.__template_tau1, self.__template_tau2)
                    if f == "2-exp" else "tau1 %g" % self.__template_tau1)
            return "%s %s, duration %g, %s" % (f, taus, self.__template_duration, base)
        if self.__template_source == "data":
            source = self.__template_data
            path = getattr(source, "_nm_obj_path", None) or getattr(source, "name", None)
            return "data %s, %s" % (path, base)
        n = len(self.__template) if self.__template is not None else 0
        return "array n=%d, %s" % (n, base)

    def keep_template(self, config: NMToolEventConfig) -> None:
        """The template's settings in *config*, for event.toml (#673): the
        function's, and the data array's command path ("" if none); a
        script's array isn't kept (the function's then)."""
        config.template_source = "data" if self.__template_source == "data" else "function"
        config.template_function = self.__template_function
        config.template_tau1 = self.__template_tau1
        config.template_tau2 = self.__template_tau2
        config.template_duration = self.__template_duration
        config.template_baseline = self.__template_baseline
        source = self.__template_data
        config.template_data = getattr(source, "_nm_obj_path", None) or ""

    def load_template(self, config: NMToolEventConfig, manager: Any = None) -> None:
        """The template's settings from *config* (event.toml, #673), not as
        commands: the function's, then the data array, if *config* names one
        *manager* has (else the function's)."""
        history = nmch.get_command_history()
        enabled, history.enabled = history.enabled, False
        try:
            self.set_template_function(
                config.template_function, config.template_tau1, config.template_tau2,
                config.template_baseline, config.template_duration)
            if config.template_source == "data":
                data = data_from_path(manager, config.template_data)
                if data is not None:
                    self.template_data = data
                    self.__template_baseline = config.template_baseline
        finally:
            history.enabled = enabled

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
        """The length (x units) of the template's baseline, at its start
        (#673): a function template's zeros (:meth:`set_template_function`
        sets it), or a data array's time before its event (e.g.
        Waveforms...' Before). It's part of the match: its mean is the
        template's 0, and an event's onset is the criterion's peak + this,
        as iNM. Default 4.0 (iNM's).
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
        """The template-matching criterion of *data* (:meth:`template_for`
        matched to it), from a cache when neither *data*'s values nor the
        template have changed (#673: keyed on both, not on ``id()``); None
        when the algorithm isn't ``"template"`` or *data* has no values.
        """
        if self.__algorithm != "template":
            return None
        arr = data.nparray
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            return None
        tpl = self.template_for(data)
        values = np.ascontiguousarray(arr, dtype=float)
        cache_key = (hashlib.blake2b(values.tobytes(), digest_size=16).hexdigest(),
                     hashlib.blake2b(tpl.tobytes(), digest_size=16).hexdigest())
        if cache_key != self._match_criterion_cache_id:
            self._match_criterion_cache    = nm_math.match_template(values, tpl)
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

    # ------------------------------------------------------------------
    # Event waveforms (#670): Event2's Waveforms...

    @property
    def waveforms_to(self) -> str:
        """Where :meth:`waveforms` saves a subfolder's waveforms: "subfolder"
        (default) or "folder" (a data series to analyse with its data)."""
        return self.__waveforms_to

    @waveforms_to.setter
    @nmch.records_command
    def waveforms_to(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "waveforms_to", "string"))
        if value not in WAVEFORMS_TO:
            raise ValueError("waveforms_to: %r; one of %s" % (value, ", ".join(WAVEFORMS_TO)))
        self.__waveforms_to = value
        nmch.add_nm_command("%s.waveforms_to = %r" % (self._name, value))

    @nmch.records_command
    def delete_waveforms(self, toolfolder: NMToolFolder) -> list[str]:
        """Delete *toolfolder*'s event waveforms from its folder, and their
        data series (e.g. Delete Subfolder's "Also delete its arrays in the
        folder"); those in the subfolder go with it. One command. Returns the
        names deleted."""
        deleted = delete_event_waveforms(toolfolder)
        nmch.add_nm_command("%s.delete_waveforms(%s)" % (self._name, nm_ref(toolfolder)))
        return deleted

    def waveforms_destination(self, toolfolder: NMToolFolder, rejected: bool = False,
                              to: str | None = None,
                              prefix: str | None = None) -> tuple[str, str]:
        """(where, prefix) :meth:`waveforms` would save *toolfolder*'s
        waveforms (or rejected events'): "subfolder" or "folder" (*to*, else
        :attr:`waveforms_to`), and the data series' prefix: *prefix* if
        given (the rejected events': "x" + it), else in the subfolder EVT_
        (xEVT_), in the folder its own if it has them there, else the first
        of EVT_, EVT1_, EVT2_... not in use. Nothing is changed (e.g. for
        the dialog's note).

        Raises:
            ValueError: *to* not one of its choices; *prefix* not a data
                series prefix (e.g. "EVT_"), or holding arrays that aren't
                *toolfolder*'s own waveforms there.
        """
        where = to or self.__waveforms_to
        if where not in WAVEFORMS_TO:
            raise ValueError("to: %r; one of %s" % (where, ", ".join(WAVEFORMS_TO)))
        home = toolfolder if where == "subfolder" else toolfolder._parent
        own = waveforms_prefix_of(toolfolder, rejected)
        own_here = own is not None and waveforms_in_subfolder(toolfolder, rejected) == (
            where == "subfolder")
        if prefix is not None:  # typed (#670)
            if not isinstance(prefix, str):
                raise TypeError(nmu.type_error_str(prefix, "prefix", "string"))
            parsed = nmu.parse_data_name(prefix + "A0")
            if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix) or parsed is None
                    or parsed[0] != prefix):
                raise ValueError("prefix: %r isn't a data series prefix, e.g. 'EVT_'"
                                 % prefix)
            chosen = "x" + prefix if rejected else prefix
            taken = _prefix_arrays(home, chosen)
            if taken and not (own_here and own.lower() == chosen.lower()):
                raise ValueError("%s is in use in the %s (%s...)"
                                 % (chosen, where, taken[0]))
            return where, chosen
        base = REJECTED_WAVEFORMS_PREFIX if rejected else WAVEFORMS_PREFIX
        if own_here:
            return where, own
        if where == "subfolder":
            return where, base
        stem = base[:-1]
        for n in range(0, 1000):
            chosen = "%s%s_" % (stem, n if n else "")
            if not _prefix_arrays(home, chosen):
                return where, chosen
        raise ValueError("no free prefix for the waveforms in %s" % home.name)

    WAVEFORM_EDGES = ("skip", "pad")
    # A waveform's x (#670), as Spike's: 0 at the event (the time aligned
    # on), starting at 0, or its times as recorded
    WAVEFORM_X_ORIGINS = ("event", "start", "recording")

    @nmch.records_command
    def waveforms(self, toolfolder: NMToolFolder, before: float, after: float,
                  align: str = "x", rejected: bool = False, to: str | None = None,
                  prefix: str | None = None, edge: str = "skip",
                  clip_to_next: bool = False, x_origin: str = "event") -> list[NMData]:
        """Each event's waveform (#670): a window of its recording (as
        plotted: the channel's filters and transforms, as a run), *before*
        and *after* its crossing (*align* "x", the default), onset
        ("onset") or peak ("peak"), at x = 0; saved as a data series, EVT_A0,
        EVT_A1... (EVT_, a row per event in order), in *toolfolder* or its
        folder (*to*, else :attr:`waveforms_to`; see
        :meth:`waveforms_destination`). With *rejected*, the rejected
        events' too, as xEVT_. Made again: the subfolder's waveforms are
        replaced. One command, e.g.::

            nm.event.waveforms(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'],
                               before=2.0, after=20.0)

        Measure them in Stats (e.g. amplitudes: #668), or average them in Main.

        Args:
            prefix: The data series, e.g. "PSC_" (the rejected events':
                "xPSC_"); None: EVT_, or the next free in the folder.
            edge: An event whose window runs past its recording: "skip"
                (default, left out) or "pad" (NaN where it's outside).
            clip_to_next: NaN after the next event's crossing (accepted or
                rejected, in the same trace), so a waveform doesn't show the
                next event; the trace's last isn't clipped.
            x_origin: Each waveform's x: "event" (default, 0 at the time
                aligned on: -before to +after), "start" (0 at the window's
                start: 0 to before + after) or "recording" (its times as
                recorded).

        An event without the time aligned on (no onset, or no peak) is left
        out; the subfolder's note says how many, and how many were padded
        or clipped.

        Returns:
            The waveforms made (the events', then the rejected events').

        Raises:
            ValueError: *before* / *after* not > 0, *align*, *to* or *edge*
                not one of its choices, *prefix* unusable, or no waveforms
                (none fit).
        """
        for name, value in (("before", before), ("after", after)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(nmu.type_error_str(value, name, "float"))
            if not (math.isfinite(value) and value > 0):
                raise ValueError("%s must be > 0, got %r" % (name, value))
        if align not in WAVEFORM_ALIGNS:
            raise ValueError("align: %r; one of %s" % (align, ", ".join(WAVEFORM_ALIGNS)))
        if edge not in self.WAVEFORM_EDGES:
            raise ValueError("edge: %r; one of %s" % (edge, ", ".join(self.WAVEFORM_EDGES)))
        if x_origin not in self.WAVEFORM_X_ORIGINS:
            raise ValueError("x_origin: %r; one of %s"
                             % (x_origin, ", ".join(self.WAVEFORM_X_ORIGINS)))
        for name, value in (("rejected", rejected), ("clip_to_next", clip_to_next)):
            if not isinstance(value, bool):
                raise TypeError(nmu.type_error_str(value, name, "bool"))
        folder = toolfolder._parent
        if not isinstance(folder, NMFolder):
            raise ValueError("%s isn't in a folder" % toolfolder.name)
        kinds = (False, True) if rejected else (False,)
        # Every prefix checked first: nothing changed if one can't be used
        destinations = {kind: self.waveforms_destination(toolfolder, kind, to, prefix)
                        for kind in kinds}
        made: list[NMData] = []
        for kind in kinds:
            made += self._save_waveforms(toolfolder, folder, float(before), float(after),
                                         align, kind, destinations[kind], edge, clip_to_next,
                                         x_origin)
        if not made:
            raise ValueError("no waveforms: no event's window fits its recording")
        call = "%s, before=%r, after=%r" % (nm_ref(toolfolder), float(before), float(after))
        if align != "x":
            call += ", align=%r" % align
        if rejected:
            call += ", rejected=True"
        if to is not None:
            call += ", to=%r" % to
        if prefix is not None:
            call += ", prefix=%r" % prefix
        if edge != "skip":
            call += ", edge=%r" % edge
        if clip_to_next:
            call += ", clip_to_next=True"
        if x_origin != "event":
            call += ", x_origin=%r" % x_origin
        nmch.add_nm_command("%s.waveforms(%s)" % (self._name, call))
        return made

    def _save_waveforms(self, toolfolder: NMToolFolder, folder: NMFolder, before: float,
                        after: float, align: str, rejected: bool,
                        destination: tuple[str, str], edge: str,
                        clip_to_next: bool, x_origin: str = "event") -> list:
        where, prefix = destination
        pending, missing, outside, padded, clipped = [], 0, 0, 0, 0
        numbers = self._values(toolfolder, "EV_epoch_num")
        names = self._row_names(toolfolder)
        table = self.table(toolfolder, rejected)
        every = self.table(toolfolder) + self.table(toolfolder, rejected=True)
        channel = "A"
        for row, name in enumerate(names):
            source = folder.data.get(name) if name else None
            if source is None or source.nparray is None or numbers is None:
                continue
            parsed = nmu.parse_data_name(name)
            if parsed is not None:
                channel = parsed[1]
            data = self.as_plotted(source)
            y = np.asarray(data.nparray, dtype=float)
            if data.xarray is not None:
                xs = np.asarray(data.xarray, dtype=float)
                delta = abs(float(np.median(np.diff(xs)))) if xs.size > 1 else 1.0
            else:
                delta = abs(float(data.xscale.delta or 1.0))
                xs = float(data.xscale.start or 0.0) + float(data.xscale.delta) * np.arange(y.size)
            n_before, n_after = int(round(before / delta)), int(round(after / delta))
            epoch = float(numbers[row])
            crossings = sorted(e["x"] for e in every if e["epoch"] == epoch)
            for event in table:
                if event["epoch"] != epoch:
                    continue
                t = event[align]
                if not math.isfinite(t):
                    missing += 1
                    continue
                centre = int(np.argmin(np.abs(xs - t)))
                i0, i1 = centre - n_before, centre + n_after
                inside = 0 <= i0 and i1 < y.size
                if not inside and edge == "skip":
                    outside += 1
                    continue
                # The window, NaN where it's outside the recording ("pad")
                snippet = np.full(n_before + n_after + 1, np.nan)
                lo, hi = max(i0, 0), min(i1, y.size - 1)
                if hi >= lo:
                    snippet[lo - i0:hi - i0 + 1] = y[lo:hi + 1]
                if not inside:
                    padded += 1
                rel = np.arange(-n_before, n_after + 1) * delta  # x, 0 at the alignment
                if clip_to_next:  # NaN from the next event's crossing on
                    later = [c for c in crossings if c > event["x"] + delta / 2]
                    if later:
                        cut = later[0] - xs[centre]
                        beyond = rel >= cut
                        if beyond.any():
                            snippet[beyond] = np.nan
                            clipped += 1
                arrays = {"nparray": snippet,
                          "yscale": {"label": data.yscale.label, "units": data.yscale.units}}
                # Its x: 0 at the event, at the window's start, or as recorded
                origin = {"event": float(xs[centre]),
                          "start": float(xs[centre]) - n_before * delta,
                          "recording": 0.0}[x_origin]
                if data.xarray is not None and inside:
                    arrays["xarray"] = xs[i0:i1 + 1] - origin
                    arrays["xscale"] = {"label": data.xscale.label, "units": data.xscale.units}
                else:
                    start = float(xs[centre]) - n_before * delta - origin
                    arrays["xscale"] = {"start": float(f"{start:.12g}"), "delta": delta,
                                        "label": data.xscale.label, "units": data.xscale.units}
                note = ("%s%s, %s event at %g (its %s at 0), %s"
                        % (_WAVEFORM_NOTE, name, "rejected" if rejected else "an",
                           event["x"], WAVEFORM_ALIGNS[align], toolfolder.name))
                pending.append((arrays, note))
        home = toolfolder if where == "subfolder" else folder
        old = waveforms_prefix_of(toolfolder, rejected)
        if old is not None:  # replaced (wherever they were)
            _clear_waveforms(waveforms_home(toolfolder, rejected) or home, old)
        _clear_waveforms(home, prefix)
        made: list[NMData] = []
        matches: dict[tuple[str, int], NMData] = {}
        for number, (arrays, note) in enumerate(pending):
            d = home.data.new("%s%s%d" % (prefix, channel, number), **arrays)
            d.notes.add(note, readonly=True)
            matches[channel, number] = d
            made.append(d)
        what = "rejected events" if rejected else "events"
        if made:
            text = ("%s%s%s: %d %s, %g before to %g after their %s"
                    % (_WAVEFORMS_NOTE[rejected], prefix,
                       _IN_SUBFOLDER if where == "subfolder" else "", len(made), what,
                       before, after, WAVEFORM_ALIGNS[align]))
            if padded:
                text += "; %d padded with NaN (at an edge)" % padded
            if clipped:
                text += "; %d clipped at the next event" % clipped
            left = []
            if missing:
                left.append("%d without a %s" % (missing, WAVEFORM_ALIGNS[align]))
            if outside:
                left.append("%d not within the recording" % outside)
            if left:
                text += "; left out: " + ", ".join(left)
            toolfolder.notes.add(text, readonly=True)
            if where == "subfolder":
                toolfolder.build_dataseries(prefix, matches)
            else:
                folder.build_dataseries(prefix, matches, by_number=True)
        elif old is not None:
            toolfolder.notes.add("%snone (none fit)" % _WAVEFORMS_NOTE[rejected],
                                 readonly=True)
        return made

    # ------------------------------------------------------------------
    # Intervals (#670): Event2's Interval histogram..., as Spike's ISI...

    INTERVALS_NAME = "H_EV_intervals"
    OUTPUT_MODES = ("count", "probability")

    def intervals(self, toolfolder: NMToolFolder, xbgn: float | None = None,
                  xend: float | None = None) -> list[np.ndarray]:
        """The intervals between *toolfolder*'s events, each epoch's (a row
        per epoch, in order): the differences of its events' times (EV_x,
        sorted), those from *xbgn* to *xend* only (None or infinite: no
        limit). An epoch that continues the one before (#686: contiguous,
        as one recording) also has its first event's, from that epoch's
        last (or the one before it, through epochs with none); otherwise
        not across epochs, and an epoch with fewer than two events has none."""
        times = self._values(toolfolder, "EV_x")
        epochs = self._values(toolfolder, "EV_epoch")
        numbers = self._values(toolfolder, "EV_epoch_num")
        if times is None or epochs is None or numbers is None:
            return []
        times = np.asarray(times, dtype=float)
        epochs = np.asarray(epochs, dtype=float)
        keep = np.isfinite(times)
        if xbgn is not None and math.isfinite(xbgn):
            keep &= times >= xbgn
        if xend is not None and math.isfinite(xend):
            keep &= times <= xend
        numbers = [float(n) for n in numbers]
        links = _continues(_folder_of(toolfolder), self._row_names(toolfolder), numbers)
        result, last = [], {}
        for n in numbers:
            mine = np.sort(times[keep & (epochs == n)])
            before, epoch, seen = None, n, {n}
            while before is None and epoch in links and links[epoch] not in seen:
                epoch = links[epoch]
                seen.add(epoch)
                before = last.get(epoch)
            if before is not None and mine.size:
                mine = np.concatenate([[before], mine])
            result.append(np.diff(mine))
            if mine.size:
                last[n] = float(mine[-1])
        return result

    @nmch.records_command
    def intervals_histogram(self, toolfolder: NMToolFolder, bins: int = 100,
                            binwidth: float | None = None, xbgn: float | None = None,
                            xend: float | None = None,
                            min_interval: float | None = None,
                            max_interval: float | None = None,
                            output_mode: str = "count") -> NMData | None:
        """A histogram of the intervals between *toolfolder*'s events
        (#670), as Spike's ISI: each epoch's intervals (:meth:`intervals`,
        not across epochs) pooled; saved as H_EV_intervals in the subfolder
        (replaced if made again). One command, e.g.::

            nm.event.intervals_histogram(
                nm.folders['Demo'].toolfolders['Event_Record_A_All_0'], binwidth=5.0)

        Args:
            bins: Equal bins over the intervals' range (or *min_interval*
                to *max_interval*). Default 100.
            binwidth: Bins of this width instead, on its multiples (or from
                *min_interval*).
            xbgn, xend: Only the events from *xbgn* to *xend* (their times).
            min_interval, max_interval: The intervals binned (None or
                infinite: the shortest, the longest).
            output_mode: "count" (default, intervals per bin) or
                "probability" (count / intervals: heights add up to 1).

        Returns:
            H_EV_intervals; None if no epoch has two events.

        Raises:
            ValueError: *output_mode* not one of its choices, or *bins* /
                *binwidth* not > 0.
        """
        if output_mode not in self.OUTPUT_MODES:
            raise ValueError("output_mode: %r; one of %s"
                             % (output_mode, ", ".join(self.OUTPUT_MODES)))
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
            raise ValueError("bins must be a whole number > 0, got %r" % (bins,))
        if binwidth is not None and not (math.isfinite(binwidth) and binwidth > 0):
            raise ValueError("binwidth must be > 0, got %r" % (binwidth,))
        valid = [iv for iv in self.intervals(toolfolder, xbgn, xend) if len(iv)]
        result = None
        if valid:
            values = np.concatenate(valid)
            lo = None if min_interval is None or math.isinf(min_interval) else min_interval
            hi = None if max_interval is None or math.isinf(max_interval) else max_interval
            xrange = None
            if lo is not None or hi is not None:
                xrange = (lo if lo is not None else float(values.min()),
                          hi if hi is not None else float(values.max()))
            if binwidth is None:
                made = nm_math.histogram(values, bins=bins, xrange=xrange)
            else:
                made = nm_math.histogram_round_edges(values, binwidth=binwidth,
                                                     xrange=xrange)
            counts = np.asarray(made["counts"], dtype=float)
            edges = np.asarray(made["edges"], dtype=float)
            n = int(counts.sum())
            ydata = counts / float(values.size) if output_mode == "probability" else counts
            times = toolfolder.data.get("EV_x")
            units = times.yscale.units if times is not None else None
            name = self.INTERVALS_NAME
            if name in toolfolder.data:
                toolfolder.data.pop(name, quiet=True)
            result = toolfolder.data.new(
                name, nparray=ydata,
                xscale={"start": float(edges[0]), "delta": float(edges[1] - edges[0]),
                        "label": "Interval", "units": units},
                yscale={"label": "Probability" if output_mode == "probability" else "Count"})
            bins_text = ("bins=%d" % len(counts) if binwidth is None
                         else "binwidth=%g, bins=%d" % (binwidth, len(counts)))
            parts = [bins_text]  # the ranges set only, e.g. "events 40 to 100"
            for label, a, b in (("events", xbgn, xend),
                                ("intervals", min_interval, max_interval)):
                if a is not None or b is not None:
                    parts.append("%s %s to %s" % (label, "%g" % a if a is not None else "-inf",
                                                  "%g" % b if b is not None else "inf"))
            parts.append(output_mode)
            result.notes.add("NMEvent intervals: %s; %d intervals in %d epochs"
                             % (", ".join(parts), n, len(valid)), readonly=True)
        values = {"bins": bins, "binwidth": binwidth, "xbgn": xbgn, "xend": xend,
                  "min_interval": min_interval, "max_interval": max_interval,
                  "output_mode": output_mode}
        call = nmu.kwargs_repr(self.intervals_histogram, values)
        nmch.add_nm_command("%s.intervals_histogram(%s%s)"
                            % (self._name, nm_ref(toolfolder), call))
        return result

    # ------------------------------------------------------------------
    # Time histogram (#670): Event2's Time histogram..., as Spike's PST...

    TIME_HISTOGRAM_NAME = "H_EV_time"
    TIME_OUTPUT_MODES = ("count", "rate", "probability")

    def epochs_analysed(self, toolfolder: NMToolFolder) -> int:
        """How many of *toolfolder*'s epochs were analysed (its rows with a
        data name), with or without events: a time histogram's rate is per
        epoch."""
        return sum(1 for name in self._row_names(toolfolder) if name)

    def _data_range(self, toolfolder: NMToolFolder) -> tuple[float, float] | None:
        """The x range of the data analysed (its rows' data, in the
        subfolder's folder): the earliest start to the latest end (a sample
        past the last point); None if none is found."""
        folder = getattr(toolfolder, "_parent", None)
        found = getattr(folder, "data", None)
        if found is None:
            return None
        lo, hi = math.inf, -math.inf
        for name in self._row_names(toolfolder):
            data = found.get(name) if name else None
            if data is None or data.nparray is None or data.nparray.size == 0:
                continue
            first, last = data.get_xvalue(0), data.get_xvalue(data.nparray.size - 1)
            if first is None or last is None:
                continue
            if data.xarray is None:
                last = float(last) + abs(float(data.xscale.delta))
            lo, hi = min(lo, float(first)), max(hi, float(last))
        return (lo, hi) if hi > lo else None

    def time_range(self, toolfolder: NMToolFolder) -> tuple[float, float] | None:
        """A time histogram's default range: the x range the run searched
        (its note) within the data analysed (e.g. 0 to 200 ms); else the
        first to last event's time; None if neither is known."""
        times = self._values(toolfolder, "EV_x")
        times = (np.asarray(times, dtype=float)[np.isfinite(np.asarray(times, dtype=float))]
                 if times is not None else np.array([]))
        xbgn, xend = self._searched_range(toolfolder)
        lo = float(xbgn) if xbgn is not None and math.isfinite(xbgn) else None
        hi = float(xend) if xend is not None and math.isfinite(xend) else None
        data = self._data_range(toolfolder)
        if data is not None:
            lo = data[0] if lo is None else max(lo, data[0])
            hi = data[1] if hi is None else min(hi, data[1])
        if times.size == 0:
            return (lo, hi) if lo is not None and hi is not None else None
        return (lo if lo is not None else float(times.min()),
                hi if hi is not None else float(times.max()))

    @nmch.records_command
    def time_histogram(self, toolfolder: NMToolFolder, bins: int = 100,
                       binwidth: float | None = None, xbgn: float | None = None,
                       xend: float | None = None,
                       output_mode: str = "count") -> NMData | None:
        """A histogram of *toolfolder*'s event times (EV_x), pooled over its
        epochs (#670), as Spike's PST; saved as H_EV_time in the subfolder
        (replaced if made again). One command, e.g.::

            nm.event.time_histogram(
                nm.folders['Demo'].toolfolders['Event_Record_A_All_0'],
                binwidth=10.0, output_mode='rate')

        Args:
            bins: Equal bins over the range. Default 100.
            binwidth: Bins of this width instead, on its multiples (or from
                *xbgn*).
            xbgn, xend: The range binned; events outside it are left out.
                None (or infinite): the x range the run searched, within the
                data analysed (e.g. 0 to 200 ms); else the first or last
                event's time (:meth:`time_range`).
            output_mode: "count" (default, events per bin), "rate" (count /
                (epochs x bin width), in Hz for times in s or ms) or
                "probability" (count / epochs). The epochs are those
                analysed, with or without events.

        Returns:
            H_EV_time; None if the subfolder has no events.

        Raises:
            ValueError: *output_mode* not one of its choices, *bins* /
                *binwidth* not > 0, or *xend* not after *xbgn*.
        """
        if output_mode not in self.TIME_OUTPUT_MODES:
            raise ValueError("output_mode: %r; one of %s"
                             % (output_mode, ", ".join(self.TIME_OUTPUT_MODES)))
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
            raise ValueError("bins must be a whole number > 0, got %r" % (bins,))
        if binwidth is not None and not (math.isfinite(binwidth) and binwidth > 0):
            raise ValueError("binwidth must be > 0, got %r" % (binwidth,))
        values = self._values(toolfolder, "EV_x")
        values = np.asarray(values if values is not None else [], dtype=float)
        values = values[np.isfinite(values)]
        result = None
        default = self.time_range(toolfolder)
        if values.size and default is not None:
            lo = xbgn if xbgn is not None and math.isfinite(xbgn) else default[0]
            hi = xend if xend is not None and math.isfinite(xend) else default[1]
            if not hi > lo:
                raise ValueError("xend (%g) must be after xbgn (%g)" % (hi, lo))
            if binwidth is None:
                made = nm_math.histogram(values, bins=bins, xrange=(lo, hi))
            else:  # bins from lo, the last ending at hi (or the bin past it)
                n = max(int(math.ceil((hi - lo) / binwidth - 1e-9)), 1)
                made = nm_math.histogram_round_edges(
                    values, bins=list(lo + binwidth * np.arange(n + 1)))
            counts = np.asarray(made["counts"], dtype=float)
            edges = np.asarray(made["edges"], dtype=float)
            delta = float(edges[1] - edges[0])
            n_epochs = max(self.epochs_analysed(toolfolder), 1)
            times = toolfolder.data.get("EV_x")
            units = times.yscale.units if times is not None else None
            if output_mode == "rate":
                factor, rate_units = _rate_units(units or "")
                ydata = counts / (n_epochs * delta) * factor
                yscale = {"label": "Rate", "units": rate_units}
            elif output_mode == "probability":
                ydata = counts / n_epochs
                yscale = {"label": "Probability"}
            else:
                ydata = counts
                yscale = {"label": "Count"}
            name = self.TIME_HISTOGRAM_NAME
            if name in toolfolder.data:
                toolfolder.data.pop(name, quiet=True)
            result = toolfolder.data.new(
                name, nparray=ydata,
                xscale={"start": float(edges[0]), "delta": delta,
                        "label": "Time", "units": units},
                yscale=yscale)
            bins_text = ("bins=%d" % len(counts) if binwidth is None
                         else "binwidth=%g, bins=%d" % (binwidth, len(counts)))
            result.notes.add("NMEvent time histogram: %s, x %g to %g, %s; %d events "
                             "in %d epochs" % (bins_text, edges[0], edges[-1], output_mode,
                                               int(counts.sum()), n_epochs),
                             readonly=True)
        values = {"bins": bins, "binwidth": binwidth, "xbgn": xbgn, "xend": xend,
                  "output_mode": output_mode}
        call = nmu.kwargs_repr(self.time_histogram, values)
        nmch.add_nm_command("%s.time_histogram(%s%s)"
                            % (self._name, nm_ref(toolfolder), call))
        return result

    # ------------------------------------------------------------------
    # Histogram (#670): Event2's Histogram..., as Stats2's

    @nmch.records_command
    def histogram(self, toolfolder: NMToolFolder, name: str,
                  bins: int | str | list = "auto", binwidth: float | None = None,
                  xrange: tuple | None = None, pad: int = 1,
                  output: str = "count") -> dict[str, Any]:
        """A histogram of *toolfolder*'s array *name* (#670): an event or
        rejection table column (e.g. EV_peak_y, EV_intervals, EVR_x) or a
        row array (e.g. EV_rate); saved as ``H_{name}`` in the subfolder
        (replacing an earlier one), as Stats2's Histogram... (#492). One
        command, e.g.::

            nm.event.histogram(nm.folders['Demo'].toolfolders['Event_Record_A_All_0'],
                               'EV_peak_y', binwidth=2)

        See :meth:`NMToolStats2.histogram` for the arguments and result.

        Raises:
            ValueError: *name* isn't an EV_ or EVR_ array, has no finite
                values, or bad bins or output.
            KeyError: *name* isn't in *toolfolder*.
        """
        if not isinstance(name, str) or not name.startswith(("EV_", "EVR_")):
            raise ValueError("not an EV_ or EVR_ array: %r" % (name,))
        if name == "EV_data_names":
            raise ValueError("EV_data_names has no values to histogram")
        result = NMToolStats2.histogram(toolfolder, name, bins=bins, binwidth=binwidth,
                                        xrange=xrange, pad=pad, output=output)
        call = nmu.kwargs_repr(self.histogram,
                               {"bins": bins, "binwidth": binwidth, "xrange": xrange,
                                "pad": pad, "output": output})
        nmch.add_nm_command("%s.histogram(%s, %r%s)"
                            % (self._name, nm_ref(toolfolder), name, call))
        return result

    # What reset() resets: Event1's detection settings (not its Settings ›
    # Event preferences, e.g. refractory, search skip)
    RESET_KEYS = ("algorithm", "polarity", "threshold", "nstdv", "level", "baseline_avg",
                  "baseline_dt", "onset_search", "onset_avg", "onset_nstdv", "onset_limit",
                  "peak_search", "peak_avg", "peak_nstdv", "peak_limit",
                  "criterion_threshold")

    @nmch.records_command
    def reset(self) -> None:
        """Reset the detection settings to their defaults (#666): the
        algorithm, polarity, threshold, nstdv, level (not given, so Event1
        suggests one again), criterion threshold (not the template), baseline, onset and peak searches, and X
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

    def next_search_x(self, data: NMData, event_x: float,
                      peak_x: float | None = None,
                      onset_x: float | None = None) -> float:
        """Where the search after an event at *event_x* (its peak at
        *peak_x*) starts, as a run's (#674, as iNM): its peak (or its
        crossing, with no peak) plus the search skip's points (at least
        one); at least the refractory period past its crossing (#659). So
        Find next finds the events a run does. Template matching (#673):
        one point past its peak, else its onset *onset_x*."""
        delta = abs(float(data.xscale.delta or 1.0))
        if self.__algorithm == "template":
            return next_event_search_x(event_x, peak_x, delta, 1, self.__refractory,
                                       t_onset=onset_x)
        return next_event_search_x(event_x, peak_x, delta, self.__search_skip,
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
        if self.__algorithm == "template" and not self._manual:
            if self.__template_source == "data" and self.__template_data is None:
                raise ValueError("template_data must be set before running "
                                 "algorithm='template'")
            if self.__template_source == "array" and self.__template is None:
                raise ValueError("template must be set before running algorithm='template'")
        self._run_template = None  # the template matched, for EV_template (#673)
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
        # Contiguous epochs (#686): where the last epoch's search went on to
        self._carry: tuple[str, float] | None = None
        self._neighbour_cache = {}
        return True

    def run(self) -> bool:
        """Find events in the current NMData array, as plotted (its channel's
        filters and transforms, as Spike and Stats): each accepted event's
        x, onset, peak and baseline (and their y values), and the rejected ones (an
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
            xbgn = self._carried_start(source, self._xbgn)
            events, rejects, criterion = self._detect(data, xbgn, self._xend,
                                                      self.__max_events)
            self._carry_on(source, data, events + rejects)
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

    def _carried_start(self, source: NMData, xbgn: float) -> float:
        """A run's search start in *source* (#686): if the epoch searched
        before it is the one before it, and contiguous, no earlier than
        where that one's search went on to (past its last event's peak +
        the skip, which may be in this epoch), as in one long recording."""
        carry = getattr(self, "_carry", None)
        if carry is None:
            return xbgn
        place = _channel_arrays(source)
        if place is None or place[1] == 0:
            return xbgn
        arrays, index, _channel = place
        previous = arrays[index - 1]
        if previous.name != carry[0] or not contiguous(previous, arrays[index]):
            return xbgn
        return max(xbgn, carry[1])

    def _carry_on(self, source: NMData, data: NMData, found: list[dict]) -> None:
        """Where the search after *source*'s last event (accepted or
        rejected) goes on to, for the next epoch's (#686)."""
        if not found:
            self._carry = None
            return
        last = max(found, key=lambda e: e["x"])
        self._carry = (source.name, self.next_search_x(
            data, last["x"], _none(last.get("peak")), _none(last.get("onset"))))

    def _detect(self, data: NMData, xbgn: float, xend: float,
                max_events: int = 0) -> tuple[list[dict], list[dict], np.ndarray | None]:
        """*data*'s events from *xbgn* to *xend* with the tool's settings:
        (accepted, rejected, match criterion); each event a dict of x,
        onset, peak (NaN if not searched or found) and base."""
        template = None
        if self.__algorithm == "template":  # #673: as matched to *data*
            template = self.template_for(data)
            if getattr(self, "_run_template", None) is None:
                self._run_template = (template, abs(float(data.xscale.delta or 1.0)))
        # Contiguous epochs (#686): searched with their neighbours' data
        # either side, its crossings in its own x range only
        own = data
        data, before, xbgn, xend = self._padded(own, xbgn, xend, template)
        res = find_events_nmdata(
            data,
            algorithm=self.__algorithm,
            polarity=self.__polarity,
            value=self._detection_value(),
            baseline_avg=self.__baseline_avg,
            baseline_dt=self.__baseline_dt,
            template=template,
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
            search_skip=self.__search_skip,
        )
        events = [self._event(data, x, onset, peak) for x, onset, peak in zip(
            res["detect_times"], res["onset_times"], res["peak_times"])]
        rejects = [_with_y(data, {"x": float(x), "onset": _nan(onset), "peak": _nan(peak)})
                   for x, onset, peak in zip(res["reject_times"],
                                             res["reject_onset_times"],
                                             res["reject_peak_times"])]
        criterion = res["match_criterion"]
        if criterion is not None and data is not own:  # its own points
            n = own.nparray.size
            criterion = np.asarray(criterion, dtype=float)[before:before + n]
            if criterion.size < n:
                criterion = np.concatenate([criterion, np.full(n - criterion.size, np.nan)])
        return events, rejects, criterion

    def _pad_length(self, delta: float, template: np.ndarray | None) -> int:
        """How many points of a contiguous epoch to search on either side of
        one (#686): its baseline, onset and peak windows and limits, the
        template (template matching) and the search skip, so an event near
        its start (its baseline before it) or end (its peak after) is found
        as in one long recording."""
        span = (self.__baseline_dt + self.__baseline_avg + self.__onset_limit
                + self.__onset_avg + self.__peak_limit + self.__peak_avg + self.__refractory)
        if template is not None:
            span += len(template) * delta + self.__template_baseline
        return int(math.ceil(span / delta)) + self.__search_skip + 2

    def _neighbour_values(self, array: NMData, channel, transformed: bool) -> np.ndarray:
        """A neighbouring epoch's values, with the channel's filters and
        transforms if the epoch searched has them; a few kept (#686: each
        epoch of a run is a neighbour twice)."""
        if not transformed:
            return array.nparray
        cache = self.__dict__.setdefault("_neighbour_cache", {})
        key = (id(array), id(array.nparray), channel.transform_str())
        values = cache.get(key)
        if values is None:
            values = channel.transformed(array).nparray
            if len(cache) >= 4:
                cache.pop(next(iter(cache)))
            cache[key] = values
        return values

    def _padded(self, data: NMData, xbgn: float, xend: float,
                template: np.ndarray | None = None) -> tuple[NMData, int, float, float]:
        """*data* with its contiguous neighbours' data either side (#686), as
        (the array searched, its points before *data*'s, the search start
        and end): crossings in *data*'s own x range only (an event belongs
        to the epoch its crossing is in), from its start (Threshold and
        Nstdv: their baseline from Baseline dt before it) to just before its
        end. *data* itself (and *xbgn*, *xend*) if no neighbour is
        contiguous: a channel's epoch whose x scale runs on from the one
        before (:meth:`NMDataSeries.set_xstart_continuous`)."""
        place = _channel_arrays(data) if data.nparray is not None else None
        if place is None:
            return data, 0, xbgn, xend
        arrays, index, channel = place
        previous = arrays[index - 1] if index > 0 else None
        following = arrays[index + 1] if index + 1 < len(arrays) else None
        stored = arrays[index]
        if previous is not None and not contiguous(previous, stored):
            previous = None
        if following is not None and not contiguous(stored, following):
            following = None
        if previous is None and following is None:
            return data, 0, xbgn, xend
        delta = float(data.xscale.delta)
        pad = self._pad_length(delta, template)
        transformed = data is not stored  # the channel's filters, as *data*
        parts, before = [], 0
        if previous is not None:
            values = self._neighbour_values(previous, channel, transformed)
            before = min(pad, values.size)
            parts.append(np.asarray(values[values.size - before:], dtype=float))
        parts.append(np.asarray(data.nparray, dtype=float))
        if following is not None:
            values = self._neighbour_values(following, channel, transformed)
            parts.append(np.asarray(values[:pad], dtype=float))
        start = data.xscale.start
        end = start + data.nparray.size * delta
        searched = NMData(parent=data._parent, name=data.name, nparray=np.concatenate(parts),
                          xscale=dict(data.xscale.to_dict(), start=start - before * delta),
                          yscale=data.yscale.to_dict())
        sliding = self.__algorithm in ("threshold", "nstdv")
        if previous is not None:  # from its own start: its baseline from before it
            xbgn = max(xbgn, start - self.__baseline_dt if sliding else start)
        else:
            xbgn = max(xbgn, start)
        if following is not None:  # its own crossings: not one at the next's start
            xend = min(xend, end - (0.75 * delta if sliding else 1e-6 * delta))
        return searched, before, xbgn, xend

    def baseline_window(self, x: float, onset: float | None = None) -> tuple[float, float]:
        """An event's baseline window, as (centre, width) in x units: for
        Threshold (and Level, Nstdv), baseline_avg wide, centred baseline_dt
        before its crossing *x* (#656); for Template (#673), the template's
        baseline (template_baseline wide) just before its *onset* (else its
        crossing + the baseline), where the template's baseline was matched."""
        if self.__algorithm == "template":
            width = self.__template_baseline
            end = onset if onset is not None and math.isfinite(onset) \
                else float(x) + width
            return end - width / 2.0, width
        return float(x) - self.__baseline_dt, self.__baseline_avg

    def _event(self, data: NMData, x: float, onset, peak) -> dict:
        """An accepted event at *x*: its onset and peak (NaN if not searched
        or found), its baseline (the average over its baseline window, see
        :meth:`baseline_window`; the point there, if 0 wide), #656, and each
        time's y (#658). No amplitude (#668)."""
        centre, width = self.baseline_window(x, _nan(onset))
        base = event_baseline(data, centre, width, 0.0)
        return _with_y(data, {"x": float(x), "onset": _nan(onset), "peak": _nan(peak),
                              "base": base})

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
        if alg == "template":  # #673
            parts.append("template %s" % self.template_description())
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
        ``EV_onset``, ``EV_peak``, ``EV_base``, each time's y, ``EV_epoch``,
        ``EV_intervals``: a row per event, in epoch then time order), the rejection table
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
        if self.__algorithm == "template" and self._run_template is not None:
            tpl, delta = self._run_template  # as matched (#673): from 0 to +1
            ev_template = f.data.new(
                "EV_template", nparray=tpl.copy(),
                xscale={"start": 0.0, "delta": delta, "units": xunits},
                yscale={"label": "Normalized template", "units": ""})
            self._add_note(ev_template, "NMEvent template: %s" % self.template_description())
        numbers = self._row_numbers()
        events = [dict(e, epoch=float(n)) for es, n in zip(self._events, numbers) for e in es]
        rejects = [dict(r, epoch=float(n)) for rs, n in zip(self._rejects, numbers)
                   for r in rs]
        continues = _continues(self.folder, list(self._epoch_names), numbers)  # #686
        _write_table(f, "EV_", self.EVENT_COLUMNS, events, xunits, yunits, continues)
        _write_table(f, "EVR_", self.REJECT_COLUMNS, rejects, xunits, yunits, continues)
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
            (float or None), ``"base"`` (float, NaN if not found; #656;
            no amplitude, #668), ``"y"``, ``"onset_y"``, ``"peak_y"`` (the data at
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
        if not accepted:  # its baseline, as an accepted one's
            event = self._event(data, event["x"], _none(event["onset"]),
                                _none(event["peak"]))
        return {
            "t_event": event["x"],
            "t_onset": _none(event["onset"]),
            "t_peak": _none(event["peak"]),
            "base": event["base"],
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
        continues = _continues(_folder_of(toolfolder), names,  # #686
                               [float(n) for n in self._values(toolfolder, "EV_epoch_num")])
        for prefix, columns, mine, rejected in (
                ("EV_", self.EVENT_COLUMNS, events, False),
                ("EVR_", self.REJECT_COLUMNS, rejects, True)):
            others = [e for e in self.table(toolfolder, rejected) if e["epoch"] != number]
            mine = [dict(e, epoch=number) for e in sorted(mine, key=lambda e: e["x"])]
            rows = sorted(others + mine, key=lambda e: (e["epoch"], e["x"]))
            _write_table(toolfolder, prefix, columns, rows, xunits, yunits, continues)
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
