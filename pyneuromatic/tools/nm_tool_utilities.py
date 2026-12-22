# -*- coding: utf-8 -*-
"""
NMData-aware wrappers for nm_math functions.

Convenience functions that accept NMData objects and automatically unpack
x-scale parameters (start, delta, units) before delegating to the
corresponding pure-numpy functions in nm_math.py.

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

import numpy as np

from pyneuromatic.core.nm_data import NMData
import pyneuromatic.core.nm_math as nm_math


def _sample_rate_from_xscale(data: NMData) -> float:
    """Derive sample rate (Hz) from *data*.xscale.delta and xscale.units.

    Args:
        data: NMData whose xscale.delta gives the sample interval.

    Returns:
        Sample rate in Hz (samples per second).

    Raises:
        ValueError: If data has a non-uniform xarray (variable sample rate),
            or if xscale.delta is zero or unset.
    """
    if data.xarray is not None:
        raise ValueError(
            "cannot derive a single sample_rate: data has a non-uniform "
            "xarray (variable sample rate); filtering is not supported"
        )
    delta = data.xscale.delta
    units = data.xscale.units
    if not delta or delta == 0:
        raise ValueError(
            "cannot derive sample_rate: xscale.delta is zero or unset"
        )
    factor = nm_math.si_scale_factor(units, "s") if units else 1.0
    return 1.0 / (delta * factor)


def find_level_crossings_nmdata(
    data: NMData,
    ylevel: float,
    func_name: str = "level",
    xbgn: float = -math.inf,
    xend: float = math.inf,
    x_interp: bool = True,
    ignore_nans: bool = True,
) -> tuple:
    """Find threshold crossings in an NMData array.

    Convenience wrapper around :func:`~pyneuromatic.core.nm_math.find_level_crossings`
    that unpacks x-scale parameters from *data* automatically.  If *data* has
    a non-uniform ``xarray`` (e.g. variable sample rate), it is passed through
    directly; otherwise ``xscale.start`` and ``xscale.delta`` are used.

    Args:
        data:        NMData containing the y-values and x-scale.
        ylevel:      Y-axis threshold.
        func_name:   Crossing direction: ``"level"`` (all), ``"level+"``
                     (rising), or ``"level-"`` (falling).
        xbgn:          Window start. Default ``-inf`` (no lower bound).
                     If *xbgn* > *xend*, crossings are returned in descending
                     x order (backwards search).
        xend:          Window end. Default ``+inf`` (no upper bound).
        x_interp:    If True (default), return interpolated x at crossing.
        ignore_nans: If True (default), ignore NaN values.

    Returns:
        Tuple ``(indexes, xvalues)`` of numpy arrays.
    """
    if data.xarray is not None:
        return nm_math.find_level_crossings(
            data.nparray,
            ylevel,
            func_name=func_name,
            xarray=data.xarray,
            xbgn=xbgn,
            xend=xend,
            x_interp=x_interp,
            ignore_nans=ignore_nans,
        )
    return nm_math.find_level_crossings(
        data.nparray,
        ylevel,
        func_name=func_name,
        xstart=data.xscale.start,
        xdelta=data.xscale.delta,
        xbgn=xbgn,
        xend=xend,
        x_interp=x_interp,
        ignore_nans=ignore_nans,
    )


def linear_regression_nmdata(
    data: NMData,
    ignore_nans: bool = True,
) -> tuple:
    """Fit a line to an NMData array.

    Convenience wrapper around :func:`~pyneuromatic.core.nm_math.linear_regression`
    that unpacks x-scale parameters from *data* automatically.  If *data* has
    a non-uniform ``xarray``, it is passed through directly; otherwise
    ``xscale.start`` and ``xscale.delta`` are used.

    Args:
        data:        NMData containing the y-values and x-scale.
        ignore_nans: If True (default), ignore NaN values.

    Returns:
        Tuple ``(slope, intercept)``.
    """
    if data.xarray is not None:
        return nm_math.linear_regression(
            data.nparray,
            xarray=data.xarray,
            ignore_nans=ignore_nans,
        )
    return nm_math.linear_regression(
        data.nparray,
        xstart=data.xscale.start,
        xdelta=data.xscale.delta,
        ignore_nans=ignore_nans,
    )


def filter_butterworth_nmdata(
    data: NMData,
    cutoff: float | list[float],
    order: int = 4,
    btype: str = "low",
) -> np.ndarray:
    """Apply a Butterworth filter to an NMData array.

    Convenience wrapper around :func:`~pyneuromatic.core.nm_math.filter_butterworth`
    that derives the sample rate from *data*.xscale automatically.

    Args:
        data:   NMData containing the signal and x-scale.
        cutoff: Cut-off frequency in the same units as the sample rate (Hz).
        order:  Filter order. Default 4.
        btype:  Filter type: ``"low"``, ``"high"``, or ``"band"``.

    Returns:
        Filtered numpy array (same shape as input).
    """
    sr = _sample_rate_from_xscale(data)
    return nm_math.filter_butterworth(data.nparray, cutoff, sr, order, btype)


def filter_bessel_nmdata(
    data: NMData,
    cutoff: float | list[float],
    order: int = 4,
    btype: str = "low",
) -> np.ndarray:
    """Apply a Bessel filter to an NMData array.

    Convenience wrapper around :func:`~pyneuromatic.core.nm_math.filter_bessel`
    that derives the sample rate from *data*.xscale automatically.

    Args:
        data:   NMData containing the signal and x-scale.
        cutoff: Cut-off frequency in Hz.
        order:  Filter order. Default 4.
        btype:  Filter type: ``"low"``, ``"high"``, or ``"band"``.

    Returns:
        Filtered numpy array (same shape as input).
    """
    sr = _sample_rate_from_xscale(data)
    return nm_math.filter_bessel(data.nparray, cutoff, sr, order, btype)


def next_event_search_x(t_event: float, t_peak: float | None, xdelta: float,
                        search_skip: int = 5, refractory: float = 0.0) -> float:
    """Where the search after an event starts (#674), as iNM's: its peak (or,
    with none, its crossing *t_event*) plus *search_skip* points (at least
    one); at least *refractory* after the crossing.

    For Threshold and Nstdv this is the next baseline window's midpoint, so
    the next crossing is at least *baseline_dt* later; for Level, the next
    crossing itself.
    """
    xdelta = abs(float(xdelta)) or 1.0
    from_x = t_peak if t_peak is not None and math.isfinite(t_peak) else t_event
    return max(float(from_x) + max(int(search_skip), 1) * xdelta,
               float(t_event) + float(refractory))


def find_events_nmdata(
    data: NMData,
    algorithm: str,
    polarity: str,
    value: float = 20.0,
    baseline_avg: float = 2.0,
    baseline_dt: float = 2.0,
    template: np.ndarray | None = None,
    criterion_threshold: float = 4.0,
    template_baseline: float = 0.0,
    refractory: float = 0.0,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    onset_search: bool = False,
    onset_avg: float = 1.0,
    onset_nstdv: float = 1.0,
    onset_limit: float = 5.0,
    peak_search: bool = False,
    peak_avg: float = 1.0,
    peak_nstdv: float = 1.0,
    peak_limit: float = 10.0,
    max_events: int = 0,
    match_criterion: np.ndarray | None = None,
    search_slope: bool = False,
    search_skip: int = 5,
) -> dict:
    """Find spontaneous events in an NMData array.

    Convenience wrapper around the nm_math event-detection functions that
    unpacks x-scale parameters from *data* automatically. Supports three
    detection algorithms, optional onset refinement, and optional peak
    refinement (Kudoh & Taguchi 2002; Clements & Bekkers 1997).

    Args:
        data: NMData containing the y-values and x-scale.
        algorithm: Detection algorithm — ``"threshold"``, ``"nstdv"``,
            ``"level"`` (a simple level crossing, on a falling slope for
            negative events or a rising one for positive;
            *value* is the level, #656) or ``"template"``.
        polarity: ``"negative"`` or ``"positive"``.
        value: Threshold magnitude (threshold/nstdv algorithms).
            Ignored for template algorithm.
        baseline_avg: Baseline averaging window (x-units, threshold/nstdv).
        baseline_dt: Detection window after t0 (x-units, threshold/nstdv).
        template: 1-D numpy array (template algorithm only). Normalized to
            [0, 1] internally before calling match_template. If a baseline
            window is desired, it must already be included in this array
            (e.g. leading zeros prepended by the caller). Used only when
            *match_criterion* is ``None``.
        criterion_threshold: Criterion threshold for template matching (default 4).
        template_baseline: Offset (x-units) applied to shift detected times
            forward after criterion level-crossing detection. Use this to
            correct for a baseline window included at the start of the
            template: a baseline of length *B* causes the criterion crossing
            to occur *B* before the true event onset, and this shift recovers
            that offset. Default 0.0 (no shift). Note: the baseline prepending
            itself is the caller's responsibility (see above).
        refractory: Minimum inter-event interval (x-units, all algorithms):
            the next search starts at least this far after an event's
            crossing.
        xbgn: Search start (x-units). Default ``-inf``.
        xend: Search end (x-units). Default ``+inf``.
        onset_search: If True, search backward from each t_event for onset.
        onset_avg: Onset window size (x-units).
        onset_nstdv: Onset N×stdv.
        onset_limit: Max backward search distance (x-units).
        peak_search: If True, search forward from each t_event for peak.
        peak_avg: Peak window size (x-units).
        peak_nstdv: Peak N×stdv.
        peak_limit: Max forward search distance (x-units).
        max_events: Stop after this many accepted events. 0 means no limit
            (default).
        search_slope: Threshold and Nstdv: a crossing counts only on the
            event's slope (#658, iNM SearchSlope; Level's always is).
            Default False.
        search_skip: Threshold, Nstdv and Level search one event at a time,
            as iNM (#674): a crossing, its onset and peak, then the next
            search starts at its peak (or crossing, with no peak) plus this
            many points (at least one; :func:`next_event_search_x`).
            Default 5 (iNM's SearchSkip). Template matching takes each
            criterion crossing in turn (#674: step 6).
        match_criterion: Pre-computed template criterion array (template algorithm
            only). When provided, ``match_template()`` is skipped. Pass the
            cached result of a prior call to avoid recomputing for long
            recordings.

    Returns:
        Dict with keys:
        ``"detect_times"`` — list[float], accepted event x-times.
        ``"onset_times"``  — list[float | None], onset per accepted event.
        ``"peak_times"``   — list[float | None], peak per accepted event.
        ``"reject_times"`` — list[float], t_event for rejected events.
        ``"reject_onset_times"``, ``"reject_peak_times"`` — list[float |
            None], a rejected event's onset and peak where found (#656).
        ``"match_criterion"`` — np.ndarray | None, criterion wave (template
            algorithm only, else None).
        ``"xunits"``       — str, from data.xscale.units.
    """
    yarray = data.nparray
    xstart = data.xscale.start if data.xscale.start is not None else 0.0
    xdelta = data.xscale.delta if data.xscale.delta is not None else 1.0
    xunits = data.xscale.units or ""

    result: dict = {
        "detect_times":    [],
        "onset_times":     [],
        "peak_times":      [],
        "reject_times":    [],
        "reject_onset_times": [],
        "reject_peak_times":  [],
        "match_criterion": None,
        "xunits":          xunits,
    }

    if yarray is None or len(yarray) == 0:
        return result

    if algorithm == "template":
        if match_criterion is None:
            if template is None:
                raise ValueError("template must be provided when algorithm='template'")
            tpl = template.astype(float, copy=True)
            tpl_min = tpl.min()
            tpl_max = tpl.max()
            if tpl_max != tpl_min:
                tpl = (tpl - tpl_min) / (tpl_max - tpl_min)
            match_criterion = nm_math.match_template(yarray, tpl)
        result["match_criterion"] = match_criterion
        func_name = "level-" if polarity == "negative" else "level+"
        thresh = -criterion_threshold if polarity == "negative" else criterion_threshold
        _idxs, candidate_times = nm_math.find_level_crossings(
            match_criterion,
            thresh,
            func_name=func_name,
            xstart=xstart,
            xdelta=xdelta,
            xbgn=xbgn,
            xend=xend,
        )
        candidate_times = list(candidate_times)
        # Shift times to recover true event onset (baseline offset correction)
        if template_baseline > 0:
            candidate_times = [t + template_baseline for t in candidate_times]
        # Apply refractory filter
        if refractory > 0 and len(candidate_times) > 1:
            filtered = [candidate_times[0]]
            for t in candidate_times[1:]:
                if t - filtered[-1] >= refractory:
                    filtered.append(t)
            candidate_times = filtered
        candidates = iter(candidate_times)  # each in turn (step 6: as iNM)

        def next_crossing(_start: float) -> float | None:
            return next(candidates, None)
    elif algorithm == "level":  # a level crossing on the event's slope (#656)
        func_name = "level-" if polarity == "negative" else "level+"
        _idxs, crossings = nm_math.find_level_crossings(
            yarray, value, func_name=func_name, xstart=xstart, xdelta=xdelta,
            xbgn=xbgn, xend=xend)
        crossings = [float(t) for t in crossings]
        tolerance = 1e-9 * abs(xdelta)

        def next_crossing(start: float) -> float | None:
            # As iNM's FindLevel from the search start (#674)
            return next((t for t in crossings if t >= start - tolerance), None)
    else:
        mode = "nstdv" if algorithm == "nstdv" else "threshold"

        def next_crossing(start: float) -> float | None:
            # The baseline window's midpoint starts at *start* (#674)
            found = nm_math.find_events_sliding_baseline(
                yarray, xstart=xstart, xdelta=xdelta, polarity=polarity,
                mode=mode, threshold=value, baseline_avg=baseline_avg,
                baseline_dt=baseline_dt, xbgn=start, xend=xend, max_events=1,
                slope=search_slope)
            return found[0] if found else None

    # One event at a time, as iNM (#674): a crossing, its onset and peak,
    # then the next search from its peak (or crossing) + search_skip points
    start = -math.inf if xbgn is None else float(xbgn)
    while True:
        t_event = next_crossing(start)
        if t_event is None:
            break
        t_onset = None
        t_peak  = None
        rejected = False

        if onset_search:
            t_onset = nm_math.find_event_onset(
                yarray, xstart, xdelta, t_event,
                polarity=polarity,
                avg=onset_avg,
                nstdv=onset_nstdv,
                limit=onset_limit,
            )
            if t_onset is None:
                rejected = True

        # The peak is searched for even if the onset wasn't found (#666): a
        # rejected event still shows its peak, to see why
        if peak_search:
            t_peak = nm_math.find_event_peak(
                yarray, xstart, xdelta, t_event,
                polarity=polarity,
                avg=peak_avg,
                nstdv=peak_nstdv,
                limit=peak_limit,
            )
            if t_peak is None:
                rejected = True

        if rejected:
            result["reject_times"].append(t_event)
            result["reject_onset_times"].append(t_onset)
            result["reject_peak_times"].append(t_peak)
        else:
            result["detect_times"].append(t_event)
            result["onset_times"].append(t_onset)
            result["peak_times"].append(t_peak)
            if max_events > 0 and len(result["detect_times"]) >= max_events:
                break

        if algorithm != "template":
            following = next_event_search_x(t_event, t_peak, xdelta,
                                            search_skip, refractory)
            start = max(following, start + abs(xdelta))  # always moves on

    return result


def fit_nmdata(
    data: NMData,
    func_name: str,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    degree: int = 2,
    x_origin: float = 0.0,
    p0: dict | None = None,
    sigma: np.ndarray | None = None,
    maxfev: int = 10000,
    ignore_nans: bool = True,
    hold: dict | None = None,
    weights: np.ndarray | None = None,
) -> dict:
    """Fit a curve to an NMData array.

    Convenience wrapper around :func:`~pyneuromatic.core.nm_math.fit_line`,
    :func:`~pyneuromatic.core.nm_math.fit_poly`,
    :func:`~pyneuromatic.core.nm_math.fit_exp`, and
    :func:`~pyneuromatic.core.nm_math.fit_gauss` that unpacks x-scale
    parameters from *data* automatically.

    Args:
        data:        NMData containing the y-values and x-scale.
        func_name:   Fitting function — ``"line"``, ``"poly"``, ``"exp"``,
                     or ``"gauss"``.
        xbgn:          Fit window start (x-units). Default ``-inf``.
        xend:          Fit window end (x-units). Default ``+inf``.
        degree:      Polynomial degree (``func_name="poly"`` only). Default 2.
        p0:          Initial parameter estimates for nonlinear fits
                     (``func_name="exp"`` or ``"gauss"`` only). Dict with
                     optional keys specific to each model.
        sigma:       Per-point standard deviations for weighted fitting.
        ignore_nans: If True (default), exclude NaN values before fitting.
        hold:        Parameters fixed at a value, not fitted (#570), e.g.
                     ``{"Y0": 0.0}``.
        weights:     Per-point standard deviations as long as the data
                     (e.g. its Stdv_ array, #571), windowed with it; a
                     point whose weight is NaN or not positive is left out.
                     Instead of *sigma* (the windowed data's).

    Returns:
        Result dict from the underlying ``nm_math.fit_*`` function.

    Raises:
        ValueError: If *func_name* is not one of the supported values.
    """
    xstart = data.xscale.start if data.xscale.start is not None else 0.0
    xdelta = data.xscale.delta if data.xscale.delta is not None else 1.0
    xarray = data.xarray

    yarray = data.nparray
    if weights is not None:  # windowed with the data: their sigma (#571)
        yarray = np.asarray(yarray, dtype=float).copy()
        weights = np.asarray(weights, dtype=float)
        if weights.shape != yarray.shape:
            raise ValueError("weights have %d points, the data %d"
                             % (weights.size, yarray.size))
        bad = ~np.isfinite(weights) | (weights <= 0)
        yarray[bad] = np.nan  # left out
        xdata = (np.asarray(xarray, dtype=float) if xarray is not None
                 else xstart + np.arange(yarray.size) * xdelta)
        keep = (xdata >= xbgn) & (xdata <= xend) & ~np.isnan(yarray)
        sigma = weights[keep]
        ignore_nans = True
    common = dict(xbgn=xbgn, xend=xend, ignore_nans=ignore_nans, hold=hold)
    if xarray is not None:
        common["xarray"] = xarray
    else:
        common["xstart"] = xstart
        common["xdelta"] = xdelta

    if func_name == "line":
        return nm_math.fit_line(yarray, sigma=sigma, **common)
    if func_name.startswith("poly"):
        return nm_math.fit_poly(yarray, degree=degree, sigma=sigma, **common)
    if func_name == "exp":
        return nm_math.fit_exp(yarray, x_origin=x_origin, p0=p0, sigma=sigma, maxfev=maxfev, **common)
    if func_name == "exp2":
        return nm_math.fit_exp2(yarray, x_origin=x_origin, p0=p0, sigma=sigma, maxfev=maxfev, **common)
    if func_name == "gauss":
        return nm_math.fit_gauss(yarray, p0=p0, sigma=sigma, maxfev=maxfev, **common)
    if func_name == "boltzmann":
        return nm_math.fit_boltzmann(yarray, p0=p0, sigma=sigma, maxfev=maxfev, **common)
    raise ValueError(
        "fit_nmdata: func_name must be 'line', 'poly2'–'poly9', 'exp', 'exp2', "
        "'gauss', or 'boltzmann', got %r" % func_name
    )


def filter_notch_nmdata(
    data: NMData,
    freq: float,
    q: float = 30.0,
) -> np.ndarray:
    """Apply a notch filter to an NMData array.

    Convenience wrapper around :func:`~pyneuromatic.core.nm_math.filter_notch`
    that derives the sample rate from *data*.xscale automatically.

    Args:
        data: NMData containing the signal and x-scale.
        freq: Notch frequency in Hz.
        q:    Quality factor. Default 30.0.

    Returns:
        Filtered numpy array (same shape as input).
    """
    sr = _sample_rate_from_xscale(data)
    return nm_math.filter_notch(data.nparray, freq, sr, q)
