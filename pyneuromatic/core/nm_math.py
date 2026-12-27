"""Pure math utility functions shared across pyNeuroMatic.

No NM object dependencies — only numpy/math and nm_utilities.
"""
from __future__ import annotations

import math
import re

import numpy as np

import pyneuromatic.core.nm_utilities as nmu

# =========================================================================
# Inequality helpers
# =========================================================================

_SINGLE_INEQUALITY_OPS: frozenset[str] = frozenset({">", ">=", "<", "<=", "==", "!="})
_RANGE_INEQUALITY_OPS: frozenset[str] = frozenset({"<<", "<=<=", "<=<", "<<="})
VALID_INEQUALITY_OPS: frozenset[str] = _SINGLE_INEQUALITY_OPS | _RANGE_INEQUALITY_OPS


def inequality_mask(
    arr: np.ndarray,
    op: str,
    a: float,
    b: float | None = None,
) -> np.ndarray:
    """Return a boolean mask: True where *arr* satisfies the inequality.

    NaN elements propagate as False (numpy comparison behaviour).

    Args:
        arr: 1-D (or N-D) numpy array of values to test.
        op:  Comparison operator.  Single-threshold: ``">"``, ``">="``,
             ``"<"``, ``"<="``, ``"=="``, ``"!="``.  Range (requires *b*):
             ``"<<"`` (a < y < b), ``"<=<="`` (a <= y <= b),
             ``"<=<"`` (a <= y < b), ``"<<="`` (a < y <= b).
        a:   Threshold value (or lower bound for range operators).
        b:   Upper bound; required for range operators.

    Returns:
        Boolean numpy array, same shape as *arr*.

    Raises:
        ValueError: If *op* is not in ``VALID_INEQUALITY_OPS``, or a range
            op is used without providing *b*.
    """
    if op not in VALID_INEQUALITY_OPS:
        raise ValueError(
            "unknown operator %r. Valid ops: %s" % (op, sorted(VALID_INEQUALITY_OPS))
        )
    if op in _RANGE_INEQUALITY_OPS and b is None:
        raise ValueError("range operator %r requires b to be specified" % op)

    if op == ">":
        return arr > a
    if op == ">=":
        return arr >= a
    if op == "<":
        return arr < a
    if op == "<=":
        return arr <= a
    if op == "==":
        return arr == a
    if op == "!=":
        return arr != a
    if op == "<<":      # a < y < b
        return (arr > a) & (arr < b)
    if op == "<=<=":    # a <= y <= b
        return (arr >= a) & (arr <= b)
    if op == "<=<":     # a <= y < b
        return (arr >= a) & (arr < b)
    # op == "<<="       # a < y <= b
    return (arr > a) & (arr <= b)


def apply_inequality(
    arr: np.ndarray,
    op: str,
    a: float,
    b: float | None = None,
    binary_output: bool = True,
) -> np.ndarray:
    """Apply an inequality test and return the result array.

    Args:
        arr:           Array to test.
        op:            Comparison operator (see :func:`inequality_mask`).
        a:             Threshold / lower bound.
        b:             Upper bound; required for range ops.
        binary_output: If True (default), returns 1.0 where mask is True,
                       0.0 elsewhere.  If False, returns the original value
                       where mask is True and NaN elsewhere.

    Returns:
        Float numpy array, same shape as *arr*.
    """
    mask = inequality_mask(arr, op, a, b)
    if binary_output:
        return mask.astype(float)
    return np.where(mask, arr, np.nan)


def inequality_condition_str(op: str, a: float, b: float | None) -> str:
    """Build a human-readable condition string.

    Examples: ``"y > 50"``, ``"2 < y < 5"``, ``"y == 0"``.
    """
    if op == ">":    return "y > %g" % a
    if op == ">=":   return "y >= %g" % a
    if op == "<":    return "y < %g" % a
    if op == "<=":   return "y <= %g" % a
    if op == "==":   return "y == %g" % a
    if op == "!=":   return "y != %g" % a
    if op == "<<":   return "%g < y < %g" % (a, b)
    if op == "<=<=": return "%g <= y <= %g" % (a, b)
    if op == "<=<":  return "%g <= y < %g" % (a, b)
    if op == "<<=":  return "%g < y <= %g" % (a, b)
    return ""


# =========================================================================
# Arithmetic helpers
# =========================================================================

VALID_ARITH_OPS: frozenset[str] = frozenset({"x", "/", "+", "-", "=", "**"})


def apply_arithmetic(arr: np.ndarray, value, op: str) -> np.ndarray:
    """Apply a binary arithmetic operation between *arr* and *value*.

    Args:
        arr:   Input array.
        value: Scalar float or ndarray of the same length as *arr*.
        op:    One of ``"x"`` (multiply), ``"/"`` (divide), ``"+"`` (add),
               ``"-"`` (subtract), ``"="`` (assign constant/array),
               ``"**"`` (exponentiate).

    Returns:
        Result array (same dtype promotion as numpy default, except ``"="``
        which returns float64).

    Raises:
        ValueError: If *op* is not in ``VALID_ARITH_OPS``.
    """
    if op == "x":
        return arr * value
    if op == "/":
        return arr / value
    if op == "+":
        return arr + value
    if op == "-":
        return arr - value
    if op == "=":
        return np.full_like(arr, value, dtype=float)
    if op == "**":
        return arr ** value
    raise ValueError("unknown op: %r" % op)


# =========================================================================
# Reference-value helper
# =========================================================================


def compute_ref_value(arr: np.ndarray, fxn: str, n_mean: int) -> float:
    """Compute a scalar reference value from *arr* using the given function.

    Args:
        arr:    Array slice to compute the reference from.
        fxn:    One of ``"mean"``, ``"min"``, ``"max"``, ``"mean@min"``,
                ``"mean@max"``.
        n_mean: Number of points to average around the extremum (used
                only for ``"mean@min"`` and ``"mean@max"``).

    Returns:
        Scalar reference value, or ``float("nan")`` if *arr* is empty.
    """
    if len(arr) == 0:
        return float("nan")
    if fxn == "mean":
        return float(np.nanmean(arr))
    if fxn == "min":
        return float(np.nanmin(arr))
    if fxn == "max":
        return float(np.nanmax(arr))
    if fxn == "mean@min":
        i = int(np.nanargmin(arr))
        half = n_mean // 2
        return float(np.nanmean(arr[max(0, i - half):i + half + 1]))
    if fxn == "mean@max":
        i = int(np.nanargmax(arr))
        half = n_mean // 2
        return float(np.nanmean(arr[max(0, i - half):i + half + 1]))
    return float("nan")


# =========================================================================
# Xscale-window helper
# =========================================================================


def xscale_window_to_slice(
    arr: np.ndarray,
    xscale_dict: dict,
    xbgn: float,
    xend: float,
) -> slice:
    """Convert a xscale window to an array slice using xscale start/delta.

    Clips to valid range; returns an empty slice if the window is fully
    outside the array bounds.  Infinite bounds are treated as array
    boundaries (``-inf`` → index 0, ``+inf`` → index len(arr)).

    Args:
        arr:         Array whose length defines the valid index range.
        xscale_dict: Dict with ``"start"`` and ``"delta"`` keys (floats);
                     with ``"xarray"`` (x values, e.g.
                     :meth:`NMData.x_window_dict`), the points by x value,
                     increasing or decreasing (#415).
        xbgn:     Start of the xscale window.  ``-inf`` selects from the
                     beginning of the array.
        xend:       End of the xscale window (inclusive).  ``+inf`` selects
                     to the end of the array.

    Returns:
        A :class:`slice` suitable for indexing *arr*.
    """
    xarray = xscale_dict.get("xarray")
    if xarray is not None:
        # x values (an x array, #415): the points from xbgn to xend by value,
        # whichever way x runs (one way: they're together)
        x = np.asarray(xarray, dtype=float)[:len(arr)]
        lo, hi = min(xbgn, xend), max(xbgn, xend)
        inside = np.flatnonzero((x >= lo) & (x <= hi))
        if inside.size == 0:
            return slice(0, 0)
        return slice(int(inside[0]), int(inside[-1]) + 1)
    start = xscale_dict.get("start", 0.0)
    delta = xscale_dict.get("delta", 1.0)
    if delta == 0:
        return slice(0, 0)
    i0 = 0 if math.isinf(xbgn) else int(round((xbgn - start) / delta))
    i1 = len(arr) if math.isinf(xend) else int(round((xend - start) / delta)) + 1
    i0 = max(0, i0)
    i1 = min(len(arr), i1)
    return slice(i0, i1)


# =========================================================================
# Baseline helper
# =========================================================================


def baseline(
    arr: np.ndarray,
    xscale_dict: dict,
    xbgn: float,
    xend: float,
    ignore_nans: bool = True,
) -> np.ndarray:
    """Subtract a baseline mean from *arr*.

    The baseline is the mean of *arr* over the xscale window [*xbgn*, *xend*].
    If the window slice is empty the baseline is taken as 0.

    Args:
        arr:         Input array.
        xscale_dict: Dict with ``"start"`` and ``"delta"`` keys.
        xbgn:        Window start in xscale units.
        xend:        Window end in xscale units.
        ignore_nans: If True use ``np.nanmean``; otherwise ``np.mean``.

    Returns:
        Float ndarray with baseline subtracted.
    """
    arr = arr.astype(float)
    sl = xscale_window_to_slice(arr, xscale_dict, xbgn, xend)
    segment = arr[sl]
    if len(segment) == 0:
        baseline = 0.0
    elif ignore_nans:
        baseline = float(np.nanmean(segment))
    else:
        baseline = float(np.mean(segment))
    return arr - baseline


# =========================================================================
# Normalize helper
# =========================================================================


def normalize(
    arr: np.ndarray,
    ref_min: float,
    ref_max: float,
    norm_min: float = 0.0,
    norm_max: float = 1.0,
) -> np.ndarray:
    """Rescale *arr* so that *ref_min* maps to *norm_min* and *ref_max* maps to *norm_max*.

    If ``ref_max == ref_min`` the result is a constant array of *norm_min*.

    Args:
        arr:      Input array.
        ref_min:  Low reference value.
        ref_max:  High reference value.
        norm_min: Target minimum (default 0.0).
        norm_max: Target maximum (default 1.0).

    Returns:
        Float ndarray rescaled to [*norm_min*, *norm_max*].
    """
    arr = arr.astype(float)
    ref_range = ref_max - ref_min
    if ref_range == 0:
        return np.full_like(arr, norm_min)
    return (arr - ref_min) / ref_range * (norm_max - norm_min) + norm_min


def apply_normalize(
    arr: np.ndarray,
    xscale_dict: dict,
    min_xbgn: float,
    min_xend: float,
    min_fxn: str,
    min_mean_n: int,
    max_xbgn: float,
    max_xend: float,
    max_fxn: str,
    max_mean_n: int,
    norm_min: float = 0.0,
    norm_max: float = 1.0,
) -> np.ndarray:
    """Rescale *arr* so that a low reference maps to *norm_min* and a high reference maps to *norm_max*.

    Two independent xscale windows define the low and high reference values via
    :func:`compute_ref_value`.  Delegates the rescaling to
    :func:`normalize`.

    Args:
        arr:         Input array.
        xscale_dict: Dict with ``"start"`` and ``"delta"`` keys.
        min_xbgn:    Window 1 start in xscale units.
        min_xend:    Window 1 end in xscale units.
        min_fxn:     Function for the low reference: ``"mean"``, ``"min"``, or
                     ``"mean@min"``.
        min_mean_n:  Points around extremum for ``"mean@min"``.
        max_xbgn:    Window 2 start in xscale units.
        max_xend:    Window 2 end in xscale units.
        max_fxn:     Function for the high reference: ``"mean"``, ``"max"``, or
                     ``"mean@max"``.
        max_mean_n:  Points around extremum for ``"mean@max"``.
        norm_min:    Target normalized minimum (default 0.0).
        norm_max:    Target normalized maximum (default 1.0).

    Returns:
        Float ndarray normalized to [*norm_min*, *norm_max*].
    """
    arr = arr.astype(float)
    sl1 = xscale_window_to_slice(arr, xscale_dict, min_xbgn, min_xend)
    sl2 = xscale_window_to_slice(arr, xscale_dict, max_xbgn, max_xend)
    ref_min = compute_ref_value(arr[sl1], min_fxn, min_mean_n)
    ref_max = compute_ref_value(arr[sl2], max_fxn, max_mean_n)
    return normalize(arr, ref_min, ref_max, norm_min, norm_max)


# =========================================================================
# Fluorescence dF/F₀ helper
# =========================================================================


def dfof(
    arr: np.ndarray,
    xscale_dict: dict,
    xbgn: float,
    xend: float,
    ignore_nans: bool = True,
) -> np.ndarray:
    """Compute dF/F₀ using a baseline window to determine F₀.

    F₀ is the mean of *arr* over the xscale window [*xbgn*, *xend*].
    Delegates to :func:`apply_dfof` once F₀ is determined.
    If the window slice is empty, F₀ is taken as 0.

    Args:
        arr:         Input fluorescence array.
        xscale_dict: Dict with ``"start"`` and ``"delta"`` keys.
        xbgn:        Baseline window start in xscale units.
        xend:        Baseline window end in xscale units.
        ignore_nans: If True use ``np.nanmean``; otherwise ``np.mean``.

    Returns:
        Float ndarray of dF/F₀ = (arr − F₀) / F₀.
    """
    sl = xscale_window_to_slice(arr, xscale_dict, xbgn, xend)
    segment = arr.astype(float)[sl]
    if len(segment) == 0:
        f0 = 0.0
    elif ignore_nans:
        f0 = float(np.nanmean(segment))
    else:
        f0 = float(np.mean(segment))
    return apply_dfof(arr, f0)


def apply_dfof(arr: np.ndarray, f0: float) -> np.ndarray:
    """Return dF/F₀ = (arr − f0) / f0.

    If *f0* is zero, returns an array of NaN (avoids division by zero).

    Args:
        arr: Input fluorescence array (float).
        f0:  Baseline scalar F₀.

    Returns:
        ndarray with same shape as *arr*.
    """
    if f0 == 0.0:
        return np.full_like(arr, np.nan, dtype=float)
    return (arr - f0) / f0


# =========================================================================
# SI unit helpers
# =========================================================================

# SI prefix → base-10 exponent
_SI_PREFIX_EXPONENTS: dict[str, int] = {
    "f": -15,       # femto
    "p": -12,       # pico
    "n": -9,        # nano
    "u": -6,        # micro (ASCII)
    "\u00b5": -6,   # µ (U+00B5 micro sign)
    "\u03bc": -6,   # μ (U+03BC Greek mu)
    "m": -3,        # milli
    "":   0,        # (no prefix — base unit)
    "k":  3,        # kilo
    "M":  6,        # mega
    "G":  9,        # giga
    "T": 12,        # tera
}

# Spelled-out base units → their SI symbol, e.g. iNM's "msec" (ms)
_BASE_UNIT_ALIASES: dict[str, str] = {
    "sec": "s",
    "secs": "s",
}


def parse_si_units(units: str) -> tuple[str, str]:
    """Split an SI-prefixed units string into ``(prefix, base_unit)``.

    The first character is treated as a prefix if it is a known SI prefix
    AND the string is longer than one character.

    Examples::

        parse_si_units("pA")  → ("p",  "A")
        parse_si_units("mV")  → ("m",  "V")
        parse_si_units("V")   → ("",   "V")
        parse_si_units("ms")  → ("m",  "s")
        parse_si_units("kHz") → ("k",  "Hz")
        parse_si_units("msec") → ("m", "s")   (as iNM's; "sec" → ("", "s"))

    Args:
        units: Non-empty units string (e.g. ``"pA"``, ``"mV"``).

    Returns:
        Tuple ``(prefix, base_unit)`` where *prefix* is ``""`` when no
        recognised SI prefix is present.

    Raises:
        ValueError: If *units* is empty.
    """
    if not units:
        raise ValueError("units string is empty")
    first = units[0]
    if len(units) > 1 and first in _SI_PREFIX_EXPONENTS:
        prefix, base = first, units[1:]
    else:
        prefix, base = "", units
    return (prefix, _BASE_UNIT_ALIASES.get(base, base))


def si_scale_factor(from_units: str, to_units: str) -> float:
    """Return the multiplicative factor to convert *from_units* → *to_units*.

    Both strings must share the same base unit (e.g. ``"A"``).

    Examples::

        si_scale_factor("pA", "nA") → 1e-3   (1 pA = 0.001 nA)
        si_scale_factor("mV", "V")  → 1e-3
        si_scale_factor("V",  "mV") → 1e3

    Supported base units include ``"V"`` (volts), ``"A"`` (amperes),
    ``"Ohm"`` or ``"Ω"`` (ohms), and ``"s"`` (seconds).

    Args:
        from_units: Source units string (e.g. ``"pA"``).
        to_units:   Target units string (e.g. ``"nA"``).

    Returns:
        Float scale factor.

    Raises:
        ValueError: If base units differ, or either prefix is unrecognised.
    """
    from_prefix, from_base = parse_si_units(from_units)
    to_prefix, to_base = parse_si_units(to_units)
    if from_base != to_base:
        raise ValueError(
            "base units must match: %r (from %r) vs %r (from %r)"
            % (from_base, from_units, to_base, to_units)
        )
    exp_diff = _SI_PREFIX_EXPONENTS[from_prefix] - _SI_PREFIX_EXPONENTS[to_prefix]
    return 10.0 ** exp_diff


# =========================================================================
# Array statistics
# =========================================================================


def array_stats(
    yarray: np.ndarray,
    ignore_nans: bool = False,
    results: dict | None = None,
) -> dict:
    """Compute all summary statistics of a numpy array in a single pass.

    Computes mean, std, sem, rms, N, NaNs, INFs, min, max.

    Args:
        yarray:      Input numpy array.
        ignore_nans: If True, exclude NaN values from calculations.
        results:     Optional dict to populate. Created if None.

    Returns:
        Results dict with keys: mean, std, sem, rms, N, NaNs, INFs, min, max.

    Raises:
        TypeError: If *yarray* is not a numpy ndarray or *results* is not
            a dict.
    """
    if not isinstance(yarray, np.ndarray):
        raise TypeError(nmu.type_error_str(yarray, "yarray", "NumPy ndarray"))
    if results is None:
        results = {}
    elif not isinstance(results, dict):
        raise TypeError(nmu.type_error_str(results, "results", "dictionary"))

    nans = int(np.count_nonzero(np.isnan(yarray)))
    infs = int(np.count_nonzero(np.isinf(yarray)))
    results["NaNs"] = nans
    results["INFs"] = infs

    if ignore_nans:
        arr = yarray[~np.isnan(yarray)]
    else:
        arr = yarray

    n = arr.size
    results["N"] = n

    if n == 0:
        results["mean"] = math.nan
        results["std"] = math.nan
        results["sem"] = math.nan
        results["rms"] = math.nan
        results["min"] = math.nan
        results["max"] = math.nan
        return results

    results["mean"] = float(np.mean(arr))
    results["std"] = float(np.std(arr, ddof=1) if n > 1 else math.nan)
    results["sem"] = (results["std"] / math.sqrt(n) if n > 1 else math.nan)
    results["rms"] = float(math.sqrt(np.mean(np.square(arr))))
    results["min"] = float(np.min(arr))
    results["max"] = float(np.max(arr))

    return results


# =========================================================================
# Level crossings
# =========================================================================


def interp_x(ylevel: float, x0: float, y0: float, x1: float, y1: float) -> float:
    """Interpolate the x-coordinate where a line segment crosses *ylevel*.

    Fits a line through (x0, y0) and (x1, y1) and returns the xvalue
    where that line equals *ylevel*.

    Args:
        ylevel: The y-axis threshold to intersect.
        x0, y0: Coordinates of the first point.
        x1, y1: Coordinates of the second point.

    Returns:
        Interpolated xvalue (float) at y = ylevel.
    """
    dx = x1 - x0
    dy = y1 - y0
    m = dy / dx
    b = y1 - m * x1
    x = (ylevel - b) / m
    return x


def find_level_crossings(
    yarray: np.ndarray,
    ylevel: float,
    func_name: str = "level",
    xarray: np.ndarray | None = None,
    xstart: float = 0,
    xdelta: float = 1,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    x_interp: bool = True,
    ignore_nans: bool = True,
) -> tuple:
    """Find crossings of a y-axis level in a data array.

    A crossing is detected wherever the signal transitions across *ylevel*
    (i.e. ``np.diff(yarray > ylevel)`` is True). For each crossing, the
    nearest sample index and interpolated xvalue are returned.

    Args:
        yarray:      1-D numpy array of yvalues to search.
        ylevel:      The y-axis threshold to search for.
        func_name:   Controls which crossing directions are returned:
                     ``"level"`` — all crossings (both rising and falling).
                     ``"level+"`` — rising crossings only.
                     ``"level-"`` — falling crossings only.
        xarray:      Optional 1-D numpy array of xvalues (same size as
                     *yarray*). Used instead of *xstart*/*xdelta* when
                     provided.
        xstart:      X-scale start value; used when *xarray* is None.
        xdelta:      X-scale sample interval; used when *xarray* is None.
        xbgn:          X-axis window start. Only crossings at x >= xbgn are
                     returned. Default ``-inf`` (no lower bound).
                     If *xbgn* > *xend*, a backwards search is performed: the
                     window is ``[xend, xbgn]`` and crossings are returned in
                     descending x order.
        xend:          X-axis window end. Only crossings at x <= xend are
                     returned. Default ``+inf`` (no upper bound).
        x_interp:    If True (default), returns the interpolated xvalue at
                     the exact crossing. If False, returns the xvalue at
                     the nearest sample index.
        ignore_nans: If True (default), NaN values are skipped during
                     transition detection. A crossing between two non-NaN
                     samples is still detected even if NaN values lie
                     between them; the two bounding non-NaN samples and
                     their x positions are used to linearly interpolate
                     the crossing x location.
                     If False, a NaN sample acts as ``False`` in the
                     ``y > ylevel`` comparison, which silently blocks
                     detection of crossings that span a NaN gap.

    Returns:
        Tuple ``(indexes, xvalues)`` of numpy arrays:
        *indexes* — sample indices (int) nearest to each crossing.
        *xvalues* — xvalues (float) at each crossing location.
        Both arrays are empty if no crossings are found.
        If *xbgn* > *xend* (backwards search), both arrays are in descending
        x order.

    Raises:
        TypeError:  If *func_name* is not a string, *yarray*/*xarray* is
                    not a numpy ndarray, or *xbgn*/*xend* is a bool.
        ValueError: If *func_name* does not contain ``"level"``, *ylevel*
                    is inf/nan, *xstart*/*xdelta* is inf/nan, *xbgn*/*xend*
                    is NaN, or *xarray* size differs from *yarray*.
    """
    if not isinstance(func_name, str):
        raise TypeError(nmu.type_error_str(func_name, "func_name", "string"))

    f = func_name.lower()
    if "level" not in f:
        raise ValueError("func_name: '%s'" % func_name)

    if isinstance(ylevel, float):
        if math.isinf(ylevel) or math.isnan(ylevel):
            raise ValueError("ylevel: '%s'" % ylevel)
    else:
        ylevel = float(ylevel)

    if not isinstance(yarray, np.ndarray):
        raise TypeError(nmu.type_error_str(yarray, "yarray", "NumPy.ndarray"))

    found_xarray = False

    if xarray is None:
        pass
    elif isinstance(xarray, np.ndarray):
        if xarray.size == yarray.size:
            found_xarray = True
        else:
            raise ValueError(
                "x-y paired NumPy arrays have different size: %s != %s"
                % (xarray.size, yarray.size)
            )
    else:
        raise TypeError(nmu.type_error_str(xarray, "xarray", "NumPy.ndarray"))

    if isinstance(xstart, float):
        if math.isinf(xstart) or math.isnan(xstart):
            raise ValueError("xstart: '%s'" % xstart)
    else:
        xstart = float(xstart)

    if isinstance(xdelta, float):
        if math.isinf(xdelta) or math.isnan(xdelta):
            raise ValueError("xdelta: '%s'" % xdelta)
    else:
        xdelta = float(xdelta)

    if not isinstance(x_interp, bool):
        x_interp = True
    if not isinstance(ignore_nans, bool):
        ignore_nans = True

    # Validate xbgn / xend window parameters
    if isinstance(xbgn, bool):
        raise TypeError(nmu.type_error_str(xbgn, "xbgn", "float"))
    if isinstance(xend, bool):
        raise TypeError(nmu.type_error_str(xend, "xend", "float"))
    xbgn = float(xbgn)
    xend = float(xend)
    if math.isnan(xbgn):
        raise ValueError("xbgn: '%s'" % xbgn)
    if math.isnan(xend):
        raise ValueError("xend: '%s'" % xend)

    backward = xbgn > xend
    x_low  = min(xbgn, xend)
    x_high = max(xbgn, xend)

    # NaN compaction: remove NaN samples but keep their
    # x positions so that a crossing between two non-NaN samples separated by
    # a NaN gap is still detected via linear interpolation of their x values.
    orig_indices = None  # maps compact index → original yarray index
    if ignore_nans and np.any(np.isnan(yarray)):
        keep = ~np.isnan(yarray)
        orig_indices = np.where(keep)[0]
        # Build explicit x values for the kept samples before discarding yarray
        if found_xarray:
            xarray = xarray[keep]
        else:
            xarray = xstart + orig_indices * xdelta
            found_xarray = True
        yarray = yarray[keep]

    n = len(yarray)

    # Slice yarray (and xarray) to the x-window before running np.diff.
    # A crossing between samples i-1 and i has x_cross in (x[i-1], x[i]).
    # If x[i] < x_low the crossing is definitely before the window; if
    # x[i-1] > x_high it is definitely after.  Convert the window to an
    # index range (with floor/ceil so boundary crossings are never missed),
    # then keep the precise x_cross check inside the loop.
    if not found_xarray:
        i_low  = (max(0, math.floor((x_low  - xstart) / xdelta))
                  if not math.isinf(x_low)  else 0)
        i_high = (min(n - 1, math.ceil((x_high - xstart) / xdelta))
                  if not math.isinf(x_high) else n - 1)
    else:
        # The points from x_low to x_high by value, whichever way x runs
        # (#415; increasing: as searchsorted's left and right)
        inside = np.flatnonzero((xarray >= x_low) & (xarray <= x_high))
        i_low = int(inside[0]) if inside.size else n
        i_high = int(inside[-1]) if inside.size else -1

    # i_offset is added back to local indices after slicing
    i_offset = i_low
    y_slice  = yarray[i_low: i_high + 1]

    level_crossings = np.diff(y_slice > ylevel, prepend=False)
    locations = np.argwhere(level_crossings)
    if len(locations.shape) != 2:
        raise RuntimeError("locations shape should be 2")
    locations = locations[:, 0]

    indexes = []
    xvalues = []

    for i_local in locations:
        if i_local == 0 and i_offset == 0:
            continue

        i = i_local + i_offset   # global index in yarray

        y0 = yarray[i - 1]
        y1 = yarray[i]

        # The window's first sample (prepend=False) is a candidate whether or
        # not the sample before it is across the level: only a real crossing
        # (#673: else the line through them meets the level far away)
        if (y0 > ylevel) == (y1 > ylevel):
            continue

        if f == "level+":
            if y1 <= y0:
                continue
        elif f == "level-":
            if y1 >= y0:
                continue

        if found_xarray:
            xa = xarray[i - 1]
            xb = xarray[i]
            dx = xb - xa
        else:
            xa = xstart + (i - 1) * xdelta
            xb = xstart + i * xdelta
            dx = xdelta

        # Interpolated crossing x — used for window check and nearest-sample logic
        dy = y1 - y0
        m = dy / dx
        b = y1 - m * xb
        x_cross = (ylevel - b) / m

        # Precise window check (guards against floor/ceil boundary cases)
        if not (x_low <= x_cross <= x_high):
            continue

        if abs(x_cross - xa) <= abs(x_cross - xb):
            idx = int(orig_indices[i - 1]) if orig_indices is not None else i - 1
            indexes.append(idx)
            xvalues.append(x_cross if x_interp else xa)
        else:
            idx = int(orig_indices[i]) if orig_indices is not None else i
            indexes.append(idx)
            xvalues.append(x_cross if x_interp else xb)

    if backward:
        indexes.reverse()
        xvalues.reverse()

    return (np.array(indexes), np.array(xvalues))


# =========================================================================
# Event detection
# =========================================================================

_VALID_EVENT_POLARITIES: frozenset[str] = frozenset({"negative", "positive"})
_VALID_SLIDING_MODES: frozenset[str] = frozenset({"threshold", "nstdv"})


def find_events_sliding_baseline(
    yarray: np.ndarray,
    xstart: float,
    xdelta: float,
    polarity: str,
    mode: str,
    threshold: float,
    baseline_avg: float,
    baseline_dt: float,
    refractory: float = 0.0,
    xbgn: float | None = None,
    xend: float | None = None,
    max_events: int = 0,
    slope: bool = False,
) -> list[float]:
    """Detect events using a sliding baseline (Kudoh & Taguchi 2002).

    Forward sliding-window search. At each baseline midpoint t0, computes
    the local average (and optionally stdv) within a window of size
    *baseline_avg*, then checks whether the data at t0 + *baseline_dt*
    crosses the detection level. After a detection, the search resumes at
    t_event + *refractory*.

    Args:
        yarray: 1-D numpy array of y-values.
        xstart: X-value of the first sample.
        xdelta: Sample interval (must be > 0).
        polarity: ``"negative"`` (detect downward deflections) or
            ``"positive"`` (detect upward deflections).
        mode: ``"threshold"`` (fixed amplitude) or ``"nstdv"`` (N×stdv of
            local baseline).
        threshold: Threshold magnitude (>= 0). For mode="threshold" the
            detection level is Y_avg ± threshold; for mode="nstdv" it is
            Y_avg ± threshold × Y_stdv.
        baseline_avg: Baseline averaging window size (x-units). Set to 0
            to use the single point at t0 instead of a windowed average.
        baseline_dt: Time from t0 to the candidate detection point (x-units,
            > 0). Equivalent to *wi* of Kudoh & Taguchi 2002.
        refractory: Minimum time between events (x-units, >= 0). After each
            detection the next search begins at t_event + refractory.
            Default 0.0 (next t0 = t_event, no enforced gap).
        xbgn: Search start (x-units). Default None (start of array).
        xend: Search end (x-units). Default None (end of array).
        max_events: Stop after finding this many events. 0 means no limit
            (default).
        slope: A crossing counts only on the event's slope (#658):
            the data falling through it (negative events) or
            rising (positive), its points before and after it on either
            side; else the search moves on a point. Default False.

    Returns:
        List of detected event x-times (floats).

    Raises:
        TypeError: If yarray is not a numpy ndarray or numeric params have
            wrong types (bool rejected).
        ValueError: If polarity or mode are invalid, or threshold/baseline_dt
            violate their bounds.
    """
    if not isinstance(yarray, np.ndarray):
        raise TypeError(nmu.type_error_str(yarray, "yarray", "numpy.ndarray"))
    if not isinstance(polarity, str) or polarity not in _VALID_EVENT_POLARITIES:
        raise ValueError(
            "polarity must be one of %s, got %r"
            % (sorted(_VALID_EVENT_POLARITIES), polarity)
        )
    if not isinstance(mode, str) or mode not in _VALID_SLIDING_MODES:
        raise ValueError(
            "mode must be one of %s, got %r"
            % (sorted(_VALID_SLIDING_MODES), mode)
        )
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(nmu.type_error_str(threshold, "threshold", "float"))
    threshold = float(threshold)
    if threshold < 0:
        raise ValueError("threshold must be >= 0, got %g" % threshold)
    if isinstance(xstart, bool) or not isinstance(xstart, (int, float)):
        raise TypeError(nmu.type_error_str(xstart, "xstart", "float"))
    xstart = float(xstart)
    if isinstance(xdelta, bool) or not isinstance(xdelta, (int, float)):
        raise TypeError(nmu.type_error_str(xdelta, "xdelta", "float"))
    xdelta = float(xdelta)
    if xdelta <= 0:
        raise ValueError("xdelta must be > 0, got %g" % xdelta)
    if isinstance(baseline_avg, bool) or not isinstance(baseline_avg, (int, float)):
        raise TypeError(nmu.type_error_str(baseline_avg, "baseline_avg", "float"))
    baseline_avg = float(baseline_avg)
    if baseline_avg < 0:
        raise ValueError("baseline_avg must be >= 0, got %g" % baseline_avg)
    if mode == "nstdv" and baseline_avg == 0:
        raise ValueError("baseline_avg must be > 0 when mode='nstdv' (required to compute stdv)")
    if isinstance(baseline_dt, bool) or not isinstance(baseline_dt, (int, float)):
        raise TypeError(nmu.type_error_str(baseline_dt, "baseline_dt", "float"))
    baseline_dt = float(baseline_dt)
    if baseline_dt <= 0:
        raise ValueError("baseline_dt must be > 0, got %g" % baseline_dt)
    if isinstance(refractory, bool) or not isinstance(refractory, (int, float)):
        raise TypeError(nmu.type_error_str(refractory, "refractory", "float"))
    refractory = float(refractory)
    if refractory < 0:
        raise ValueError("refractory must be >= 0, got %g" % refractory)

    n = len(yarray)
    if n == 0:
        return []

    i0 = (0 if xbgn is None or (isinstance(xbgn, float) and math.isinf(xbgn))
          else max(0, round((float(xbgn) - xstart) / xdelta)))
    i1 = (n - 1 if xend is None or (isinstance(xend, float) and math.isinf(xend))
          else min(n - 1, round((float(xend) - xstart) / xdelta)))
    if i0 > i1:
        return []

    avg_ihalf = max(0, round(baseline_avg / xdelta / 2)) if baseline_avg > 0 else 0
    dt_pts   = max(1, round(baseline_dt / xdelta))
    ref_pts  = max(0, round(refractory / xdelta))

    yf = yarray.astype(float, copy=False)
    neg      = (polarity == "negative")
    use_nstdv = (mode == "nstdv")

    # Whether each baseline midpoint t0 crosses depends on t0 alone, so
    # blocks of t0 are tested at once (#688), the next search from the first
    # crossing found + the refractory period; small blocks first, as a
    # search for the next event (max_events=1) usually stops soon
    last = min(i1, n - 1) - dt_pts  # the last t0 with its detection point
    width = 2 * avg_ihalf + 1
    block_max = max(_BLOCK_MIN, _BLOCK_POINTS // width)
    events: list[float] = []
    t0_idx = i0
    block = _BLOCK_MIN
    while t0_idx <= last:
        b = min(last, t0_idx + block - 1)
        hits = np.flatnonzero(_sliding_crossed(
            yf, t0_idx, b, avg_ihalf, dt_pts, threshold, neg, use_nstdv, slope))
        if hits.size == 0:
            t0_idx = b + 1
            block = min(2 * block, block_max)
            continue
        det_idx = t0_idx + int(hits[0]) + dt_pts
        events.append(xstart + det_idx * xdelta)
        if max_events > 0 and len(events) >= max_events:
            break
        t0_idx = det_idx + max(1, ref_pts)

    return events


# Window statistics are computed for blocks of points at once (#688): at
# first this many points, doubling, at most _BLOCK_POINTS values in a block
_BLOCK_MIN = 64
_BLOCK_POINTS = 1 << 20


def _sliding_crossed(yf: np.ndarray, a: int, b: int, avg_ihalf: int, dt_pts: int,
                     threshold: float, neg: bool, use_nstdv: bool,
                     slope: bool) -> np.ndarray:
    """For baseline midpoints t0 = *a* to *b* (both included): whether the
    data at t0 + *dt_pts* crosses the detection level, as
    find_events_sliding_baseline's. The baseline is the mean (and sample
    stdv) of t0 ± *avg_ihalf* points, clipped to the data; a NaN in it, no
    crossing."""
    n = len(yf)
    t0 = np.arange(a, b + 1)
    if avg_ihalf == 0:
        y_avg = yf[a:b + 1]
        y_std = np.zeros(t0.size)
    else:
        width = 2 * avg_ihalf + 1
        y_avg = np.empty(t0.size)
        y_std = np.zeros(t0.size)
        # Whole windows, at once
        lo = max(a, avg_ihalf)
        hi = min(b, n - 1 - avg_ihalf)
        if lo <= hi:
            windows = np.lib.stride_tricks.sliding_window_view(
                yf[lo - avg_ihalf:hi + avg_ihalf + 1], width)
            y_avg[lo - a:hi - a + 1] = windows.mean(axis=1)
            if use_nstdv:  # sample stdv, as iNM's WaveStats V_sdev (#674)
                y_std[lo - a:hi - a + 1] = windows.std(axis=1, ddof=1)
        # Windows clipped at the data's edges, one at a time
        edges = ([t for t in range(a, b + 1)] if lo > hi
                 else [*range(a, lo), *range(hi + 1, b + 1)])
        for t in edges:
            window = yf[max(0, t - avg_ihalf):min(n - 1, t + avg_ihalf) + 1]
            y_avg[t - a] = np.mean(window)
            if use_nstdv and window.size > 1:
                y_std[t - a] = np.std(window, ddof=1)
    offset = threshold * y_std if use_nstdv else threshold
    det = t0 + dt_pts
    y_det = yf[det]
    with np.errstate(invalid="ignore"):
        # At or beyond the level, as iNM's NMEventFindNext (#674)
        crossed = (y_det <= y_avg - offset) if neg else (y_det >= y_avg + offset)
        if slope:  # on the event's slope (#658)
            inside = (det >= 1) & (det + 1 < n)
            before = yf[np.clip(det - 1, 0, n - 1)]
            after = yf[np.clip(det + 1, 0, n - 1)]
            if neg:
                on_slope = (before > y_det) & (y_det > after)
            else:
                on_slope = (before < y_det) & (y_det < after)
            crossed &= inside & on_slope
    return crossed


def _block_stats(yf: np.ndarray, first: int, count: int,
                 width: int) -> tuple[np.ndarray, np.ndarray]:
    """(means, sample stdvs) of the *count* windows of *width* points
    starting at *first*, *first* + 1, ..., NaNs left out, as _window_stats
    for each (#688)."""
    windows = np.lib.stride_tricks.sliding_window_view(
        yf[first:first + count + width - 1], width)
    finite = np.isfinite(windows)
    if finite.all():
        mean = windows.mean(axis=1)
        std = (windows.std(axis=1, ddof=1) if width > 1
               else np.full(count, math.nan))
        return mean, std
    k = finite.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(finite, windows, 0.0).sum(axis=1) / k
        dev = np.where(finite, windows - mean[:, None], 0.0)
        std = np.sqrt((dev * dev).sum(axis=1) / (k - 1))
    mean[k == 0] = math.nan
    std[k <= 1] = math.nan
    return mean, std


def _blocks(start: int, stop: int, step: int):
    """(first, last) index blocks from *start* towards *stop* (excluded),
    forwards (*step* 1) or backwards (-1); small ones first (#688)."""
    size = _BLOCK_MIN
    i = start
    while (i < stop) if step > 0 else (i > stop):
        j = min(stop - 1, i + size - 1) if step > 0 else max(stop + 1, i - size + 1)
        yield (i, j) if step > 0 else (j, i)
        i = j + step
        size = min(2 * size, _BLOCK_POINTS)


def _window_points(avg: float, xdelta: float) -> int:
    """A sliding window's extra points, as iNM's ``floor(avg/dx)`` (#674):
    the window is this many points plus one. At least 1 (iNM's onset and
    peak searches need one); a tiny tolerance so e.g. 0.3 / 0.1 gives 3."""
    return max(1, int(math.floor(float(avg) / xdelta + 1e-9))) if avg > 0 else 1


def _window_stats(yf: np.ndarray, lo: int, hi: int) -> tuple[float, float]:
    """(mean, sample stdv) of points *lo* to *hi* (both included), NaNs left
    out, as Igor's WaveStats (V_avg, V_sdev). One window's; the searches
    use _block_stats, the same for a block of windows at once (#688)."""
    window = yf[lo: hi + 1]
    window = window[np.isfinite(window)]
    if window.size == 0:
        return math.nan, math.nan
    mean = float(window.mean())
    std = float(window.std(ddof=1)) if window.size > 1 else math.nan
    return mean, std


def _check_event_search(yarray, polarity, xdelta, limit) -> tuple[float, float]:
    if not isinstance(yarray, np.ndarray):
        raise TypeError(nmu.type_error_str(yarray, "yarray", "numpy.ndarray"))
    if not isinstance(polarity, str) or polarity not in _VALID_EVENT_POLARITIES:
        raise ValueError(
            "polarity must be one of %s, got %r"
            % (sorted(_VALID_EVENT_POLARITIES), polarity)
        )
    if isinstance(xdelta, bool) or not isinstance(xdelta, (int, float)):
        raise TypeError(nmu.type_error_str(xdelta, "xdelta", "float"))
    xdelta = float(xdelta)
    if xdelta <= 0:
        raise ValueError("xdelta must be > 0, got %g" % xdelta)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)):
        raise TypeError(nmu.type_error_str(limit, "limit", "float"))
    limit = float(limit)
    if limit <= 0:
        raise ValueError("limit must be > 0, got %g" % limit)
    return xdelta, limit


def find_event_onset(
    yarray: np.ndarray,
    xstart: float,
    xdelta: float,
    t_event: float,
    polarity: str,
    avg: float,
    nstdv: float,
    limit: float,
) -> float | None:
    """Backward sliding-window search for event onset (Kudoh & Taguchi
    2002), as iNM's ``NMFindOnset`` (#674).

    From *t_event* back to *t_event* - *limit*: at each point, the mean and
    sample stdv of a window of it and the ``floor(avg/dx)`` points before it
    (all within the limit); the onset is the first point at or below
    ``mean + nstdv × stdv`` (positive events; at or above ``mean - nstdv ×
    stdv`` for negative), i.e. back at the baseline's noise.

    Args:
        yarray: 1-D numpy array of y-values.
        xstart: X-value of the first sample.
        xdelta: Sample interval (must be > 0).
        t_event: X-time of the detected event (start of backward search).
        polarity: ``"negative"`` or ``"positive"``.
        avg: Window size (x-units, >= 0): ``floor(avg/dx)`` + 1 points (at
            least 2).
        nstdv: Number of standard deviations for the level (>= 0).
        limit: Maximum backward search distance from t_event (x-units, > 0).

    Returns:
        X-time of onset (float), or None if not found within *limit*.

    Raises:
        TypeError: If yarray is not a numpy ndarray or params have wrong types.
        ValueError: If polarity is invalid or limit <= 0.
    """
    xdelta, limit = _check_event_search(yarray, polarity, xdelta, limit)
    n = len(yarray)
    if n == 0:
        return None
    xstart = float(xstart)
    avg_n = _window_points(avg, xdelta)
    # iNM: ibgn = x2pnt(t_event - limit) + avgN, iend = x2pnt(t_event)
    ibgn = max(0, round((float(t_event) - limit - xstart) / xdelta)) + avg_n
    iend = min(n - 1, round((float(t_event) - xstart) / xdelta))
    if ibgn >= iend:
        return None
    yf = yarray.astype(float, copy=False)
    neg = (polarity == "negative")
    # Blocks of points at once, back from iend (#688)
    for lo, hi in _blocks(iend, ibgn, -1):
        mean, std = _block_stats(yf, lo - avg_n, hi - lo + 1, avg_n + 1)
        y = yf[lo:hi + 1]
        with np.errstate(invalid="ignore"):
            level = (mean - nstdv * std) if neg else (mean + nstdv * std)
            found = np.isfinite(level) & ((y >= level) if neg else (y <= level))
        hits = np.flatnonzero(found)
        if hits.size:
            return xstart + (lo + int(hits[-1])) * xdelta
    return None


def find_event_peak(
    yarray: np.ndarray,
    xstart: float,
    xdelta: float,
    t_event: float,
    polarity: str,
    avg: float,
    nstdv: float,
    limit: float,
) -> float | None:
    """Forward sliding-window search for event peak (Kudoh & Taguchi
    2002), as iNM's ``NMFindPeak`` (#674).

    From the point after *t_event* to *t_event* + *limit*: at each point,
    the mean and sample stdv of a window of it and the ``floor(avg/dx)``
    points after it (all within the limit); the peak is the first point
    whose window's mean is beyond the data at *t_event* (above it for
    positive events, below for negative: the event still rising) and which
    is at or above ``mean + nstdv × stdv`` (at or below ``mean - nstdv ×
    stdv`` for negative), i.e. the window falls away from it.

    Args:
        yarray: 1-D numpy array of y-values.
        xstart: X-value of the first sample.
        xdelta: Sample interval (must be > 0).
        t_event: X-time of the detected event (start of forward search).
        polarity: ``"negative"`` or ``"positive"``.
        avg: Window size (x-units, >= 0): ``floor(avg/dx)`` + 1 points (at
            least 2).
        nstdv: Number of standard deviations for the level (>= 0).
        limit: Maximum forward search distance from t_event (x-units, > 0).

    Returns:
        X-time of peak (float), or None if not found within *limit*.

    Raises:
        TypeError: If yarray is not a numpy ndarray or params have wrong types.
        ValueError: If polarity is invalid or limit <= 0.
    """
    xdelta, limit = _check_event_search(yarray, polarity, xdelta, limit)
    n = len(yarray)
    if n == 0:
        return None
    xstart = float(xstart)
    avg_n = _window_points(avg, xdelta)
    # iNM: ibgn = x2pnt(t_event), iend = x2pnt(t_event + limit) - avgN (the
    # end clipped to the data's right edge, x2pnt of which is n)
    ibgn = min(n - 1, max(0, round((float(t_event) - xstart) / xdelta)))
    iend = min(n, round((float(t_event) + limit - xstart) / xdelta)) - avg_n
    if ibgn >= iend:
        return None
    yf = yarray.astype(float, copy=False)
    neg = (polarity == "negative")
    ybgn = yf[ibgn]
    # Blocks of points at once, on from ibgn (#688)
    for lo, hi in _blocks(ibgn + 1, iend, 1):
        mean, std = _block_stats(yf, lo, hi - lo + 1, avg_n + 1)
        y = yf[lo:hi + 1]
        with np.errstate(invalid="ignore"):
            level = (mean - nstdv * std) if neg else (mean + nstdv * std)
            if neg:
                found = (mean < ybgn) & (y <= level)
            else:
                found = (mean > ybgn) & (y >= level)
            found &= np.isfinite(level)
        hits = np.flatnonzero(found)
        if hits.size:
            return xstart + (lo + int(hits[0])) * xdelta
    return None


# =========================================================================
# Linear regression
# =========================================================================


def linear_regression(
    yarray: np.ndarray,
    xarray: np.ndarray | None = None,
    xstart: float = 0,
    xdelta: float = 1,
    ignore_nans: bool = True,
) -> tuple:
    """Fit a linear regression line to y-data using ``numpy.polyfit``.

    Args:
        yarray:      1-D numpy array of yvalues.
        xarray:      Optional 1-D numpy array of xvalues (same size as
                     *yarray*). Used instead of *xstart*/*xdelta* when
                     provided.
        xstart:      X-scale start value; used to build a uniform x-array
                     when *xarray* is None.
        xdelta:      X-scale sample interval; used to build a uniform
                     x-array when *xarray* is None.
        ignore_nans: If True (default), NaN samples are removed from both
                     arrays before fitting (a NaN x too).

    Returns:
        Tuple ``(m, b)`` where *m* is the slope and *b* is the y-intercept;
        ``(nan, nan)`` if no line can be fitted (#641): fewer than two
        points, a NaN or inf left in the data (e.g. *ignore_nans* False),
        or every point at the same x. (``numpy.polyfit`` raises for some of
        these, e.g. a one-point window whose value is NaN, depending on the
        data.)

    Raises:
        TypeError:  If *yarray* or *xarray* is not a numpy ndarray, or
                    *xstart*/*xdelta* is not a number.
        ValueError: If *xstart*/*xdelta* is inf/nan, or array sizes differ.
    """
    if not isinstance(yarray, np.ndarray):
        raise TypeError(nmu.type_error_str(yarray, "yarray", "NumPy.ndarray"))

    found_xarray = False

    if xarray is None:
        pass
    elif isinstance(xarray, np.ndarray):
        if xarray.size == yarray.size:
            found_xarray = True
        else:
            raise ValueError(
                "x-y paired NumPy arrays have different size: %s != %s"
                % (xarray.size, yarray.size)
            )
    else:
        raise TypeError(nmu.type_error_str(xarray, "xarray", "NumPy.ndarray"))

    if not found_xarray:
        if isinstance(xstart, float):
            if math.isinf(xstart) or math.isnan(xstart):
                raise ValueError("xstart: '%s'" % xstart)
        elif isinstance(xstart, int) and not isinstance(xstart, bool):
            pass
        else:
            raise TypeError(nmu.type_error_str(xstart, "xstart", "float"))

        if isinstance(xdelta, float):
            if math.isinf(xdelta) or math.isnan(xdelta):
                raise ValueError("xdelta: '%s'" % xdelta)
        elif isinstance(xdelta, int) and not isinstance(xdelta, bool):
            pass
        else:
            raise TypeError(nmu.type_error_str(xdelta, "xdelta", "float"))

        xbgn = xstart
        xend = xstart + (yarray.size - 1) * xdelta
        xarray = np.linspace(xbgn, xend, yarray.size)

    if ignore_nans:
        mask = ~np.isnan(yarray) & ~np.isnan(xarray)
        xarray = xarray[mask]
        yarray = yarray[mask]

    # No line: NaN, never an error (#641)
    nan = (math.nan, math.nan)
    if (yarray.size < 2 or not np.all(np.isfinite(yarray))
            or not np.all(np.isfinite(xarray)) or np.ptp(xarray) == 0):
        return nan
    try:
        m, b = np.polyfit(xarray, yarray, deg=1)
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return nan

    return (float(m), float(b))


# =========================================================================
# Smooth functions
# =========================================================================

_VALID_SMOOTH_METHODS: frozenset[str] = frozenset({"boxcar", "binomial", "savgol"})


def smooth_boxcar(
    y: np.ndarray,
    window: int,
    passes: int = 1,
) -> np.ndarray:
    """Boxcar (moving average) smooth via ``np.convolve``.

    Args:
        y: 1-D numpy array of yvalues.
        window: Kernel width in points. Must be an odd integer >= 3.
        passes: Number of times to apply the kernel. Must be >= 1. Default 1.

    Returns:
        Smoothed copy of *y* with the same length (``mode='same'``).

    Raises:
        TypeError: If *y* is not a numpy ndarray, or *window*/*passes* are
            not integers (bool rejected).
        ValueError: If *window* is not odd, < 3, or *passes* < 1.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError(nmu.type_error_str(window, "window", "int"))
    if window < 3:
        raise ValueError("window must be >= 3, got %d" % window)
    if window % 2 == 0:
        raise ValueError("window must be odd, got %d" % window)
    if isinstance(passes, bool) or not isinstance(passes, int):
        raise TypeError(nmu.type_error_str(passes, "passes", "int"))
    if passes < 1:
        raise ValueError("passes must be >= 1, got %d" % passes)
    kernel = np.ones(window) / window
    result = y.copy().astype(float)
    for _ in range(passes):
        result = np.convolve(result, kernel, mode='same')
    return result


def smooth_binomial(
    y: np.ndarray,
    passes: int = 1,
) -> np.ndarray:
    """Binomial smooth: apply 3-point binomial kernel via ``np.convolve``.

    Args:
        y: 1-D numpy array of yvalues.
        passes: Number of times to apply the 3-point binomial kernel.
            Must be >= 1. More passes produce a wider effective smooth.

    Returns:
        Smoothed copy of *y* with the same length (``mode='same'``).

    Raises:
        TypeError: If *y* is not a numpy ndarray, or *passes* is not an
            integer (bool rejected).
        ValueError: If *passes* < 1.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if isinstance(passes, bool) or not isinstance(passes, int):
        raise TypeError(nmu.type_error_str(passes, "passes", "int"))
    if passes < 1:
        raise ValueError("passes must be >= 1, got %d" % passes)
    kernel = np.array([0.25, 0.5, 0.25]) # 3-point binomial filter
    result = y.copy().astype(float)
    for _ in range(passes):
        result = np.convolve(result, kernel, mode='same')
    return result


def smooth_savgol(
    y: np.ndarray,
    window: int,
    polyorder: int = 2,
) -> np.ndarray:
    """Savitzky-Golay smooth via ``scipy.signal.savgol_filter``.

    Args:
        y: 1-D numpy array of yvalues.
        window: Kernel width in points. Must be an odd integer and
            >= *polyorder* + 2.
        polyorder: Polynomial order. Must be an integer >= 1 and
            < *window*. Default 2.

    Returns:
        Smoothed copy of *y* with the same length.

    Raises:
        TypeError: If *y* is not a numpy ndarray, or any numeric
            parameter is not an integer (bool rejected).
        ValueError: If *window* is not odd, too small, or *polyorder* is
            out of range.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError(nmu.type_error_str(window, "window", "int"))
    if window < 3:
        raise ValueError("window must be >= 3, got %d" % window)
    if window % 2 == 0:
        raise ValueError("window must be odd, got %d" % window)
    if isinstance(polyorder, bool) or not isinstance(polyorder, int):
        raise TypeError(nmu.type_error_str(polyorder, "polyorder", "int"))
    if polyorder < 1:
        raise ValueError("polyorder must be >= 1, got %d" % polyorder)
    if polyorder >= window:
        raise ValueError(
            "polyorder (%d) must be < window (%d)" % (polyorder, window)
        )
    from scipy.signal import savgol_filter
    return savgol_filter(y.copy().astype(float), window, polyorder)


# =========================================================================
# Filter functions
# =========================================================================

_VALID_FILTER_TYPES: frozenset[str] = frozenset({"butterworth", "bessel", "notch"})
_VALID_FILTER_BTYPES: frozenset[str] = frozenset({"low", "high", "bandpass"})


def round_down_125(value: float) -> float:
    """*value* rounded down to 1, 2 or 5 x 10^n (e.g. 3700 -> 2000)."""
    if value <= 0:
        return value
    power = 10 ** math.floor(math.log10(value))
    return float(max(m for m in (1, 2, 5) if m * power <= value * (1 + 1e-12)) * power)


def bandpass_example(sample_rate: float | None) -> list[float]:
    """Band-pass cutoffs (Hz) for an example: 300, 3000 if they fit below the
    Nyquist frequency, else round numbers that do."""
    if sample_rate is None or sample_rate <= 0 or 3000 < sample_rate / 2:
        return [300.0, 3000.0]
    high = round_down_125(sample_rate / 2 / 5)
    return [round_down_125(high / 10), high]


def _sosfiltfilt(sos: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``scipy.signal.sosfiltfilt`` on *y*, with a plain message when *y* has
    too few points for the filter (rather than SciPy's "padlen").

    NaNs (and infs) stay where they are, and each run of finite points
    between them is filtered on its own; otherwise one NaN (e.g. at the end
    of a last, short epoch) would make the whole array NaN. A run too short
    for the filter is NaN.
    """
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    if finite.all():
        return _sosfiltfilt_finite(sos, y)
    out = np.full_like(y, np.nan)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], finite.astype(np.int8), [0]))))
    for start, stop in zip(edges[::2], edges[1::2]):
        try:
            out[start:stop] = _sosfiltfilt_finite(sos, y[start:stop])
        except ValueError:  # too few points for the filter
            pass
    out[~finite] = y[~finite]
    return out


def _sosfiltfilt_finite(sos: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``_sosfiltfilt`` of an array with no NaNs."""
    from scipy.signal import sosfiltfilt
    try:
        return sosfiltfilt(sos, y)
    except ValueError as error:
        found = re.search(r"padlen, which is (\d+)", str(error))
        if found is None:
            raise
        raise ValueError(
            "the array has %d points, too few for this filter (it needs more "
            "than %s); a lower order needs fewer" % (y.size, found.group(1))
        ) from error


def _filter_cutoff_norm(
    cutoff: float | list[float],
    sample_rate: float,
    btype: str,
) -> float | list[float]:
    """*cutoff* as a fraction of the Nyquist frequency, checked.

    Raises ValueError with the frequencies in Hz (rather than SciPy's
    normalised ``Wn``) if a cutoff is not between 0 and the Nyquist
    frequency (half the sample rate), or the band doesn't fit *btype*.
    """
    nyq = sample_rate / 2.0
    if btype == "bandpass":
        if not isinstance(cutoff, list) or len(cutoff) != 2:
            raise ValueError(
                "a band-pass filter needs two cutoffs, low and high (e.g. %g, %g)"
                % tuple(bandpass_example(sample_rate))
            )
        if not cutoff[0] < cutoff[1]:
            raise ValueError(
                "band-pass cutoffs must be low < high, got %g, %g" % tuple(cutoff)
            )
    elif isinstance(cutoff, list):
        raise ValueError(
            "a %s-pass filter needs one cutoff, got %d" % (btype, len(cutoff))
        )
    for c in cutoff if isinstance(cutoff, list) else [cutoff]:
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            raise TypeError(nmu.type_error_str(c, "cutoff", "float"))
        if not 0 < c < nyq:
            raise ValueError(
                "cutoff %g Hz must be above 0 and below the Nyquist frequency, "
                "%g Hz (half the sample rate, %g Hz)" % (c, nyq, sample_rate)
            )
    if isinstance(cutoff, list):
        return [c / nyq for c in cutoff]
    return cutoff / nyq


def filter_butterworth(
    y: np.ndarray,
    cutoff: float | list[float],
    sample_rate: float,
    order: int = 4,
    btype: str = "low",
) -> np.ndarray:
    """Butterworth filter via ``scipy.signal.butter`` + ``sosfiltfilt``.

    Applies a zero-phase Butterworth filter (forward-backward via
    ``sosfiltfilt``), which introduces no phase distortion.  Suitable for
    general-purpose low-pass, high-pass, and band-pass filtering.

    Args:
        y: 1-D numpy array of y-values.
        cutoff: Cutoff frequency in Hz.  For ``btype='bandpass'`` supply a
            two-element list ``[low_hz, high_hz]``.
        sample_rate: Sample rate in Hz (must be > 0).
        order: Filter order (int >= 1). Default 4.
        btype: ``'low'``, ``'high'``, or ``'bandpass'``. Default ``'low'``.

    Returns:
        Filtered copy of *y* with the same length.

    Raises:
        TypeError: If *y* is not a numpy ndarray or numeric params have
            wrong types (bool rejected for int params).
        ValueError: If *sample_rate* <= 0, *order* < 1, *btype* is invalid,
            or *cutoff* is at or above the Nyquist frequency.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)):
        raise TypeError(nmu.type_error_str(sample_rate, "sample_rate", "float"))
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0, got %g" % sample_rate)
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError(nmu.type_error_str(order, "order", "int"))
    if order < 1:
        raise ValueError("order must be >= 1, got %d" % order)
    if not isinstance(btype, str) or btype not in _VALID_FILTER_BTYPES:
        raise ValueError(
            "btype must be one of %s, got %r" % (sorted(_VALID_FILTER_BTYPES), btype)
        )
    if isinstance(cutoff, bool):
        raise TypeError(nmu.type_error_str(cutoff, "cutoff", "float or list"))
    if isinstance(cutoff, (int, float)):
        if cutoff <= 0:
            raise ValueError("cutoff must be > 0, got %g" % cutoff)
    elif not isinstance(cutoff, list):
        raise TypeError(nmu.type_error_str(cutoff, "cutoff", "float or list"))
    from scipy.signal import butter
    norm = _filter_cutoff_norm(cutoff, sample_rate, btype)
    sos = butter(order, norm, btype=btype, output="sos")
    return _sosfiltfilt(sos, y)


def filter_bessel(
    y: np.ndarray,
    cutoff: float | list[float],
    sample_rate: float,
    order: int = 4,
    btype: str = "low",
) -> np.ndarray:
    """Bessel filter via ``scipy.signal.bessel`` + ``sosfiltfilt``.

    Applies a zero-phase Bessel filter (forward-backward via
    ``sosfiltfilt``).  Bessel filters have maximally flat group delay,
    which preserves waveform shape — preferred when timing is critical
    (e.g. spike kinetics, EPSC rise times).

    Args:
        y: 1-D numpy array of y-values.
        cutoff: Cutoff frequency in Hz.  For ``btype='bandpass'`` supply a
            two-element list ``[low_hz, high_hz]``.
        sample_rate: Sample rate in Hz (must be > 0).
        order: Filter order (int >= 1). Default 4.
        btype: ``'low'``, ``'high'``, or ``'bandpass'``. Default ``'low'``.

    Returns:
        Filtered copy of *y* with the same length.

    Raises:
        TypeError: If *y* is not a numpy ndarray or numeric params have
            wrong types (bool rejected for int params).
        ValueError: If *sample_rate* <= 0, *order* < 1, *btype* is invalid,
            or *cutoff* is at or above the Nyquist frequency.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)):
        raise TypeError(nmu.type_error_str(sample_rate, "sample_rate", "float"))
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0, got %g" % sample_rate)
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError(nmu.type_error_str(order, "order", "int"))
    if order < 1:
        raise ValueError("order must be >= 1, got %d" % order)
    if not isinstance(btype, str) or btype not in _VALID_FILTER_BTYPES:
        raise ValueError(
            "btype must be one of %s, got %r" % (sorted(_VALID_FILTER_BTYPES), btype)
        )
    if isinstance(cutoff, bool):
        raise TypeError(nmu.type_error_str(cutoff, "cutoff", "float or list"))
    if isinstance(cutoff, (int, float)):
        if cutoff <= 0:
            raise ValueError("cutoff must be > 0, got %g" % cutoff)
    elif not isinstance(cutoff, list):
        raise TypeError(nmu.type_error_str(cutoff, "cutoff", "float or list"))
    from scipy.signal import bessel
    norm = _filter_cutoff_norm(cutoff, sample_rate, btype)
    sos = bessel(order, norm, btype=btype, output="sos", norm="phase")
    return _sosfiltfilt(sos, y)


def filter_notch(
    y: np.ndarray,
    freq: float,
    sample_rate: float,
    q: float = 30.0,
) -> np.ndarray:
    """Notch (band-stop) filter via ``scipy.signal.iirnotch`` + ``filtfilt``.

    Removes a narrow frequency band centred on *freq* (e.g. 50 or 60 Hz
    mains interference).  Applies zero-phase filtering via ``filtfilt``.

    Args:
        y: 1-D numpy array of y-values.
        freq: Centre frequency to remove, in Hz (must be > 0 and < Nyquist).
        sample_rate: Sample rate in Hz (must be > 0).
        q: Quality factor — ratio of centre frequency to bandwidth.
            Higher values give a narrower notch. Default 30.

    Returns:
        Filtered copy of *y* with the same length.

    Raises:
        TypeError: If *y* is not a numpy ndarray or numeric params have
            wrong types (bool rejected).
        ValueError: If *sample_rate* <= 0, *freq* <= 0 or >= Nyquist,
            or *q* <= 0.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)):
        raise TypeError(nmu.type_error_str(sample_rate, "sample_rate", "float"))
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0, got %g" % sample_rate)
    if isinstance(freq, (list, tuple)):
        raise ValueError(
            "a notch filter removes one frequency: give one cutoff "
            "(e.g. 50 for mains), not %d" % len(freq)
        )
    if isinstance(freq, bool) or not isinstance(freq, (int, float)):
        raise TypeError(nmu.type_error_str(freq, "freq", "float"))
    nyq = sample_rate / 2.0
    if freq <= 0 or freq >= nyq:
        raise ValueError(
            "notch frequency %g Hz must be above 0 and below the Nyquist "
            "frequency, %g Hz (half the sample rate, %g Hz)" % (freq, nyq, sample_rate)
        )
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise TypeError(nmu.type_error_str(q, "q", "float"))
    if q <= 0:
        raise ValueError("q must be > 0, got %g" % q)
    from scipy.signal import iirnotch, tf2sos
    b, a = iirnotch(freq / nyq, q)
    sos = tf2sos(b, a)
    return _sosfiltfilt(sos, y)


# =========================================================================
# Resample and interpolate
# =========================================================================


def resample(
    y: np.ndarray,
    old_delta: float,
    new_delta: float,
) -> np.ndarray:
    """Resample a 1-D array to a new sample interval using polyphase filtering.

    Wraps ``scipy.signal.resample_poly`` which applies an anti-aliasing FIR
    filter before decimation, making it appropriate for both upsampling and
    downsampling.  The ratio ``old_delta / new_delta`` is approximated as a
    rational number (numerator / denominator, limited to 1000) to satisfy
    ``resample_poly``'s integer ``up`` / ``down`` requirement.

    Args:
        y: 1-D numpy array of yvalues.
        old_delta: Current sample interval (any consistent units).
        new_delta: Desired sample interval (same units as *old_delta*).

    Returns:
        Resampled copy of *y*.  Length will be approximately
        ``len(y) * old_delta / new_delta``.

    Raises:
        TypeError: If *y* is not a numpy ndarray, or *old_delta*/*new_delta*
            are not numeric.
        ValueError: If *old_delta* or *new_delta* are <= 0.
    """
    from fractions import Fraction  # noqa: PLC0415

    from scipy.signal import resample_poly  # noqa: PLC0415

    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if not isinstance(old_delta, (int, float)) or isinstance(old_delta, bool):
        raise TypeError(nmu.type_error_str(old_delta, "old_delta", "float"))
    if not isinstance(new_delta, (int, float)) or isinstance(new_delta, bool):
        raise TypeError(nmu.type_error_str(new_delta, "new_delta", "float"))
    if old_delta <= 0:
        raise ValueError("old_delta must be > 0, got %g" % old_delta)
    if new_delta <= 0:
        raise ValueError("new_delta must be > 0, got %g" % new_delta)
    frac = Fraction(old_delta / new_delta).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    return resample_poly(y.copy().astype(float), up, down)


_VALID_INTERPOLATE_METHODS: frozenset[str] = frozenset({"linear", "cubic"})


def interpolate(
    y: np.ndarray,
    x_old: np.ndarray,
    x_new: np.ndarray,
    method: str = "linear",
) -> np.ndarray:
    """Interpolate a 1-D array from one x-axis to another.

    Uses ``numpy.interp`` for linear interpolation and
    ``scipy.interpolate.CubicSpline`` for cubic interpolation.  Values
    outside the range of *x_old* are filled with ``NaN``.

    Args:
        y: 1-D numpy array of yvalues corresponding to *x_old*.
        x_old: 1-D numpy array of original x-positions (must be strictly
            increasing).
        x_new: 1-D numpy array of target x-positions.
        method: ``"linear"`` (default) or ``"cubic"``.

    Returns:
        1-D numpy array of interpolated yvalues at *x_new* positions.

    Raises:
        TypeError: If any array argument is not a numpy ndarray.
        ValueError: If *method* is not ``"linear"`` or ``"cubic"``.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if not isinstance(x_old, np.ndarray):
        raise TypeError(nmu.type_error_str(x_old, "x_old", "numpy.ndarray"))
    if not isinstance(x_new, np.ndarray):
        raise TypeError(nmu.type_error_str(x_new, "x_new", "numpy.ndarray"))
    if method not in _VALID_INTERPOLATE_METHODS:
        raise ValueError(
            "method must be one of %s, got %r"
            % (sorted(_VALID_INTERPOLATE_METHODS), method)
        )
    if method == "linear":
        return np.interp(x_new, x_old, y, left=np.nan, right=np.nan)
    # cubic
    from scipy.interpolate import CubicSpline  # noqa: PLC0415

    cs = CubicSpline(x_old, y, extrapolate=False)
    return cs(x_new).astype(float)


# =========================================================================
# Stats functions
# =========================================================================


def histogram(
    y: np.ndarray,
    bins: int | list = 10,
    xrange: tuple | None = None,
    density: bool = False,
) -> dict:
    """Thin wrapper around ``np.histogram`` that excludes NaN and Inf values.

    Args:
        y: 1-D numpy array of values.
        bins: Number of equal-width bins (int) or explicit bin edges (list).
            Default 10.
        xrange: ``(min, max)`` tuple to restrict the data range. Default None
            (full data range).
        density: If True, return probability density instead of counts.
            Default False.

    Returns:
        Dict with keys:

        - ``"counts"``: bin counts or density values (numpy array).
        - ``"edges"``: bin edge values, length = bins + 1 (numpy array).

    Raises:
        TypeError: If *y* is not a numpy ndarray.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    arr = y.astype(float)
    arr = arr[np.isfinite(arr)]
    counts, edges = np.histogram(arr, bins=bins, range=xrange, density=density)
    return {"counts": counts, "edges": edges}


HISTOGRAM_OUTPUTS = ("count", "probability", "density")


def histogram_round_edges(
    y: np.ndarray,
    bins: int | str | list = "auto",
    binwidth: float | None = None,
    xrange: tuple | None = None,
    pad: int = 0,
    output: str = "count",
) -> dict:
    """A histogram whose bin edges are on round numbers (multiples of the bin
    width), with empty bins at each end, as Stats2 makes them (#492). NaN and
    Inf values are excluded.

    The bins:

    * *binwidth*, or *bins* ``"auto"`` (numpy's "auto" width: the larger of
      Freedman–Diaconis and Sturges): without *xrange*, they start at a
      multiple of the width (the largest at or below the values' min, e.g.
      width 2 from -55.3: -56, -54, ...), so the same width gives the same
      bins for any values; the last bin extends to a whole bin past the max.
    * *bins* an int: that many equal bins over the values' range.
    * *bins* a list: the bins' edges, as given (equal or not).
    * With *xrange* ``(min, max)``: the bins start at its min (a width's last
      bin extends to a whole bin past its max); values outside are left out.

    *pad* empty bins are added at each end (not with *xrange* or a list of
    edges), so the histogram starts and ends at zero.

    Args:
        y: 1-D numpy array of values.
        bins: ``"auto"``, a number of bins, or a list of bin edges.
        binwidth: The bins' width (instead of *bins*).
        xrange: ``(min, max)`` the bins span, or None (the values' range).
        pad: Empty bins added at each end.
        output: ``"count"``; ``"probability"`` (count ÷ number of values
            counted: the heights add up to 1); or ``"density"`` (count ÷
            (number of values × bin width): the areas add up to 1).

    Returns:
        Dict with keys ``"counts"`` (the output, float), ``"edges"`` (length
        bins + 1), ``"width"`` (None if the bins differ in width) and ``"n"``
        (the number of values counted).

    Raises:
        TypeError: If *y* is not a numpy ndarray.
        ValueError: For no finite values (and no *xrange*), a width or
            number of bins below 1, a range with max <= min, or an unknown
            *output*.
    """
    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))
    if output not in HISTOGRAM_OUTPUTS:
        raise ValueError("output: %r (%s)" % (output, ", ".join(HISTOGRAM_OUTPUTS)))
    arr = y.astype(float)
    arr = arr[np.isfinite(arr)]
    edges_given = binwidth is None and not isinstance(bins, (str, int, np.integer))
    if not edges_given and xrange is None and arr.size == 0:
        raise ValueError("no finite values to histogram")
    if binwidth is not None and not binwidth > 0:
        raise ValueError("binwidth: %r (must be > 0)" % binwidth)
    if isinstance(bins, (int, np.integer)) and binwidth is None and bins < 1:
        raise ValueError("bins: %r (must be >= 1)" % bins)

    def snap(x, width: float):
        """*x* rounded to *width*'s precision (12 significant digits), so
        multiples of e.g. 0.1 are 0.3, not 0.30000000000000004."""
        return np.round(x, 12 - math.floor(math.log10(width)))

    def whole_bins(start: float, end: float, width: float) -> np.ndarray:
        """Bins of *width* from *start*, the last reaching *end*."""
        n = max(1, math.ceil((end - start) / width - 1e-9))
        while start + n * width < end:  # rounding
            n += 1
        return snap(start + width * np.arange(n + 1), width)

    def auto_width(values: np.ndarray) -> float:
        if values.size < 2 or values.min() == values.max():
            return 1.0
        auto = np.histogram_bin_edges(values, bins="auto")
        return float(auto[1] - auto[0])

    if edges_given:
        edges = np.asarray(bins, dtype=float)
        pad = 0
    elif xrange is not None:
        lo, hi = float(xrange[0]), float(xrange[1])
        if not hi > lo:
            raise ValueError("xrange: %r (max must be > min)" % (xrange,))
        if binwidth is None and bins != "auto":
            edges = np.linspace(lo, hi, int(bins) + 1)
        else:
            inside = arr[(arr >= lo) & (arr <= hi)]
            width = binwidth if binwidth is not None else auto_width(inside)
            edges = whole_bins(lo, hi, width)
        pad = 0  # the range as given
    else:
        lo, hi = float(arr.min()), float(arr.max())
        if binwidth is None and bins != "auto":
            if hi == lo:  # one value: a bin either side of it, as numpy
                lo, hi = lo - 0.5, hi + 0.5
            edges = np.linspace(lo, hi, int(bins) + 1)
        else:
            width = binwidth if binwidth is not None else auto_width(arr)
            start = snap(math.floor(lo / width + 1e-9) * width, width)
            while start > lo:  # rounding
                start = snap(start - width, width)
            edges = whole_bins(start, hi, width)

    counts, edges = np.histogram(arr, bins=edges)
    counts = counts.astype(float)
    widths = np.diff(edges)
    if pad > 0:  # empty bins outside those counted (the max stays in its bin)
        width = float(widths[0])
        edges = np.concatenate([snap(edges[0] - width * np.arange(pad, 0, -1), width), edges,
                                snap(edges[-1] + width * np.arange(1, pad + 1), width)])
        counts = np.concatenate([np.zeros(pad), counts, np.zeros(pad)])
        widths = np.diff(edges)
    n = float(counts.sum())
    if output == "probability":
        counts = counts / n if n else counts
    elif output == "density":
        counts = counts / (n * widths) if n else counts
    equal = bool(np.allclose(widths, widths[0], rtol=1e-9, atol=0)) if widths.size else True
    return {"counts": counts, "edges": edges,
            "width": (None if not equal or not widths.size
                      else float(binwidth) if binwidth is not None
                      else float(snap(widths[0], widths[0]))),
            "n": int(n)}


def ks_test(
    y1: np.ndarray,
    y2: np.ndarray,
    alpha: float = 0.05,
    method: str = "auto",
) -> dict:
    """Two-sample Kolmogorov-Smirnov test on two 1-D arrays.

    NaN and Inf values are excluded before testing, matching iNM
    ``NMKSTest()`` behaviour of removing NaNs before sorting.

    This mirrors iNM ``NMKSTest()`` function
    (``NM_StatsTabKolmogorov.ipf``), originally written by Dr. Angus
    Silver (UCL) based on *Numerical Recipes*, but now uses 
    ``scipy.stats.ks_2samp`` for p-value calculation.

    Args:
        y1: First 1-D numpy array of values.
        y2: Second 1-D numpy array of values.
        alpha: Significance level; ``significant`` is True when
            ``pvalue <= alpha``. Default 0.05.
        method: P-value calculation method forwarded to
            ``scipy.stats.ks_2samp``. One of ``"auto"`` (default),
            ``"exact"``, or ``"asymp"``.

    Returns:
        Dict with keys:

        - ``"d"``: KS statistic — max |CDF1 - CDF2|.
        - ``"pvalue"``: p-value.
        - ``"alpha"``: significance level (echoed from param).
        - ``"significant"``: True if ``pvalue <= alpha``.
        - ``"message"``: ``"different populations"`` or ``"same population"``.
        - ``"n1"``: sample size of y1 after NaN/Inf removal.
        - ``"n2"``: sample size of y2 after NaN/Inf removal.
        - ``"sort1"``: sorted finite values of y1 (for empirical CDF).
        - ``"ecdf1"``: empirical CDF values for y1.
        - ``"sort2"``: sorted finite values of y2 (for empirical CDF).
        - ``"ecdf2"``: empirical CDF values for y2.

    Raises:
        TypeError: If *y1* or *y2* are not numpy ndarrays.
        ImportError: If scipy is not installed.
    """
    from scipy.stats import ks_2samp  # noqa: PLC0415

    if not isinstance(y1, np.ndarray):
        raise TypeError(nmu.type_error_str(y1, "y1", "numpy.ndarray"))
    if not isinstance(y2, np.ndarray):
        raise TypeError(nmu.type_error_str(y2, "y2", "numpy.ndarray"))
    arr1 = y1.astype(float)
    arr2 = y2.astype(float)
    arr1 = arr1[np.isfinite(arr1)]
    arr2 = arr2[np.isfinite(arr2)]
    stat, pvalue = ks_2samp(arr1, arr2, method=method)
    significant = bool(pvalue <= alpha)
    sort1 = np.sort(arr1)
    ecdf1 = np.arange(1, len(sort1) + 1) / len(sort1)
    sort2 = np.sort(arr2)
    ecdf2 = np.arange(1, len(sort2) + 1) / len(sort2)
    return {
        "d":           float(stat),
        "pvalue":      float(pvalue),
        "alpha":       float(alpha),
        "significant": significant,
        "message":     "different populations" if significant else "same population",
        "n1":          int(len(arr1)),
        "n2":          int(len(arr2)),
        "sort1":       sort1,
        "ecdf1":       ecdf1,
        "sort2":       sort2,
        "ecdf2":       ecdf2,
    }


def stability_test(
    y: np.ndarray,
    alpha: float = 0.05,
    min_window: int = 10,
) -> dict:
    """Find the largest stable (trend-free) window in a 1-D array.

    Tests whether consecutive subsets of values have no significant monotonic
    trend using the Spearman rank-order correlation between values
    and their array indices. Searches from the largest possible window down to
    ``min_window``, stopping as soon as the largest stable window is found.

    This mirrors the iNM ``NMStabilityRankOrderTest()`` function
    (``NM_StatsTabStability.ipf``, pass 1 only), originally written by
    Dr. Angus Silver and Simon Mitchell (UCL), based on *Numerical Recipes in C*,
    but now uses ``scipy.stats.spearmanr`` for p-value calculation.

    NaN and Inf values are excluded before the search; returned indices
    (``start``, ``end``) refer to positions in the original array *y*.

    Args:
        y: 1-D numpy array of values.
        alpha: Significance level. A window is "stable" when its Spearman
            p-value exceeds this threshold. Default 0.05.
        min_window: Minimum window size in data points. Must be >= 3 (scipy
            requires at least 3 points to compute a p-value for non-constant
            data). Default 10.

    Returns:
        Dict with keys:

        - ``"stable"``: True if a stable region was found.
        - ``"start"``: Index into original *y* of first stable point, or None.
        - ``"end"``: Index into original *y* of last stable point
          (inclusive), or None.
        - ``"n"``: Window size (``end - start + 1``), or None.
        - ``"rs"``: Spearman rs at best window, or None.
        - ``"pvalue"``: p-value at best window, or None.
        - ``"alpha"``: significance level (echoed from param).
        - ``"mask"``: Boolean numpy array (length = len(y)), True where the
          stable region falls.

    Raises:
        TypeError: If *y* is not a numpy ndarray.
        ValueError: If *min_window* < 3 or > number of finite data points.
        ImportError: If scipy is not installed.
    """
    import warnings  # noqa: PLC0415

    from scipy.stats import spearmanr  # noqa: PLC0415

    if not isinstance(y, np.ndarray):
        raise TypeError(nmu.type_error_str(y, "y", "numpy.ndarray"))

    arr = y.astype(float)
    finite_mask = np.isfinite(arr)
    finite_idx = np.where(finite_mask)[0]
    arr_clean = arr[finite_mask]
    n = len(arr_clean)

    if min_window < 3:
        raise ValueError("min_window must be >= 3, got %d" % min_window)
    if min_window > n:
        raise ValueError(
            "min_window (%d) > available data points (%d)" % (min_window, n)
        )

    best_start: int | None = None
    best_size: int = 0
    best_rs: float | None = None
    best_pvalue: float = 0.0

    for w in range(n, min_window - 1, -1):
        for i in range(n - w + 1):
            x = np.arange(i, i + w, dtype=float)
            ywin = arr_clean[i: i + w]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rs, pvalue = spearmanr(x, ywin)
            if math.isnan(rs):
                rs, pvalue = 0.0, 1.0
            elif math.isnan(pvalue):
                continue
            if pvalue > alpha and pvalue > best_pvalue:
                best_start = i
                best_size = w
                best_rs = float(rs)
                best_pvalue = float(pvalue)
        if best_start is not None:
            break

    mask = np.zeros(len(arr), dtype=bool)

    if best_start is None:
        return {
            "stable":  False,
            "start":   None,
            "end":     None,
            "n":       None,
            "rs":      None,
            "pvalue":  None,
            "alpha":   float(alpha),
            "mask":    mask,
        }

    best_end = best_start + best_size - 1
    orig_start = int(finite_idx[best_start])
    orig_end = int(finite_idx[best_end])
    mask[finite_idx[best_start: best_end + 1]] = True

    return {
        "stable":  True,
        "start":   orig_start,
        "end":     orig_end,
        "n":       best_size,
        "rs":      best_rs,
        "pvalue":  best_pvalue,
        "alpha":   float(alpha),
        "mask":    mask,
    }


# =========================================================================
# Template matching
# =========================================================================


TEMPLATE_FUNCTIONS = ("2-exp", "alpha")  # as iNM's MatchTemplateMake (#673)


def template_function(
    function: str,
    tau1: float,
    tau2: float,
    baseline: float,
    duration: float,
    xdelta: float,
) -> np.ndarray:
    """An event template from a function, as iNM's MatchTemplateMake (#673).

    *baseline* of zeros, then the event for *duration*, at *xdelta*:
    ``"2-exp"``, (1 − e^(−t/τ1))·e^(−t/τ2), or ``"alpha"``, t·e^(−t/τ1)
    (*tau2* not used), with t from the end of the baseline; normalized
    to a peak of 1.

    Raises:
        ValueError: An unknown function, or a time constant, *duration* or
            *xdelta* not positive, or *baseline* negative.
    """
    if function not in TEMPLATE_FUNCTIONS:
        raise ValueError("template function: %r not in %s" % (function, TEMPLATE_FUNCTIONS))
    for name, value in (("tau1", tau1), ("duration", duration), ("xdelta", xdelta)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("template %s must be > 0, got %r" % (name, value))
    if function == "2-exp" and (not math.isfinite(tau2) or tau2 <= 0):
        raise ValueError("template tau2 must be > 0, got %r" % (tau2,))
    if not math.isfinite(baseline) or baseline < 0:
        raise ValueError("template baseline must be >= 0, got %r" % (baseline,))
    n = int(math.floor((baseline + duration) / xdelta + 1e-9))
    if n < 2:
        raise ValueError("template has fewer than 2 points (baseline + duration < 2 * dx)")
    t = np.arange(n) * xdelta - baseline
    with np.errstate(over="ignore", invalid="ignore"):
        if function == "alpha":
            y = t * np.exp(-t / tau1)
        else:
            y = (1.0 - np.exp(-t / tau1)) * np.exp(-t / tau2)
    y[t <= 0] = 0.0  # the baseline, to its last point (iNM: [0, x2pnt(baseline)])
    peak = float(np.max(y))
    if peak <= 0:
        raise ValueError("template has no event (duration too short)")
    return y / peak


def normalize_template(template: np.ndarray, baseline_points: int = 0) -> np.ndarray:
    """*template* rising from 0 to +1 (#673): less its baseline (the mean of
    its first *baseline_points*; with none, its 0 as it is, as iNM's
    templates), divided by its peak
    (the point farthest from the baseline, with its sign). A negative-going
    template (e.g. an average of EPSCs) rises to +1 too, so the criterion's
    sign is the events'. NaNs become 0 (as iNM offers).

    Raises:
        ValueError: *template* isn't 1-D, has fewer than 2 points, or is flat.
    """
    tpl = np.asarray(template, dtype=float)
    if tpl.ndim != 1 or tpl.size < 2:
        raise ValueError("template must be 1-D with at least 2 points")
    finite = np.isfinite(tpl)
    if not finite.any():
        raise ValueError("template has no numbers")
    n = min(max(int(baseline_points), 0), tpl.size)
    head = tpl[:n][finite[:n]]
    base = float(np.mean(head)) if head.size else 0.0
    centred = np.where(finite, tpl - base, 0.0)
    peak = centred[int(np.argmax(np.abs(centred)))]
    if peak == 0:
        raise ValueError("template is flat")
    return centred / peak


def match_template(
    data: np.ndarray,
    template: np.ndarray,
    circular: bool = False,
) -> np.ndarray:
    """Sliding template matching (Clements & Bekkers 1997).

    Fits a scaled, offset copy of *template* to each position in *data* using
    ordinary least-squares and returns a detection-criterion array
    (scale / SE) of the same length as *data*.  An event is detected when the
    criterion crosses a threshold (Clements & Bekkers suggest ±4 for synaptic
    events).

    Ports the core algorithm from iNM XOP ``MatchTemplate.cpp``
    (``DoWave`` function).

    Reference:
        Clements JD, Bekkers JM. Detection of spontaneous synaptic events with
        an optimally scaled template. Biophys J. 1997 Jul;73(1):220-9.
        doi: 10.1016/S0006-3495(97)78062-7.
        PMID: 9199786; PMCID: PMC1180923.

    Note:
        The criterion (scale / SE) is inversely proportional to the template
        amplitude: multiplying the template by ``k`` divides the criterion by
        ``k`` while leaving SE unchanged.  The conventional threshold of ±4
        therefore assumes a template normalized to unit amplitude.  Use a
        template built from an average event waveform and normalize its peak
        to 1, or adjust the threshold to match the template amplitude.

    Args:
        data: 1-D numpy array of recorded values.
        template: 1-D numpy array representing a single-event waveform.
            Must have at least 2 points and be no longer than *data*.
        circular: If True, windows wrap circularly at the end of *data*
            (equivalent to the ``/C`` flag in iNM XOP).  The number of
            active positions equals ``len(data)``.  If False (default), only
            positions ``0`` to ``len(data) - len(template)`` are computed;
            the remaining tail is set to zero.

    Returns:
        1-D float64 numpy array of length ``len(data)``.  Each value is the
        detection criterion (scale / SE) at that position (the template's
        first point there), or zero where the standard error is zero (a
        perfect fit, e.g. noiseless data) or beyond the valid window range.

    Raises:
        TypeError: If *data* or *template* is not a numpy ndarray.
        ValueError: If *data* or *template* is not 1-D, if *template* has
            fewer than 2 points, or if *template* is longer than *data*.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError(nmu.type_error_str(data, "data", "NumPy ndarray"))
    if not isinstance(template, np.ndarray):
        raise TypeError(nmu.type_error_str(template, "template", "NumPy ndarray"))
    if data.ndim != 1:
        raise ValueError("data must be 1-D, got shape %s" % str(data.shape))
    if template.ndim != 1:
        raise ValueError("template must be 1-D, got shape %s" % str(template.shape))

    n = len(data)
    m = len(template)

    if m < 2:
        raise ValueError("template must have at least 2 points, got %d" % m)
    if m > n:
        raise ValueError(
            "template length (%d) exceeds data length (%d)" % (m, n)
        )

    data = data.astype(float, copy=False)
    template = template.astype(float, copy=False)

    tsum = float(np.sum(template))
    tsumsqr = float(np.sum(template ** 2))
    pnts = float(m)
    denom = tsumsqr - tsum * tsum / pnts

    if denom == 0.0:
        return np.zeros(n)

    if circular:
        passes = n
        ext = np.concatenate([data, data[:m - 1]])
    else:
        passes = n - m + 1
        ext = data

    # Sliding window sums via prefix sums
    cs = np.concatenate([[0.0], np.cumsum(ext)])
    dsum = cs[m:m + passes] - cs[:passes]

    cssq = np.concatenate([[0.0], np.cumsum(ext ** 2)])
    dsumsqr = cssq[m:m + passes] - cssq[:passes]

    # Cross-product sum: dtsum[i] = sum(ext[i:i+m] * template)
    dtsum = np.correlate(ext, template, mode="valid")[:passes]

    # Optimal scale and offset (Clements & Bekkers 1997, Eq. 3-4)
    scale = (dtsum - tsum * dsum / pnts) / denom
    offset = (dsum - scale * tsum) / pnts

    # Sum of squared errors (Eq. 5)
    sse = (
        dsumsqr
        + scale ** 2 * tsumsqr
        + pnts * offset ** 2
        - 2.0 * (scale * dtsum + offset * dsum - scale * offset * tsum)
    )

    se = np.sqrt(np.maximum(sse, 0.0) / (pnts - 1.0))
    safe_se = np.where(se == 0.0, 1.0, se)
    detect = np.where(se == 0.0, 0.0, scale / safe_se)

    result = np.zeros(n)
    result[:passes] = detect
    return result


# ---------------------------------------------------------------------------
# Curve-fitting functions
# ---------------------------------------------------------------------------

def _extract_xy_window(
    yarray: np.ndarray,
    xstart: float,
    xdelta: float,
    xarray: np.ndarray | None,
    xbgn: float,
    xend: float,
    ignore_nans: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract x and y within [xbgn, xend], optionally removing NaNs."""
    n = len(yarray)
    if xarray is not None:
        xdata = xarray.astype(float, copy=False)
    else:
        xdata = xstart + np.arange(n) * xdelta

    mask = (xdata >= xbgn) & (xdata <= xend)
    x = xdata[mask]
    y = yarray[mask].astype(float, copy=False)

    if ignore_nans:
        valid = ~np.isnan(y)
        x = x[valid]
        y = y[valid]

    return x, y


def _start_values(
    func_name: str,
    x: np.ndarray,
    y: np.ndarray,
    p0: dict[str, float] | None = None,
    hold: dict[str, float] | None = None,
) -> dict[str, float]:
    """A nonlinear fit's starting values from the windowed *x*, *y*: each
    parameter's guess (*p0*) or held value (*hold*), else one from the data.
    The curve fit starts here; Fit1 draws it (#571)."""
    given = {**(p0 or {}), **(hold or {})}  # held: its value
    n = len(x)
    x_span = float(x[-1] - x[0]) if n else 0.0
    if func_name in ("exp", "exp2"):
        # Short-window medians at each end, to resist outliers and noise
        win = max(1, n // 10)
        y_start = float(np.nanmedian(y[:win]))
        y_end = float(np.nanmedian(y[-win:]))
        if func_name == "exp":
            return {"A": given.get("A", y_start - y_end),
                    "Tau": given.get("Tau", x_span / 3.0 if x_span > 0 else 1.0),
                    "Y0": given.get("Y0", y_end)}
        half_amp = (y_start - y_end) / 2.0
        return {"A1": given.get("A1", half_amp),
                "Tau1": given.get("Tau1", x_span / 5.0 if x_span > 0 else 1.0),
                "A2": given.get("A2", half_amp),
                "Tau2": given.get("Tau2", x_span / 2.0 if x_span > 0 else 2.0),
                "Y0": given.get("Y0", y_end)}
    if func_name == "gauss":
        i_peak = int(np.argmax(np.abs(y - np.mean(y))))
        return {"A": given.get("A", float(y[i_peak])),
                "Mu": given.get("Mu", float(x[i_peak])),
                "Sigma": given.get("Sigma", x_span / 4.0 if x_span > 0 else 1.0),
                "Y0": given.get("Y0", float(np.mean(y)))}
    if func_name == "boltzmann":
        y_min, y_max = float(np.nanmin(y)), float(np.nanmax(y))
        Y0 = given.get("Y0", y_min)
        A = given.get("A", y_max - y_min)
        half = Y0 + A / 2.0  # x closest to half-maximum
        X50 = given.get("X50", float(x[int(np.argmin(np.abs(y - half)))]))
        # Sign of K: positive for rising, negative for falling sigmoid
        k_mag = x_span / 10.0 if x_span > 0 else 1.0
        rising = float(np.nanmean(y[n // 2:])) >= float(np.nanmean(y[:n // 2]))
        return {"A": A, "X50": X50, "K": given.get("K", k_mag if rising else -k_mag),
                "Y0": Y0}
    raise ValueError("no starting values for %r (a linear fit needs none)" % func_name)


def _r2(y: np.ndarray, y_fit: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = float(np.sum((y - y_fit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _fit_held(
    model,
    x: np.ndarray,
    y: np.ndarray,
    names: list[str],
    guesses: list[float],
    hold: dict | None,
    sigma: np.ndarray | None,
    maxfev: int,
) -> tuple[list[float], list[float], bool]:
    """``curve_fit`` of *model* (``model(x, *params)``, params in *names*'
    order) with the parameters in *hold* fixed at their values (#570).

    Returns each parameter's value, its one-sigma error (NaN for a held
    one) and whether the fit converged (if not: the guesses, NaN errors).

    Raises:
        ValueError: *hold* names a parameter not in *names*, or holds them all.
    """
    from scipy.optimize import curve_fit  # noqa: PLC0415

    hold = hold or {}
    unknown = [k for k in hold if k not in names]
    if unknown:
        raise ValueError("hold: %s not a parameter of %s"
                         % (", ".join(map(repr, unknown)), ", ".join(names)))
    free = [i for i, name in enumerate(names) if name not in hold]
    if not free:
        raise ValueError("hold: every parameter is held (%s): nothing to fit"
                         % ", ".join(names))
    full = [float(hold.get(name, guess)) for name, guess in zip(names, guesses)]

    def _free_model(xv, *params):
        values = list(full)
        for i, v in zip(free, params):
            values[i] = v
        return model(xv, *values)

    values, errors = list(full), [float("nan")] * len(names)
    try:
        popt, pcov = curve_fit(
            _free_model, x, y,
            p0=[full[i] for i in free],
            sigma=sigma,
            absolute_sigma=(sigma is not None),
            maxfev=maxfev,
        )
    except RuntimeError:
        return values, errors, False
    perr = np.sqrt(np.maximum(0.0, np.diag(pcov)))
    for i, v, e in zip(free, popt, perr):
        values[i], errors[i] = float(v), float(e)
    return values, errors, True


def fit_line(
    yarray: np.ndarray,
    xstart: float = 0.0,
    xdelta: float = 1.0,
    xarray: np.ndarray | None = None,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    sigma: np.ndarray | None = None,
    ignore_nans: bool = True,
    hold: dict | None = None,
) -> dict:
    """Fit a straight line to *yarray*.

    Without *sigma* uses ``scipy.stats.linregress``.  With *sigma* uses
    ``numpy.polyfit(deg=1, w=1/sigma)`` for weighted least squares.

    Args:
        yarray:  1-D numpy array of y-values.
        xstart:  X-axis start value (uniform spacing). Ignored when *xarray*
                 is provided.
        xdelta:  X-axis sample interval (uniform spacing). Ignored when
                 *xarray* is provided.
        xarray:  Non-uniform x-values array. When provided, *xstart* and
                 *xdelta* are ignored.
        xbgn:    Fit window start (x-units). Default ``-inf``.
        xend:    Fit window end (x-units). Default ``+inf``.
        sigma:   Per-point standard deviations for weighted fitting. When
                 provided weights are ``1/sigma`` and chi-squared uses sigma
                 in the denominator.
        ignore_nans: If True (default), exclude NaN values before fitting.
        hold:    Parameters fixed at a value, not fitted (#570): ``"M"``
                 (slope) and/or ``"B"`` (intercept), e.g. ``{"B": 0.0}``
                 for a line through the origin. A held parameter's error
                 is NaN.

    Returns:
        Dict with keys ``"slope"``, ``"intercept"``, ``"r2"``,
        ``"chi_sqr"``, ``"n"``.

    Raises:
        ValueError: If fewer than 2 data points remain after windowing/NaN
            removal, or if *sigma* has a different length than the windowed
            y-data.
    """
    x, y = _extract_xy_window(yarray, xstart, xdelta, xarray, xbgn, xend, ignore_nans)
    n = len(x)
    if n < 2:
        raise ValueError("fit_line: need at least 2 data points, got %d" % n)

    if hold:
        if sigma is not None and len(sigma) != n:
            raise ValueError(
                "fit_line: sigma length (%d) != windowed data length (%d)" % (len(sigma), n)
            )
        (slope, intercept), (slope_err, intercept_err), _ok = _fit_held(
            lambda xv, M, B: M * xv + B, x, y, ["M", "B"],
            [0.0, float(np.mean(y))], hold, sigma, 10000)
        y_fit = slope * x + intercept
        r2 = _r2(y, y_fit)
        residuals = y - y_fit
        if sigma is not None:
            chi_sqr = float(np.sum((residuals / np.asarray(sigma, dtype=float)) ** 2))
        else:
            chi_sqr = float(np.sum(residuals ** 2)) / n
    elif sigma is not None:
        w = 1.0 / np.asarray(sigma, dtype=float)
        if len(w) != n:
            raise ValueError(
                "fit_line: sigma length (%d) != windowed data length (%d)" % (len(w), n)
            )
        try:
            coeffs, cov = np.polyfit(x, y, 1, w=w, cov=True)
            slope_err     = float(np.sqrt(max(0.0, cov[0, 0])))
            intercept_err = float(np.sqrt(max(0.0, cov[1, 1])))
        except np.linalg.LinAlgError:
            coeffs = np.polyfit(x, y, 1, w=w)
            slope_err = intercept_err = float("nan")
        slope = float(coeffs[0])
        intercept = float(coeffs[1])
        y_fit = slope * x + intercept
        r2 = _r2(y, y_fit)
        residuals = y - y_fit
        chi_sqr = float(np.sum((residuals / np.asarray(sigma, dtype=float)) ** 2))
    else:
        from scipy.stats import linregress  # noqa: PLC0415
        res = linregress(x, y)
        slope = float(res.slope)
        intercept = float(res.intercept)
        slope_err     = float(res.stderr)
        intercept_err = float(getattr(res, "intercept_stderr", float("nan")))
        y_fit = slope * x + intercept
        r2 = float(res.rvalue ** 2)
        residuals = y - y_fit
        chi_sqr = float(np.sum(residuals ** 2)) / n

    return {
        "slope":         slope,
        "intercept":     intercept,
        "slope_err":     slope_err,
        "intercept_err": intercept_err,
        "r2":            r2,
        "chi_sqr":       chi_sqr,
        "yfit":          y_fit,
        "residuals":     residuals,
        "x":             x,
        "n":             n,
    }


def fit_poly(
    yarray: np.ndarray,
    xstart: float = 0.0,
    xdelta: float = 1.0,
    xarray: np.ndarray | None = None,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    degree: int = 2,
    sigma: np.ndarray | None = None,
    ignore_nans: bool = True,
    hold: dict | None = None,
) -> dict:
    """Fit a polynomial to *yarray*.

    Uses ``numpy.polyfit``.  Coefficients are stored in ascending order:
    ``coefficients[0]`` is the constant term (C0), ``coefficients[k]`` is
    the coefficient of x^k.

    Args:
        yarray:  1-D numpy array of y-values.
        xstart:  X-axis start value (uniform spacing).
        xdelta:  X-axis sample interval (uniform spacing).
        xarray:  Non-uniform x-values array.
        xbgn:    Fit window start (x-units). Default ``-inf``.
        xend:    Fit window end (x-units). Default ``+inf``.
        degree:  Polynomial degree ≥ 1.
        sigma:   Per-point standard deviations for weighted fitting.
        ignore_nans: If True (default), exclude NaN values before fitting.
        hold:    Coefficients fixed at a value, not fitted (#570): ``"C0"``
                 … ``"Cn"``, e.g. ``{"C0": 0.0}``. A held one's error is NaN.

    Returns:
        Dict with keys ``"coefficients"`` (list, ascending order),
        ``"degree"``, ``"r2"``, ``"chi_sqr"``, ``"n"``.

    Raises:
        ValueError: If *degree* < 1, fewer than ``degree + 1`` points remain,
            or *sigma* length mismatch.
    """
    if degree < 1:
        raise ValueError("fit_poly: degree must be >= 1, got %d" % degree)
    x, y = _extract_xy_window(yarray, xstart, xdelta, xarray, xbgn, xend, ignore_nans)
    n = len(x)
    if n < degree + 1:
        raise ValueError(
            "fit_poly: need at least %d data points for degree %d, got %d"
            % (degree + 1, degree, n)
        )

    w: np.ndarray | None = None
    if sigma is not None:
        w = 1.0 / np.asarray(sigma, dtype=float)
        if len(w) != n:
            raise ValueError(
                "fit_poly: sigma length (%d) != windowed data length (%d)" % (len(w), n)
            )

    if hold:  # some coefficients fixed (#570): the others by least squares
        names = ["C%d" % k for k in range(degree + 1)]
        coeffs_asc, coef_errors_asc, _ok = _fit_held(
            lambda xv, *c: np.polyval(list(reversed(c)), xv), x, y, names,
            [float(np.mean(y))] + [0.0] * degree, hold, sigma, 10000)
        coeffs_desc = list(reversed(coeffs_asc))
    else:
        # polyfit returns coefficients highest-order first — reverse to ascending
        try:
            coeffs_desc, cov = np.polyfit(x, y, degree, w=w, cov=True)
            # cov[0,0] = variance of highest-degree coeff; cov[degree,degree] = constant
            coef_errors_asc = [
                float(np.sqrt(max(0.0, cov[degree - k, degree - k])))
                for k in range(degree + 1)
            ]
        except np.linalg.LinAlgError:
            coeffs_desc = np.polyfit(x, y, degree, w=w)
            coef_errors_asc = [float("nan")] * (degree + 1)
        coeffs_asc = list(reversed([float(c) for c in coeffs_desc]))
    y_fit = np.polyval(coeffs_desc, x)
    r2 = _r2(y, y_fit)
    residuals = y - y_fit

    if sigma is not None and w is not None:
        chi_sqr = float(np.sum((residuals / np.asarray(sigma, dtype=float)) ** 2))
    else:
        chi_sqr = float(np.sum(residuals ** 2)) / n

    return {
        "coefficients":  coeffs_asc,
        "coef_errors":   coef_errors_asc,
        "degree":        degree,
        "r2":            r2,
        "chi_sqr":       chi_sqr,
        "yfit":          y_fit,
        "residuals":     residuals,
        "x":             x,
        "n":             n,
    }


def fit_exp(
    yarray: np.ndarray,
    xstart: float = 0.0,
    xdelta: float = 1.0,
    xarray: np.ndarray | None = None,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    x_origin: float = 0.0,
    p0: dict | None = None,
    sigma: np.ndarray | None = None,
    maxfev: int = 10000,
    ignore_nans: bool = True,
    hold: dict | None = None,
) -> dict:
    """Fit a single exponential to *yarray*.

    Model: ``f(x) = A * exp(-(x - X0) / Tau) + Y0``

    where:

    * **A** — amplitude (y-scale units)
    * **Tau** — decay time constant (x-scale units; use ``Tau > 0`` for decay,
      ``Tau < 0`` for growth)
    * **X0** — fixed x-origin (``x_origin``); not fitted
    * **Y0** — y-offset

    *X0* (``x_origin``) shifts the x-origin and is not fitted.  Set it to
    the start of the recording window so that ``Tau`` is measured from that
    point rather than from x = 0.

    Missing initial-parameter keys in *p0* are auto-estimated from the data:
    ``A = y[0] - y[-1]``, ``Tau = (x[-1] - x[0]) / 3``, ``Y0 = y[-1]``.

    Args:
        yarray:    1-D numpy array of y-values.
        xstart:    X-axis start value (uniform spacing).
        xdelta:    X-axis sample interval (uniform spacing).
        xarray:    Non-uniform x-values array; overrides *xstart*/*xdelta*.
        xbgn:      Fit window start (x-units). Default ``-inf``.
        xend:      Fit window end (x-units). Default ``+inf``.
        x_origin:  Fixed x-offset (X0) in the model. Default 0.0.
        p0:        Initial parameter estimates as a dict with optional keys
                   ``"A"``, ``"Tau"``, ``"Y0"``.  Missing keys are
                   auto-estimated.
        sigma:     Per-point standard deviations for weighted fitting.
        maxfev:    Maximum function evaluations for the optimizer. Default 10000.
        ignore_nans: If True (default), exclude NaN values before fitting.
        hold:      Parameters fixed at a value, not fitted (#570), e.g.
                   ``{"Y0": 0.0}``; keys as *p0*'s. A held parameter's
                   error is NaN.

    Returns:
        Dict with keys:

        * ``"A"``, ``"Tau"``, ``"X0"``, ``"Y0"`` — fitted parameters
          (``"X0"`` echoes the fixed ``x_origin`` value)
        * ``"A_err"``, ``"Tau_err"``, ``"Y0_err"`` — one-standard-deviation
          parameter uncertainties from the covariance matrix
        * ``"r2"`` — coefficient of determination
        * ``"chi_sqr"`` — weighted sum of squared residuals (if *sigma*
          supplied) or mean sum of squared residuals
        * ``"yfit"`` — model evaluated at the fit x-points
        * ``"residuals"`` — ``y - yfit`` at the fit x-points
        * ``"x"`` — x-values used for the fit (after windowing / NaN removal)
        * ``"n"`` — number of data points used
        * ``"converged"`` — ``True`` if the optimizer converged

    Raises:
        ValueError: Fewer than 3 data points, or *sigma* length mismatch.
    """
    x, y = _extract_xy_window(yarray, xstart, xdelta, xarray, xbgn, xend, ignore_nans)
    n = len(x)
    if n < 3:
        raise ValueError("fit_exp: need at least 3 data points, got %d" % n)

    if sigma is not None and len(sigma) != n:
        raise ValueError(
            "fit_exp: sigma length (%d) != windowed data length (%d)" % (len(sigma), n)
        )

    start = _start_values("exp", x, y, p0, hold)
    A0, B0, Y0_0 = start["A"], start["Tau"], start["Y0"]

    def _model(xv: np.ndarray, A: float, B: float, Y0: float) -> np.ndarray:
        return A * np.exp(-(xv - x_origin) / B) + Y0

    (A_fit, B_fit, Y0_fit), (A_err, B_err, Y0_err), converged = _fit_held(
        _model, x, y, ["A", "Tau", "Y0"], [A0, B0, Y0_0], hold, sigma, maxfev)

    y_fit = _model(x, A_fit, B_fit, Y0_fit)
    r2 = _r2(y, y_fit)
    residuals = y - y_fit
    if sigma is not None:
        chi_sqr = float(np.sum((residuals / np.asarray(sigma, dtype=float)) ** 2))
    else:
        chi_sqr = float(np.sum(residuals ** 2)) / n

    return {
        "A":         A_fit,
        "Tau":       B_fit,
        "X0":        float(x_origin),
        "Y0":        Y0_fit,
        "A_err":     A_err,
        "Tau_err":   B_err,
        "Y0_err":    Y0_err,
        "r2":        r2,
        "chi_sqr":   chi_sqr,
        "yfit":      y_fit,
        "residuals": residuals,
        "x":         x,
        "n":         n,
        "converged": converged,
    }


def fit_gauss(
    yarray: np.ndarray,
    xstart: float = 0.0,
    xdelta: float = 1.0,
    xarray: np.ndarray | None = None,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    p0: dict | None = None,
    sigma: np.ndarray | None = None,
    maxfev: int = 10000,
    ignore_nans: bool = True,
    hold: dict | None = None,
) -> dict:
    """Fit a Gaussian to *yarray*.

    Model: ``f(x) = A * exp(-0.5 * ((x - mu) / sigma)^2) + Y0``

    Missing initial-parameter keys are auto-estimated:
    ``A = y at peak (with sign)``, ``mu = x at peak``,
    ``sigma = (x[-1] - x[0]) / 4``, ``Y0 = mean(y)``.

    Args:
        yarray:  1-D numpy array of y-values.
        xstart:  X-axis start value (uniform spacing).
        xdelta:  X-axis sample interval (uniform spacing).
        xarray:  Non-uniform x-values array.
        xbgn:    Fit window start (x-units). Default ``-inf``.
        xend:    Fit window end (x-units). Default ``+inf``.
        p0:      Initial parameter estimates with optional keys ``"A"``,
                 ``"Mu"``, ``"Sigma"``, ``"Y0"``.
        sigma:   Per-point standard deviations for weighted fitting.
        ignore_nans: If True (default), exclude NaN values before fitting.
        hold:      Parameters fixed at a value, not fitted (#570), e.g.
                   ``{"Y0": 0.0}``; keys as *p0*'s. A held parameter's
                   error is NaN.

    Returns:
        Dict with keys ``"A"``, ``"Mu"``, ``"Sigma"``, ``"Y0"``, ``"r2"``,
        ``"chi_sqr"``, ``"n"``, ``"converged"`` (bool).

    Raises:
        ValueError: Fewer than 4 data points, or *sigma* length mismatch.
    """
    x, y = _extract_xy_window(yarray, xstart, xdelta, xarray, xbgn, xend, ignore_nans)
    n = len(x)
    if n < 4:
        raise ValueError("fit_gauss: need at least 4 data points, got %d" % n)

    if sigma is not None and len(sigma) != n:
        raise ValueError(
            "fit_gauss: sigma length (%d) != windowed data length (%d)" % (len(sigma), n)
        )

    start = _start_values("gauss", x, y, p0, hold)
    A0, mu0, sigma0, Y0_0 = start["A"], start["Mu"], start["Sigma"], start["Y0"]

    def _model(xv: np.ndarray, A: float, mu: float, sg: float, Y0: float) -> np.ndarray:
        return A * np.exp(-0.5 * ((xv - mu) / sg) ** 2) + Y0

    (A_fit, mu_fit, sg_fit, Y0_fit), (A_err, mu_err, sg_err, Y0_err), converged = (
        _fit_held(_model, x, y, ["A", "Mu", "Sigma", "Y0"],
                  [A0, mu0, sigma0, Y0_0], hold, sigma, maxfev))

    y_fit = _model(x, A_fit, mu_fit, sg_fit, Y0_fit)
    r2 = _r2(y, y_fit)
    residuals = y - y_fit
    if sigma is not None:
        chi_sqr = float(np.sum((residuals / np.asarray(sigma, dtype=float)) ** 2))
    else:
        chi_sqr = float(np.sum(residuals ** 2)) / n

    return {
        "A":         A_fit,
        "Mu":        mu_fit,
        "Sigma":     sg_fit,
        "Y0":        Y0_fit,
        "A_err":     A_err,
        "Mu_err":    mu_err,
        "Sigma_err": sg_err,
        "Y0_err":    Y0_err,
        "r2":        r2,
        "chi_sqr":   chi_sqr,
        "yfit":      y_fit,
        "residuals": residuals,
        "x":         x,
        "n":         n,
        "converged": converged,
    }


def fit_exp2(
    yarray: np.ndarray,
    xstart: float = 0.0,
    xdelta: float = 1.0,
    xarray: np.ndarray | None = None,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    x_origin: float = 0.0,
    p0: dict | None = None,
    sigma: np.ndarray | None = None,
    maxfev: int = 10000,
    ignore_nans: bool = True,
    hold: dict | None = None,
) -> dict:
    """Fit a double exponential to *yarray*.

    Model: ``f(x) = A1 * exp(-(x - X0) / Tau1) + A2 * exp(-(x - X0) / Tau2) + Y0``

    where:

    * **A1**, **A2** — amplitudes
    * **Tau1**, **Tau2** — time constants (sorted so Tau1 ≤ Tau2 after fitting)
    * **X0** — fixed x-origin (``x_origin``); not fitted
    * **Y0** — y-offset

    Missing initial-parameter keys in *p0* are auto-estimated:
    ``A1 = A2 = (y[0] - y[-1]) / 2``, ``Tau1 = range/5``,
    ``Tau2 = range/2``, ``Y0 = y[-1]``.

    Args:
        yarray:    1-D numpy array of y-values.
        xstart:    X-axis start value (uniform spacing).
        xdelta:    X-axis sample interval (uniform spacing).
        xarray:    Non-uniform x-values array; overrides *xstart*/*xdelta*.
        xbgn:      Fit window start (x-units). Default ``-inf``.
        xend:      Fit window end (x-units). Default ``+inf``.
        x_origin:  Fixed x-offset (X0) in the model. Default 0.0.
        p0:        Initial parameter estimates as a dict with optional keys
                   ``"A1"``, ``"Tau1"``, ``"A2"``, ``"Tau2"``, ``"Y0"``.
                   Missing keys are auto-estimated.
        sigma:     Per-point standard deviations for weighted fitting.
        maxfev:    Maximum function evaluations for the optimizer. Default 10000.
        ignore_nans: If True (default), exclude NaN values before fitting.
        hold:      Parameters fixed at a value, not fitted (#570), e.g.
                   ``{"Y0": 0.0}``; keys as *p0*'s. A held parameter's
                   error is NaN.

    Returns:
        Dict with keys:

        * ``"A1"``, ``"Tau1"``, ``"A2"``, ``"Tau2"``, ``"X0"``, ``"Y0"``
          — fitted parameters (Tau1 ≤ Tau2; ``"X0"`` echoes ``x_origin``)
        * ``"A1_err"``, ``"Tau1_err"``, ``"A2_err"``, ``"Tau2_err"``,
          ``"Y0_err"`` — one-standard-deviation parameter uncertainties
        * ``"r2"``, ``"chi_sqr"``, ``"yfit"``, ``"residuals"``, ``"x"``,
          ``"n"``, ``"converged"``

    Raises:
        ValueError: Fewer than 5 data points, or *sigma* length mismatch.
    """
    x, y = _extract_xy_window(yarray, xstart, xdelta, xarray, xbgn, xend, ignore_nans)
    n = len(x)
    if n < 5:
        raise ValueError("fit_exp2: need at least 5 data points, got %d" % n)

    if sigma is not None and len(sigma) != n:
        raise ValueError(
            "fit_exp2: sigma length (%d) != windowed data length (%d)" % (len(sigma), n)
        )

    start = _start_values("exp2", x, y, p0, hold)
    A1_0, Tau1_0, A2_0, Tau2_0, Y0_0 = (
        start["A1"], start["Tau1"], start["A2"], start["Tau2"], start["Y0"])

    def _model(xv, A1, B1, A2, B2, Y0):
        return A1 * np.exp(-(xv - x_origin) / B1) + A2 * np.exp(-(xv - x_origin) / B2) + Y0

    (A1_f, B1_f, A2_f, B2_f, Y0_f), (A1_e, B1_e, A2_e, B2_e, Y0_e), converged = (
        _fit_held(_model, x, y, ["A1", "Tau1", "A2", "Tau2", "Y0"],
                  [A1_0, Tau1_0, A2_0, Tau2_0, Y0_0], hold, sigma, maxfev))
    # Sort so Tau1 <= Tau2, unless a component is held (it keeps its name)
    held = set(hold or {})
    if converged and B1_f > B2_f and not held & {"A1", "Tau1", "A2", "Tau2"}:
        A1_f, B1_f, A1_e, B1_e, A2_f, B2_f, A2_e, B2_e = (
            A2_f, B2_f, A2_e, B2_e, A1_f, B1_f, A1_e, B1_e
        )

    y_fit = _model(x, A1_f, B1_f, A2_f, B2_f, Y0_f)
    r2 = _r2(y, y_fit)
    residuals = y - y_fit
    if sigma is not None:
        chi_sqr = float(np.sum((residuals / np.asarray(sigma, dtype=float)) ** 2))
    else:
        chi_sqr = float(np.sum(residuals ** 2)) / n

    return {
        "A1":      A1_f,
        "Tau1":    B1_f,
        "A2":      A2_f,
        "Tau2":    B2_f,
        "X0":      float(x_origin),
        "Y0":      Y0_f,
        "A1_err":  A1_e,
        "Tau1_err": B1_e,
        "A2_err":  A2_e,
        "Tau2_err": B2_e,
        "Y0_err":  Y0_e,
        "r2":        r2,
        "chi_sqr":   chi_sqr,
        "yfit":      y_fit,
        "residuals": residuals,
        "x":         x,
        "n":         n,
        "converged": converged,
    }


def fit_boltzmann(
    yarray: np.ndarray,
    xstart: float = 0.0,
    xdelta: float = 1.0,
    xarray: np.ndarray | None = None,
    xbgn: float = -math.inf,
    xend: float = math.inf,
    p0: dict | None = None,
    sigma: np.ndarray | None = None,
    maxfev: int = 10000,
    ignore_nans: bool = True,
    hold: dict | None = None,
) -> dict:
    """Fit a Boltzmann sigmoid to *yarray*.

    Model: ``f(x) = A / (1 + exp(-(x - X50) / K)) + Y0``

    where:

    * **A** — amplitude (range of the sigmoid)
    * **X50** — midpoint (x at half-maximum)
    * **K** — slope factor (positive = rising, negative = falling)
    * **Y0** — y-offset (baseline)

    Missing initial-parameter keys in *p0* are auto-estimated:
    ``Y0 = min(y)``, ``A = max(y) - min(y)``,
    ``X50 = x at y closest to Y0 + A/2``, ``K = (x[-1] - x[0]) / 10``.

    Args:
        yarray:    1-D numpy array of y-values.
        xstart:    X-axis start value (uniform spacing).
        xdelta:    X-axis sample interval (uniform spacing).
        xarray:    Non-uniform x-values array; overrides *xstart*/*xdelta*.
        xbgn:      Fit window start (x-units). Default ``-inf``.
        xend:      Fit window end (x-units). Default ``+inf``.
        p0:        Initial parameter estimates as a dict with optional keys
                   ``"A"``, ``"X50"``, ``"K"``, ``"Y0"``.
                   Missing keys are auto-estimated.
        sigma:     Per-point standard deviations for weighted fitting.
        maxfev:    Maximum function evaluations for the optimizer. Default 10000.
        ignore_nans: If True (default), exclude NaN values before fitting.
        hold:      Parameters fixed at a value, not fitted (#570), e.g.
                   ``{"Y0": 0.0}``; keys as *p0*'s. A held parameter's
                   error is NaN.

    Returns:
        Dict with keys:

        * ``"A"``, ``"X50"``, ``"K"``, ``"Y0"`` — fitted parameters
        * ``"A_err"``, ``"X50_err"``, ``"K_err"``, ``"Y0_err"``
          — one-standard-deviation parameter uncertainties
        * ``"r2"``, ``"chi_sqr"``, ``"yfit"``, ``"residuals"``, ``"x"``,
          ``"n"``, ``"converged"``

    Raises:
        ValueError: Fewer than 4 data points, or *sigma* length mismatch.
    """
    x, y = _extract_xy_window(yarray, xstart, xdelta, xarray, xbgn, xend, ignore_nans)
    n = len(x)
    if n < 4:
        raise ValueError("fit_boltzmann: need at least 4 data points, got %d" % n)

    if sigma is not None and len(sigma) != n:
        raise ValueError(
            "fit_boltzmann: sigma length (%d) != windowed data length (%d)"
            % (len(sigma), n)
        )

    from scipy.special import expit  # noqa: PLC0415

    start = _start_values("boltzmann", x, y, p0, hold)
    A0, X50_0, K0, Y0_0 = start["A"], start["X50"], start["K"], start["Y0"]

    def _model(xv, A, X50, K, Y0):
        # A/(1 + exp(-(x-X50)/K)) + Y0, as A·expit: no overflow far from X50
        return A * expit((xv - X50) / K) + Y0

    (A_f, X50_f, K_f, Y0_f), (A_e, X50_e, K_e, Y0_e), converged = _fit_held(
        _model, x, y, ["A", "X50", "K", "Y0"], [A0, X50_0, K0, Y0_0],
        hold, sigma, maxfev)

    y_fit = _model(x, A_f, X50_f, K_f, Y0_f)
    r2 = _r2(y, y_fit)
    residuals = y - y_fit
    if sigma is not None:
        chi_sqr = float(np.sum((residuals / np.asarray(sigma, dtype=float)) ** 2))
    else:
        chi_sqr = float(np.sum(residuals ** 2)) / n

    return {
        "A":       A_f,
        "X50":     X50_f,
        "K":       K_f,
        "Y0":      Y0_f,
        "A_err":   A_e,
        "X50_err": X50_e,
        "K_err":   K_e,
        "Y0_err":  Y0_e,
        "r2":        r2,
        "chi_sqr":   chi_sqr,
        "yfit":      y_fit,
        "residuals": residuals,
        "x":         x,
        "n":         n,
        "converged": converged,
    }

