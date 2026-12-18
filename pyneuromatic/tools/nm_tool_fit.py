# -*- coding: utf-8 -*-
"""
NMToolFit: curve-fitting analysis tool.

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
from pyneuromatic.tools.nm_tool_utilities import fit_nmdata
from pyneuromatic.core import nm_math

# The fit curves (Fit_) and residuals (Res_) are saved as data series, in
# the run's subfolder (curves_to "subfolder", the default, #654), or in the
# folder (#622), named as Main's per-array outputs: Fit_RecordA0 (data series
# Fit_Record), or with the next run number, Fit1_RecordA0, as Spike's SPK1_.
# The Fit subfolder's note names its prefixes, and where ("Curves: Fit1_ (fit
# curves), Res1_ (residuals)", "...; in the subfolder"); each curve's note its
# source, function and subfolder. A run can be given its own prefix (#638).
CURVE_KINDS = ("Fit_", "Res_")
CURVES_NOTE = "Curves: "
CURVE_NOTE = "NMFitCurve("
_KIND_WORDS = {"Fit_": "fit curves", "Res_": "residuals"}
IN_SUBFOLDER = "; in the subfolder"
# Where a run saves its curves (#654): the run's subfolder, or the folder
CURVES_TO = ("subfolder", "folder")


def curves_note(prefixes: dict[str, str], in_subfolder: bool = False) -> str:
    """The subfolder's note of its curves' *prefixes*, e.g. "Curves: ExpFit_
    (fit curves), ResExp_ (residuals)", and "; in the subfolder" if saved
    there (#654)."""
    return CURVES_NOTE + ", ".join("%s (%s)" % (prefix, _KIND_WORDS[kind])
                                   for kind, prefix in prefixes.items()) + (
        IN_SUBFOLDER if in_subfolder else "")


def _curves_text(toolfolder) -> str | None:
    """*toolfolder*'s last "Curves: ..." note, after "Curves: "; None."""
    for note in reversed(list(getattr(toolfolder, "notes", None) or [])):
        text = str(note.get("note", ""))
        if text.startswith(CURVES_NOTE):
            return text[len(CURVES_NOTE):]
    return None


def curves_in_subfolder(toolfolder) -> bool:
    """*toolfolder*'s curves are saved in it (#654), not in its folder."""
    text = _curves_text(toolfolder)
    return text is not None and text.endswith(IN_SUBFOLDER)


def curve_home(toolfolder):
    """Where *toolfolder*'s curves are (#654): itself, or its folder; None
    if neither."""
    if curves_in_subfolder(toolfolder):
        return toolfolder
    folder = getattr(toolfolder, "_parent", None)
    return folder if isinstance(folder, NMFolder) else None


def curve_prefixes(toolfolder) -> dict[str, str]:
    """*toolfolder*'s curves' prefixes (its last "Curves: ..." note), e.g.
    {"Fit_": "Fit1_", "Res_": "Res1_"}; {} if it has none ("Curves: none")."""
    words = {word: kind for kind, word in _KIND_WORDS.items()}
    text = _curves_text(toolfolder)
    if text is not None:
        if text.endswith(IN_SUBFOLDER):
            text = text[:-len(IN_SUBFOLDER)]
        found = {}
        for part in text.split(","):
            named = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_]*) \(([a-z ]+)\)\s*", part)
            if named and named.group(2) in words:  # e.g. "ExpFit_ (fit curves)"
                found[words[named.group(2)]] = named.group(1)
                continue
            for kind in CURVE_KINDS:  # as #622 wrote it: "Fit1_, Res1_"
                if re.fullmatch(re.escape(kind[:-1]) + r"\d*_", part.strip()):
                    found[kind] = part.strip()
        return found
    return {}


def residuals_prefix(prefix: str) -> str:
    """The residuals' prefix for curves' *prefix* (#638): "Fit" replaced by
    "Res" (Fit1_: Res1_, FitExp_: ResExp_), else "Res_" before it (Exp_:
    Res_Exp_)."""
    if prefix[:3].lower() == "fit":
        return "Res" + prefix[3:]
    return "Res_" + prefix


def made_by_fit(data) -> bool:
    """*data* is a fit curve or residuals (its note says so)."""
    return curve_subfolder(data) is not None


def curve_subfolder(data) -> str | None:
    """The Fit subfolder fit curve *data* was saved for (its last
    NMFitCurve note); None if Fit didn't make it."""
    for note in reversed(list(getattr(data, "notes", None) or [])):
        text = str(note.get("note", ""))
        if text.startswith(CURVE_NOTE):
            found = re.search(r"subfolder=([^,)]+)", text)
            return found.group(1) if found else ""
    return None


def curve_source(data) -> str:
    """The name of the array fit curve *data* was made from (its note's
    source), e.g. RecordA0 for Fit1_RecordA0."""
    for note in reversed(list(getattr(data, "notes", None) or [])):
        text = str(note.get("note", ""))
        if text.startswith(CURVE_NOTE):
            found = re.search(r"source=([^,)]+)", text)
            if found:
                return found.group(1)
    return re.sub(r"^(Fit|Res)\d*_", "", data.name)


def _row_names(toolfolder) -> list[str]:
    """The names of the arrays *toolfolder*'s rows fitted, in row order
    (a row not fitted: left out)."""
    names = toolfolder.data.get("FT_data_names") if toolfolder is not None else None
    if names is None or names.nparray is None:
        return []
    return [str(p).rsplit(".", 1)[-1] for p in names.nparray if str(p)]


def curve_of(toolfolder, kind: str, name: str):
    """*toolfolder*'s fit curve (*kind* "Fit_") or residuals ("Res_") of
    array *name*, in it or its folder (#654); None if it has none."""
    prefix = curve_prefixes(toolfolder).get(kind)
    home = curve_home(toolfolder)
    if prefix is None or home is None:
        return None
    data = home.data.get(prefix + name)
    if data is None or not made_by_fit(data):
        return None
    if home is not toolfolder and curve_subfolder(data) != toolfolder.name:
        return None  # in the folder, e.g. replaced by another subfolder's (Overwrite)
    return data


def curve_arrays(toolfolder, kind: str) -> list:
    """*toolfolder*'s fit curves (*kind* "Fit_") or residuals ("Res_"), in
    its folder, in the order of its rows."""
    found = []
    for name in _row_names(toolfolder):
        data = curve_of(toolfolder, kind, name)
        if data is not None and all(data is not d for d in found):
            found.append(data)
    return found


def curve_series_names(toolfolder) -> list[str]:
    """The data series *toolfolder*'s curves make in its folder, e.g.
    ["Fit1_Record", "Res1_Record"]; [] if they're in the subfolder (#654:
    they go with it)."""
    if curves_in_subfolder(toolfolder):
        return []
    names = []
    for kind in CURVE_KINDS:
        for data in curve_arrays(toolfolder, kind):
            parsed = nmu.parse_data_name(data.name)
            stem = parsed[0] if parsed is not None else data.name
            if stem not in names:
                names.append(stem)
    return names


def delete_curves(toolfolder) -> list[str]:
    """Delete *toolfolder*'s fit curves and residuals from its folder, and
    their data series (#622; e.g. with the subfolder, Fit2's Delete…); the
    subfolder is noted as having none. Returns the names deleted.

    Raises:
        RuntimeError: A curve is in a locked data series, or other arrays
            take their x values from it (those before it are deleted).
    """
    folder = getattr(toolfolder, "_parent", None)
    prefixes = curve_prefixes(toolfolder)
    if not isinstance(folder, NMFolder) or not prefixes or curves_in_subfolder(toolfolder):
        return []  # none, or in the subfolder (#654): they go with it
    deleted = []
    try:
        for kind in CURVE_KINDS:
            for data in curve_arrays(toolfolder, kind):
                folder.data.pop(data.name, quiet=True)  # one command (#639)
                deleted.append(data.name)
    finally:
        NMToolFit.curve_series(folder, prefixes.values())
        if deleted:
            toolfolder.notes.add("%snone (%s deleted)" % (
                CURVES_NOTE, ", ".join(prefixes.values())), readonly=True)
    return deleted


_POLY_FUNC_NAMES: list[str] = ["poly%d" % d for d in range(2, 10)]
_VALID_FUNC_NAMES: frozenset[str] = frozenset(
    {"line", "exp", "exp2", "gauss", "boltzmann"} | set(_POLY_FUNC_NAMES)
)


def _poly_degree(func_name: str) -> int:
    """Extract polynomial degree from a ``'polyN'`` func_name string."""
    return int(func_name[4:])


# Each function's parameters (#570), as named in its FT_ arrays and in
# hold: the fitted ones, in order (exp's X0 is set by x_origin, not fitted)
_FIT_PARAMS: dict[str, tuple[str, ...]] = {
    "line": ("M", "B"),
    "exp": ("A", "Tau", "Y0"),
    "exp2": ("A1", "Tau1", "A2", "Tau2", "Y0"),
    "gauss": ("A", "Mu", "Sigma", "Y0"),
    "boltzmann": ("A", "X50", "K", "Y0"),
}
_X_PARAMS = frozenset({"Tau", "Tau1", "Tau2", "Mu", "Sigma", "X50", "K", "X0"})


def fit_params(func_name: str) -> tuple[str, ...]:
    """*func_name*'s fitted parameters, e.g. ``("A", "Tau", "Y0")`` for
    ``"exp"``; ``("C0", ..., "Cn")`` for ``"polyN"``."""
    if func_name.startswith("poly"):
        return tuple("C%d" % k for k in range(_poly_degree(func_name) + 1))
    return _FIT_PARAMS[func_name]


# A function's part of its subfolders' names, if not its name capitalized
_SUBFOLDER_NAMES = {"boltzmann": "Boltz"}


def _param_units(param: str, xunits: str, yunits: str) -> str:
    """The units of a parameter's FT_ array (#570): y units (A, Y0, B, C0),
    x units (Tau, Mu, Sigma, X50, K, X0), y/x for a slope (M, C1) and
    y/x^k for a coefficient Ck; "" when the data have none."""
    if param in _X_PARAMS:
        return xunits
    power = 1 if param == "M" else (int(param[1:]) if param[0] == "C" and param[1:].isdigit()
                                    else 0)
    if power == 0:
        return yunits
    if not xunits:
        return yunits
    per = xunits if power == 1 else "%s^%d" % (xunits, power)
    return "%s/%s" % (yunits, per) if yunits else "1/%s" % per


def _result_values(func_name: str, result: dict) -> dict[str, tuple[float, float]]:
    """A fit's parameters: name -> (value, one-sigma error)."""
    if func_name == "line":
        return {"M": (result["slope"], result["slope_err"]),
                "B": (result["intercept"], result["intercept_err"])}
    if func_name.startswith("poly"):
        return {"C%d" % k: (c, e) for k, (c, e) in
                enumerate(zip(result["coefficients"], result["coef_errors"]))}
    return {name: (result[name], result.get(name + "_err", math.nan))
            for name in _FIT_PARAMS[func_name]}


def _eval_model(func_name: str, result: dict, x: np.ndarray) -> np.ndarray:
    """Evaluate the fitted model at *x* using parameters from *result*.

    Returns an array of NaNs if *func_name* is not recognised.
    Comparison is case-insensitive.
    """
    fn = func_name.lower()
    if fn == "line":
        return result["slope"] * x + result["intercept"]
    if fn.startswith("poly"):
        # polyval expects descending order; result["coefficients"] is ascending
        coeffs_desc = list(reversed(result["coefficients"]))
        return np.polyval(coeffs_desc, x)
    if fn == "exp":
        A, B, X0, Y0 = result["A"], result["Tau"], result["X0"], result["Y0"]
        return A * np.exp(-(x - X0) / B) + Y0
    if fn == "exp2":
        A1, B1, A2, B2 = result["A1"], result["Tau1"], result["A2"], result["Tau2"]
        X0, Y0 = result["X0"], result["Y0"]
        return A1 * np.exp(-(x - X0) / B1) + A2 * np.exp(-(x - X0) / B2) + Y0
    if fn == "gauss":
        A, mu, sg, Y0 = result["A"], result["Mu"], result["Sigma"], result["Y0"]
        return A * np.exp(-0.5 * ((x - mu) / sg) ** 2) + Y0
    if fn == "boltzmann":
        A, X50, K, Y0 = result["A"], result["X50"], result["K"], result["Y0"]
        from scipy.special import expit  # no overflow far from X50
        return A * expit((x - X50) / K) + Y0
    return np.full_like(x, float("nan"), dtype=float)


class NMToolFitConfig(NMToolConfig):
    """Configuration for NMToolFit.

    Parameters:
        func_name: Fitting function — ``"line"`` (default),
            ``"poly2"``–``"poly9"`` (polynomial of that degree),
            ``"exp"``, or ``"gauss"``.
        xbgn: Fit window start (x-units). Default ``-inf``.
        xend: Fit window end (x-units). Default ``+inf``.
        maxfev: Maximum function evaluations for nonlinear fits. Default 1000.
        ignore_nans: If True (default), exclude NaN values before fitting.
        overwrite: Reuse existing toolfolder instead of creating a new one.
            Default False, as Main, Stats and Spike: ``_0``, ``_1``... (#570).
        results_to_history: Print fit results to history log. Default False.
        results_to_cache: Save results dict to folder.toolresults. Default True.
        results_to_numpy: Write FT_ NMData arrays to a toolfolder. Default True.
        results_all_epochs: For a data series run, FT_ arrays with one row
            per epoch of the series (NaN where an epoch wasn't fitted), as
            Stats' and Spike's (#580). Default False: a row per array fitted.
    """

    _TOML_TYPE = "fit_config"
    _schema = {
        "func_name":          {"type": str,   "default": "line",
                               "choices": ["line"] + _POLY_FUNC_NAMES + ["exp", "exp2", "gauss", "boltzmann"]},
        "xbgn":                 {"type": float, "default": -math.inf},
        "xend":                 {"type": float, "default":  math.inf},
        "maxfev":             {"type": int,   "default": 1000, "min": 1},
        "ignore_nans":        {"type": bool,  "default": True},
        "overwrite":          {"type": bool,  "default": False},
        "results_to_history":  {"type": bool,  "default": False},
        "results_to_cache":    {"type": bool,  "default": True},
        "results_to_numpy":    {"type": bool,  "default": True},
        "results_errors":      {"type": bool,  "default": True},
        "results_residuals":   {"type": bool,  "default": False},
        "x_origin":            {"type": float, "default": 0.0},
        "results_fit_array":   {"type": bool,  "default": True},
        "results_fit_npts":    {"type": int,   "default": 1000, "min": 0},  # #648
        "results_fit_extend":  {"type": bool,  "default": False},
        "curves_to":           {"type": str,   "default": "subfolder",
                                "choices": list(CURVES_TO)},  # #654
        "weights_prefix":      {"type": str,   "default": ""},
        "auto_fit":            {"type": bool,  "default": False},
        "auto_advance":        {"type": bool,  "default": False},
        "confirm_clear":       {"type": bool,  "default": True},
        "show_window_arrays":  {"type": bool,  "default": True},
        "plot_residuals":      {"type": bool,  "default": False},
        "results_all_epochs":  {"type": bool,  "default": False},
    }


class NMToolFit(NMTool):
    """Curve-fitting tool for NMData arrays.

    Fits a mathematical function to each epoch's NMData array over the
    specified x-range and writes per-epoch result arrays (``FT_`` prefix)
    to a toolfolder.

    Supported functions (``func_name``):

    * ``"line"``              — ``y = M * x + B``
      (M = slope, B = intercept)
    * ``"poly2"``–``"poly9"`` — ``y = C0 + C1*x + … + Cn*x^n``
      (Ck = coefficient of x^k)
    * ``"exp"``               — ``y = A * exp(-(x - X0) / Tau) + Y0``
      (A = amplitude, Tau = decay time constant, X0 = fixed x-origin, Y0 = y-offset)
    * ``"exp2"``              — ``y = A1 * exp(-(x - X0) / Tau1) + A2 * exp(-(x - X0) / Tau2) + Y0``
      (Tau1 ≤ Tau2 after fitting; X0 = fixed x-origin)
    * ``"gauss"``             — ``y = A * exp(-0.5 * ((x - mu) / sigma)^2) + Y0``
      (A = amplitude, mu = mean, sigma = std dev, Y0 = y-offset)
    * ``"boltzmann"``         — ``y = A / (1 + exp(-(x - X50) / K)) + Y0``
      (A = amplitude, X50 = midpoint, K = slope factor, Y0 = y-offset)

    Initial parameters for nonlinear fits (``exp``, ``gauss``) are
    auto-estimated from the data; supply *p0* to override.  ``X0`` in the
    exp model is a fixed constant set via ``x_origin`` (not fitted).
    Per-point standard deviations for weighted fitting can be supplied via
    *sigma*.

    Attributes:
        func_name: Active fitting function. Default ``"line"``.
        xbgn: Fit window start. Default ``-inf``.
        xend: Fit window end. Default ``+inf``.
        maxfev: Maximum function evaluations for nonlinear fits. Default 1000.
        p0: Initial parameter dict for ``exp``/``gauss`` fits, or ``None``
            for auto-estimation. Not TOML-serializable.
        sigma: Per-point standard deviations array for weighted fitting,
            or ``None``. Not TOML-serializable.
        results_errors: When True, writes ``FT_err_*`` arrays of one-sigma
            parameter uncertainties to the toolfolder. Default True (#571).
        results_residuals: When True, saves per-epoch ``Res_*`` arrays
            (data − model, over the fit window) in the folder, as a data
            series (#622). Default False.
        results_fit_array: When True, saves per-epoch ``Fit_*`` arrays
            containing the model evaluated at the fit x-values, in the
            folder as a data series (#622). Default True (#571), so Fit2
            can draw them over their data.
        results_fit_npts: Number of points for the fit array (#648):
            1000 (default) evenly spaced over the fit range, whatever the
            data's length, saved with an x scale, not an x array; 0 uses
            the same x-points as the original data.
        results_fit_extend: The ``Fit_`` curves over the data's whole x
            range (extrapolated), not just the fit window (#571). Default
            False.
        curves_to: Where a run saves its ``Fit_`` and ``Res_`` arrays
            (#654): ``"subfolder"`` (default), the run's subfolder
            (copied, deleted, replaced by Overwrite); or
            ``"folder"`` (#622), as a data series of the folder, run-numbered
            (Fit1_...), to analyse further.
        weights_prefix: Weighted fits (#571): each array's standard
            deviations are the folder's array of this prefix and its name,
            e.g. ``"Stdv_"``: ``Stdv_RecordA0`` for ``RecordA0``. ``""``
            (default): unweighted.
        auto_fit: The GUI fits each epoch shown, while stepping (#571).
            Default False (#580): fits are made with Fit this trace or Run.
        auto_advance: The GUI steps to the next trace after Fit1's Save
            (fitting by hand, #581). Default False.
        confirm_clear: The GUI asks before Fit1's Clear clears a trace's fit.
            Default True.
        show_window_arrays: Fit2 lists each row's window and points
            (FT_xbgn, FT_xend, FT_n, FT_nans, #585). Default True (off:
            they're saved, but not listed).
        plot_residuals: The GUI plots the fit's residuals (data − fit) in a
            pane above the trace (#589). Default False.
        results_all_epochs: For a data series run, FT_ arrays with one row
            per epoch of the series (#580): NaN (Converged NaN) and a blank
            FT_data_names entry where an epoch wasn't fitted (not in the
            epoch set, or omitted). Default False: a row per array fitted.
        x_origin: Fixed x-offset (X0) for the ``exp`` model: ``A*exp(-(x-X0)/Tau)+Y0``.
            Default 0.0. Has no effect on other fit functions.
        hold: Parameters fixed at a value instead of fitted (#570), e.g.
            ``{"Y0": 0.0}``; names as :func:`fit_params`. A held
            parameter's ``FT_`` array is its value, its ``FT_err_`` NaN.
            Not TOML-serializable.
        param_names: Optional dict remapping default parameter names to
            user-defined names for output arrays.  Keys are default names
            (e.g. ``"A"``, ``"B"``, ``"Tau"``, ``"Y0"``, ``"Mu"``, ``"Sigma"``);
            values are replacement names.  Partial overrides are supported.
            Not TOML-serializable.
    """

    TOOLFOLDER_PREFIX = "Fit_"  # its results subfolders (#570)

    def __init__(self) -> None:
        super().__init__(name="fit")
        self._config = NMToolFitConfig()

        self._ignore_nans = self._config.ignore_nans
        self._overwrite = self._config.overwrite
        self._results_to_history = self._config.results_to_history
        self._results_to_cache = self._config.results_to_cache
        self._results_to_numpy = self._config.results_to_numpy

        self._xbgn = self._config.xbgn
        self._xend = self._config.xend

        self.__func_name: str = "line"
        self.__maxfev: int = self._config.maxfev
        self.__x_origin: float = self._config.x_origin

        self.__results_errors: bool = self._config.results_errors
        self.__results_residuals: bool = self._config.results_residuals
        self.__results_fit_array: bool = self._config.results_fit_array
        self.__results_fit_npts: int = self._config.results_fit_npts
        self.__results_fit_extend: bool = self._config.results_fit_extend
        self.__curves_to: str = self._config.curves_to  # #654
        self.__weights_prefix: str = self._config.weights_prefix
        self.__auto_fit: bool = self._config.auto_fit
        self.__auto_advance: bool = self._config.auto_advance
        self.__confirm_clear: bool = self._config.confirm_clear
        self.__show_window_arrays: bool = self._config.show_window_arrays
        self.__plot_residuals: bool = self._config.plot_residuals
        self._results_all_epochs: bool = self._config.results_all_epochs

        # Function-specific / not TOML-serializable — not in config
        self.__p0: dict | None = None
        self.__hold: dict | None = None
        self.__sigma: np.ndarray | None = None
        self.__param_names: dict | None = None

        # Internal run state — reset by run_init(). A row per array fitted
        # (#570): its fit (None: failed), path, and epoch number
        self._fit_results: list[dict | None] = []
        # A run's own prefix for its curves (#638), and the prefixes it uses
        self._output_prefix: str | None = None
        self._run_prefixes: dict[str, str] | None = None
        self._epoch_names: list[str] = []
        self._fit_data: list[NMData] = []  # each as fitted (for its curve)
        self._data_paths: list[str] = []
        self._epoch_numbers: list[int | None] = []
        self._positions: list[int | None] = []  # among the series' epochs (#580)
        self._manual = False  # new_results: rows written, nothing fitted (#581)
        self._run_epoch_numbers: list[int] = []  # the series' epochs' numbers
        self._xunits = ""
        self._yunits = ""
        self._toolfolder: NMToolFolder | None = None

    # ------------------------------------------------------------------
    # Properties

    @property
    def func_name(self) -> str:
        """Fitting function: ``'line'``, ``'poly2'``–``'poly9'``, ``'exp'``, or ``'gauss'``."""
        return self.__func_name

    @func_name.setter
    def func_name(self, value: str) -> None:
        self._func_name_set(value)

    @nmch.records_command
    def _func_name_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "func_name", "string"))
        if value not in _VALID_FUNC_NAMES:
            raise ValueError(
                "func_name must be one of %s, got %r"
                % (sorted(_VALID_FUNC_NAMES), value)
            )
        self.__func_name = value
        nmch.add_nm_command("%s.func_name = %r" % (self._name, self.__func_name))

    @property
    def maxfev(self) -> int:
        """Maximum function evaluations for nonlinear fits (exp/gauss). Default 1000."""
        return self.__maxfev

    @maxfev.setter
    def maxfev(self, value: int) -> None:
        self._maxfev_set(value)

    @nmch.records_command
    def _maxfev_set(self, value: int, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(nmu.type_error_str(value, "maxfev", "int"))
        if value < 1:
            raise ValueError("maxfev must be >= 1, got %d" % value)
        self.__maxfev = value
        nmch.add_nm_command("%s.maxfev = %r" % (self._name, self.__maxfev))

    @property
    def p0(self) -> dict | None:
        """Initial parameter estimates for nonlinear fits (exp/gauss), or None."""
        return self.__p0

    @p0.setter
    @nmch.records_command
    def p0(self, value: dict | None) -> None:
        if value is not None and not isinstance(value, dict):
            raise TypeError(nmu.type_error_str(value, "p0", "dict or None"))
        self.__p0 = value
        nmch.add_nm_command("%s.p0 = %r" % (self._name, self.__p0))

    @property
    def hold(self) -> dict | None:
        """Parameters fixed at a value, not fitted (#570), e.g.
        ``{"Y0": 0.0}``; None: all fitted."""
        return self.__hold

    @hold.setter
    @nmch.records_command
    def hold(self, value: dict | None) -> None:
        if value is not None and not isinstance(value, dict):
            raise TypeError(nmu.type_error_str(value, "hold", "dict or None"))
        for key, v in (value or {}).items():
            if not isinstance(key, str):
                raise TypeError(nmu.type_error_str(key, "hold key", "string"))
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(nmu.type_error_str(v, "hold[%r]" % key, "float"))
            if not math.isfinite(v):
                raise ValueError("hold[%r] must be finite, got %r" % (key, v))
        self.__hold = ({k: float(v) for k, v in value.items()} or None
                       if value is not None else None)
        nmch.add_nm_command("%s.hold = %r" % (self._name, self.__hold))

    @property
    def sigma(self) -> np.ndarray | None:
        """Per-point standard deviations for weighted fitting, or None."""
        return self.__sigma

    @sigma.setter
    @nmch.records_command
    def sigma(self, value: np.ndarray | None) -> None:
        if value is not None and not isinstance(value, np.ndarray):
            raise TypeError(nmu.type_error_str(value, "sigma", "numpy ndarray or None"))
        self.__sigma = value
        nmch.add_nm_command("%s.sigma = <array>" % self._name)

    @property
    def x_origin(self) -> float:
        """Fixed x-offset (X0) for the ``exp`` model. Default 0.0."""
        return self.__x_origin

    @x_origin.setter
    def x_origin(self, value: float) -> None:
        self._x_origin_set(value)

    @nmch.records_command
    def _x_origin_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "x_origin", "float"))
        if math.isnan(value):
            raise ValueError("x_origin cannot be NaN")
        self.__x_origin = float(value)
        nmch.add_nm_command("%s.x_origin = %r" % (self._name, self.__x_origin))

    @property
    def param_names(self) -> dict | None:
        """Dict remapping default parameter names to user-defined output names, or None."""
        return self.__param_names

    @param_names.setter
    @nmch.records_command
    def param_names(self, value: dict | None) -> None:
        if value is not None and not isinstance(value, dict):
            raise TypeError(nmu.type_error_str(value, "param_names", "dict or None"))
        self.__param_names = value
        nmch.add_nm_command("%s.param_names = %r" % (self._name, self.__param_names))

    @property
    def results_errors(self) -> bool:
        """Write parameter standard-deviation arrays (``FT_err_*``) to the toolfolder."""
        return self.__results_errors

    @results_errors.setter
    def results_errors(self, value: bool) -> None:
        self._results_errors_set(value)

    @nmch.records_command
    def _results_errors_set(self, value: bool, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "results_errors", "bool"))
        self.__results_errors = value
        nmch.add_nm_command("%s.results_errors = %r" % (self._name, self.__results_errors))

    @property
    def results_all_epochs(self) -> bool:
        """For a data series run, FT_ arrays with one row per epoch of the
        series, NaN where an epoch wasn't fitted (#580)."""
        return self._results_all_epochs

    @results_all_epochs.setter
    @nmch.records_command
    def results_all_epochs(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "results_all_epochs", "boolean"))
        self._results_all_epochs = value
        nmch.add_nm_command("%s.results_all_epochs = %r" % (self._name, value))

    @property
    def results_residuals(self) -> bool:
        """Save per-epoch residual arrays (``Res_*``, #571) in the folder (#622)."""
        return self.__results_residuals

    @results_residuals.setter
    def results_residuals(self, value: bool) -> None:
        self._results_residuals_set(value)

    @nmch.records_command
    def _results_residuals_set(self, value: bool, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "results_residuals", "bool"))
        self.__results_residuals = value
        nmch.add_nm_command("%s.results_residuals = %r" % (self._name, self.__results_residuals))

    @property
    def results_fit_array(self) -> bool:
        """Save per-epoch ``Fit_*`` model arrays in the folder (#622)."""
        return self.__results_fit_array

    @results_fit_array.setter
    def results_fit_array(self, value: bool) -> None:
        self._results_fit_array_set(value)

    @nmch.records_command
    def _results_fit_array_set(self, value: bool, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "results_fit_array", "bool"))
        self.__results_fit_array = value
        nmch.add_nm_command("%s.results_fit_array = %r" % (self._name, self.__results_fit_array))

    @property
    def results_fit_npts(self) -> int:
        """Points in fit array. 0 = same x-points as the source data."""
        return self.__results_fit_npts

    @results_fit_npts.setter
    def results_fit_npts(self, value: int) -> None:
        self._results_fit_npts_set(value)

    @nmch.records_command
    def _results_fit_npts_set(self, value: int, quiet: bool = nmc.QUIET) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(nmu.type_error_str(value, "results_fit_npts", "int"))
        if value < 0:
            raise ValueError("results_fit_npts must be >= 0, got %d" % value)
        self.__results_fit_npts = value
        nmch.add_nm_command("%s.results_fit_npts = %r" % (self._name, self.__results_fit_npts))

    @property
    def toolfolder(self) -> NMToolFolder | None:
        """The Fit subfolder the most recent run wrote, if any (as Stats')."""
        return self._toolfolder

    @property
    def results_fit_extend(self) -> bool:
        """``Fit_`` curves over the data's whole x range (extrapolated)."""
        return self.__results_fit_extend

    @results_fit_extend.setter
    def results_fit_extend(self, value: bool) -> None:
        self._results_fit_extend_set(value)

    @nmch.records_command
    def _results_fit_extend_set(self, value: bool, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "results_fit_extend", "bool"))
        self.__results_fit_extend = value
        nmch.add_nm_command("%s.results_fit_extend = %r" % (self._name, value))

    @property
    def curves_to(self) -> str:
        """Where a run saves its curves and residuals (#654): "subfolder"
        (the run's) or "folder"."""
        return self.__curves_to

    @curves_to.setter
    def curves_to(self, value: str) -> None:
        self._curves_to_set(value)

    @nmch.records_command
    def _curves_to_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "curves_to", "string"))
        if value not in CURVES_TO:
            raise ValueError("curves_to: %r; one of %s" % (value, ", ".join(CURVES_TO)))
        self.__curves_to = value
        nmch.add_nm_command("%s.curves_to = %r" % (self._name, value))

    @property
    def weights_prefix(self) -> str:
        """Weighted fits: the prefix of each array's standard deviations
        (e.g. ``"Stdv_"``); ``""`` unweighted (#571)."""
        return self.__weights_prefix

    @weights_prefix.setter
    def weights_prefix(self, value: str) -> None:
        self._weights_prefix_set(value)

    @nmch.records_command
    def _weights_prefix_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "weights_prefix", "string"))
        self.__weights_prefix = value.strip()
        nmch.add_nm_command("%s.weights_prefix = %r" % (self._name, self.__weights_prefix))

    @property
    def auto_fit(self) -> bool:
        """The GUI fits each epoch shown, while stepping (#571)."""
        return self.__auto_fit

    @auto_fit.setter
    def auto_fit(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "auto_fit", "bool"))
        self.__auto_fit = value

    @property
    def auto_advance(self) -> bool:
        """The GUI steps to the next trace after Fit1's Save (#581)."""
        return self.__auto_advance

    @auto_advance.setter
    def auto_advance(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "auto_advance", "bool"))
        self.__auto_advance = value

    @property
    def confirm_clear(self) -> bool:
        """The GUI asks before Fit1's Clear clears a trace's fit."""
        return self.__confirm_clear

    @confirm_clear.setter
    def confirm_clear(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "confirm_clear", "bool"))
        self.__confirm_clear = value

    @property
    def plot_residuals(self) -> bool:
        """The GUI plots the residuals above the trace (#589)."""
        return self.__plot_residuals

    @plot_residuals.setter
    def plot_residuals(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "plot_residuals", "bool"))
        self.__plot_residuals = value

    @property
    def show_window_arrays(self) -> bool:
        """Fit2 lists FT_xbgn, FT_xend, FT_n and FT_nans (#585)."""
        return self.__show_window_arrays

    @show_window_arrays.setter
    def show_window_arrays(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "show_window_arrays", "bool"))
        self.__show_window_arrays = value

    # ------------------------------------------------------------------
    # One fit, and its curve (#571)

    def weights_for(self, data: NMData, folder: NMFolder | None = None) -> np.ndarray | None:
        """*data*'s weights (#571): the array of :attr:`weights_prefix` and
        its name (``Stdv_RecordA0`` for ``RecordA0``, ``Stdv_Avg_Record_All_A0``
        for Main's ``Avg_Record_All_A0``), in *data*'s own folder (e.g. a
        subfolder), else *folder* (default: the run's); None if unweighted.

        Raises:
            ValueError: There's no such array.
        """
        if not self.__weights_prefix:
            return None
        names = [self.__weights_prefix + data.name]
        folders = []
        for f in (getattr(data, "_parent", None),
                  folder if folder is not None else self.folder):
            if f is not None and hasattr(f, "data") and f not in folders:
                folders.append(f)
        for f in folders:
            for wname in names:
                found = f.data.get(wname)
                if found is not None and found.nparray is not None:
                    return np.asarray(found.nparray, dtype=float)
        raise ValueError("no weights array %s in %s" % (
            " or ".join(names), " or ".join(f.name for f in folders) or "the folder"))

    def fit_data(self, data: NMData, weights: np.ndarray | None = None) -> dict:
        """Fit *data* with the tool's settings, saving nothing (e.g. the GUI's
        Fit this epoch). The result dict of :func:`fit_nmdata`.

        Raises:
            ValueError, RuntimeError: The fit can't be done (too few points...).
        """
        self._check_hold()
        degree = _poly_degree(self.__func_name) if self.__func_name.startswith("poly") else 2
        result = fit_nmdata(
            data,
            func_name=self.__func_name,
            xbgn=self._xbgn,
            xend=self._xend,
            degree=degree,
            x_origin=self.__x_origin,
            p0=self.__p0,
            sigma=self.__sigma if weights is None else None,
            maxfev=self.__maxfev,
            ignore_nans=self._ignore_nans,
            hold=self.__hold,
            weights=weights,
        )
        result["window"] = self.window_counts(data, self._xbgn, self._xend, result)
        return result

    # The window each row was fitted over, and its points (#585): FT_xbgn,
    # FT_xend (x units), FT_n, FT_nans
    WINDOW_ARRAYS = ("FT_xbgn", "FT_xend", "FT_n", "FT_nans")

    @classmethod
    def window_counts(cls, data: NMData, xbgn: float, xend: float,
                      result: dict | None = None) -> tuple[float, float, float, float]:
        """*data*'s window from *xbgn* to *xend*, clipped to its x values:
        (first x, last x, points fitted, NaNs in it, which a fit with Ignore
        NaNs skips); points fitted from *result* if given. NaN if it's
        empty (#585)."""
        nan = math.nan
        if data.nparray is None:
            return nan, nan, nan, nan
        xstart = data.xscale.start if data.xscale.start is not None else 0.0
        xdelta = data.xscale.delta if data.xscale.delta is not None else 1.0
        xarray = None if data.xarray is None else np.asarray(data.xarray, dtype=float)
        x, y = nm_math._extract_xy_window(
            np.asarray(data.nparray, dtype=float), xstart, xdelta, xarray,
            xbgn, xend, ignore_nans=False)
        if x.size == 0:
            return nan, nan, nan, nan
        nans = int(np.isnan(y).sum())
        fitted = result.get("n") if result is not None else None
        if fitted is None:
            fitted = (len(result["x"]) if result is not None and "x" in result
                      else int(x.size) - nans)
        return float(x[0]), float(x[-1]), float(fitted), float(nans)

    def _window_units(self, name: str, xunits: str | None) -> str:
        return (xunits or "") if name in ("FT_xbgn", "FT_xend") else ""

    # ------------------------------------------------------------------
    # Reviewing a run's fits (#578): a Fit subfolder's saved rows

    _NOTE_FIELD = re.compile(r"(\w+)=([^,()]+)")
    # The rows' data and epochs: not results
    _ROW_ARRAYS = ("FT_data_names", "FT_epoch_num")

    @classmethod
    def run_settings(cls, toolfolder: NMToolFolder) -> dict:
        """How *toolfolder*'s run was set up, from its FT_ arrays' note:
        ``func_name``, ``xbgn``, ``xend``, ``x_origin`` and ``weights_prefix``.

        Raises:
            ValueError: *toolfolder* has no Fit run's note.
        """
        for name, data in toolfolder.data.items():
            if not name.startswith("FT_") or name in cls._ROW_ARRAYS:
                continue
            for note in data.notes:
                text = str(note["note"])
                if text.startswith("NMFit("):
                    fields = {k: v.strip().strip("'\"")
                              for k, v in cls._NOTE_FIELD.findall(text)}
                    return {
                        "func_name": fields.get("func_name", ""),
                        "xbgn": float(fields.get("xbgn", "-inf")),
                        "xend": float(fields.get("xend", "inf")),
                        "x_origin": float(fields.get("x_origin", "0")),
                        "weights_prefix": fields.get("weights_prefix", ""),
                        "manual": fields.get("manual") == "True",
                    }
        raise ValueError("%s has no Fit run's note" % toolfolder.name)

    @staticmethod
    def _row_paths(toolfolder: NMToolFolder) -> list[str]:
        names = toolfolder.data.get("FT_data_names")
        if names is None or names.nparray is None:
            return []
        return [str(p) if p is not None else "" for p in names.nparray]

    def row_of(self, toolfolder: NMToolFolder, data: NMData | str) -> int | None:
        """*data*'s row in *toolfolder* (FT_data_names: paths), by its path
        or name; None if it wasn't in the run."""
        name = data if isinstance(data, str) else data.name
        path = None if isinstance(data, str) else data.path_str
        for row, entry in enumerate(self._row_paths(toolfolder)):
            if entry and (entry == path or entry.rsplit(".", 1)[-1] == name):
                return row
        return None

    @staticmethod
    def _channel_epoch(data: NMData) -> tuple | None:
        """*data*'s channel (its data arrays), epoch number and epoch name in
        its folder's data series, or None if it isn't a channel's."""
        folder = getattr(data, "_parent", None)
        for series in getattr(folder, "dataseries", {}).values():
            for channel in series.channels.values():
                if not any(d is data for d in channel.data):
                    continue
                for name, d in series.epoch_data_map(channel.name).items():
                    if d is data and name in series.epochs:
                        return channel, series.epochs[name].number, name
        return None

    def open_row(self, toolfolder: NMToolFolder, data: NMData) -> int | None:
        """With one point per epoch (#580): *data*'s epoch's row, not fitted
        in the run (a blank FT_data_names entry), if *data* is the run's
        channel's; else None."""
        paths = self._row_paths(toolfolder)
        numbers = toolfolder.data.get("FT_epoch_num")
        if "" not in paths or numbers is None or numbers.nparray is None:
            return None
        found = self._channel_epoch(data)
        if found is None:
            return None
        channel, number, _epoch = found
        if not self._same_channel(paths, channel):
            return None  # another channel's (or series') run
        for row, (path, n) in enumerate(zip(paths, numbers.nparray)):
            if not path and int(n) == number:
                return row
        return None

    @staticmethod
    def _same_channel(paths: list[str], channel) -> bool:
        """True if the run's rows (*paths*) are *channel*'s (or none is named)."""
        names = {d.name for d in channel.data}
        fitted = [p.rsplit(".", 1)[-1] for p in paths if p]
        return not fitted or any(name in names for name in fitted)

    @staticmethod
    def _omitted_from(toolfolder: NMToolFolder) -> set[str]:
        """The epochs (or data arrays) omitted from the run, from its note
        (e.g. "omitted: E2, E5")."""
        names: set[str] = set()
        for note in toolfolder.notes:
            text = str(note["note"])
            if text.startswith("omitted: "):
                names.update(n.strip() for n in text[len("omitted: "):].split(","))
        return names

    def omitted_row(self, toolfolder: NMToolFolder, data: NMData) -> int | None:
        """*data* omitted from the run (#580), with no row: where its row
        goes (in epoch order), for :meth:`refit`; else None."""
        omitted = self._omitted_from(toolfolder)
        if not omitted or self.row_of(toolfolder, data) is not None:
            return None
        paths = self._row_paths(toolfolder)
        found = self._channel_epoch(data)
        if found is None:  # a Data Set's array: by its name, at the end
            return len(paths) if data.name in omitted else None
        channel, number, epoch = found
        if epoch not in omitted or not self._same_channel(paths, channel):
            return None
        numbers = toolfolder.data.get("FT_epoch_num")
        if numbers is None or numbers.nparray is None:
            return len(paths)
        return int(np.searchsorted(np.asarray(numbers.nparray, dtype=int), number))

    def _insert_row(self, toolfolder: NMToolFolder, row: int, data: NMData) -> None:
        """A NaN row at *row* in every FT_ array, for *data* (#580)."""
        found = self._channel_epoch(data)
        for name in list(toolfolder.data.keys()):
            if not name.startswith("FT_"):
                continue
            array = toolfolder.data.get(name)
            if array is None or array.nparray is None:
                continue
            if name == "FT_data_names":
                value, dtype = data.path_str, object
            elif name == "FT_epoch_num":
                value, dtype = (found[1] if found else -1), int
            else:
                value, dtype = math.nan, float
            array.nparray = np.insert(np.asarray(array.nparray, dtype=dtype), row,
                                      value).astype(dtype)

    def _window_array(self, toolfolder: NMToolFolder, name: str,
                      xunits: str | None) -> None:
        """FT_ array *name* (FT_xbgn...), all NaN, if *toolfolder* hasn't
        one (made before #585), as long as its other FT_ arrays."""
        if name in toolfolder.data:
            return
        rows = toolfolder.data.get("FT_data_names")
        if rows is None or rows.nparray is None:
            return
        units = self._window_units(name, xunits)
        d = toolfolder.data.new(name, nparray=np.full(len(rows.nparray), math.nan),
                                xscale={"start": 0.0, "delta": 1.0, "units": "epoch"},
                                yscale={"units": units} if units else None)
        self._add_note(d, self._note_str())

    def _row_value(self, toolfolder: NMToolFolder, name: str, row: int) -> float:
        data = toolfolder.data.get(name)
        values = data.nparray if data is not None else None
        if values is None or row >= len(values):
            return math.nan
        return float(values[row])

    def fit_status(self, toolfolder: NMToolFolder, data: NMData | str) -> str:
        """*data*'s fit in *toolfolder*: ``"fitted"``, ``"failed"`` (NaN),
        ``"cleared"`` (by :meth:`clear_fit`), ``"omitted"`` (from the run,
        at its prompt), ``"not fitted"`` (a row not fitted: one point per
        epoch's, #580, or :meth:`new_results`', #581; Converged NaN) or
        ``"absent"`` (not in the subfolder). All but absent can be saved
        (:meth:`save_fit`)."""
        row = self.row_of(toolfolder, data)
        if row is None:
            if isinstance(data, str):
                return "absent"
            if self.omitted_row(toolfolder, data) is not None:
                return "omitted"
            if self.open_row(toolfolder, data) is not None:
                found = self._channel_epoch(data)
                if found is not None and found[2] in self._omitted_from(toolfolder):
                    return "omitted"
                return "not fitted"
            return "absent"
        func = self.run_settings(toolfolder)["func_name"]
        if any(math.isfinite(self._row_value(toolfolder, "FT_" + self._pname(p), row))
               for p in fit_params(func)):
            return "fitted"
        name = data if isinstance(data, str) else data.name
        for note in reversed(list(toolfolder.notes)):
            text = str(note["note"])
            if text.startswith(name + " cleared"):
                return "cleared"
            if text.startswith((name + " refitted", name + " saved")):
                break
        if math.isnan(self._row_value(toolfolder, "FT_Converged", row)) and \
                "FT_Converged" in toolfolder.data:  # never fitted (#581)
            return "not fitted"
        return "failed"

    _SAVED_RANGE = re.compile(r": x (\S+) to ([^;\s]+)")

    def saved_range(self, toolfolder: NMToolFolder,
                    data: NMData) -> tuple[float, float] | None:
        """The X begin and X end *data*'s saved fit was made with, as typed
        (#585): its last Save's (its note, e.g. "RecordA3 saved: x 2 to
        40"), else the run's. None if it has no saved fit."""
        if self.fit_status(toolfolder, data) != "fitted":
            return None
        for note in reversed(list(toolfolder.notes)):
            text = str(note["note"])
            if text.startswith((data.name + " saved: ", data.name + " refitted: ")):
                found = self._SAVED_RANGE.search(text)
                if found is not None:
                    try:
                        return float(found.group(1)), float(found.group(2))
                    except ValueError:
                        break
                break
        settings = self.run_settings(toolfolder)
        return float(settings["xbgn"]), float(settings["xend"])

    def as_plotted(self, data: NMData) -> NMData:
        """*data* as it's fitted: with its channel's filters and transforms,
        if it's a channel's (the Plot's view, as a run fits it)."""
        folder = getattr(data, "_parent", None)
        for series in getattr(folder, "dataseries", {}).values():
            for channel in series.channels.values():
                if any(d is data for d in channel.data):
                    return channel.transformed(data)
        return data

    def saved_fit(self, toolfolder: NMToolFolder, data: NMData) -> dict | None:
        """*data*'s saved fit in *toolfolder* as a fit result (as
        :meth:`fit_data`'s, for its values and R²), with ``"curve"``: its
        Fit_ curve's (x, y), in the folder (#622), else the curve its values
        make over the run's X range; None if it has none (failed, cleared or
        not in the run)."""
        if self.fit_status(toolfolder, data) != "fitted":
            return None
        row = self.row_of(toolfolder, data)
        settings = self.run_settings(toolfolder)
        func = settings["func_name"]
        value = lambda p: self._row_value(toolfolder, "FT_" + self._pname(p), row)  # noqa: E731
        error = lambda p: self._row_value(toolfolder, "FT_err_" + self._pname(p), row)  # noqa: E731
        params = fit_params(func)
        if func == "line":
            result = {"slope": value("M"), "slope_err": error("M"),
                      "intercept": value("B"), "intercept_err": error("B")}
        elif func.startswith("poly"):
            result = {"coefficients": [value(p) for p in params],
                      "coef_errors": [error(p) for p in params]}
        else:
            result = {}
            for p in params:
                result[p], result[p + "_err"] = value(p), error(p)
            x0 = self._row_value(toolfolder, "FT_X0", row)
            result["X0"] = x0 if math.isfinite(x0) else settings["x_origin"]
        result["r2"] = self._row_value(toolfolder, "FT_R2", row)
        result["converged"] = True
        result["saved"] = True  # the subfolder's, not one made here (#581)
        plotted = self.as_plotted(data)
        x, _y = self._window(plotted, settings["xbgn"], settings["xend"])
        result["n"] = int(x.size)
        # Its residuals (#589): its Res_ array, else data − fit over the
        # range it was fitted with
        res = curve_of(toolfolder, "Res_", data.name)
        if res is not None and res.nparray is not None:
            rx = (np.asarray(res.xarray, dtype=float) if res.xarray is not None
                  else res.xscale.start + res.xscale.delta * np.arange(len(res.nparray)))
            result["x"], result["residuals"] = rx, np.asarray(res.nparray, dtype=float)
        else:
            fitted_range = self.saved_range(toolfolder, data) or (
                settings["xbgn"], settings["xend"])
            rx, ry = self._window(plotted, *fitted_range)
            result["x"], result["residuals"] = rx, ry - _eval_model(func, result, rx)
        curve = curve_of(toolfolder, "Fit_", data.name)
        if curve is not None and curve.nparray is not None:
            cx = (np.asarray(curve.xarray, dtype=float) if curve.xarray is not None
                  else curve.xscale.start + curve.xscale.delta * np.arange(len(curve.nparray)))
            result["curve"] = (cx, np.asarray(curve.nparray, dtype=float))
        else:
            result["curve"] = (x, _eval_model(func, result, x))
        return result

    @staticmethod
    def _window(data: NMData, xbgn: float, xend: float) -> tuple[np.ndarray, np.ndarray]:
        """*data*'s (x, y) from *xbgn* to *xend*, NaNs left out."""
        if data.nparray is None:
            return np.array([]), np.array([])
        xstart = data.xscale.start if data.xscale.start is not None else 0.0
        xdelta = data.xscale.delta if data.xscale.delta is not None else 1.0
        xarray = None if data.xarray is None else np.asarray(data.xarray, dtype=float)
        return nm_math._extract_xy_window(
            np.asarray(data.nparray, dtype=float), xstart, xdelta, xarray,
            xbgn, xend, ignore_nans=True)

    def _set_row(self, toolfolder: NMToolFolder, name: str, row: int, value: float) -> None:
        data = toolfolder.data.get(name)
        if data is None or data.nparray is None or row >= len(data.nparray):
            return
        values = np.array(data.nparray, dtype=float)
        values[row] = value
        data.nparray = values

    def _result_arrays(self, toolfolder: NMToolFolder) -> list[str]:
        return [n for n in toolfolder.data.keys()
                if n.startswith("FT_") and n not in self._ROW_ARRAYS]

    @staticmethod
    def curve_series(folder: NMFolder, prefixes) -> None:
        """*folder*'s data series of fit curves of *prefixes* (e.g. "Fit1_",
        #622), made again from the arrays Fit made: e.g. Fit_RecordA0 and
        Fit_RecordA2 make Fit_Record, a channel A and an epoch each (in
        epoch order: E0, E1). Made again only if they changed (a curve
        saved or cleared)."""
        prefixes = tuple(p.lower() for p in prefixes)
        wanted: dict[str, dict] = {}
        for name in folder.data.keys():
            if not name.lower().startswith(prefixes):
                continue
            parsed = nmu.parse_data_name(name)
            data = folder.data.get(name)
            if parsed is not None and made_by_fit(data):  # e.g. Fit_Wave: left out
                stem, channel, epoch = parsed
                wanted.setdefault(stem, {})[(channel, epoch)] = data
        container = folder.dataseries
        for key in [k for k in container.keys() if k.lower().startswith(prefixes)]:
            series = container.get(key)
            matches = wanted.get(key)
            members = [d for ch in series.channels.values() for d in ch.data]
            if matches is None and members and not any(made_by_fit(d) for d in members):
                continue  # not Fit's (one with none left: removed)
            have = {id(d) for ch in series.channels.values() for d in ch.data}
            full = all(len(ep.data) > 0 for ep in series.epochs.values())  # none cleared
            if matches is not None and full and have == {id(d) for d in matches.values()}:
                del wanted[key]  # as it is
                continue
            container.pop(key, quiet=True)  # made again (or none left)
        quiet = {"quiet": True} if isinstance(folder, NMFolder) else {}  # a subfolder's: none
        for stem, matches in wanted.items():
            folder.build_dataseries(stem, dict(sorted(matches.items(),
                                                      key=lambda kv: (kv[0][1], kv[0][0]))),
                                    **quiet)

    @property
    def output_prefix(self) -> str | None:
        """The next run's own prefix for its fit curves (#638), e.g.
        "ExpFit_" (its residuals': :func:`residuals_prefix`, "ResExp_"),
        instead of the one suggested (:meth:`curves_plan`); used by one run,
        then None again, as Main's."""
        return self._output_prefix

    @output_prefix.setter
    @nmch.records_command
    def output_prefix(self, value: str | None) -> None:
        if value is not None:
            self._check_prefix(value)
        self._output_prefix = value
        if value is not None:
            nmch.add_nm_command("%s.output_prefix = %r" % (self._name, value))

    @staticmethod
    def _check_prefix(prefix) -> None:
        """TypeError / ValueError if *prefix* can't start a data series'
        names (prefix + channel + epoch, e.g. Fit1_RecordA0)."""
        if not isinstance(prefix, str):
            raise TypeError(nmu.type_error_str(prefix, "output_prefix", "string"))
        parsed = nmu.parse_data_name(prefix + "RecordA0")
        if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix) or parsed is None
                or parsed[0] != prefix + "Record"):
            raise ValueError("output prefix %r: a letter, then letters, numbers and _ "
                             "(e.g. 'ExpFit_')" % prefix)

    def curve_kinds(self) -> list[str]:
        """What a run saves, as Fit Preferences say: "Fit_" (curves), "Res_"."""
        return [k for k, on in (("Fit_", self.__results_fit_array),
                                ("Res_", self.__results_residuals)) if on]

    def curves_plan(self, folder: NMFolder, names, prefix: str | None = None) -> dict:
        """How a run of arrays *names* would save its curves in *folder*
        (#622, #638): "prefixes" ({"Fit_": "Fit1_", "Res_": "Res1_"}, as Fit
        Preferences save them), "suggested" (the curves' prefix it would
        choose, e.g. "Fit1_"), "names" (the arrays it would save) and
        "skipped" ([(prefix, array)]: prefixes passed over for arrays Fit
        didn't make, e.g. ("Fit_", "Fit_RecordA0")). *prefix*: the run's
        own (its residuals': :func:`residuals_prefix`). Nothing is changed.

        Raises:
            ValueError: *prefix* can't be used: not a prefix, arrays Fit
                didn't make, or (Overwrite off) another fit's curves.
        """
        from pyneuromatic.tools.nm_tool_main import numbered_prefix

        kinds = self.curve_kinds()
        names = [n for n in dict.fromkeys(names) if n]
        if self.__curves_to == "subfolder":  # #654: the run's own, new (or cleared)
            if prefix is not None:
                self._check_prefix(prefix)
            own = {"Fit_": prefix or "Fit_",
                   "Res_": residuals_prefix(prefix) if prefix else "Res_"}
            prefixes = {kind: own[kind] for kind in kinds}
            return {"prefixes": prefixes, "suggested": "Fit_",
                    "names": [prefixes[k] + n for k in kinds for n in names],
                    "skipped": []}
        skipped: list[tuple[str, str]] = []
        number = 0
        while True:
            prefixes = {kind: numbered_prefix(kind, number) for kind in kinds}
            reasons = [self._curves_clash(folder, p, names) for p in prefixes.values()]
            if not any(reasons):
                break
            skipped += [(numbered_prefix("Fit_", number), r[1]) for r in reasons
                        if r is not None and r[0] == "not_fit"][:1]
            number += 1
        suggested = numbered_prefix("Fit_", number)
        if prefix is not None:
            self._check_prefix(prefix)
            own = {"Fit_": prefix, "Res_": residuals_prefix(prefix)}
            prefixes = {kind: own[kind] for kind in kinds}
            for p in prefixes.values():
                reason = self._curves_clash(folder, p, names)
                if reason is not None:
                    raise ValueError(reason[2])
        saved = [prefixes[k] + n for k in kinds for n in names]
        return {"prefixes": prefixes, "suggested": suggested, "names": saved,
                "skipped": skipped}

    @nmch.records_command
    def delete_curves(self, toolfolder: NMToolFolder) -> list[str]:
        """Delete *toolfolder*'s fit curves and residuals from its folder, and
        their data series (#622), as one command (#639), e.g.::

            nm.fit.delete_curves(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'])

        Returns:
            The names deleted.

        Raises:
            RuntimeError: A curve is in a locked data series, or other
                arrays take their x values from it.
        """
        deleted = delete_curves(toolfolder)  # the module's
        nmch.add_nm_command("%s.delete_curves(%s)" % (self._name, nm_ref(toolfolder)))
        return deleted

    def choose_curve_prefixes(self, folder: NMFolder, kinds, names) -> dict[str, str]:
        """The prefixes a subfolder's curves of *kinds* ("Fit_", "Res_") of
        arrays *names* would be saved with in *folder* (#622): Fit_ and
        Res_, else the next run number's (Fit1_ and Res1_...), the first
        whose names aren't arrays Fit didn't make (never written over) and,
        with Overwrite off, aren't taken (nor their data series' by other
        fits). With Overwrite on, Fit's curves of the same names are
        replaced. Nothing is changed."""
        from pyneuromatic.tools.nm_tool_main import numbered_prefix

        names = [n for n in dict.fromkeys(names) if n]
        number = 0
        while True:
            prefixes = {kind: numbered_prefix(kind, number) for kind in kinds}
            if not any(self._curves_clash(folder, prefix, names)
                       for prefix in prefixes.values()):
                return prefixes
            number += 1

    def _curves_clash(self, folder: NMFolder, prefix: str,
                      names: list[str]) -> tuple[str, str, str] | None:
        """Why curves *prefix* + *names* can't be saved in *folder*, as
        (kind, array, message): kind "not_fit" (an array Fit didn't make) or
        "taken" (Overwrite off: another fit's); None if they can."""
        stems = set()
        for name in names:
            existing = folder.data.get(prefix + name)
            if existing is not None and not made_by_fit(existing):
                return ("not_fit", existing.name, "%s exists and wasn't made by Fit: "
                        "type another prefix" % existing.name)
            if existing is not None and not self._overwrite:
                return ("taken", existing.name, "%s holds another fit's curves "
                        "(%s): turn on Overwrite to replace them, or type another "
                        "prefix" % (prefix, existing.name))
            parsed = nmu.parse_data_name(prefix + name)
            if parsed is not None:
                stems.add(parsed[0].lower())
        for name in folder.data.keys():  # their data series': none but Fit's
            parsed = nmu.parse_data_name(name)
            if parsed is None or parsed[0].lower() not in stems:
                continue
            if not made_by_fit(folder.data.get(name)):
                return ("not_fit", name, "%s exists and wasn't made by Fit: type "
                        "another prefix" % name)
            if not self._overwrite:
                return ("taken", name, "%s holds another fit's curves (%s): turn on "
                        "Overwrite to replace them, or type another prefix"
                        % (prefix, name))
        return None

    def _check_curve(self, folder: NMFolder, name: str) -> None:
        """ValueError if *name* is an array Fit didn't make (never written over)."""
        existing = folder.data.get(name)
        if existing is not None and not made_by_fit(existing):
            raise ValueError("%s exists and isn't a fit curve: Fit doesn't write over "
                             "arrays it didn't make" % name)

    def _save_curve(self, folder: NMFolder, toolfolder: NMToolFolder, name: str,
                    source: str, x, y, scales: dict, note: str | None = None,
                    scale: tuple[float, float] | None = None) -> NMData:
        """Curve *name* (e.g. Fit_RecordA0) of array *source* in *folder*,
        noted with its source, function and *toolfolder*; one Fit made
        before is replaced, in its place. *scale* (start, delta): evenly
        spaced points, saved with an x scale, not an x array (#648)."""
        self._check_curve(folder, name)
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        data = folder.data.get(name)
        if data is not None:
            data.nparray = y
            if scale is not None:
                data.xarray = None
                data.xscale._set_start(scale[0], log=False)
                data.xscale._set_delta(scale[1], log=False)
            else:
                data.xarray = x
        elif scale is not None:
            xscale = dict(scales.get("xscale") or {})
            xscale.update({"start": scale[0], "delta": scale[1]})
            data = folder.data.new(name, nparray=y, **{**scales, "xscale": xscale})
        else:
            data = folder.data.new(name, nparray=y, xarray=x, **scales)
        if note:
            self._add_note(data, note)
        self._add_note(data, "%ssource=%s, func_name=%r, subfolder=%s)" % (
            CURVE_NOTE, source, self.__func_name, toolfolder.name))
        return data

    @nmch.records_command
    def clear_fit(self, toolfolder: NMToolFolder, name: str) -> None:
        """Clear trace *name*'s fit in *toolfolder* (#578): its row NaN in
        every FT_ array (Converged 0), its fit curve and residuals deleted
        from the folder (#622), and a note, e.g. "RecordA3 cleared". One command (no history line: the
        command says it), e.g.::

            nm.fit.clear_fit(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'],
                             'RecordA3')

        Raises:
            ValueError: *name* wasn't in the run.
        """
        row = self.row_of(toolfolder, name)
        if row is None:
            raise ValueError("%s isn't in %s" % (name, toolfolder.name))
        for array in self._result_arrays(toolfolder):
            self._set_row(toolfolder, array, row, 0.0 if array == "FT_Converged" else math.nan)
        home = curve_home(toolfolder)  # the subfolder (#654) or the folder
        for kind in CURVE_KINDS:
            curve = curve_of(toolfolder, kind, name)
            if curve is not None:
                home.data.pop(curve.name)
        if home is not None:
            self.curve_series(home, curve_prefixes(toolfolder).values())
        toolfolder.notes.add("%s cleared" % name, readonly=True)
        nmch.add_nm_command("%s.clear_fit(%s, %r)" % (self._name, nm_ref(toolfolder), name))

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
        """An empty Fit subfolder, to fit by hand (#581): what
        :meth:`run_selection` would make for the same selection (its name,
        e.g. Fit_Exp_Record_A_All_0, and a row per epoch or data array,
        FT_data_names and FT_epoch_num), with nothing fitted: every row NaN,
        Converged NaN. Rows are then fitted with :meth:`save_fit` and
        cleared with :meth:`clear_fit`. One command, e.g.::

            nm.fit.new_results(nm.folders['Demo'].dataseries['Record'],
                               channel='A', epochs='all')

        Returns:
            The new subfolder.
        """
        progress, self.progress = self.progress, None  # no prompt: nothing fitted
        self._manual = True
        try:
            self.run_selection(source, channel=channel, epochs=epochs, group=group,
                               group_operator=group_operator, data=data)
        finally:
            self._manual = False
            self.progress = progress
        values = {"channel": channel, "epochs": epochs, "group": group,
                  "group_operator": group_operator, "data": data}
        text = {"epochs": nmu.names_repr(epochs)} if isinstance(epochs, list) else None
        call = nmu.kwargs_repr(self.new_results, values, text=text)
        nmch.add_nm_command("%s.new_results(%s%s)" % (self._name, nm_ref(source), call))
        return self._toolfolder

    def refit(self, toolfolder: NMToolFolder, data: NMData) -> dict:
        """As :meth:`save_fit` (#578's name for it)."""
        return self.save_fit(toolfolder, data)

    @nmch.records_command
    def save_fit(self, toolfolder: NMToolFolder, data: NMData) -> dict:
        """Fit *data* into its row of *toolfolder* (#578, #581), with the
        tool's settings (guesses, holds, X range, X0, weights; the
        subfolder's function), on the data as it's plotted (its channel's
        transforms): its FT_ values, errors, R², χ² and Converged, and its
        fit curve and residuals in the folder if the subfolder has them, with
        its names (#622; made by :meth:`new_results`: as Fit Preferences
        say, named at its first save); a note says how, e.g. "RecordA3 saved: x 2 to
        40; guesses Tau=4". A row not fitted, or omitted from the run (a row
        made for it, #580), is fitted too. One command (no history line:
        the command says it; R² is in the result), e.g.::

            nm.fit.save_fit(nm.folders['Demo'].toolfolders['Fit_Exp_Record_A_All_0'],
                            nm.folders['Demo'].data['RecordA3'])

        Returns:
            The fit's result.

        Raises:
            ValueError: Another function than the subfolder's, *data* not
                in it, its curve's name an array Fit didn't make (#622), or
                the fit can't be done or doesn't converge (the row is left
                as it was).
        """
        settings = self.run_settings(toolfolder)
        func = self.__func_name
        if func != settings["func_name"]:
            raise ValueError("the fit must use the subfolder's function (%s), not %s"
                             % (settings["func_name"], func))
        row = self.row_of(toolfolder, data)
        if row is None:  # one point per epoch: its epoch's row (#580)
            row = self.open_row(toolfolder, data)
        insert = None
        if row is None:  # omitted, with no row: one is made for it (#580)
            insert = self.omitted_row(toolfolder, data)
        if row is None and insert is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        folder = toolfolder._parent
        prefixes = None  # the subfolder's (or chosen now: None if they're its own)
        in_subfolder = False  # where chosen now (#654)
        if isinstance(folder, NMFolder):
            own = curve_prefixes(toolfolder)
            if own:
                folder = curve_home(toolfolder)  # its curves' place: it, or the folder
                for prefix in own.values():
                    self._check_curve(folder, prefix + data.name)
            elif settings["manual"]:  # by hand, none saved yet: named (and placed) now
                kinds = self.curve_kinds()
                if kinds and self.__curves_to == "subfolder":
                    in_subfolder, folder = True, toolfolder
                    prefixes = {k: k for k in kinds}
                elif kinds:
                    prefixes = self.choose_curve_prefixes(
                        folder, kinds, _row_names(toolfolder) + [data.name])
        else:
            folder = None
        fitted = self.as_plotted(data)
        try:
            result = self.fit_data(fitted, self.weights_for(data))
        except (RuntimeError, np.linalg.LinAlgError) as error:
            raise ValueError(str(error)) from None
        if not result.get("converged", True):
            raise ValueError("it didn't converge: try other guesses")
        if insert is not None:  # the fit is good: its row
            self._insert_row(toolfolder, insert, data)
            row = insert
        values = _result_values(func, result)
        for p, (value, error) in values.items():
            self._set_row(toolfolder, "FT_" + self._pname(p), row, value)
            self._set_row(toolfolder, "FT_err_" + self._pname(p), row, error)
        if "X0" in result:
            self._set_row(toolfolder, "FT_X0", row, result["X0"])
        self._set_row(toolfolder, "FT_R2", row, result["r2"])
        self._set_row(toolfolder, "FT_ChiSqr", row, result["chi_sqr"])
        self._set_row(toolfolder, "FT_Converged", row, 1.0)
        # Its window and points (#585); an older subfolder: the arrays made
        for name, value in zip(self.WINDOW_ARRAYS, result["window"]):
            self._window_array(toolfolder, name, fitted.xscale.units)
            self._set_row(toolfolder, name, row, value)
        names_array = toolfolder.data.get("FT_data_names")
        if names_array is not None and not str(names_array.nparray[row]):
            paths = np.array(names_array.nparray, dtype=object)
            paths[row] = data.path_str  # now fitted: its row is named
            names_array.nparray = paths
        # Its curve and residuals, where its run saved them (the subfolder,
        # #654, or the folder, #622); made by hand (new_results), as Fit
        # Preferences say, its names and place chosen when it saves its first
        scales = {"xscale": {"units": fitted.xscale.units} if fitted.xscale.units else None,
                  "yscale": {"units": fitted.yscale.units} if fitted.yscale.units else None}
        if folder is not None:
            if prefixes is None:
                prefixes = curve_prefixes(toolfolder)
            elif prefixes:
                toolfolder.notes.add(curves_note(prefixes, in_subfolder), readonly=True)
            for kind, (x, y, scale) in (
                    ("Fit_", self.fit_curve(fitted, result, scaled=True)),
                    ("Res_", (result["x"], result["residuals"], None))):
                if kind in prefixes:
                    self._save_curve(folder, toolfolder, prefixes[kind] + data.name,
                                     data.name, x, y, scales, scale=scale)
            if prefixes:
                self.curve_series(folder, prefixes.values())
        how = ["x %g to %g" % (self._xbgn, self._xend)]
        if func in ("exp", "exp2"):
            how.append("x_origin %g" % self.__x_origin)
        if self.__p0:
            how.append("guesses %s" % ", ".join("%s=%g" % kv for kv in self.__p0.items()))
        if self.__hold:
            how.append("hold %s" % ", ".join("%s=%g" % kv for kv in self.__hold.items()))
        if self.__weights_prefix:
            how.append("weights %s<array>" % self.__weights_prefix)
        toolfolder.notes.add("%s saved: %s" % (data.name, "; ".join(how)), readonly=True)
        nmch.add_nm_command("%s.save_fit(%s, %s)" % (self._name, nm_ref(toolfolder),
                                                     nm_ref(data)))
        return result

    def guess_curve(self, data: NMData) -> tuple[np.ndarray, np.ndarray]:
        """The curve (x, y) a nonlinear fit of *data* starts from, over the
        fit window: the guesses and held values, and for a blank guess the
        value the fit takes from the data (#571, Fit1's Plot guess).

        Raises:
            ValueError: A linear function (Line, Poly: no guesses needed),
                or no data points between X begin and X end.
        """
        func = self.__func_name
        if func not in ("exp", "exp2", "gauss", "boltzmann"):
            raise ValueError("%s fits don't start from guesses" % func)
        if data.nparray is None:
            raise ValueError("%s has no data" % data.name)
        xstart = data.xscale.start if data.xscale.start is not None else 0.0
        xdelta = data.xscale.delta if data.xscale.delta is not None else 1.0
        xarray = None if data.xarray is None else np.asarray(data.xarray, dtype=float)
        x, y = nm_math._extract_xy_window(
            np.asarray(data.nparray, dtype=float), xstart, xdelta, xarray,
            self._xbgn, self._xend, ignore_nans=True)
        if x.size == 0:
            raise ValueError("no data points between X begin and X end")
        values = nm_math._start_values(func, x, y, self.__p0, self.__hold)
        values["X0"] = self.__x_origin
        return x, _eval_model(func, values, x)

    def fit_curve(self, data: NMData, result: dict,
                  scaled: bool = False) -> tuple:
        """The fitted curve (x, y) of *result*, a fit of *data*: over the fit
        window, or the data's whole x range with :attr:`results_fit_extend`.
        :attr:`results_fit_npts` points (#648; 1000 by default), evenly
        spaced, whatever the data's length (a short fit drawn smoothly); 0:
        the data's own x.
        With *scaled*, (x, y, scale): *scale* (start, delta) for evenly
        spaced points (saved with an x scale, not an x array), else None."""
        x_window = np.asarray(result["x"], dtype=float)
        x_fit = x_window
        if self.__results_fit_extend and data.nparray is not None:
            n = len(data.nparray)
            x_fit = (np.asarray(data.xarray, dtype=float) if data.xarray is not None
                     else data.xscale.start + data.xscale.delta * np.arange(n))
        scale = None
        npts = self.__results_fit_npts
        if x_fit.size == 0:
            x, y = x_fit, x_fit
        elif npts > 1:  # evenly spaced over the range, more or fewer than the data
            first, last = float(np.nanmin(x_fit)), float(np.nanmax(x_fit))
            x = np.linspace(first, last, npts)
            y = _eval_model(self.__func_name, result, x)
            scale = (first, (last - first) / (npts - 1))
        elif x_fit is x_window:  # the fit's own points
            x, y = x_window, np.asarray(result["yfit"], dtype=float)
        else:
            x, y = x_fit, _eval_model(self.__func_name, result, x_fit)
        return (x, y, scale) if scaled else (x, y)

    # ------------------------------------------------------------------
    # Lifecycle

    @staticmethod
    def target_names(targets: list[dict]) -> list[str]:
        """The names of the arrays *targets* would fit."""
        names = []
        for target in targets:
            series, channel, epoch = (target.get("dataseries"), target.get("channel"),
                                      target.get("epoch"))
            if series is not None and channel is not None and epoch is not None:
                data = series.get_data(channel.name, epoch.name)
            else:
                data = target.get("data")
            if data is not None:
                names.append(data.name)
        return names

    def run_all(self, targets: list[dict], run_keys: dict | None = None) -> bool:
        """As :meth:`NMTool.run_all`; first, the prefixes its curves will be
        saved with (#622, #638): its :attr:`output_prefix` (used by this run,
        then None), else the one suggested. A prefix that can't be used is
        refused before anything is fitted.

        Raises:
            ValueError: The output prefix can't be used (:meth:`curves_plan`).
        """
        self._run_prefixes = None
        if self._manual:  # new_results: named at its first save_fit
            return super().run_all(targets, run_keys=run_keys)
        prefix, self._output_prefix = self._output_prefix, None  # for this run
        folder = next((t.get("folder") for t in targets if t.get("folder") is not None),
                      None)
        if self.curve_kinds() and isinstance(folder, NMFolder):
            self._run_prefixes = self.curves_plan(
                folder, self.target_names(targets), prefix)["prefixes"]
        return super().run_all(targets, run_keys=run_keys)

    def run_init(self) -> bool:
        """Reset internal state before the run loop; a hold that doesn't fit
        the function is refused before any fit (#570)."""
        self._check_hold()
        self._fit_results = []
        self._epoch_names = []
        self._fit_data = []
        self._data_paths = []
        self._epoch_numbers = []
        self._positions = []
        self._run_epoch_numbers = []
        self._xunits = self._yunits = ""
        self._toolfolder = None
        return True

    def _check_hold(self) -> None:
        """Refused: a held parameter the function doesn't have (e.g. X0,
        set by x_origin), or every parameter held."""
        if not self.__hold:
            return
        params = fit_params(self.__func_name)
        unknown = [k for k in self.__hold if k not in params]
        if unknown:
            extra = (" (X0 is set by x_origin)" if "X0" in unknown
                     and self.__func_name in ("exp", "exp2") else "")
            raise ValueError("hold: %s not a parameter of %s (%s)%s"
                             % (", ".join(map(repr, unknown)), self.__func_name,
                                ", ".join(params), extra))
        if all(p in self.__hold for p in params):
            raise ValueError("hold: every parameter of %s is held: nothing to fit"
                             % self.__func_name)

    def run(self) -> bool:
        """Fit the active function to the current NMData array.

        Returns:
            True on success.
        """
        self._last_added = False  # for discard_last
        source = self.data
        if not isinstance(source, NMData):
            raise RuntimeError("no data selected")
        if source.nparray is None:
            return True
        # As the Plot shows it: with its channel's filters and transforms (#571)
        data = self.transformed_data() or source

        try:
            # new_results (#581): its row, to be fitted by hand (save_fit)
            result = None if self._manual else self.fit_data(data, self.weights_for(source))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            result = None
            self._warn_failed(data, str(error))
        if result is not None and not result.get("converged", True):
            result = None
            self._warn_failed(data, "it didn't converge")
        if not self._xunits and not self._yunits:  # the FT_ arrays' units (#570)
            self._xunits = data.xscale.units or ""
            self._yunits = data.yscale.units or ""
        epoch = self.epoch if self.dataseries is not None else None
        self._fit_results.append(result)
        self._epoch_names.append(source.name)
        self._fit_data.append(data)
        self._data_paths.append(source.path_str)
        self._epoch_numbers.append(epoch.number if epoch is not None else None)
        self._positions.append(self._epoch_position())
        self._last_added = True
        return True

    def discard_last(self) -> None:
        """Drop the fit of the data array :meth:`run` just fitted (an epoch
        omitted from the run, #472): it gets no row in the FT_ arrays."""
        if not getattr(self, "_last_added", False):
            return  # it had no data
        self._last_added = False
        for values in (self._fit_results, self._epoch_names, self._fit_data,
                       self._data_paths, self._epoch_numbers, self._positions):
            if values:
                values.pop()

    def _epoch_position(self) -> int | None:
        """The current epoch's position in its data series (E0 is 0), or None
        outside a data series; notes the series' epoch numbers (#580)."""
        series, epoch = self.dataseries, self.epoch
        if series is None or epoch is None:
            return None
        names = list(series.epochs.keys())
        if epoch.name not in names:
            return None
        self._run_epoch_numbers = [e.number for e in series.epochs.values()]
        return names.index(epoch.name)

    def _all_epoch_rows(self) -> list[int] | None:
        """With results_all_epochs, each fit's row among the series' epochs,
        if every fit has its own; else None (a row per array fitted)."""
        positions = self._positions
        if (not self._results_all_epochs or not self._run_epoch_numbers
                or len(positions) != len(self._epoch_names)
                or any(p is None for p in positions)
                or len(set(positions)) != len(positions)):
            return None
        return positions  # type: ignore[return-value]

    def _warn_failed(self, data: NMData, why: str) -> None:
        """A failed fit (#570): its row is NaN, and the run carries on."""
        nmh.history("%s: the %s fit failed (%s): its row is NaN"
                    % (data.name, self.__func_name, why), title="ALERT", red=True)

    def run_finish(self) -> bool:
        """Persist results via enabled output sinks.

        Returns:
            True on success.
        """
        if not self._epoch_names:
            return True
        if self._manual:  # new_results (#581): the empty FT_ arrays only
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

    def _note_str(self) -> str:
        """Build the notes annotation string for output arrays."""
        parts = [
            "NMFit(func_name=%r" % self.__func_name,
            "xbgn=%s" % self._xbgn,
            "xend=%s" % self._xend,
            "n_epochs=%d" % len(self._epoch_names),
        ]
        if self.__func_name in ("exp", "exp2") and self.__x_origin != 0.0:
            parts.append("x_origin=%s" % self.__x_origin)
        if not self._ignore_nans:
            parts.append("ignore_nans=False")
        if self.__p0 is not None:
            parts.append("p0=%r" % self.__p0)
        if self.__hold:
            parts.append("hold=%r" % self.__hold)
        if self.__weights_prefix:
            parts.append("weights_prefix=%r" % self.__weights_prefix)
        if self._all_epoch_rows() is not None:
            parts.append("per_epoch=True")
        if self._manual:
            parts.append("manual=True")
        return ", ".join(parts) + ")"

    def _run_note(self) -> str:
        """How the run was made, for its results folder (#570), e.g.
        "NMFit: Record, channel A, epochs all (n=3); exp, x 0 to 50;
        hold Y0=0; 1 failed"."""
        parts = ["NMFit: " + self._run_scope(len(self._epoch_names)),
                 "%s, x %g to %g" % (self.__func_name, self._xbgn, self._xend)]
        if self.__func_name in ("exp", "exp2"):
            parts.append("x_origin %g" % self.__x_origin)
        if self.__hold:
            parts.append("hold " + ", ".join("%s=%g" % kv for kv in self.__hold.items()))
        if self.__weights_prefix:
            parts.append("weights %s<array>" % self.__weights_prefix)
        failed = sum(r is None for r in self._fit_results)
        if failed and not self._manual:
            parts.append("%d failed" % failed)
        if self._all_epoch_rows() is not None:
            parts.append("one point per epoch")
        if self._manual:
            parts.append("manual")
        return "; ".join(parts)

    def _add_note(self, data: NMData, text: str) -> None:
        notes = getattr(data, "notes", None)
        if notes is not None:
            notes.add(text, readonly=True)  # a record of what was done (#505)

    def _pname(self, default: str) -> str:
        """Return user-defined output name for *default*, or *default* if no mapping."""
        if self.__param_names:
            return self.__param_names.get(default, default)
        return default

    def _write_results_to_numpy(self) -> NMToolFolder | None:
        """Write FT_ NMData arrays to a Fit toolfolder.

        Output arrays depend on ``func_name``:

        * **line**: ``FT_M`` (slope), ``FT_B`` (intercept), ``FT_R2``,
          ``FT_ChiSqr``
        * **poly2–poly9**: ``FT_C0`` … ``FT_Cn``, ``FT_R2``, ``FT_ChiSqr``
        * **exp**: ``FT_A``, ``FT_Tau``, ``FT_X0``, ``FT_Y0``, ``FT_R2``,
          ``FT_ChiSqr``, ``FT_Converged``
        * **exp2**: ``FT_A1``, ``FT_Tau1``, ``FT_A2``, ``FT_Tau2``,
          ``FT_X0``, ``FT_Y0``, ``FT_R2``, ``FT_ChiSqr``, ``FT_Converged``
        * **gauss**: ``FT_A``, ``FT_Mu``, ``FT_Sigma``, ``FT_Y0``,
          ``FT_R2``, ``FT_ChiSqr``, ``FT_Converged``
        * **boltzmann**: ``FT_A``, ``FT_X50``, ``FT_K``, ``FT_Y0``,
          ``FT_R2``, ``FT_ChiSqr``, ``FT_Converged``

        A row per array fitted, as Stats' (#476, #570): ``FT_data_names``
        (the arrays' paths) and, for a data series, ``FT_epoch_num`` (their
        epoch numbers). A failed fit's row is NaN (Converged 0). Parameter
        arrays have units (:func:`_param_units`), e.g. Tau in ms, A in mV.
        The subfolder's note says how the run was made.

        All parameter array names pass through ``param_names`` so they can be
        customised (e.g. ``param_names={"A": "amplitude", "Y0": "baseline"}``).

        When ``results_errors`` is True, adds ``FT_err_*`` arrays with
        one-standard-deviation parameter uncertainties for each epoch.

        When ``results_residuals`` is True, saves per-epoch ``Res_*``
        arrays containing the fit residuals (data − model) over the fit
        window; when ``results_fit_array`` is True, ``Fit_*`` arrays
        containing the model evaluated at the fit x-values (or at a uniform
        grid of ``results_fit_npts`` points when that is non-zero). Both
        are saved in the folder, not the subfolder, as data series (#622):
        e.g. ``Fit_RecordA0`` (data series ``Fit_Record``), or with the
        next run number, ``Fit1_RecordA0`` (:meth:`choose_curve_prefixes`);
        the subfolder's note names its prefixes ("Curves: Fit1_, Res1_").

        Returns:
            The NMToolFolder written to, or None if no folder is set.
        """
        if not isinstance(self.folder, NMFolder):
            return None
        # e.g. Fit_Exp_Record_A_All_0; Boltzmann shortened, as names are long
        prefix = "Fit_" + _SUBFOLDER_NAMES.get(self.__func_name, self.__func_name.capitalize())
        self._toolfolder = self._make_toolfolder(prefix, overwrite=self._overwrite)
        f = self._toolfolder
        f.notes.add(self._run_note(), readonly=True)  # how the results were made
        note = self._note_str()
        epoch_scale = {"start": 0.0, "delta": 1.0, "units": "epoch"}
        func = self.__func_name
        results = list(self._fit_results)
        # Converged: 1, 0 failed, NaN not fitted (new_results' rows, #581)
        fitted_rows = [math.nan if self._manual else 1.0] * len(results)
        data_paths, epoch_numbers = list(self._data_paths), list(self._epoch_numbers)
        nan = math.nan
        positions = self._all_epoch_rows()
        if positions is not None:  # a row per epoch of the series (#580)
            n = len(self._run_epoch_numbers)
            padded: list = [None] * n
            fitted_rows = [nan] * n
            data_paths, epoch_numbers = [""] * n, list(self._run_epoch_numbers)
            for position, result, path in zip(positions, results, self._data_paths):
                padded[position] = result
                fitted_rows[position] = math.nan if self._manual else 1.0
                data_paths[position] = path
            results = padded

        p = self._pname  # shorthand; applied to parameter names, not metadata

        def _write(name: str, values: list[float], units: str = "") -> NMData:
            d = f.data.new("FT_" + name,
                           nparray=np.array(values, dtype=float),
                           xscale=epoch_scale,
                           yscale={"units": units} if units else None)
            self._add_note(d, note)
            return d

        # A row per array fitted (#570); a failed fit's row is NaN
        rows = [_result_values(func, r) if r is not None else None for r in results]
        params = list(fit_params(func))
        if func in ("exp", "exp2"):
            params.insert(-1, "X0")  # set, not fitted: before Y0, as before
        for name in params:
            units = _param_units(name, self._xunits, self._yunits)
            if name == "X0":
                _write(p("X0"), [r["X0"] if r is not None else nan for r in results],
                       units)
                continue
            _write(p(name), [row[name][0] if row else nan for row in rows], units)
        _write("R2", [r["r2"] if r is not None else nan for r in results])
        _write("ChiSqr", [r["chi_sqr"] if r is not None else nan for r in results])
        # Line and Poly: no Converged, unless rows are fitted by hand (#581)
        if self._manual or (func not in ("line",) and not func.startswith("poly")):
            _write("Converged", [nan if math.isnan(f) else float(r is not None)
                                 for r, f in zip(results, fitted_rows)])
        # Each row's window and points (#585)
        for i, name in enumerate(self.WINDOW_ARRAYS):
            _write(name[3:], [r["window"][i] if r is not None and "window" in r else nan
                              for r in results], self._window_units(name, self._xunits))
        if self.__results_errors:
            for name in fit_params(func):
                _write("err_" + p(name), [row[name][1] if row else nan for row in rows],
                       _param_units(name, self._xunits, self._yunits))

        # The rows, as Stats' (#476, #570): the arrays' paths and, for a
        # data series, their epoch numbers
        f.data.new("FT_data_names", nparray=np.array(data_paths, dtype=object))
        if epoch_numbers and all(n is not None for n in epoch_numbers):
            f.data.new("FT_epoch_num", nparray=np.array(epoch_numbers, dtype=int))

        # The fit curves and residuals, as data series in the run's subfolder
        # (#654) or the folder (#622), in the data's units, to plot with it
        # (#572); their prefixes, and where, noted
        kinds = self.curve_kinds()
        if kinds and not self._manual:  # by hand: chosen at its first save_fit
            in_subfolder = self.__curves_to == "subfolder"
            folder = f if in_subfolder else self.folder
            prefixes = self._run_prefixes  # chosen as the run started (#638)
            if not prefixes or set(prefixes) != set(kinds):
                prefixes = ({k: k for k in kinds} if in_subfolder else
                            self.choose_curve_prefixes(folder, kinds, self._epoch_names))
            f.notes.add(curves_note(prefixes, in_subfolder), readonly=True)
            scales = {"xscale": {"units": self._xunits} if self._xunits else None,
                      "yscale": {"units": self._yunits} if self._yunits else None}
            for name, data, result in zip(self._epoch_names, self._fit_data,
                                          self._fit_results):
                if result is None:
                    continue
                if "Res_" in prefixes:  # Res_RecordA0... (#571)
                    self._save_curve(folder, f, prefixes["Res_"] + name, name,
                                     result["x"], result["residuals"], scales, note)
                if "Fit_" in prefixes:
                    x_fit, y_fit, scale = self.fit_curve(data, result, scaled=True)
                    self._save_curve(folder, f, prefixes["Fit_"] + name, name,
                                     x_fit, y_fit, scales, note, scale=scale)
            self.curve_series(folder, prefixes.values())
        return f

    def _write_results_to_cache(self) -> None:
        """Save fit results dict to folder.toolresults."""
        if not isinstance(self.folder, NMFolder):
            return
        results = {
            name: result
            for name, result in zip(self._epoch_names, self._fit_results)
        }
        self.folder.toolresults_save("fit", results)

    def _write_results_to_history(self) -> None:
        """Print fit results to the history log."""
        for name, result in zip(self._epoch_names, self._fit_results):
            if result is None:
                nmh.history("fit: %s: %s failed" % (name, self.__func_name))
            else:
                nmh.history("fit: %s: %s R²=%.4f" % (name, self.__func_name, result["r2"]))
