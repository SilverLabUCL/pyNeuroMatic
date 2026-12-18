# -*- coding: utf-8 -*-
"""
NMToolSpike: spike detection tool.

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

import functools
import inspect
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
import pyneuromatic.core.nm_math as nm_math
import pyneuromatic.core.nm_utilities as nmu
from pyneuromatic.tools.nm_tool_utilities import find_level_crossings_nmdata


def _bin_range(lo: float | None, hi: float | None,
               values: np.ndarray) -> tuple[float, float] | None:
    """A PST / ISI histogram's range: *lo* to *hi*, an end that's None or
    infinite (no limit, e.g. -inf, as Spike1's x range) the values' min or
    max (#530); None if neither end is a limit."""
    lo = None if lo is None or math.isinf(float(lo)) else float(lo)
    hi = None if hi is None or math.isinf(float(hi)) else float(hi)
    if lo is None and hi is None:
        return None
    return (lo if lo is not None else float(values.min()),
            hi if hi is not None else float(values.max()))


def _histogram(values: np.ndarray, bins: int, binwidth: float | None,
               xrange: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray]:
    """(counts, edges) of a PST or ISI histogram: *bins* equal bins over
    *xrange* (or the values' range), or bins of *binwidth* on its multiples
    (from *xrange*'s min if given), as Stats2's (#530)."""
    if binwidth is None:
        result = nm_math.histogram(values, bins=bins, xrange=xrange)
    else:
        result = nm_math.histogram_round_edges(values, binwidth=binwidth, xrange=xrange)
    return np.asarray(result["counts"]), np.asarray(result["edges"])


def _bins_note(counts: np.ndarray, binwidth: float | None) -> str:
    """The bins, for a histogram's note: "bins=20" or "binwidth=5, bins=12"."""
    if binwidth is None:
        return "bins=%d" % len(counts)
    return "binwidth=%g, bins=%d" % (binwidth, len(counts))


def _records_analysis(func):
    """Record a Spike analysis (pst, isi, extract_spike_waveforms) as one
    command once it's done, e.g. ``nm.spike.pst(bins=50,
    toolfolder=nm.folders['Demo'].toolfolders['Spike_Record_A_All_0'])``
    (#530); its required arguments first, then those not at their defaults.
    An argument the analysis resolved (``self._resolved``, e.g. the waveforms'
    prefix, #617) is recorded as resolved, so the command makes the same."""
    signature = inspect.signature(func)

    @functools.wraps(func)
    @nmch.records_command
    def wrapper(self, *args, **kwargs):
        self._resolved = {}
        result = func(self, *args, **kwargs)
        values = dict(signature.bind(self, *args, **kwargs).arguments)
        values.pop("self")
        values.update(self._resolved)
        values = {name: values[name] for name in signature.parameters if name in values}
        required = [name for name, p in signature.parameters.items()
                    if name != "self" and p.default is inspect.Parameter.empty]
        written = [repr(values.pop(name)) for name in required if name in values]
        rest = nmu.kwargs_repr(func, values,
                               text={"toolfolder": nm_ref(values.get("toolfolder"))})
        call = ", ".join(written) + (rest if written else rest[len(", "):])
        nmch.add_nm_command("%s.%s(%s)" % (self._name, func.__name__, call))
        return result

    return wrapper

# The spike waveforms (#530) are saved as a data series, in the run's
# subfolder (waveforms_to "subfolder", the default, #654) or in the folder
# (#617): SPK_A0, SPK_A1... (in the folder, SPK1_, SPK2_... for other
# subfolders' with Overwrite off); the Spike subfolder's note names its
# prefix, and where ("Waveforms: SPK1_", "Waveforms: SPK_ (in the subfolder)")
WAVEFORMS_PREFIX = "SPK_"
WAVEFORMS_NOTE = "Waveforms: "
_WAVEFORM_NOTE = "NMSpike.extract_spike_waveforms("
_IN_SUBFOLDER = " (in the subfolder)"
WAVEFORMS_TO = ("subfolder", "folder")


def _waveforms_text(toolfolder) -> str | None:
    """*toolfolder*'s last "Waveforms: ..." note, after "Waveforms: "."""
    for note in reversed(list(getattr(toolfolder, "notes", None) or [])):
        text = str(note.get("note", ""))
        if text.startswith(WAVEFORMS_NOTE):
            return text[len(WAVEFORMS_NOTE):]
    return None


def waveforms_in_subfolder(toolfolder) -> bool:
    """*toolfolder*'s waveforms are saved in it (#654), not in its folder."""
    text = _waveforms_text(toolfolder)
    return text is not None and text.endswith(_IN_SUBFOLDER)


def waveform_home(toolfolder):
    """Where *toolfolder*'s waveforms are (#654): itself, or its folder."""
    if waveforms_in_subfolder(toolfolder):
        return toolfolder
    folder = getattr(toolfolder, "_parent", None)
    return folder if isinstance(folder, NMFolder) else None


def waveform_prefix(toolfolder) -> str | None:
    """The prefix of *toolfolder*'s waveforms, in it or its folder (its last
    "Waveforms: SPK1_" note), e.g. "SPK1_"; None if it has none (or they
    were replaced, "Waveforms: none")."""
    text = _waveforms_text(toolfolder)
    if text is None:
        return None
    prefix = text.split()
    return None if not prefix or prefix[0] == "none" else prefix[0]


def prefix_arrays(folder, prefix: str) -> list[str]:
    """*folder*'s arrays of data series *prefix* (any case), e.g. SPK_A0,
    SPK_A1..., in the order made."""
    found = []
    for name in folder.data.keys():
        parsed = nmu.parse_data_name(name)
        if parsed is not None and parsed[0].lower() == prefix.lower():
            found.append(name)
    return found


def made_by_spike(data) -> bool:
    """*data* is a spike waveform (its note says so)."""
    return any(str(note.get("note", "")).startswith(_WAVEFORM_NOTE)
               for note in getattr(data, "notes", None) or [])


def waveform_data(toolfolder) -> list[NMData]:
    """*toolfolder*'s waveforms, in it (#654) or its folder (#617), in
    order; [] if none."""
    prefix, home = waveform_prefix(toolfolder), waveform_home(toolfolder)
    if prefix is None or home is None:
        return []
    return [home.data.get(name) for name in prefix_arrays(home, prefix)]


def delete_waveforms(toolfolder) -> list[str]:
    """Delete *toolfolder*'s waveforms from its folder, and their data
    series (e.g. with the subfolder, Spike2's Delete…); the subfolder is
    noted as having none ("Waveforms: none (SPK1_ deleted)"). Returns the
    names deleted.

    Raises:
        RuntimeError: A waveform is in a locked data series, or other
            arrays take their x values from it (those before it are deleted).
    """
    prefix, folder = waveform_prefix(toolfolder), getattr(toolfolder, "_parent", None)
    if prefix is None or not isinstance(folder, NMFolder) or waveforms_in_subfolder(toolfolder):
        return []  # none, or in the subfolder (#654): they go with it
    deleted = []
    for data in waveform_data(toolfolder):
        if data is not None and made_by_spike(data):
            folder.data.pop(data.name, quiet=True)  # one command (#639)
            deleted.append(data.name)
    for key in [k for k in folder.dataseries.keys() if k.lower() == prefix.lower()]:
        series = folder.dataseries.get(key)
        if not any(d is not None for ch in series.channels.values() for d in ch.data):
            folder.dataseries.pop(key, quiet=True)  # none left
    if deleted:
        toolfolder.notes.add("%snone (%s deleted)" % (WAVEFORMS_NOTE, prefix), readonly=True)
    return deleted


_VALID_FUNC_NAMES: frozenset[str] = frozenset({"level", "level+", "level-"})

# How a run's spike times are saved (#526): two raster arrays, SP_RX (the
# times) and SP_RY (each spike's epoch), or an SP_<data> array per epoch
RESULTS_FORMATS: tuple[str, ...] = ("raster", "epochs")

# The per-epoch arrays (one row per data array analysed), as Stats' ST_ arrays
SP_ROW_ARRAYS: tuple[str, ...] = (
    "SP_count", "SP_rate", "SP_first", "SP_isi", "SP_epoch_num", "SP_data_names")
# Arrays a Spike subfolder holds that aren't an epoch's spike times
_SP_RESERVED: frozenset[str] = frozenset(
    {"SP_RX", "SP_RY", "SP_PST", "SP_ISI", "SP_epoch_names", *SP_ROW_ARRAYS})


def _epoch_array_name(name: str) -> str:
    """The ``"epochs"`` format's array of data *name*'s spike times:
    ``SP_{name}``, or ``SP_{name}_times`` if that's a per-epoch array's
    name (e.g. data named "count")."""
    array_name = "SP_" + name
    return array_name + "_times" if array_name in _SP_RESERVED else array_name


def _rate_units(xunits: str | None) -> tuple[float, str | None]:
    """(factor, units) of a rate of spikes per *xunits*: Hz for s or ms."""
    if xunits == "s":
        return 1.0, "Hz"
    if xunits == "ms":
        return 1000.0, "Hz"
    return 1.0, ("1/%s" % xunits if xunits else None)


class NMToolSpikeConfig(NMToolConfig):
    """Configuration for NMToolSpike.

    Parameters:
        ylevel: Y-axis detection threshold. Default 0.0.
        func_name: Crossing direction — ``"level+"`` (rising, default),
            ``"level-"`` (falling), or ``"level"`` (both).
        xbgn: X-axis window start for detection. Default ``-inf`` (no lower
            bound). If *xbgn* > *xend*, a backwards search is performed.
        xend: X-axis window end for detection. Default ``+inf`` (no upper
            bound).
        ignore_nans: If True (default), detect crossings across NaN gaps
            via linear interpolation.
        results_to_history: If True, print spike counts to the history log
            after each run. Default False.
        results_to_cache: If True, save spike times dict to
            ``folder.toolresults`` after each run. Default True.
        results_to_numpy: If True, write ``SP_`` NMData arrays to a new
            Spike subfolder after each run. Default True.
        results_format: How spike times are saved: ``"raster"`` (default;
            ``SP_RX`` and ``SP_RY``) or ``"epochs"`` (an ``SP_{data}`` array
            per epoch).
        results_all_epochs: If True, the row arrays of a data series run
            have one row per epoch of the series (NaN where an epoch wasn't
            analysed), as Stats' option (#529). Defaults to False: one row
            per analysed epoch.
        waveforms_to: Where Waveforms… saves a run's waveforms (#654):
            ``"subfolder"`` (default), the run's subfolder, with it; or
            ``"folder"`` (#617), as a data series of the folder,
            run-numbered (SPK1_...), to analyse with its data.
        auto_detect: Spike1's Edit mode (#602): a trace with no spikes saved
            shows its threshold crossings (unsaved, for Save) as it's
            plotted. Default False.
        auto_advance: Spike1's Edit mode: step to the next trace after
            Save. Default False.
        confirm_clear: Spike1's Edit mode: ask before Clear. Default True.
    """

    _TOML_TYPE = "spike_config"
    _schema = {
        "ylevel":             {"type": float, "default": 0.0},
        "func_name":          {"type": str,   "default": "level+",
                               "choices": ["level", "level+", "level-"]},
        "xbgn":                 {"type": float, "default": -math.inf},
        "xend":                 {"type": float, "default":  math.inf},
        "ignore_nans":        {"type": bool,  "default": True},
        "overwrite":          {"type": bool,  "default": False},
        "results_to_history": {"type": bool,  "default": False},
        "results_to_cache":   {"type": bool,  "default": True},
        "results_to_numpy":   {"type": bool,  "default": True},
        "results_format":     {"type": str,   "default": "raster",
                               "choices": list(RESULTS_FORMATS)},
        "results_all_epochs": {"type": bool,  "default": False},
        "waveforms_to":       {"type": str,   "default": "subfolder",
                               "choices": list(WAVEFORMS_TO)},  # #654
        # Spike1's Edit mode (#602), as Fit1's
        "auto_detect":        {"type": bool,  "default": False},
        "auto_advance":       {"type": bool,  "default": False},
        "confirm_clear":      {"type": bool,  "default": True},
    }


class NMToolSpike(NMTool):
    """Spike detection tool using threshold crossings.

    Detects action potentials (or other threshold-crossing events) in
    NMData arrays via :func:`~pyneuromatic.core.nm_math.find_level_crossings`.
    After each run, the results are written to a new Spike subfolder
    (:meth:`_write_results_to_numpy`, #526): the spike times as a raster
    (``SP_RX``, ``SP_RY``) or as an array per epoch, and a row per epoch of
    measures (``SP_count``, ``SP_rate``, ``SP_first``, ``SP_isi``), as
    Stats' ST_ arrays.

    After detection, call :meth:`pst` or :meth:`isi` to compute histograms
    from the most recent run's spike times, or from a subfolder's.

    Attributes:
        ylevel: Y-axis detection threshold. Default 0.0.
        func_name: Crossing direction — ``"level+"`` (rising, default),
            ``"level-"`` (falling), or ``"level"`` (both).
        xbgn: X-axis window start. Default ``-inf`` (no lower bound).
        xend: X-axis window end. Default ``+inf`` (no upper bound).
        ignore_nans: If True (default), detect crossings across NaN gaps
            via linear interpolation.
        results_to_history: If True, print spike counts to the history log
            after each run. Default False.
        results_to_cache: If True, save spike times dict to
            ``folder.toolresults`` after each run. Default True.
        results_to_numpy: If True, write ``SP_`` NMData arrays to a new
            Spike subfolder after each run. Default True.
        results_format: ``"raster"`` (default) or ``"epochs"``.
        results_all_epochs: If True, the row arrays of a data series run
            have one row per epoch of the series (NaN where not analysed).
    """

    TOOLFOLDER_PREFIX = "Spike_"  # its results subfolders

    def __init__(self) -> None:
        super().__init__(name="spike")
        self._config = NMToolSpikeConfig()

        # Initialize output flags from config defaults
        self._ignore_nans = self._config.ignore_nans
        self._overwrite = self._config.overwrite
        self._results_to_history = self._config.results_to_history
        self._results_to_cache = self._config.results_to_cache
        self._results_to_numpy = self._config.results_to_numpy
        self.__results_format: str = self._config.results_format
        self._results_all_epochs: bool = self._config.results_all_epochs
        self.__waveforms_to: str = self._config.waveforms_to  # #654
        self.__auto_detect: bool = self._config.auto_detect
        self.__auto_advance: bool = self._config.auto_advance
        self.__confirm_clear: bool = self._config.confirm_clear
        self._manual = False  # new_results: rows written, nothing detected (#602)

        self._xbgn = self._config.xbgn
        self._xend = self._config.xend

        self.__ylevel: float = 0.0
        self._ylevel_given = False  # set by a script, typed or suggested (#623)
        self.__func_name: str = "level+"

        # Internal run state — reset by run_init()
        self._spike_times: list[np.ndarray] = []
        self._epoch_names: list[str] = []
        self._epoch_numbers: list[int | None] = []  # in its data series
        self._positions: list[int | None] = []  # in its series' epochs (E0 is 0)
        self._run_epoch_numbers: list[int] | None = None  # the series' epochs
        self._durations: list[float] = []  # the x range searched
        self._detected_xunits: str | None = None
        self._toolfolder: NMToolFolder | None = None
        self._transforms: list[str] = []  # channel filters/transforms used

    # ------------------------------------------------------------------
    # Properties

    @property
    def toolfolder(self) -> NMToolFolder | None:
        """The Spike subfolder the most recent run wrote, if any."""
        return self._toolfolder

    @property
    def ylevel(self) -> float:
        """Y-axis detection threshold."""
        return self.__ylevel

    @ylevel.setter
    def ylevel(self, value: float) -> None:
        self._ylevel_set(value)

    @nmch.records_command
    def _ylevel_set(self, value: float, quiet: bool = nmc.QUIET) -> None:
        """Set ylevel.

        Args:
            value: Threshold y-value (float, bool rejected).
            quiet: If True, suppress history log output.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(nmu.type_error_str(value, "ylevel", "float"))
        self.__ylevel = float(value)
        self._ylevel_given = True
        nmch.add_nm_command("%s.ylevel = %r" % (self._name, self.__ylevel))

    @property
    def ylevel_given(self) -> bool:
        """A threshold has been set (by a script, typed or suggested), not
        the default 0 (#623): Spike1 suggests one from the trace if not."""
        return self._ylevel_given

    # How far from the baseline a suggested threshold is at least: this many
    # times the noise (the median absolute deviation / 0.6745)
    SUGGEST_NOISE_FACTOR = 5.0

    def suggest_ylevel(self, data: NMData, func_name: str | None = None,
                       xbgn: float | None = None,
                       xend: float | None = None) -> float | None:
        """A threshold for *data*'s spikes (#623), not set: whichever is
        further from the baseline (the median), halfway to the peak or
        baseline + 5 × noise (noise: the median absolute deviation / 0.6745);
        below the baseline toward the trough for a falling crossing (for
        "level", either: the side reaching further). Within *xbgn* to *xend*
        (default: the tool's), rounded to 3 significant figures of its
        distance from the baseline. None if *data* is flat (or has no
        values)."""
        func_name = self.__func_name if func_name is None else func_name
        if func_name not in _VALID_FUNC_NAMES:
            raise ValueError("func_name: %r" % func_name)
        y = getattr(data, "nparray", None)
        if y is None or not isinstance(y, np.ndarray) or y.size == 0:
            return None
        y = np.asarray(y, dtype=float)
        lo = self._xbgn if xbgn is None else xbgn
        hi = self._xend if xend is None else xend
        if lo > -math.inf or hi < math.inf:
            if data.xarray is not None:
                x = np.asarray(data.xarray, dtype=float)[:y.size]
            else:
                x = data.xscale.start + data.xscale.delta * np.arange(y.size)
            y = y[:x.size][(x >= min(lo, hi)) & (x <= max(lo, hi))]
        y = y[np.isfinite(y)]
        if y.size == 0:
            return None
        baseline = float(np.median(y))
        noise = float(np.median(np.abs(y - baseline))) / 0.6745
        above, below = float(y.max()) - baseline, baseline - float(y.min())
        if func_name == "level":
            func_name = "level+" if above >= below else "level-"
        reach = above if func_name == "level+" else below
        distance = max(reach / 2, self.SUGGEST_NOISE_FACTOR * noise)
        if not distance > 0:
            return None  # flat: no spikes nor noise
        level = baseline + distance if func_name == "level+" else baseline - distance
        digits = 2 - int(math.floor(math.log10(distance)))
        return float(round(level, digits))

    @property
    def func_name(self) -> str:
        """Crossing direction: ``'level+'``, ``'level-'``, or ``'level'``."""
        return self.__func_name

    @func_name.setter
    def func_name(self, value: str) -> None:
        self._func_name_set(value)

    @nmch.records_command
    def _func_name_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        """Set func_name.

        Args:
            value: One of ``'level'``, ``'level+'``, ``'level-'``.
            quiet: If True, suppress history log output.
        """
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
    def waveforms_to(self) -> str:
        """Where Waveforms… saves a run's waveforms (#654): "subfolder" (the
        run's) or "folder"."""
        return self.__waveforms_to

    @waveforms_to.setter
    def waveforms_to(self, value: str) -> None:
        self._waveforms_to_set(value)

    @nmch.records_command
    def _waveforms_to_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "waveforms_to", "string"))
        if value not in WAVEFORMS_TO:
            raise ValueError("waveforms_to: %r; one of %s" % (value, ", ".join(WAVEFORMS_TO)))
        self.__waveforms_to = value
        nmch.add_nm_command("%s.waveforms_to = %r" % (self._name, value))

    @property
    def results_format(self) -> str:
        """How spike times are saved (#526): ``"raster"`` (``SP_RX``, the
        times, and ``SP_RY``, each spike's epoch) or ``"epochs"`` (an
        ``SP_{data}`` array of times per epoch)."""
        return self.__results_format

    @results_format.setter
    def results_format(self, value: str) -> None:
        self._results_format_set(value)

    @nmch.records_command
    def _results_format_set(self, value: str, quiet: bool = nmc.QUIET) -> None:
        if not isinstance(value, str):
            raise TypeError(nmu.type_error_str(value, "results_format", "string"))
        if value not in RESULTS_FORMATS:
            raise ValueError("results_format must be one of %s, got %r"
                             % (list(RESULTS_FORMATS), value))
        self.__results_format = value
        nmch.add_nm_command("%s.results_format = %r" % (self._name, value))

    @property
    def results_all_epochs(self) -> bool:
        """If True, the row arrays (SP_count, SP_rate, SP_first, SP_isi,
        SP_epoch_num, SP_data_names) of a data series run have one row per
        epoch of the series, NaN (and "") where an epoch wasn't analysed, so
        they line up with the series and its ST_ arrays (#529)."""
        return self._results_all_epochs

    @results_all_epochs.setter
    @nmch.records_command
    def results_all_epochs(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "results_all_epochs", "boolean"))
        self._results_all_epochs = value
        nmch.add_nm_command("%s.results_all_epochs = %r" % (self._name, value))

    @property
    def auto_detect(self) -> bool:
        """Spike1's Edit mode (#602): a trace with no spikes saved shows its
        crossings, unsaved, as it's plotted."""
        return self.__auto_detect

    @auto_detect.setter
    def auto_detect(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "auto_detect", "bool"))
        self.__auto_detect = value

    @property
    def auto_advance(self) -> bool:
        """Spike1's Edit mode (#602): step to the next trace after Save."""
        return self.__auto_advance

    @auto_advance.setter
    def auto_advance(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "auto_advance", "bool"))
        self.__auto_advance = value

    @property
    def confirm_clear(self) -> bool:
        """Spike1's Edit mode (#602): ask before Clear."""
        return self.__confirm_clear

    @confirm_clear.setter
    def confirm_clear(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "confirm_clear", "bool"))
        self.__confirm_clear = value

    # ------------------------------------------------------------------
    # Lifecycle

    def run_init(self) -> bool:
        """Reset internal state before the run loop."""
        self._spike_times = []
        self._epoch_names = []
        self._epoch_numbers = []
        self._positions = []
        self._run_epoch_numbers = None
        self._durations = []
        self._source_data: list[NMData] = []
        self._detected_xunits = None
        self._toolfolder = None
        self._transforms = []
        return True

    def run(self) -> bool:
        """Detect threshold crossings in the current NMData array.

        Appends the detected spike times (interpolated x-values), the data
        name, its epoch number (in a data series) and the x range searched
        to the internal lists.  Silently skips arrays with no numpy data
        (``nparray`` is None).

        Spikes are detected in the data as plotted: with its channel's
        filters and transforms (a copy), as Stats measures (#528).

        Returns:
            True on success.
        """
        self._last_added = False  # for discard_last
        source = self.data
        if not isinstance(source, NMData):
            raise RuntimeError("no data selected")
        if source.nparray is None:
            return True
        data = self.transformed_data()
        if data is not source and self.channel is not None:
            steps = self.channel.transform_str()
            if steps not in self._transforms:
                self._transforms.append(steps)
        if self._detected_xunits is None:
            self._detected_xunits = data.xscale.units
        if self._manual:  # new_results (#602): a row, no spikes yet
            x_times = []
        else:
            _indexes, x_times = find_level_crossings_nmdata(
                data, self.__ylevel,
                func_name=self.__func_name,
                xbgn=self._xbgn,
                xend=self._xend,
                ignore_nans=self._ignore_nans,
            )
        self._spike_times.append(np.asarray(x_times, dtype=float))
        self._epoch_names.append(source.name)
        epoch = self.epoch if self.dataseries is not None else None
        self._epoch_numbers.append(epoch.number if epoch is not None else None)
        self._positions.append(self._epoch_position())
        self._durations.append(self._searched(data))
        self._source_data.append(source)
        self._last_added = True
        return True

    def discard_last(self) -> None:
        """Drop the spikes of the data array :meth:`run` just analysed (an
        epoch omitted from the run, #472)."""
        if not getattr(self, "_last_added", False):
            return  # it had no data
        self._last_added = False
        for values in (self._spike_times, self._epoch_names, self._epoch_numbers,
                       self._positions, self._durations, self._source_data):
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

    def _all_epoch_rows(self) -> list[int | None] | None:
        """With results_all_epochs, each row's position among the series'
        epochs, if every row has its own; else None (a row per analysed
        epoch)."""
        positions = self._positions
        if (not self._results_all_epochs or not self._run_epoch_numbers
                or len(positions) != len(self._epoch_names)
                or any(p is None for p in positions)
                or len(set(positions)) != len(positions)):
            return None
        return positions

    def _searched(self, data: NMData, xbgn: float | None = None,
                  xend: float | None = None) -> float:
        """The length of *data*'s x range searched: its x range within xbgn
        to xend (NaN if unknown). Its x range is its points × sample
        interval: from its first point's x to one interval past its last
        (Igor's leftx to rightx), so e.g. 100 points at 1 ms are 100 ms;
        with an x array, the last interval is its last two points'."""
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
            return math.nan  # one x value: no interval
        lo, hi = sorted((float(first), float(last)))
        hi += interval
        bgn, end = sorted((self._xbgn if xbgn is None else xbgn,
                           self._xend if xend is None else xend))
        return max(min(hi, end) - max(lo, bgn), 0.0)

    def run_finish(self) -> bool:
        """Persist results via the enabled output sinks.

        Dispatches to :meth:`_results_to_history`, :meth:`_results_to_cache`,
        and/or :meth:`_results_to_numpy` based on the ``results_to_*`` flags.

        Returns:
            True on success.
        """
        if not self._epoch_names:
            return True
        if self._manual:  # new_results (#602): its subfolder only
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

    def _add_note(self, data: NMData, text: str) -> None:
        """Append a note to *data*.notes if available."""
        notes = getattr(data, "notes", None)
        if notes is not None:
            notes.add(text, readonly=True)  # a record of what was done (#505)

    def _row_numbers(self) -> list[int]:
        """Each row's epoch number (SP_epoch_num, SP_RY): its epoch's in the
        data series, or the row's index when not all rows have one (or two
        rows share one, e.g. two channels)."""
        numbers = self._epoch_numbers
        if (numbers and all(n is not None for n in numbers)
                and len(set(numbers)) == len(numbers)):
            return [int(n) for n in numbers]
        return list(range(len(self._epoch_names)))

    def _row_measures(self) -> dict[str, np.ndarray]:
        """Each row's measures: spike count, rate, first spike time, mean ISI."""
        factor, _units = _rate_units(self._detected_xunits)
        count, rate, first, isi = [], [], [], []
        for times, duration in zip(self._spike_times, self._durations):
            n = len(times)
            count.append(n)
            rate.append(n / duration * factor
                        if math.isfinite(duration) and duration > 0 else math.nan)
            first.append(float(np.min(times)) if n else math.nan)
            isi.append(float(np.mean(np.diff(np.sort(times)))) if n > 1 else math.nan)
        return {"SP_count": np.array(count, dtype=float),
                "SP_rate": np.array(rate, dtype=float),
                "SP_first": np.array(first, dtype=float),
                "SP_isi": np.array(isi, dtype=float)}

    def _run_note(self) -> str:
        """How the run was made, for its results folder, e.g. "NMSpike:
        Record, channel A, epochs all (n=3); level+ 0, x -inf to inf;
        format raster"."""
        parts = ["NMSpike: " + self._run_scope(len(self._epoch_names)),
                 "%s %g, x %g to %g" % (self.__func_name, self.__ylevel,
                                        self._xbgn, self._xend),
                 "format %s" % self.__results_format]
        if self._manual:  # new_results (#602): marked by hand
            parts.append("manual")
        if self._transforms:
            parts.append("channel transform: %s" % "; ".join(self._transforms))
        return "; ".join(parts)

    def _write_results_to_numpy(self) -> NMToolFolder | None:
        """Write SP_ NMData arrays to a new Spike subfolder (#526).

        Creates a subfolder named ``Spike_{dataseries}_{channel}_{epochs}_N``
        under the current folder's toolfolder, notes how the run was made
        (one note, on the subfolder), then writes:

        * The spike times. Format ``"raster"`` (default): ``SP_RX``, every
          spike's time, and ``SP_RY``, its epoch number (as
          ``SP_epoch_num``), for a raster plot. Format ``"epochs"``: an
          ``SP_{data}`` array of times per epoch.
        * A row per data array analysed, as Stats' ST_ arrays:
          ``SP_count`` (spikes), ``SP_rate`` (spikes / x range searched, the
          data's points × sample interval within xbgn to xend; Hz
          for s or ms), ``SP_first`` (the first spike's time), ``SP_isi``
          (the mean interspike interval), ``SP_epoch_num`` and
          ``SP_data_names``.

        Returns:
            The newly created NMToolFolder, or None if no folder is set.
        """
        if not isinstance(self.folder, NMFolder):
            return None
        self._toolfolder = self._make_toolfolder(
            self.TOOLFOLDER_PREFIX.rstrip("_"), overwrite=self._overwrite)
        f = self._toolfolder
        f.notes.add(self._run_note(), readonly=True)  # how the results were made
        xunits = self._detected_xunits
        numbers = self._row_numbers()
        if self.__results_format == "raster":
            rx = (np.concatenate(self._spike_times) if self._spike_times
                  else np.array([], dtype=float))
            ry = np.concatenate([np.full(len(t), n, dtype=float)
                                 for t, n in zip(self._spike_times, numbers)])
            f.data.new("SP_RX", nparray=rx, yscale={"label": "Time", "units": xunits})
            f.data.new("SP_RY", nparray=ry, yscale={"label": "Epoch"})
        else:
            for name, times in zip(self._epoch_names, self._spike_times):
                f.data.new(_epoch_array_name(name), nparray=times,
                           yscale={"label": "Time", "units": xunits})
        _factor, rate_units = _rate_units(xunits)
        yscales = {"SP_count": {"label": "Spikes"},
                   "SP_rate": {"label": "Rate", "units": rate_units},
                   "SP_first": {"label": "First spike", "units": xunits},
                   "SP_isi": {"label": "Mean ISI", "units": xunits}}
        measures = self._row_measures()
        names = list(self._epoch_names)
        positions = self._all_epoch_rows()
        if positions is not None:  # a row per epoch of the series (#529)
            n = len(self._run_epoch_numbers)
            for key, values in measures.items():
                padded = np.full(n, np.nan)
                padded[positions] = values
                measures[key] = padded
            padded_names = [""] * n
            for position, name in zip(positions, names):
                padded_names[position] = name
            names, numbers = padded_names, list(self._run_epoch_numbers)
        for name, values in measures.items():
            f.data.new(name, nparray=values, yscale=yscales[name])
        f.data.new("SP_epoch_num", nparray=np.array(numbers, dtype=int))
        f.data.new("SP_data_names", nparray=np.array(names, dtype=object))
        return f

    def _write_results_to_cache(self) -> None:
        """Save spike times dict to folder.toolresults."""
        if not isinstance(self.folder, NMFolder):
            return
        results = {
            name: times
            for name, times in zip(self._epoch_names, self._spike_times)
        }
        self.folder.toolresults_save("spike", results)

    def _write_results_to_history(self) -> None:
        """Print spike counts to the history log."""
        for name, times in zip(self._epoch_names, self._spike_times):
            nmh.history("spike: %s: %d spike(s)" % (name, len(times)))

    # ------------------------------------------------------------------
    # Convenience methods (called after run_all)

    @staticmethod
    def _values(toolfolder: NMToolFolder, name: str) -> np.ndarray | None:
        d = toolfolder.data.get(name)
        return d.nparray if d is not None and d.nparray is not None else None

    def _spike_times_from_toolfolder(
        self, toolfolder: NMToolFolder
    ) -> tuple[list[np.ndarray], list[str], str | None]:
        """Reconstruct spike times from the SP_ arrays stored in *toolfolder*.

        Reads, in turn (#526):

        * the raster, ``SP_RX`` / ``SP_RY``: each row's times are the spikes
          whose ``SP_RY`` is its ``SP_epoch_num``; rows named by
          ``SP_data_names``;
        * an ``SP_{data}`` array per name in ``SP_data_names`` (format
          ``"epochs"``), or in ``SP_epoch_names`` (saved before #526);
        * failing those, every other ``SP_*`` array, in order.

        Returns:
            ``(spike_times, epoch_names, detected_xunits)``
        """
        names_arr = self._values(toolfolder, "SP_data_names")
        rx_d, ry = toolfolder.data.get("SP_RX"), self._values(toolfolder, "SP_RY")
        if rx_d is not None and rx_d.nparray is not None and ry is not None:
            rx = rx_d.nparray
            numbers = self._values(toolfolder, "SP_epoch_num")
            if numbers is None:
                numbers = np.unique(ry)
            names = ([str(n) for n in names_arr] if names_arr is not None
                     and len(names_arr) == len(numbers)
                     else ["E%d" % int(n) for n in numbers])
            rows = [(name, n) for name, n in zip(names, numbers) if name]  # analysed
            spike_times = [rx[ry == n] for _name, n in rows]
            return spike_times, [name for name, _n in rows], rx_d.yscale.units
        if names_arr is None:
            names_arr = self._values(toolfolder, "SP_epoch_names")  # before #526
            array_name = lambda name: "SP_" + name  # noqa: E731
        else:
            array_name = _epoch_array_name
        if names_arr is not None:
            epoch_names = [str(n) for n in names_arr if str(n)]  # analysed (#529)
            spike_times: list[np.ndarray] = []
            detected_xunits: str | None = None
            for en in epoch_names:
                d = toolfolder.data.get(array_name(en))
                arr = d.nparray if d is not None else None
                spike_times.append(arr if arr is not None else np.array([]))
                if detected_xunits is None and d is not None:
                    detected_xunits = d.yscale.units
            return spike_times, epoch_names, detected_xunits
        # Fallback: scan by name (saved without SP_data_names or SP_epoch_names)
        spike_times = []
        epoch_names = []
        detected_xunits = None
        for d in toolfolder.data.values():
            if not isinstance(d, NMData):
                continue
            name = d.name
            if not name.startswith("SP_"):
                continue
            if any(name == p or name.startswith(p + "_") for p in _SP_RESERVED):
                continue
            arr = d.nparray
            spike_times.append(arr if arr is not None else np.array([]))
            epoch_names.append(name[3:])
            if detected_xunits is None:
                detected_xunits = d.yscale.units
        return spike_times, epoch_names, detected_xunits

    def raster(
        self,
        xbgn: float | None = None,
        xend: float | None = None,
        toolfolder: NMToolFolder | None = None,
    ) -> tuple[list[np.ndarray], list[str]]:
        """Return spike times and epoch labels ready for raster plotting.

        By default returns the internal spike times collected during the most
        recent :meth:`run_all` call.  Pass *toolfolder* to reconstruct from
        the ``SP_`` NMData arrays saved in a previous run's subfolder instead.

        Example::

            times_list, labels = tool.raster()
            for i, (times, label) in enumerate(zip(times_list, labels)):
                ax.scatter(times, np.full_like(times, i), marker="|")
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)

        Args:
            xbgn: Lower bound for filtering spike times. Default None (no lower
                bound).
            xend: Upper bound for filtering spike times. Default None (no upper
                bound).
            toolfolder: Optional Spike toolfolder from a previous run.  When
                provided, spike times are read from its ``SP_*`` arrays rather
                than from in-memory state.

        Returns:
            ``(spike_times, epoch_names)`` where *spike_times* is a list of
            numpy arrays (one per epoch, possibly empty) and *epoch_names*
            is the corresponding list of data array names.

        Raises:
            RuntimeError: If called before :meth:`run_all` (no toolfolder)
                or if the toolfolder contains no ``SP_`` arrays.
        """
        if toolfolder is not None:
            spike_times, epoch_names, _ = self._spike_times_from_toolfolder(toolfolder)
            if not epoch_names:
                raise RuntimeError(
                    "NMToolSpike.raster: no SP_ arrays found in toolfolder"
                )
        else:
            if not self._epoch_names:
                raise RuntimeError(
                    "NMToolSpike.raster: no spike data — run detection first"
                )
            spike_times = list(self._spike_times)
            epoch_names = list(self._epoch_names)
        if xbgn is not None or xend is not None:
            lo = float(xbgn) if xbgn is not None else -math.inf
            hi = float(xend) if xend is not None else math.inf
            spike_times = [t[(t >= lo) & (t <= hi)] for t in spike_times]
        return spike_times, list(epoch_names)

    def raster_arrays(self, toolfolder: NMToolFolder) -> tuple[np.ndarray, np.ndarray]:
        """A results subfolder's raster: every spike's time (x) and its
        epoch number (y), in either format (#529): ``SP_RX`` / ``SP_RY``,
        or each epoch's ``SP_{data}`` array at its ``SP_epoch_num``.

        Raises:
            RuntimeError: If the subfolder has no spike times.
        """
        rx, ry = self._values(toolfolder, "SP_RX"), self._values(toolfolder, "SP_RY")
        if rx is not None and ry is not None:
            return np.asarray(rx, dtype=float), np.asarray(ry, dtype=float)
        names = self._values(toolfolder, "SP_data_names")
        numbers = self._values(toolfolder, "SP_epoch_num")
        if names is None or numbers is None or len(names) != len(numbers):
            raise RuntimeError("NMToolSpike.raster_arrays: no spike times in %s"
                               % toolfolder.name)
        xs, ys = [], []
        for name, number in zip(names, numbers):
            times = self._values(toolfolder, _epoch_array_name(str(name))) if name else None
            if times is not None:
                xs.append(np.asarray(times, dtype=float))
                ys.append(np.full(len(times), float(number)))
        if not xs:
            return np.array([], dtype=float), np.array([], dtype=float)
        return np.concatenate(xs), np.concatenate(ys)

    def _result_array_name(
        self, prefix: str, folder: NMToolFolder, overwrite: bool
    ) -> str:
        """The name of a PST / ISI histogram, e.g. ``H_SP_PST`` (#526).

        With *overwrite* True returns *prefix* (replacing an earlier one).
        With *overwrite* False, the first unused of *prefix*, ``{prefix}_1``,
        ``{prefix}_2``, … in *folder*.
        """
        if overwrite or prefix not in folder.data:
            return prefix
        i = 1
        while ("%s_%d" % (prefix, i)) in folder.data:
            i += 1
        return "%s_%d" % (prefix, i)

    def intervals(
        self,
        xbgn: float | None = None,
        xend: float | None = None,
        toolfolder: NMToolFolder | None = None,
    ) -> tuple[list[np.ndarray], list[str]]:
        """Return per-epoch interspike intervals ready for analysis or plotting.

        For each epoch computes ``numpy.diff`` of the (optionally filtered)
        spike times.  Epochs with fewer than two spikes produce an empty array.

        By default reads from the most recent :meth:`run_all` call.  Pass
        *toolfolder* to reconstruct from a previous run's ``SP_*`` arrays.

        Example::

            ivs, labels = tool.intervals()
            for ivs_epoch, label in zip(ivs, labels):
                print(label, ivs_epoch.mean())

        Args:
            xbgn: Lower bound for filtering spike times before computing
                intervals. Default None (no lower bound).
            xend: Upper bound for filtering spike times before computing
                intervals. Default None (no upper bound).
            toolfolder: Optional Spike toolfolder from a previous run.  When
                provided, spike times are read from its ``SP_*`` arrays.

        Returns:
            ``(interval_arrays, epoch_names)`` where *interval_arrays* is a
            list of numpy arrays (one per epoch, possibly empty) and
            *epoch_names* is the corresponding list of data array names.

        Raises:
            RuntimeError: If called before :meth:`run_all` (no toolfolder)
                or if the toolfolder contains no ``SP_`` arrays.
        """
        if toolfolder is not None:
            spike_times, epoch_names, _ = self._spike_times_from_toolfolder(toolfolder)
            if not epoch_names:
                raise RuntimeError(
                    "NMToolSpike.intervals: no SP_ arrays found in toolfolder"
                )
        else:
            if not self._spike_times:
                raise RuntimeError(
                    "NMToolSpike.intervals: no spike data — run detection first"
                )
            spike_times = list(self._spike_times)
            epoch_names = list(self._epoch_names)
        if xbgn is not None or xend is not None:
            lo = float(xbgn) if xbgn is not None else -math.inf
            hi = float(xend) if xend is not None else math.inf
            spike_times = [t[(t >= lo) & (t <= hi)] for t in spike_times]
        return [np.diff(t) for t in spike_times], list(epoch_names)

    @_records_analysis
    def extract_spike_waveforms(
        self,
        pre: float,
        post: float,
        xbgn: float | None = None,
        xend: float | None = None,
        clip_to_next_spike: bool = False,
        edge: str = "skip",
        align: str = "zero",
        spikes: tuple[int, int | None] | None = None,
        group_by_epoch: bool = False,
        prefix: str | None = None,
        toolfolder: NMToolFolder | None = None,
    ) -> list[NMData]:
        """Extract fixed-width waveform snippets around each detected spike.

        For each spike detected during the most recent :meth:`run_all` call,
        extracts a ``[−pre, +post]`` window of samples from the source epoch
        array and writes the snippet as a new NMData array (``SPK_{ch}{n}``)
        in the folder, as data series ``SPK_`` (#617). The run's Spike
        subfolder's note names the prefix ("Waveforms: SPK_"); extracting
        again for it replaces its waveforms. Nothing is changed if no
        spike's window fits its recording.

        Pass *toolfolder* to instead reconstruct spike times from a previous
        run's ``SP_*`` arrays.  Source recordings are looked up by epoch name
        from the subfolder's folder; epochs whose source array cannot be found
        are silently skipped.

        Args:
            pre:               Time before spike in source x-units. Must be > 0.
            post:              Time after spike in source x-units. Must be > 0.
            xbgn:                Lower bound for filtering spike times before
                extracting waveforms. Default None (no lower bound). Spikes
                with times < *xbgn* are skipped.
            xend:                Upper bound for filtering spike times before
                extracting waveforms. Default None (no upper bound). Spikes
                with times > *xend* are skipped.
            clip_to_next_spike: If True, samples in the post window that fall
                beyond the next spike time are replaced with ``NaN``, so the
                snippet does not contain data from the next spike's waveform.
                All snippets remain the same length (``pre + post`` samples).
                The last spike in each epoch is never clipped.
            edge:              How to handle spikes whose window extends
                beyond the recording edge (case-insensitive):

                * ``"skip"`` (default) — omit the spike; no array is written.
                * ``"pad"``  — write a full-length snippet, filling
                  out-of-bounds samples with ``NaN``.

            align:             X-axis alignment of output snippets
                (case-insensitive):

                * ``"zero"`` (default) — x starts at 0 (runs 0 to
                  ``pre + post``).
                * ``"spike"`` — x=0 at the threshold crossing (runs
                  ``−pre`` to ``+post``).
                * ``"source"`` — x values preserved from the source
                  recording; no shift is applied.

            spikes:            Which spikes, as ``(first, last)``: the spikes
                numbered 0, 1, 2, ... in order over all epochs (those within
                *xbgn* to *xend*), both ends included; *last* None for to the
                end (#530). E.g. ``(0, 99)``: the first 100 spikes. Default
                None: every spike.
            group_by_epoch:    If True, each waveform's epoch of the SPK_ data
                series goes in the Group of the epoch its spike was found in:
                E0's spikes in G0, E5's in G5... (#530). Default False.
            prefix:            The waveforms' data series (#617), e.g. "SPK_".
                Default None: the subfolder's own if it has waveforms, else
                "SPK_" with Overwrite on (replacing its waveforms) or the next
                free one with it off ("SPK_", "SPK1_", "SPK2_"...). The
                command records the prefix used.
            toolfolder:        Optional Spike toolfolder from a previous run.
                When provided, spike times are read from its ``SP_*`` arrays
                and source recordings are looked up from its folder by epoch
                name.

        Returns:
            List of newly created NMData arrays, one per non-skipped spike
            across all processed epochs.

        Note:
            When the source array has a non-uniform xarray (e.g. a recording
            with two different sample rates), the number of samples extracted
            is determined by ``numpy.median(numpy.diff(xarray))`` — a
            pragmatic single-pass estimate of the typical sample interval.
            This means the actual duration covered by *pre* and *post* may
            differ from requested for spikes in regions whose local sample
            rate differs from the median.  The output xarray is always a
            direct slice of the source (nonuniform spacing is preserved);
            only the sample count is affected.

        Raises:
            RuntimeError: If called before :meth:`run_all` (no toolfolder)
                or if the toolfolder contains no ``SP_`` arrays.
            ValueError:   If *pre* or *post* <= 0, or *edge* is not
                          ``"skip"`` or ``"pad"``.
            ValueError:   If *align* is not ``"zero"``, ``"spike"``, or
                          ``"source"``.
            TypeError:    If *pre*, *post*, or *clip_to_next_spike* have
                          wrong types.
            ValueError:   If *spikes* isn't ``(first, last)`` with
                          0 <= first <= last (or last None).
            ValueError:   If *prefix* isn't a data series prefix (e.g.
                          "SPK_"), holds arrays Spike didn't make, or (with
                          Overwrite off) another subfolder's waveforms.
        """
        _VALID_EDGES = ("skip", "pad")
        edge = edge.lower()
        if edge not in _VALID_EDGES:
            raise ValueError(
                "edge must be one of %s, got %r" % (list(_VALID_EDGES), edge)
            )
        if isinstance(pre, bool) or not isinstance(pre, (int, float)):
            raise TypeError(nmu.type_error_str(pre, "pre", "float"))
        if pre <= 0:
            raise ValueError("pre must be > 0, got %g" % pre)
        if isinstance(post, bool) or not isinstance(post, (int, float)):
            raise TypeError(nmu.type_error_str(post, "post", "float"))
        if post <= 0:
            raise ValueError("post must be > 0, got %g" % post)
        if not isinstance(clip_to_next_spike, bool):
            raise TypeError(
                nmu.type_error_str(clip_to_next_spike, "clip_to_next_spike", "boolean")
            )
        first_spike, last_spike = self._spike_range(spikes)
        if not isinstance(group_by_epoch, bool):
            raise TypeError(nmu.type_error_str(group_by_epoch, "group_by_epoch", "boolean"))
        _VALID_ALIGNS = ("zero", "spike", "source")
        if not isinstance(align, str):
            raise TypeError(nmu.type_error_str(align, "align", "str"))
        align = align.lower()
        if align not in _VALID_ALIGNS:
            raise ValueError(
                "align must be one of %s, got %r" % (list(_VALID_ALIGNS), align)
            )
        if toolfolder is not None:
            spike_times_list, epoch_names_list, _ = self._spike_times_from_toolfolder(toolfolder)
            if not epoch_names_list:
                raise RuntimeError(
                    "NMToolSpike.extract_spike_waveforms: no SP_ arrays found in toolfolder"
                )
            # The recordings are in the subfolder's own folder (#530), else
            # the tool's
            folder = toolfolder._parent
            if not isinstance(folder, NMFolder):
                folder = self.folder
            source_data_list: list[NMData | None] = []
            for en in epoch_names_list:
                src = (
                    folder.data.get(en)
                    if isinstance(folder, NMFolder)
                    else None
                )
                source_data_list.append(src)
            out_folder: NMToolFolder | None = toolfolder
        else:
            if not self._epoch_names:
                raise RuntimeError(
                    "NMToolSpike.extract_spike_waveforms: no spike data — run detection first"
                )
            spike_times_list = self._spike_times
            epoch_names_list = self._epoch_names
            source_data_list = self._source_data
            out_folder = self._toolfolder  # the run's subfolder, as pst() and isi()
            folder = self.folder
        if not isinstance(folder, NMFolder):
            raise RuntimeError(
                "NMToolSpike.extract_spike_waveforms: no folder to save the waveforms in")
        prefix = self._waveforms_prefix(folder, out_folder, prefix)

        # Made first, written once all are (nothing changed if none fits)
        pending: list[tuple[str, dict, str]] = []  # (name, arrays, note)
        ch_char = self.channel.name if self.channel is not None else "A"
        if toolfolder is not None:  # the recordings' channel, not the last run's
            ch_char = self._channel_of(toolfolder._parent, source_data_list) or ch_char

        spike_number = 0  # the spikes in order over all epochs (*spikes*)
        # Each row's epoch number (group_by_epoch), and each waveform's
        row_numbers = self._waveform_epoch_numbers(epoch_names_list, toolfolder)
        waveform_groups: list[int | None] = []
        for epoch_name, spike_times_arr, source, row_number in zip(
            epoch_names_list, spike_times_list, source_data_list, row_numbers
        ):
            if xbgn is not None or xend is not None:
                lo = float(xbgn) if xbgn is not None else -math.inf
                hi = float(xend) if xend is not None else math.inf
                spike_times_arr = spike_times_arr[
                    (spike_times_arr >= lo) & (spike_times_arr <= hi)
                ]
            # Numbered whether or not its recording is found (as the raster)
            first_number = spike_number
            spike_number += len(spike_times_arr)
            if source is None:
                continue
            ydata = source.nparray
            if ydata is None:
                continue
            n_total = ydata.size

            # Sample interval for converting pre/post to sample counts
            if source.xarray is not None and len(source.xarray) >= 2:
                delta_for_samples = float(np.median(np.diff(source.xarray)))
            else:
                delta_for_samples = float(source.xscale.delta)

            pre_samples = int(round(pre / abs(delta_for_samples)))

            post_samples = max(int(round(post / abs(delta_for_samples))), 1)

            for n, spike_x in enumerate(spike_times_arr):
                number = first_number + n
                if number < first_spike or (last_spike is not None and number > last_spike):
                    continue  # not one of *spikes* (the next spike still clips)
                # Nearest sample index to spike
                i_spike = source.get_xindex(spike_x, clip=False)
                if i_spike is None:
                    continue

                i0 = i_spike - pre_samples
                i1 = i_spike + post_samples

                # Edge handling: build full-length y snippet (and x if needed)
                use_xarray = source.xarray is not None
                if i0 < 0 or i1 > n_total:
                    if edge == "skip":
                        continue
                    # "pad": full-length NaN array, fill valid region
                    snippet = np.full(pre_samples + post_samples, np.nan)
                    src_start = max(i0, 0)
                    src_end   = min(i1, n_total)
                    dst_start = src_start - i0
                    dst_end   = dst_start + (src_end - src_start)
                    snippet[dst_start:dst_end] = ydata[src_start:src_end]
                    n_padded = (pre_samples + post_samples) - (src_end - src_start)
                    if use_xarray:
                        # Extrapolate out-of-bounds x-values using delta
                        x_snippet = np.full(pre_samples + post_samples, np.nan)
                        x_snippet[dst_start:dst_end] = source.xarray[src_start:src_end]
                        # fill left pad by stepping backwards from first valid x
                        if dst_start > 0:
                            xbgn_valid = source.xarray[src_start]
                            for k in range(dst_start - 1, -1, -1):
                                x_snippet[k] = xbgn_valid - (dst_start - k) * delta_for_samples
                        # fill right pad by stepping forwards from last valid x
                        if dst_end < len(x_snippet):
                            xend_valid = source.xarray[src_end - 1]
                            for k in range(dst_end, len(x_snippet)):
                                x_snippet[k] = xend_valid + (k - dst_end + 1) * delta_for_samples
                else:
                    snippet = ydata[i0:i1].copy()
                    n_padded = 0
                    if use_xarray:
                        x_snippet = source.xarray[i0:i1].copy()

                # clip_to_next_spike: NaN-fill samples beyond next spike time
                n_nan_clipped = 0
                if clip_to_next_spike and n + 1 < len(spike_times_arr):
                    next_interval = float(spike_times_arr[n + 1]) - float(spike_x)
                    clip_samples = int(round(next_interval / abs(delta_for_samples)))
                    clip_samples = max(clip_samples, 1)
                    if clip_samples < post_samples:
                        snippet = snippet.copy()
                        snippet[pre_samples + clip_samples:] = np.nan
                        n_nan_clipped = post_samples - clip_samples

                # Build output x-scale or xarray
                if use_xarray:
                    if align == "spike":
                        x_snippet = x_snippet - float(spike_x)
                    elif align == "zero":
                        x_snippet = x_snippet - float(x_snippet[0])
                    # align == "source": no shift
                    out_xscale = {
                        "label": source.xscale.label,
                        "units": source.xscale.units,
                    }
                else:
                    x_snippet = None
                    if align == "spike":
                        xstart = -float(pre)
                    elif align == "zero":
                        xstart = 0.0
                    else:  # "source"
                        xstart = float(source.xscale.start) + i0 * float(source.xscale.delta)
                    out_xscale = {
                        "start": xstart,
                        "delta": float(source.xscale.delta),
                        "label": source.xscale.label,
                        "units": source.xscale.units,
                    }
                out_yscale = {
                    "label": source.yscale.label,
                    "units": source.yscale.units,
                }
                array_name = "%s%s%d" % (prefix, ch_char, len(pending))
                arrays = {"nparray": snippet, "xarray": x_snippet,
                          "xscale": out_xscale, "yscale": out_yscale}
                note = (
                    "NMSpike.extract_spike_waveforms(source=%s, spike_x=%.6g, "
                    "pre=%g, post=%g, clip_to_next_spike=%s, edge=%r, align=%s"
                    % (epoch_name, float(spike_x), pre, post,
                       clip_to_next_spike, edge, align)
                )
                if n_padded:
                    note += ", n_padded=%d" % n_padded
                if n_nan_clipped:
                    note += ", n_nan_clipped=%d" % n_nan_clipped
                pending.append((array_name, arrays, note))
                waveform_groups.append(row_number)

        self._resolved = {"prefix": prefix}  # recorded, to make the same again
        if not pending:
            return []
        in_subfolder = self.waveforms_go_in_subfolder(out_folder)  # #654
        if out_folder is None:  # no SP_ arrays saved: a subfolder for these
            out_folder = self._make_toolfolder("Spike", overwrite=self._overwrite)
            self._toolfolder = out_folder
        home = out_folder if in_subfolder else folder
        if in_subfolder:  # its own, replaced
            self._clear_own_waveforms(out_folder, prefix)
        else:
            self._clear_waveforms(folder, prefix, out_folder)
        output: list[NMData] = []
        matches: dict[tuple[str, int], NMData] = {}
        for number, (array_name, arrays, note) in enumerate(pending):
            d = home.data.new(array_name, **arrays)
            self._add_note(d, "%s, subfolder=%s)" % (note, out_folder.name))
            matches[ch_char, number] = d
            output.append(d)
        out_folder.notes.add(WAVEFORMS_NOTE + prefix + (_IN_SUBFOLDER if in_subfolder else ""),
                             readonly=True)
        if in_subfolder:  # numbered 0, 1, 2...: in order
            series = out_folder.build_dataseries(prefix, matches)
        else:
            series = folder.build_dataseries(prefix, matches, by_number=True)
        if group_by_epoch and series is not None:
            self._group_waveforms(series, waveform_groups)
        return output

    def _waveform_epoch_numbers(self, epoch_names: list[str],
                                toolfolder: NMToolFolder | None) -> list[int | None]:
        """Each row's epoch number (E5: 5), for group_by_epoch: a subfolder's
        SP_epoch_num (by SP_data_names), else the run's; None if unknown."""
        if toolfolder is not None:
            names = self._values(toolfolder, "SP_data_names")
            numbers = self._values(toolfolder, "SP_epoch_num")
            if names is None or numbers is None or len(names) != len(numbers):
                return [None] * len(epoch_names)
            found = {str(n): int(e) for n, e in zip(names, numbers)
                     if str(n) and np.isfinite(e)}
            return [found.get(str(name)) for name in epoch_names]
        numbers = self._row_numbers()
        if len(numbers) != len(epoch_names):
            return [None] * len(epoch_names)
        return list(numbers)

    @staticmethod
    def _group_waveforms(series, groups: list[int | None]) -> None:
        """Put waveform *n*'s epoch of *series* (SPK_) in Group groups[n]:
        one assign per group."""
        epochs = list(series.epochs.keys())  # made in order: waveform n's is the nth
        by_group: dict[int, list[str]] = {}
        for name, group in zip(epochs, groups):
            if group is not None:
                by_group.setdefault(int(group), []).append(name)
        for group, names in sorted(by_group.items()):
            series.epochs.groups.assign(names, group, quiet=True)

    @staticmethod
    def _spike_range(spikes) -> tuple[int, int | None]:
        """*spikes* (``(first, last)``, or None for all) as (first, last);
        ValueError / TypeError if it isn't one."""
        if spikes is None:
            return 0, None
        if not isinstance(spikes, (tuple, list)) or len(spikes) != 2:
            raise TypeError(nmu.type_error_str(spikes, "spikes", "(first, last)"))
        first, last = spikes

        def whole(value) -> bool:
            return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

        if not whole(first) or not (last is None or whole(last)):
            raise TypeError(nmu.type_error_str(spikes, "spikes", "(first, last) integers"))
        if first < 0 or (last is not None and last < first):
            raise ValueError("spikes: %r (need 0 <= first <= last)" % (tuple(spikes),))
        return int(first), (None if last is None else int(last))

    @staticmethod
    def _channel_of(folder, sources: list) -> str | None:
        """The name of the data-series channel holding the first of *sources*
        in *folder*, e.g. "B"; None if none does."""
        source = next((s for s in sources if s is not None), None)
        if source is None or not isinstance(folder, NMFolder):
            return None
        for series in folder.dataseries.values():
            for channel in series.channels.values():
                if any(data is source for data in channel.data):
                    return channel.name
        return None

    @nmch.records_command
    def delete_waveforms(self, toolfolder: NMToolFolder) -> list[str]:
        """Delete *toolfolder*'s waveforms from its folder, and their data
        series (#617), as one command (#639), e.g.::

            nm.spike.delete_waveforms(nm.folders['Demo'].toolfolders['Spike_Record_A_All_0'])

        Returns:
            The names deleted.

        Raises:
            RuntimeError: A waveform is in a locked data series, or other
                arrays take their x values from it.
        """
        deleted = delete_waveforms(toolfolder)  # the module's
        nmch.add_nm_command("%s.delete_waveforms(%s)" % (self._name, nm_ref(toolfolder)))
        return deleted

    def waveforms_prefix(self, toolfolder: NMToolFolder | None = None,
                         prefix: str | None = None, to: str | None = None) -> str:
        """The prefix :meth:`extract_spike_waveforms` would save
        *toolfolder*'s waveforms with (the last run's subfolder if None), as
        Overwrite is now: *prefix* if usable, else (None) the one it'd
        choose; ValueError / TypeError for a prefix it can't use. Nothing is
        changed (e.g. for Spike2's Waveforms... dialog, #617). *to*: where
        they'd be saved, "subfolder" or "folder" (None: as
        :meth:`waveforms_go_in_subfolder`, #654)."""
        if toolfolder is not None:
            folder = toolfolder._parent
            if not isinstance(folder, NMFolder):
                folder = self.folder
        else:
            toolfolder, folder = self._toolfolder, self.folder
        if not isinstance(folder, NMFolder):
            raise ValueError("no folder to save the waveforms in")
        return self._waveforms_prefix(folder, toolfolder, prefix, to)

    def waveforms_go_in_subfolder(self, subfolder: NMToolFolder | None,
                                  to: str | None = None) -> bool:
        """*subfolder*'s waveforms are (or would be) saved in it (#654): where
        its own are, if it has them; else as *to* (None: :attr:`waveforms_to`)
        says."""
        if subfolder is not None and waveform_prefix(subfolder) is not None:
            return waveforms_in_subfolder(subfolder)
        return (to or self.__waveforms_to) == "subfolder"

    def _waveforms_prefix(self, folder: NMFolder, subfolder: NMToolFolder | None,
                          prefix: str | None, to: str | None = None) -> str:
        """The waveforms' prefix in *folder* (#617), or in *subfolder* (#654,
        :meth:`waveforms_go_in_subfolder`): *prefix* if given (and usable,
        else ValueError); else *subfolder*'s own, if it has one; else in the
        subfolder SPK_; in the folder, with Overwrite on the first of SPK_,
        SPK1_... free or holding Spike's waveforms (replaced), with it off
        the first free."""
        own = waveform_prefix(subfolder) if subfolder is not None else None
        if prefix is not None:
            if not isinstance(prefix, str):
                raise TypeError(nmu.type_error_str(prefix, "prefix", "string"))
            parsed = nmu.parse_data_name(prefix + "A0")
            if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix)
                    or parsed is None or parsed[0] != prefix):
                raise ValueError(
                    "prefix: %r isn't a data series prefix, e.g. 'SPK_'" % prefix)
        if self.waveforms_go_in_subfolder(subfolder, to):  # its own: no run numbers
            chosen = prefix or own or WAVEFORMS_PREFIX
            if subfolder is not None:
                for name in prefix_arrays(subfolder, chosen):
                    if not made_by_spike(subfolder.data.get(name)):
                        raise ValueError("%s wasn't made by Spike's Waveforms: use "
                                         "another prefix" % name)
            return chosen
        if prefix is not None:
            self._check_waveforms_prefix(folder, prefix, own)
            return prefix
        if own is not None:
            try:
                self._check_waveforms_prefix(folder, own, own)
                return own
            except ValueError:  # e.g. its arrays deleted, others made there
                pass
        n = 0
        while True:
            candidate = WAVEFORMS_PREFIX if n == 0 else "SPK%d_" % n
            try:
                self._check_waveforms_prefix(folder, candidate, own)
                return candidate
            except ValueError:
                n += 1

    def _check_waveforms_prefix(self, folder: NMFolder, prefix: str,
                                own: str | None) -> None:
        """ValueError if waveforms can't be saved as *prefix* in *folder*: it
        holds arrays Spike didn't make (never replaced, even with Overwrite
        on), or, with Overwrite off, another subfolder's waveforms (*own*
        the subfolder's prefix)."""
        names = prefix_arrays(folder, prefix)
        for name in names:
            if not made_by_spike(folder.data.get(name)):
                raise ValueError(
                    "%s wasn't made by Spike's Waveforms: use another prefix" % name)
        ours = set(names)
        for key in folder.dataseries.keys():
            if key.lower() != prefix.lower():
                continue
            series = folder.dataseries.get(key)
            for channel in series.channels.values():
                for data in channel.data:
                    if data is not None and data.name not in ours:
                        raise ValueError(
                            "data series %s holds %s: use another prefix"
                            % (key, data.name))
        if names and not self._overwrite and (own is None or own.lower() != prefix.lower()):
            raise ValueError(
                "%s holds other spike waveforms: turn Overwrite on to replace "
                "them, or use another prefix" % prefix)

    @staticmethod
    def _clear_own_waveforms(subfolder: NMToolFolder, prefix: str) -> None:
        """Remove *subfolder*'s own waveforms of *prefix* (in it, #654), so
        extracting replaces them."""
        for key in [k for k in subfolder.dataseries.keys() if k.lower() == prefix.lower()]:
            subfolder.dataseries.pop(key, quiet=True)
        for name in prefix_arrays(subfolder, prefix):
            if made_by_spike(subfolder.data.get(name)):
                subfolder.data.pop(name, quiet=True)

    @staticmethod
    def _clear_waveforms(folder: NMFolder, prefix: str, subfolder: NMToolFolder) -> None:
        """Remove *folder*'s waveforms of *prefix* (its arrays and data
        series), so extracting replaces them; another Spike subfolder whose
        they were is noted as having none ("Waveforms: none")."""
        for key in [k for k in folder.dataseries.keys() if k.lower() == prefix.lower()]:
            folder.dataseries.pop(key, quiet=True)
        for name in prefix_arrays(folder, prefix):
            folder.data.pop(name, quiet=True)
        for other in folder.toolfolders.values():
            theirs = waveform_prefix(other)
            if other is not subfolder and theirs is not None and theirs.lower() == prefix.lower():
                other.notes.add("%snone (%s replaced by %s)"
                                % (WAVEFORMS_NOTE, theirs, subfolder.name), readonly=True)

    # ------------------------------------------------------------------
    # Histogram methods (called after run_all)

    @_records_analysis
    def pst(
        self,
        bins: int = 100,
        binwidth: float | None = None,
        xbgn: float | None = None,
        xend: float | None = None,
        output_mode: str = "count",
        overwrite: bool = True,
        toolfolder: NMToolFolder | None = None,
    ) -> NMData | None:
        """Compute a peri-stimulus time (PST) histogram from spike times.

        Pools all spike times across epochs, computes a histogram via
        :func:`~pyneuromatic.core.nm_math.histogram`, and writes the result
        as ``H_SP_PST`` in the Spike subfolder (named as Stats' histograms).

        By default reads from the most recent :meth:`run_all` call's in-memory
        state and writes to ``self._toolfolder``.  Pass *toolfolder* to instead
        reconstruct spike times from a previous run's ``SP_*`` arrays and write
        ``H_SP_PST`` back into that same subfolder.

        Args:
            bins: Number of histogram bins. Default 100.
            binwidth: The bins' width, instead of *bins* (#530): the bins
                start at a multiple of it (e.g. width 5 from 9.5: 5, 10,
                ...), or at *xbgn* if given, so the same width gives the
                same bins for any run.
            xbgn: Lower edge of the first bin (inclusive). Default None
                (use minimum spike time); -inf as None.
            xend: Upper edge of the last bin (exclusive). Default None
                (use maximum spike time); inf as None.
            output_mode: Controls the y-axis values:

                * ``"count"`` (default) — raw spike count per bin.
                * ``"rate"`` — mean firing rate,
                  ``count / (n_epochs × bin_width)``; in Hz for times in s
                  or ms.
                * ``"probability"`` — fraction of epochs with a spike in
                  each bin: ``count / n_epochs`` (values in ``[0, 1]``).

            overwrite: If True (default), result is written as ``H_SP_PST``,
                replacing any existing array of that name.  If False, a new
                ``H_SP_PST_1``, ``H_SP_PST_2``, … is created so previous
                results are preserved.
            toolfolder: Optional Spike toolfolder from a previous run.  When
                provided, spike times are read from its ``SP_*`` arrays and
                the result is written back into it.

        Returns:
            The new ``H_SP_PST`` NMData, or None if no spikes were detected.

        Raises:
            RuntimeError: If called before :meth:`run_all` (no toolfolder)
                or if the toolfolder contains no ``SP_`` arrays.
            ValueError: If *output_mode* is not ``"count"``, ``"rate"``,
                or ``"probability"``.
        """
        _VALID_MODES = ("count", "rate", "probability")
        output_mode = output_mode.lower()
        if output_mode not in _VALID_MODES:
            raise ValueError(
                "output_mode must be one of %s, got %r"
                % (list(_VALID_MODES), output_mode)
            )
        if toolfolder is not None:
            spike_times, _, detected_xunits = self._spike_times_from_toolfolder(toolfolder)
            if not spike_times:
                raise RuntimeError(
                    "NMToolSpike.pst: no SP_ arrays found in toolfolder"
                )
            out_folder = toolfolder
        else:
            if not self._spike_times:
                raise RuntimeError(
                    "NMToolSpike.pst: no spike data — run detection first"
                )
            spike_times = self._spike_times
            detected_xunits = self._detected_xunits
            if self._toolfolder is None:
                self._toolfolder = self._make_toolfolder("Spike", overwrite=self._overwrite)
            out_folder = self._toolfolder
        all_times = np.concatenate(spike_times)
        if len(all_times) == 0:
            return None
        xrange = _bin_range(xbgn, xend, all_times)
        counts, edges = _histogram(all_times, bins, binwidth, xrange)
        delta = float(edges[1] - edges[0])
        n_epochs = len(spike_times)
        if output_mode == "rate":
            # Spikes per second for s or ms (#530), as SP_rate
            factor, rate_units = _rate_units(detected_xunits)
            ydata = counts.astype(float) / (n_epochs * delta) * factor
            ylabel = "Spike rate (%s)" % rate_units if rate_units else "Spike rate"
        elif output_mode == "probability":
            ydata = counts.astype(float) / n_epochs
            ylabel = "Spike probability"
        else:
            ydata = counts.astype(float)
            ylabel = "Spike count"
        pst_name = self._result_array_name("H_SP_PST", out_folder, overwrite)
        if pst_name in out_folder.data:
            del out_folder.data[pst_name]
        d = out_folder.data.new(
            pst_name,
            nparray=ydata,
            xscale={
                "start": float(edges[0]),
                "delta": delta,
                "label": "Time",
                "units": detected_xunits,
            },
            yscale={"label": ylabel},
        )
        self._add_note(
            d,
            "NMSpike.pst(%s, xbgn=%s, xend=%s, output_mode=%r, n_epochs=%d, n_spikes=%d)"
            % (_bins_note(counts, binwidth), xbgn, xend, output_mode, n_epochs,
               int(counts.sum())),
        )
        return d

    @_records_analysis
    def isi(
        self,
        bins: int = 100,
        binwidth: float | None = None,
        xbgn: float | None = None,
        xend: float | None = None,
        min_isi: float | None = None,
        max_isi: float | None = None,
        output_mode: str = "count",
        overwrite: bool = True,
        toolfolder: NMToolFolder | None = None,
    ) -> NMData | None:
        """Compute an interspike interval (ISI) histogram from spike times.

        Optionally filters spike times to a window [*xbgn*, *xend*] before
        computing intervals. Computes ``numpy.diff`` of each epoch's
        (filtered) spike times, pools the intervals across all epochs, and
        writes the histogram as ``H_SP_ISI`` in the Spike subfolder.
        Epochs with fewer than two spikes (after filtering) contribute no
        intervals.

        By default reads from the most recent :meth:`run_all` call's in-memory
        state.  Pass *toolfolder* to instead reconstruct spike times from a
        previous run's ``SP_*`` arrays and write ``H_SP_ISI`` back into that
        same subfolder.

        Args:
            bins:        Number of histogram bins. Default 100.
            binwidth:    The bins' width, instead of *bins* (#530): they
                         start at a multiple of it, or at *min_isi* if
                         given.
            xbgn:          Lower bound for filtering spike times before
                         computing intervals. Default None (no lower bound).
            xend:          Upper bound for filtering spike times before
                         computing intervals. Default None (no upper bound).
            min_isi:     Lower edge of the histogram x-axis. Default None
                         (use the minimum interval); -inf as None. Useful
                         for excluding refractory-period artefacts.
            max_isi:     Upper edge of the histogram x-axis. Default None
                         (use the maximum interval); inf as None.
            output_mode: Controls the y-axis values (case-insensitive):

                         * ``"count"`` (default) — raw interval counts.
                         * ``"probability"`` — count / total_intervals;
                           normalised to a probability distribution
                           (sums to 1.0).

            overwrite:   If True (default), result is written as ``H_SP_ISI``,
                         replacing any existing array of that name.  If False,
                         a new ``H_SP_ISI_1``, ``H_SP_ISI_2``, … is created so
                         previous results are preserved.
            toolfolder:  Optional Spike toolfolder from a previous run.  When
                         provided, spike times are read from its ``SP_*``
                         arrays and the result is written back into it.

        Returns:
            The new ``H_SP_ISI`` NMData, or None if fewer than 2 spikes total
            (after xbgn/xend filtering).

        Raises:
            RuntimeError: If called before :meth:`run_all` (no toolfolder)
                or if the toolfolder contains no ``SP_`` arrays.
            ValueError:   If *output_mode* is not ``"count"`` or
                          ``"probability"``.
        """
        _VALID_MODES = ("count", "probability")
        output_mode = output_mode.lower()
        if output_mode not in _VALID_MODES:
            raise ValueError(
                "output_mode must be one of %s, got %r"
                % (list(_VALID_MODES), output_mode)
            )
        # intervals() validates spike data and applies xbgn/xend filtering
        interval_arrays, _ = self.intervals(xbgn=xbgn, xend=xend, toolfolder=toolfolder)
        valid = [iv for iv in interval_arrays if len(iv) > 0]
        if not valid:
            return None
        all_isis = np.concatenate(valid)
        # output folder and x-units
        if toolfolder is not None:
            _, _, detected_xunits = self._spike_times_from_toolfolder(toolfolder)
            out_folder = toolfolder
        else:
            detected_xunits = self._detected_xunits
            if self._toolfolder is None:
                self._toolfolder = self._make_toolfolder("Spike", overwrite=self._overwrite)
            out_folder = self._toolfolder
        xrange = _bin_range(min_isi, max_isi, all_isis)
        counts, edges = _histogram(all_isis, bins, binwidth, xrange)
        delta = float(edges[1] - edges[0])
        n_intervals = int(counts.sum())
        if output_mode == "probability":
            total = float(len(all_isis))
            ydata = counts.astype(float) / total if total > 0 else counts.astype(float)
            ylabel = "ISI probability"
        else:
            ydata = counts.astype(float)
            ylabel = "Count"
        isi_name = self._result_array_name("H_SP_ISI", out_folder, overwrite)
        if isi_name in out_folder.data:
            del out_folder.data[isi_name]
        d = out_folder.data.new(
            isi_name,
            nparray=ydata,
            xscale={
                "start": float(edges[0]),
                "delta": delta,
                "label": "ISI",
                "units": detected_xunits,
            },
            yscale={"label": ylabel},
        )
        self._add_note(
            d,
            "NMSpike.isi(%s, xbgn=%s, xend=%s, min_isi=%s, max_isi=%s, "
            "output_mode=%r, n_intervals=%d)"
            % (_bins_note(counts, binwidth), xbgn, xend, min_isi, max_isi, output_mode,
               n_intervals),
        )
        return d

    # ------------------------------------------------------------------
    # Edit a Spike subfolder by hand (#602), as Fit's (#578, #581)

    _RUN_NOTE = re.compile(
        r"^NMSpike: .*?; (level[+-]?) (\S+), x (\S+) to (\S+); format (\w+)")
    # Spikes this close (in x) are the same one: a time written in a command
    # and read back, or one already saved where another is added
    _SAME_SPIKE = 1e-9

    @classmethod
    def run_settings(cls, toolfolder: NMToolFolder) -> dict:
        """How *toolfolder*'s run was set up, from its note: ``func_name``,
        ``ylevel``, ``xbgn``, ``xend``, ``results_format`` and ``manual``
        (made by :meth:`new_results`).

        Raises:
            ValueError: *toolfolder* has no Spike run's note.
        """
        for note in toolfolder.notes:
            text = str(note["note"])
            match = cls._RUN_NOTE.match(text)
            if match is not None:
                func, ylevel, xbgn, xend, fmt = match.groups()
                return {"func_name": func, "ylevel": float(ylevel),
                        "xbgn": float(xbgn), "xend": float(xend),
                        "results_format": fmt,
                        "manual": "; manual" in text}
        raise ValueError("%s has no Spike run's note" % toolfolder.name)

    @staticmethod
    def _stored(data: NMData) -> NMData:
        """The data array itself, for *data* as plotted (a transformed copy,
        with its name and folder, e.g. the trace the Plot shows)."""
        stored = getattr(getattr(data, "_parent", None), "data", {}).get(data.name)
        return stored if isinstance(stored, NMData) else data

    @classmethod
    def _epoch_number_of(cls, data: NMData) -> int | None:
        """*data*'s epoch number in its folder's data series, or None."""
        data = cls._stored(data)
        folder = getattr(data, "_parent", None)
        for series in getattr(folder, "dataseries", {}).values():
            for channel in series.channels.values():
                if not any(d is data for d in channel.data):
                    continue
                for name, d in series.epoch_data_map(channel.name).items():
                    if d is data and name in series.epochs:
                        return int(series.epochs[name].number)
        return None

    def as_plotted(self, data: NMData) -> NMData:
        """*data* as spikes are found in it: with its channel's filters and
        transforms, if it's a channel's (the Plot's view, as a run finds them)."""
        data = self._stored(data)  # not transformed twice
        folder = getattr(data, "_parent", None)
        for series in getattr(folder, "dataseries", {}).values():
            for channel in series.channels.values():
                if any(d is data for d in channel.data):
                    return channel.transformed(data)
        return data

    def _row_names(self, toolfolder: NMToolFolder) -> list[str]:
        names = self._values(toolfolder, "SP_data_names")
        return [] if names is None else [str(n) if n is not None else "" for n in names]

    def row_of(self, toolfolder: NMToolFolder, data: NMData) -> int | None:
        """*data*'s row in *toolfolder* (by its name in SP_data_names); with
        one point per epoch (#529), its epoch's row not analysed; None if
        it has none (not in the run)."""
        names = self._row_names(toolfolder)
        if data.name in names:
            return names.index(data.name)
        numbers = self._values(toolfolder, "SP_epoch_num")
        number = self._epoch_number_of(data)
        if numbers is None or number is None:
            return None
        for row, (name, n) in enumerate(zip(names, numbers)):
            if not name and int(n) == number:
                return row  # its epoch's, not analysed in the run
        return None

    def saved_spikes(self, toolfolder: NMToolFolder, data: NMData) -> np.ndarray | None:
        """*data*'s spike times saved in *toolfolder* (sorted), or None if it
        has no row (not in the run)."""
        row = self.row_of(toolfolder, data)
        if row is None:
            return None
        names = self._row_names(toolfolder)
        if not names[row]:
            return np.array([], dtype=float)  # its epoch's row, not analysed
        if "SP_RX" in toolfolder.data:
            rx = self._values(toolfolder, "SP_RX")
            ry = self._values(toolfolder, "SP_RY")
            numbers = self._values(toolfolder, "SP_epoch_num")
            if rx is None or ry is None or numbers is None:
                return np.array([], dtype=float)
            return np.sort(np.asarray(rx[ry == numbers[row]], dtype=float))
        times = self._values(toolfolder, _epoch_array_name(names[row]))
        return np.sort(np.asarray(times if times is not None else [], dtype=float))

    def _set_spikes(self, toolfolder: NMToolFolder, data: NMData,
                    times: np.ndarray, note: str) -> np.ndarray:
        """Save *times* as *data*'s spikes in *toolfolder*: its times (in the
        subfolder's format) and its row of SP_count, SP_rate, SP_first and
        SP_isi; *note* on the subfolder. The times saved (sorted)."""
        row = self.row_of(toolfolder, data)
        if row is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        times = np.sort(np.asarray(times, dtype=float))
        names = self._row_names(toolfolder)
        if not names[row]:  # its epoch's row: now analysed
            names[row] = data.name
            toolfolder.data["SP_data_names"].nparray = np.array(names, dtype=object)
        numbers = self._values(toolfolder, "SP_epoch_num")
        xunits = data.xscale.units
        if "SP_RX" in toolfolder.data:
            rx = self._values(toolfolder, "SP_RX")
            ry = self._values(toolfolder, "SP_RY")
            rx = np.array([] if rx is None else rx, dtype=float)
            ry = np.array([] if ry is None else ry, dtype=float)
            parts_x, parts_y = [], []
            for r, (name, n) in enumerate(zip(names, numbers)):
                if r == row:
                    parts_x.append(times)
                    parts_y.append(np.full(len(times), float(n)))
                elif name:
                    parts_x.append(rx[ry == n])
                    parts_y.append(ry[ry == n])
            toolfolder.data["SP_RX"].nparray = (
                np.concatenate(parts_x) if parts_x else np.array([], dtype=float))
            toolfolder.data["SP_RY"].nparray = (
                np.concatenate(parts_y) if parts_y else np.array([], dtype=float))
        else:
            array = toolfolder.data.get(_epoch_array_name(data.name))
            if array is None:
                toolfolder.data.new(_epoch_array_name(data.name), nparray=times,
                                    yscale={"label": "Time", "units": xunits})
            else:
                array.nparray = times
        # Its row's measures, as a run's (the rate: over the run's X range)
        try:
            settings = self.run_settings(toolfolder)
            duration = self._searched(data, settings["xbgn"], settings["xend"])
        except ValueError:
            duration = self._searched(data)
        factor, _units = _rate_units(xunits)
        n = len(times)
        measures = {
            "SP_count": float(n),
            "SP_rate": (n / duration * factor if math.isfinite(duration) and duration > 0
                        else math.nan),
            "SP_first": float(times[0]) if n else math.nan,
            "SP_isi": float(np.mean(np.diff(times))) if n > 1 else math.nan,
        }
        for name, value in measures.items():
            array = toolfolder.data.get(name)
            if array is None or array.nparray is None or row >= len(array.nparray):
                continue
            values = np.array(array.nparray, dtype=float)
            values[row] = value
            array.nparray = values
        toolfolder.notes.add(note, readonly=True)  # "edited": by hand
        return times

    def _times_text(self, times) -> str:
        return ", ".join("%g" % t for t in times)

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
        """An empty Spike subfolder, to mark spikes by hand (#602): what
        :meth:`run_selection` would make for the same selection (its name,
        e.g. Spike_Record_A_All_0, and a row per epoch or data array), with no
        spikes. Spikes are then saved with :meth:`save_spikes` or
        :meth:`add_spike`. One command, e.g.::

            nm.spike.new_results(nm.folders['Demo'].dataseries['Record'],
                                 channel='A', epochs='all')

        Returns:
            The new subfolder.
        """
        progress, self.progress = self.progress, None  # no prompt: nothing detected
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

    def detect(self, data: NMData) -> np.ndarray:
        """*data*'s spikes with the tool's settings (threshold, crossing, X
        range), as plotted (its channel's transforms), as Run finds them;
        nothing saved."""
        plotted = self.as_plotted(data)
        if plotted.nparray is None or plotted.nparray.size == 0:
            return np.array([], dtype=float)
        _indexes, times = find_level_crossings_nmdata(
            plotted, self.__ylevel, func_name=self.__func_name, xbgn=self._xbgn,
            xend=self._xend, ignore_nans=self._ignore_nans)
        return np.asarray(times, dtype=float)

    @nmch.records_command
    def save_spikes(self, toolfolder: NMToolFolder, data: NMData) -> np.ndarray:
        """Detect *data*'s spikes with the tool's settings (:meth:`detect`)
        and save them in its row of *toolfolder*, replacing those saved
        (#602); a note says how, e.g. "RecordA3 saved: 5 spikes (level+ -20,
        x -inf to inf)". One command, e.g.::

            nm.spike.save_spikes(nm.folders['Demo'].toolfolders['Spike_Record_A_All_0'],
                                 nm.folders['Demo'].data['RecordA3'])

        Returns:
            The spike times saved.

        Raises:
            ValueError: *data* isn't in *toolfolder*.
        """
        if self.row_of(toolfolder, data) is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        times = self.detect(data)
        note = "%s saved: %d spike%s (%s %g, x %g to %g)" % (
            data.name, len(times), "s" * (len(times) != 1), self.__func_name,
            self.__ylevel, self._xbgn, self._xend)
        times = self._set_spikes(toolfolder, data, times, note)
        nmch.add_nm_command("%s.save_spikes(%s, %s)" % (self._name, nm_ref(toolfolder),
                                                        nm_ref(data)))
        return times

    def snap(self, data: NMData, x: float, points: int = 20) -> float | None:
        """The threshold crossing (the tool's threshold and crossing; any X)
        nearest *x* in *data* as plotted, within *points* sample intervals;
        None if there's none that close."""
        plotted = self.as_plotted(data)
        if plotted.nparray is None or plotted.nparray.size < 2:
            return None
        _indexes, times = find_level_crossings_nmdata(
            plotted, self.__ylevel, func_name=self.__func_name,
            ignore_nans=self._ignore_nans)
        times = np.asarray(times, dtype=float)
        if times.size == 0:
            return None
        nearest = float(times[np.argmin(np.abs(times - x))])
        first, second = plotted.get_xvalue(0), plotted.get_xvalue(1)
        interval = (abs(float(second) - float(first))
                    if first is not None and second is not None else 0.0)
        return nearest if abs(nearest - x) <= points * interval else None

    @nmch.records_command
    def add_spike(self, toolfolder: NMToolFolder, data: NMData, x: float) -> float:
        """Add a spike to *data*'s row of *toolfolder* (#602): the threshold
        crossing nearest *x* (:meth:`snap`), measured as Run measures. A
        note, e.g. "RecordA3 edited: added spike at 55.2". One command, e.g.::

            nm.spike.add_spike(nm.folders['Demo'].toolfolders['Spike_Record_A_All_0'],
                               nm.folders['Demo'].data['RecordA3'], 55.21)

        Returns:
            The time added.

        Raises:
            ValueError: *data* isn't in *toolfolder*, there's no crossing near
                *x*, or that spike is already saved.
        """
        saved = self.saved_spikes(toolfolder, data)
        if saved is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        time = self.snap(data, float(x))
        if time is None:
            raise ValueError("no %s crossing of %g near x = %g"
                             % (self.__func_name, self.__ylevel, x))
        if np.any(np.abs(saved - time) <= self._SAME_SPIKE * max(1.0, abs(time))):
            raise ValueError("a spike at %g is saved already" % time)
        self._set_spikes(toolfolder, data, np.append(saved, time),
                         "%s edited: added spike at %g" % (data.name, time))
        nmch.add_nm_command("%s.add_spike(%s, %s, %r)" % (
            self._name, nm_ref(toolfolder), nm_ref(data), float(x)))
        return time

    @nmch.records_command
    def delete_spikes(self, toolfolder: NMToolFolder, data: NMData,
                      times: list[float]) -> int:
        """Delete spikes at *times* from *data*'s row of *toolfolder* (#602),
        e.g. noise or an artefact. A note, e.g. "RecordA3 edited: deleted 2
        spikes (12.3, 40.1)". One command, e.g.::

            nm.spike.delete_spikes(nm.folders['Demo'].toolfolders['Spike_Record_A_All_0'],
                                   nm.folders['Demo'].data['RecordA3'], [12.3, 40.1])

        Returns:
            The number of spikes deleted.

        Raises:
            ValueError: *data* isn't in *toolfolder*, or none of *times* is a
                spike saved.
        """
        saved = self.saved_spikes(toolfolder, data)
        if saved is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        times = [float(t) for t in times]
        gone = np.zeros(saved.shape, dtype=bool)
        for t in times:
            gone |= np.abs(saved - t) <= self._SAME_SPIKE * max(1.0, abs(t))
        n = int(np.sum(gone))
        if n == 0:
            raise ValueError("no spike saved at %s" % self._times_text(times))
        self._set_spikes(toolfolder, data, saved[~gone],
                         "%s edited: deleted %d spike%s (%s)" % (
                             data.name, n, "s" * (n != 1), self._times_text(saved[gone])))
        nmch.add_nm_command("%s.delete_spikes(%s, %s, %r)" % (
            self._name, nm_ref(toolfolder), nm_ref(data), times))
        return n

    @nmch.records_command
    def clear_spikes(self, toolfolder: NMToolFolder, data: NMData) -> None:
        """Delete all of *data*'s spikes in *toolfolder* (#602): its count 0.
        A note, e.g. "RecordA3 cleared". One command, e.g.::

            nm.spike.clear_spikes(nm.folders['Demo'].toolfolders['Spike_Record_A_All_0'],
                                  nm.folders['Demo'].data['RecordA3'])

        Raises:
            ValueError: *data* isn't in *toolfolder*.
        """
        if self.row_of(toolfolder, data) is None:
            raise ValueError("%s isn't in %s" % (data.name, toolfolder.name))
        self._set_spikes(toolfolder, data, np.array([], dtype=float),
                         "%s cleared" % data.name)
        nmch.add_nm_command("%s.clear_spikes(%s, %s)" % (
            self._name, nm_ref(toolfolder), nm_ref(data)))
