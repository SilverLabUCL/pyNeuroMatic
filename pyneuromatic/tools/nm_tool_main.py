# -*- coding: utf-8 -*-
"""
NMToolMain - Main tool that is always loaded.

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

from pyneuromatic.core.nm_data import NMData, is_all_data
from pyneuromatic.tools.nm_main_op import (
    NMMainOp, NMMainOpAccumulate, NMMainOpAverage, NMMainOpHistogram, op_from_name)
from pyneuromatic.tools.nm_tool import DATA_STEM, NMTool, selection_code
from pyneuromatic.tools.nm_tool_config import NMToolConfig
from pyneuromatic.core.nm_command_history import add_nm_command, records_command
from pyneuromatic.core.nm_folder import NMFolder
import pyneuromatic.core.nm_history as nmh
import pyneuromatic.core.nm_utilities as nmu


class NMToolMainConfig(NMToolConfig):
    """Settings › Main: the Main tool's options (#553).

    Parameters:
        ignore_nans: Functions ignore NaNs (otherwise a NaN input results
            in a NaN output).
        ask_before_changing: The app asks before an operation changes the
            arrays themselves (#557).
        overwrite: A function's outputs replace the last ones of the same
            name (e.g. Set1's average); off: they're added, as the next epoch
            or under the next run number (#616).

    The part of each array a function uses is its own (``xbgn``, ``xend``,
    #555), not the tool's.
    """

    _TOML_TYPE = "main_config"
    _schema = {
        "ignore_nans": {"type": bool, "default": True},
        "overwrite": {"type": bool, "default": False},
        "ask_before_changing": {"type": bool, "default": True},  # #557
    }


# The start of the note on each Main output (#616): how it was made, its
# "key" (function, settings, source and selection) before the second ";"
MAIN_NOTE = "NMMain:"
COMPANIONS = ("Stdv_", "Var_", "SEM_")  # an Average's, before its name (#571)


def main_key(data) -> str | None:
    """How Main output *data* was made, from its last Main note, e.g.
    "NMMain: Average(ignore_nans=True, ...); from Record, selection S1";
    None if Main didn't make it."""
    for note in reversed(list(getattr(data, "notes", None) or [])):
        text = str(note.get("note", ""))
        if text.startswith(MAIN_NOTE):
            return ";".join(text.split(";")[:2]).strip()
    return None


class OutputClash(ValueError):
    """A function's outputs can't be named so (:meth:`NMToolMain.output_plan`);
    :attr:`suggested`: the prefix Main would choose."""

    def __init__(self, message: str, suggested: str | None) -> None:
        super().__init__(message)
        self.suggested = suggested


def made_by_main(data) -> bool:
    """*data* is a Main output (its note says so)."""
    return main_key(data) is not None


class NMToolMain(NMTool):
    """Main NM Tool — always loaded by default.

    Provides core array operations (Average, Scale, …) and display ops
    (Plot) via a pluggable ``op`` property.  Setting ``op`` to a string
    name (e.g. ``"average"``, ``"plot"``) looks up and instantiates the
    corresponding :class:`NMMainOp` subclass from the registry.  Setting
    it to an :class:`NMMainOp` instance allows full parameter control::

        tool = NMToolMain()
        tool.op = NMMainOpArithmetic(factor=2.0)
        nm.run_tool(tool)

    Delegates to the current ``op`` via the standard ``run_init / run /
    run_finish`` lifecycle inherited from :class:`NMTool`.

    A function's outputs are data series of the folder (#616), to analyse
    again like any other, each noted with how it was made:

    - Functions that combine arrays (Average, Sum, SumSqr, Min, Max,
      Concatenate; Histogram of them all): ``<function>_<data series>_<
      selection>_`` + channel + epoch, an epoch per run, e.g.
      ``Avg_Record_S1_A0`` (Set1's average of Record, channel A). Overwrite
      replaces the selection's last epoch; off, the next is added.
    - Functions with an output per array (Copy, Inequality, Histogram of each):
      the function's prefix before the array's name, keeping its epoch,
      e.g. ``IQ_RecordA3``. A later run whose names exist: replaced
      (Overwrite), or under the next run number (``IQ1_RecordA3``); a run
      of the same settings on other epochs joins the data series.

    The prefix is suggested (:meth:`output_plan`); a run can be given its
    own (:attr:`output_prefix`). Before a run, a prefix that clashes is
    refused: arrays Main didn't make (e.g. the recordings'), or (Overwrite
    off) Main outputs made another way. Other operations change the arrays
    themselves, or write to the folder.
    """

    def __init__(self) -> None:
        super().__init__(name="main")  # its commands: nm.main...
        self._config = NMToolMainConfig()
        self._ignore_nans = self._config.ignore_nans
        self._overwrite = self._config.overwrite
        # The app asks before an operation changes the arrays (#557)
        self.ask_before_changing = self._config.ask_before_changing
        self._op: NMMainOp = NMMainOpAverage()
        self._output_prefix: str | None = None
        self._plan: dict | None = None
        self._outputs: list[str] = []
        self._output_series: list[str] = []

    @property
    def outputs(self) -> list[str]:
        """The names of the arrays the most recent function made (in the
        folder, #616)."""
        return list(self._outputs)

    @property
    def output_series(self) -> list[str]:
        """The data series the most recent function's outputs are in, e.g.
        ["Avg_Record_S1_"] (and its Stdv_..., if computed)."""
        return list(self._output_series)

    @property
    def output_prefix(self) -> str | None:
        """The next function run's own prefix for its outputs (e.g.
        "Avg_Control_"), instead of the one suggested; used by one run, then
        None again (#616)."""
        return self._output_prefix

    @output_prefix.setter
    @records_command
    def output_prefix(self, value: str | None) -> None:
        if value is not None:
            if not isinstance(value, str):
                raise TypeError(nmu.type_error_str(value, "output_prefix", "string"))
            if not value or not nmu.name_ok(value):
                raise ValueError("output prefix %r: letters, numbers and _" % value)
        self._output_prefix = value
        if value is not None:
            add_nm_command("%s.output_prefix = %r" % (self._name, value))

    # ------------------------------------------------------------------
    # op property

    @property
    def op(self) -> NMMainOp:
        """Current operation (NMMainOp instance)."""
        return self._op

    @op.setter
    @records_command
    def op(self, value: NMMainOp | str) -> None:
        """Set the current operation.

        Args:
            value: An :class:`NMMainOp` instance, or a string name looked up
                in the op registry (e.g. ``"average"``, ``"scale"``).

        Raises:
            TypeError: If value is neither an NMMainOp nor a string.
            ValueError: If value is a string not in the registry.
        """
        if isinstance(value, str):
            self._op = op_from_name(value)
        elif isinstance(value, NMMainOp):
            self._op = value
        else:
            raise TypeError(
                nmu.type_error_str(value, "op", "NMMainOp or string")
            )
        from pyneuromatic.core.nm_command_history import add_nm_command
        params = self._op._op_params_str()
        if params is None:
            params = ""
        add_nm_command("%s.op = %s(%s)" % (self._name, type(self._op).__name__, params))

    # ------------------------------------------------------------------
    # Operations change the arrays themselves: never a locked series' (#557)

    @staticmethod
    def locked_series(targets: list[dict]):
        """The locked data series one of *targets*' arrays belongs to (an
        operation can't change it), or None."""
        for target in targets:
            series = target.get("dataseries")
            if series is not None and getattr(series, "locked", False):
                return series
            data = target.get("data")
            container = getattr(data, "_container", None)
            find = getattr(container, "locked_dataseries_for_name", None)
            if data is not None and find is not None:
                series = find(data.name)
                if series is not None:
                    return series
        return None

    @staticmethod
    def unfit_xarrays(targets: list[dict]) -> list:
        """*targets*' arrays whose x array no longer fits, e.g. after Insert
        or Delete Points (#559): their x values come from start and delta
        until it's fixed."""
        unfit = []
        for target in targets:
            data = target.get("data")
            if data is None:
                continue
            values, xarray = data.nparray, data.xarray
            if data.xarray_problem() or (
                    xarray is not None and hasattr(values, "size")
                    and xarray.size != values.size):
                unfit.append(data)
        return unfit

    def run_all(self, targets, run_keys=None) -> bool:
        """As :meth:`NMTool.run_all`; an operation refuses arrays of a locked
        data series, changing none (unlock it, or copy it and run on the
        copy)."""
        if self._op.CHANGES_DATA:
            series = self.locked_series(targets)
            if series is not None:
                raise RuntimeError(
                    "%s is locked: unlock it, or copy it and run on the copy"
                    % series.name)
        self._refuse(targets, run_keys)  # e.g. an Average of one array (#630)
        prefix, self._output_prefix = self._output_prefix, None  # for this run
        self._plan = None
        if self._op.WRITES_OUTPUTS:  # their names, or refused (#616)
            self._plan = self.output_plan(targets, run_keys, prefix)
            self._op.output_name = self._plan["name_of"]
        self._targets = targets  # the op sees them all first (_op_context)
        try:
            return super().run_all(targets, run_keys=run_keys)
        finally:
            self._targets = []
            self._op.output_name = None

    # ------------------------------------------------------------------
    # Lifecycle hooks

    def run_init(self) -> bool:
        """Reset per-run context and initialise the current op."""
        self._run_folder: NMFolder | None = None
        self._run_prefix: str | None = None
        self._run_channels: list[str] = []  # in the order run
        self._run_count = 0
        self._sources: dict[str, list[NMData]] = {}  # channel: arrays used
        self._last: tuple[str, bool] | None = None  # (channel, added): discard_last
        self._outputs = []
        self._output_series = []
        self._op_context()
        self._op.run_init()
        return True

    @staticmethod
    def _target_data(target: dict) -> tuple[NMData | None, str | None]:
        """A target's array and channel name, as :meth:`run` finds them."""
        series, channel, epoch = (target.get("dataseries"), target.get("channel"),
                                  target.get("epoch"))
        name = getattr(channel, "name", None)
        if series is not None and channel is not None and epoch is not None:
            return series.get_data(channel.name, epoch.name), name
        return target.get("data"), name

    def _op_context(self) -> None:
        """What :meth:`NMMainOp.run_all` gives an op before its run_init:
        every array of the run (e.g. Interpolate's common x axis, Align's
        and Arithmetic's one value per array), its folder and prefix."""
        items = [self._target_data(t) for t in getattr(self, "_targets", [])]
        items = [(d, c) for d, c in items if d is not None]
        first = getattr(self, "_targets", None) or [{}]
        series = first[0].get("dataseries")
        self._op._folder = first[0].get("folder")
        self._op._prefix = series.name if series is not None else None
        self._op._n_items = len(items)
        self._op._data_items = items

    def run(self) -> bool:
        """Process the currently selected data item via the current op."""
        if (self.dataseries is not None
                and self.channel is not None
                and self.epoch is not None):
            d = self.dataseries.get_data(self.channel.name, self.epoch.name)
        else:
            d = self.data
        if d is None:
            return True  # skip silently, don't stop the loop

        channel_name = self.channel.name if self.channel is not None else None

        if self._run_folder is None and self.folder is not None:
            self._run_folder = self.folder
        if self._run_prefix is None and self.dataseries is not None:
            self._run_prefix = self.dataseries.name
        if channel_name is not None and channel_name not in self._run_channels:
            self._run_channels.append(channel_name)
        self._run_count += 1

        if isinstance(self._op, NMMainOpAccumulate):  # a function
            key = channel_name
            if key is None:
                parsed = nmu.parse_data_name(d.name)
                key = parsed[1] if parsed is not None else "A"
            self._sources.setdefault(key, []).append(d)
            d = self._in_x_range(d)  # only xbgn to xend (#553)
            self._last = (key, d is not None and d.nparray is not None)
            if d is None:
                return True
        self._op.run(d, channel_name)
        return True

    @property
    def can_omit(self) -> bool:
        """A function can leave out the epoch just added (Omit, at the run's
        prompt); an operation can't undo what it changed."""
        return isinstance(self._op, NMMainOpAccumulate)

    def discard_last(self) -> None:
        """Leave the array :meth:`run` just added out of the function's
        outputs and their sources (an epoch omitted from the run, #472)."""
        if self._last is None:
            return
        key, added = self._last
        self._last = None
        sources = self._sources.get(key)
        if sources:
            sources.pop()
            if not sources:
                del self._sources[key]
        self._run_count -= 1
        op = self._op
        if added and op._accum.get(key):
            op._accum[key].pop()
            op._data_names[key].pop()
            if not op._accum[key]:  # the channel's only array: no output for it
                for store in (op._accum, op._data_names, op._xscales, op._yscales):
                    store.pop(key, None)

    def _in_x_range(self, data: NMData) -> NMData | None:
        """*data* from the function's xbgn to xend (a copy, its X start where
        it begins), or *data* itself with no range; None if no points are in
        it."""
        y = data.nparray
        xbgn, xend = self._op.xbgn, self._op.xend
        if y is None or (xbgn == -math.inf and xend == math.inf):
            return data
        xarray = data.xarray
        if xarray is not None and len(xarray) == len(y) and not data.xarray_problem():
            x = np.asarray(xarray, dtype=float)
        else:
            x = data.xscale.start + data.xscale.delta * np.arange(len(y))
        inside = np.nonzero((x >= xbgn) & (x <= xend))[0]
        if inside.size == 0:
            return None
        first, last = int(inside[0]), int(inside[-1])
        xscale = data.xscale.to_dict()
        xscale["start"] = float(x[first])
        return NMData(name=data.name, nparray=np.array(y[first:last + 1], copy=True),
                      xscale=xscale, yscale=data.yscale.to_dict())

    def run_finish(self) -> bool:
        """Finalise the current op with the folder and prefix captured during
        run(): a function's outputs, data series of the folder (#616)."""
        if (self._op.WRITES_OUTPUTS and isinstance(self._run_folder, NMFolder)
                and self._plan is not None):
            self._write_outputs()
        else:
            self._op.run_finish(self._run_folder, self._run_prefix)
        if getattr(self._op, "UPDATES_TEMPLATE", False):
            self._update_templates()
        meta = self.run_meta
        nmh.history(
            "%s: folders=%s, dataseries=%s, channels=%s, epochs=%s"
            % (
                self._op.__class__.__name__,
                meta.get("folders", []),
                meta.get("dataseries", []),
                meta.get("channels", []),
                meta.get("epochs", []),
            ),
            path="NMToolMain.run_finish",
        )
        return True

    def _update_templates(self) -> None:
        """After Rescale X, Resample or Interpolate on all of a channel's
        epochs: the channel's own x scale (the template for its new arrays)
        follows, if they now agree (#561)."""
        channels: dict[int, tuple] = {}
        for target in getattr(self, "_targets", []):
            channel, data = target.get("channel"), self._target_data(target)[0]
            if channel is not None and data is not None:
                channels.setdefault(id(channel), (channel, set()))[1].add(id(data))
        for channel, changed in channels.values():
            arrays = list(getattr(channel, "data", []) or [])
            if not arrays or {id(d) for d in arrays} != changed:
                continue  # some epochs not run: left as it is
            scales = {(d.xscale.start, d.xscale.delta, d.xscale.units) for d in arrays}
            if len(scales) != 1:
                continue
            start, delta, units = scales.pop()
            for key, value in (("start", start), ("delta", delta), ("units", units)):
                getattr(channel.xscale, "_set_" + key)(value, log=False)

    # ------------------------------------------------------------------
    # A function's outputs: data series of the folder (#616)

    def _refuse(self, targets: list[dict], run_keys: dict | None = None) -> None:
        refused = self.too_few(targets, run_keys=run_keys)  # e.g. an Average of one array (#630)
        if refused is not None:
            raise ValueError(refused)

    def too_few(self, targets: list[dict], op: NMMainOp | None = None,
                run_keys: dict | None = None) -> str | None:
        """Why *op* (the current function's, if None) can't run on *targets*:
        one combining arrays (Average, Sum, SumSqr, Min, Max, Concatenate)
        needs 2 or more per channel (#630; of one, a copy), e.g. "Average
        needs 2 or more arrays; the selection has 1 (RecordA1): choose a Data
        Set or an Epoch Set, or use Copy for a copy". *run_keys* (the run's Data Set, Epoch Set or
        Group, as :meth:`run_selection` makes them) tailor the advice, e.g.
        "add arrays to Set1, or choose another Data Set". None if it can (or
        there are none)."""
        op = self._op if op is None else op
        need = getattr(op, "MIN_ARRAYS", 1)
        if need < 2:
            return None
        by_channel: dict[str, list[str]] = {}
        for target in targets:
            data = self._target_data(target)[0]
            if data is not None:
                by_channel.setdefault(self._channel_key(target, data), []).append(data.name)
        short = {c: names for c, names in by_channel.items() if len(names) < need}
        if not short:
            return None
        counts = {len(names) for names in short.values()}
        if len(by_channel) == 1:
            has = "the selection has"
        elif len(short) == len(by_channel) and len(counts) == 1:
            has = "each channel has"
        else:
            channel = next(iter(short))
            short, has = {channel: short[channel]}, "channel %s has" % channel
        names = [name for listed in short.values() for name in listed]
        text = "%s needs %d or more arrays; %s %d (%s)" % (
            op_title(op), need, has, len(next(iter(short.values()))), ", ".join(names))
        advice = self._too_few_advice(targets, run_keys or {})
        return text + (": " + advice if advice else "")

    @staticmethod
    def _too_few_advice(targets: list[dict], run_keys: dict) -> str | None:
        """What to do about too few arrays, by what was chosen: a Data Set,
        an Epoch Set or a Group (add to it, or choose another), nothing (choose
        a set), or all of a data series' epochs (nothing to choose: None)."""
        data_set = run_keys.get("data")
        if is_all_data(data_set):  # every array (#644): there's only one
            return "the folder has only one array"
        if isinstance(data_set, str):
            return "add arrays to %s, or choose another Data Set" % data_set
        if run_keys.get("group") is not None:
            return "choose another Group or Epoch Set"
        epoch = run_keys.get("epoch")
        if isinstance(epoch, str) and epoch.lower() == "all":
            return None
        series = next((t.get("dataseries") for t in targets
                       if t.get("dataseries") is not None), None)
        if series is not None and epoch in series.epochs.sets:
            return "add epochs to %s, or choose another Epoch Set" % epoch
        return "choose a Data Set or an Epoch Set, or use Copy for a copy"  # (#631)

    @staticmethod
    def combines(op: NMMainOp) -> bool:
        """*op* makes an output per channel of the arrays it combines
        (Average...; a Histogram of them all), not one per array."""
        return isinstance(op, NMMainOpAccumulate) or (
            isinstance(op, NMMainOpHistogram) and op.combine == "all")

    def output_plan(self, targets: list[dict], run_keys: dict | None = None,
                    prefix: str | None = None, op: NMMainOp | None = None) -> dict:
        """What the current function would name its outputs, run on
        *targets*: a dict of "prefix" (e.g. "Avg_Record_S1_"), "suggested"
        (the prefix it would choose), "names" (the outputs) and "name_of"
        (for the op). *prefix*: the run's own, instead of the suggested;
        *op*: another function's (e.g. Main1's form's, before it's run).

        Raises:
            ValueError: For a prefix that clashes: arrays Main didn't make,
                or (Overwrite off) Main outputs made another way.
        """
        op = op if op is not None else self._op
        folder = next((t.get("folder") for t in targets if t.get("folder") is not None), None)
        series = next((t.get("dataseries") for t in targets
                       if t.get("dataseries") is not None), None)
        if folder is None:
            raise ValueError("no folder to save the outputs in")
        params = _key_params(op)
        if self.combines(op):
            return self._combined_plan(op, folder, series, targets, run_keys, prefix, params)
        return self._per_array_plan(op, folder, targets, prefix, params)

    def suggested_prefix(self, targets: list[dict], run_keys: dict | None = None,
                         op: NMMainOp | None = None) -> str | None:
        """The prefix the function would choose for its outputs on
        *targets* (:meth:`output_plan`), even if it clashes."""
        try:
            return self.output_plan(targets, run_keys, None, op)["suggested"]
        except OutputClash as error:
            return error.suggested

    @staticmethod
    def _channel_key(target: dict, data: NMData) -> str:
        channel = target.get("channel")
        if channel is not None:
            return channel.name
        parsed = nmu.parse_data_name(data.name)
        return parsed[1] if parsed is not None else "A"

    def _combined_plan(self, op, folder, series, targets, run_keys, prefix, params) -> dict:
        """Average...: ``<function>_<data series>_<selection>_`` + channel +
        epoch, an epoch per run."""
        epochs = list(dict.fromkeys(t["epoch"].name for t in targets
                                    if t.get("epoch") is not None))
        code = selection_code(run_keys or {}, series, folder, epochs)
        if series is None:
            # Arrays without a Data Set: no code (Avg_Data_, as Stats_Data_0,
            # #628); the key still says "selection" (an Average's, Main2)
            stem, selection = DATA_STEM, code or "arrays"
        else:
            stem = series.name
            code = selection = code or "Sel"
        suggested = re.sub(r"_{2,}", "_", "%s%s_%s_" % (op.out_prefix, stem, code or ""))
        chosen = prefix or suggested
        key = "%s %s; from %s, selection %s" % (MAIN_NOTE, params, stem, selection)
        channels = []
        for target in targets:
            data = self._target_data(target)[0]
            if data is not None:
                key_c = self._channel_key(target, data)
                if key_c not in channels:
                    channels.append(key_c)
        try:
            members = self._members(folder, chosen)
            self._refuse_not_main(chosen, members)
            others = [d for d in members.values() if main_key(d) != key]
            if others and not self._overwrite:
                raise ValueError(
                    "%s holds outputs made another way (%s): change the prefix, or turn "
                    "on Overwrite to replace them" % (chosen, _key_text(main_key(others[0]))))
            used = [nmu.parse_data_name(name)[2] for name in members]
            epoch = 0 if not used else max(used) if self._overwrite else max(used) + 1
            names = {c: "%s%s%d" % (chosen, c, epoch) for c in channels}
            for name in names.values():
                self._check_name(folder, chosen, name, epoch)
                if isinstance(op, NMMainOpAverage):
                    for companion, on in zip(COMPANIONS, (op.compute_stdv, op.compute_var,
                                                          op.compute_sem)):
                        existing = folder.data.get(companion + name) if on else None
                        if existing is not None and not made_by_main(existing):
                            raise ValueError("%s exists and isn't a Main output: change "
                                             "the prefix" % existing.name)
        except OutputClash:
            raise
        except ValueError as error:
            raise OutputClash(str(error), suggested) from None
        return {"prefix": chosen, "suggested": suggested, "key": key, "epoch": epoch,
                "names": list(names.values()),
                "name_of": lambda channel, _data: "%s%s%d" % (chosen, channel or "A", epoch)}

    def _per_array_plan(self, op, folder, targets, prefix, params) -> dict:
        """Inequality...: the function's prefix before each array's name,
        keeping its epoch (IQ_RecordA3); the next run number when its names
        are taken (IQ1_RecordA3, as Spike's SPK1_), unless Overwrite."""
        sources = []  # (data, (series prefix, channel, epoch) or None)
        for target in targets:
            data = self._target_data(target)[0]
            if data is not None:
                sources.append((data, nmu.parse_data_name(data.name)))
        stems = list(dict.fromkeys(p[0] for _d, p in sources if p is not None))
        if prefix is not None and (len(stems) != 1 or any(p is None for _d, p in sources)):
            raise OutputClash("an output prefix is for arrays of one data series "
                              "(e.g. RecordA0, RecordA1...)", None)
        chosen: dict[str, str] = {}  # series prefix: output prefix
        keys = {}
        for stem in stems:  # the next free run number (#616)
            keys[stem] = "%s %s; from %s" % (MAIN_NOTE, params, stem)
            ours = [(p[1], p[2]) for _d, p in sources if p is not None and p[0] == stem]
            number = 0
            while self._per_array_clash(folder, numbered_prefix(op.out_prefix, number) + stem,
                                        keys[stem], ours, refuse=False):
                number += 1
            chosen[stem] = numbered_prefix(op.out_prefix, number) + stem
        suggested = next(iter(chosen.values()), None)
        if prefix is not None:
            stem = stems[0]
            ours = [(p[1], p[2]) for _d, p in sources if p is not None]
            try:
                self._per_array_clash(folder, prefix, keys[stem], ours, refuse=True)
            except ValueError as error:
                raise OutputClash(str(error), suggested) from None
            chosen[stem] = prefix
        names = {}
        for data, parsed in sources:
            if parsed is None:  # not prefix + channel + epoch: e.g. IQ_myarray
                name = op.out_prefix + data.name
                existing = folder.data.get(name)
                if existing is not None and (not made_by_main(existing) or not self._overwrite):
                    raise OutputClash("%s exists: %s" % (name, "turn on Overwrite to replace "
                                      "it" if made_by_main(existing) else "it isn't a Main "
                                      "output"), suggested)
            else:
                name = "%s%s%d" % (chosen[parsed[0]], parsed[1], parsed[2])
            names[data.name] = name
        first = next(iter(chosen.values()), None)
        return {"prefix": first, "suggested": suggested, "key": None,
                "names": list(names.values()),
                "name_of": lambda _channel, data: names.get(data.name, op.out_prefix + data.name)}

    def _per_array_clash(self, folder, candidate: str, key: str, ours: list,
                         refuse: bool) -> bool:
        """*candidate* can't take this run's outputs (*ours*: their channels
        and epochs): True, or ValueError if *refuse*."""
        members = self._members(folder, candidate)
        try:
            self._refuse_not_main(candidate, members)
        except ValueError:
            if refuse:
                raise
            return True
        if not members:
            return False
        for c, e in ours:
            name = "%s%s%d" % (candidate, c, e)
            if nmu.parse_data_name(name) != (candidate, c, e):
                if refuse:
                    raise ValueError("prefix %r: %s isn't prefix + channel + epoch"
                                     % (candidate, name))
                return True
        if self._overwrite:
            return False  # replaced
        others = [d for d in members.values() if main_key(d) != key]
        taken = [n for n in ("%s%s%d" % (candidate, c, e) for c, e in ours)
                 if folder.data.get(n) is not None]
        if not others and not taken:
            return False  # the same settings, other epochs: joined
        if refuse:
            raise ValueError(
                "%s %s: change the prefix, or turn on Overwrite to replace them" % (
                    candidate, "already has " + ", ".join(taken[:3]) if taken else
                    "holds outputs made another way (%s)" % _key_text(main_key(others[0]))))
        return True

    @staticmethod
    def _members(folder, prefix: str) -> dict:
        """*folder*'s arrays named *prefix* + channel + epoch (any case)."""
        members = {}
        for name in folder.data.keys():
            parsed = nmu.parse_data_name(name)
            if parsed is not None and parsed[0].lower() == prefix.lower():
                members[name] = folder.data.get(name)
        return members

    @staticmethod
    def _refuse_not_main(prefix: str, members: dict) -> None:
        """Never Main's outputs among arrays it didn't make (e.g. Record)."""
        for name, data in members.items():
            if not made_by_main(data):
                raise ValueError("%s is not a Main output data series (%s): change "
                                 "the prefix" % (prefix, name))

    @staticmethod
    def _check_name(folder, prefix: str, name: str, epoch: int) -> None:
        parsed = nmu.parse_data_name(name)
        if parsed is None or parsed[0] != prefix or parsed[2] != epoch:
            raise ValueError("prefix %r: %s isn't prefix + channel + epoch" % (prefix, name))

    def _write_outputs(self) -> None:
        """The function's outputs in the folder, noted with how they were
        made, each kind a data series (#616)."""
        folder = self._run_folder
        self._op.run_finish(folder, self._run_prefix)
        names = [n for n in self._output_names() if folder.data.get(n) is not None]
        if isinstance(self._op, NMMainOpAverage):  # its Stdv_, Var_, SEM_ (#571)
            names += [c + n for n in list(names) for c in COMPANIONS
                      if folder.data.get(c + n) is not None
                      and c + n not in names and self._computed(c)]
        note = self._run_note()
        for name in names:
            folder.data[name].notes.add(note, readonly=True)  # how it was made
        self._outputs = names
        series: dict[str, dict] = {}
        for name in names:
            parsed = nmu.parse_data_name(name)
            if parsed is not None:
                series.setdefault(parsed[0], {})[(parsed[1], parsed[2])] = folder.data[name]
        for prefix, matches in series.items():
            folder.build_dataseries(prefix, matches, quiet=True, by_number=True)
        self._output_series = list(series)
        # Which arrays each output was made from (e.g. to plot them behind it)
        if self.combines(self._op):
            for name in names:
                channel = self._output_channel(name)
                if channel in self._sources:
                    folder.sources[name] = list(self._sources[channel])

    def _computed(self, companion: str) -> bool:
        op = self._op
        return {"Stdv_": op.compute_stdv, "Var_": op.compute_var,
                "SEM_": op.compute_sem}.get(companion, False)

    def _output_names(self) -> list[str]:
        """The names of the arrays the function wrote this run: a channel
        each (Average...), or Inequality's and Histogram's (#563)."""
        names = getattr(self._op, "output_names", None)
        if names is not None:
            return list(names)
        return list(self._op.results.values())

    def _output_channel(self, name: str) -> str | None:
        parsed = nmu.parse_data_name(name)
        return parsed[1] if parsed is not None else None

    def _run_note(self) -> str:
        """How the outputs were made, e.g. "NMMain: Average(ignore_nans=True,
        ...); from Record, selection All; Record, channels A, B, epochs all
        (n=6)": its first two parts say which outputs a later run may join."""
        plan = self._plan or {}
        key = plan.get("key")
        if key is None:  # an output per array: its source series
            key = "%s %s; from %s" % (MAIN_NOTE, _key_params(self._op),
                                      self._run_prefix or DATA_STEM)
        params = self._op._op_params_str() or ""
        extras = ", ".join(re.findall(r"compute_\w+=True", params))  # its Stdv_...
        return "%s; %s%s" % (key, self._run_scope(self._run_count),
                             "; " + extras if extras else "")


def numbered_prefix(prefix: str, number: int) -> str:
    """An output prefix with run *number* (not 0), before its "_": e.g.
    IQ_, 1: IQ1_ (IQ1_RecordA3), as Spike's waveforms' SPK1_."""
    if number == 0:
        return prefix
    if prefix.endswith("_"):
        return "%s%d_" % (prefix[:-1], number)
    return "%s%d" % (prefix, number)


def op_title(op: NMMainOp) -> str:
    """*op*'s name as Main1 lists it, e.g. "Average", "SumSqr"."""
    return type(op).__name__.replace("NMMainOp", "")


def _key_params(op: NMMainOp) -> str:
    """*op* and the settings that make its outputs what they are, e.g.
    "Average(ignore_nans=True)": not Average's Stdv_, Var_ and SEM_, which
    are outputs beside them (#571)."""
    params = re.sub(r",?\s*compute_\w+=(True|False)", "", op._op_params_str() or "")
    return "%s(%s)" % (op_title(op), params.strip(", "))


def _key_text(key: str | None) -> str:
    """A Main note's key, as said in a refusal, e.g. "Average(...) from
    Record, selection S1"."""
    return (key or "")[len(MAIN_NOTE):].strip().replace("; ", " ")
