# -*- coding: utf-8 -*-
"""
NMDataSeries module for managing data series with channels and epochs.

A data series represents a collection of data where names follow the pattern:
RecordA0, RecordA1... where "Record" is the prefix, "A" is the channel,
and "0" is the epoch number.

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
import copy
import datetime
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyneuromatic.core.nm_data import NMData

from pyneuromatic.core.nm_object import NMObject
from pyneuromatic.core.nm_object_container import NMObjectContainer
from pyneuromatic.core.nm_channel import NMChannel, NMChannelContainer
from pyneuromatic.core.nm_epoch import DEFAULT_EPOCH_SETS, NMEpoch, NMEpochContainer
from pyneuromatic.core.nm_notes import NMNotes
import pyneuromatic.core.nm_command_history as nmch
import pyneuromatic.core.nm_history as nmh
import pyneuromatic.core.nm_configurations as nmc
import pyneuromatic.core.nm_utilities as nmu


"""
NM class tree:

NMManager (NMObject, root)
    NMFolderContainer
        NMFolder (folder0, folder1...)
                NMDataContainer
                    NMData (recordA0, recordA1... avgA0, avgB0)
                NMDataSeriesContainer
                    NMDataSeries (record, avg...)
                        NMChannelContainer
                            NMChannel (A, B, C...)
                        NMEpochContainer
                            NMEpoch (E0, E1, E2...)
DataSeries:
      E0  E1  E2... (epochs)
Ch A  A0  A1  A2...
Ch B  B0  B1  B2...
.
.
.
"""


class NMDataSeries(NMObject):
    """
    NM DataSeries class.

    Coordinates channels and epochs for a data series. Data dimensions
    are managed by individual NMData objects (source of truth) and
    NMChannel objects (defaults/templates for new data).
    """

    # Extend NMObject's special attrs with NMDataSeries's own
    _DEEPCOPY_SPECIAL_ATTRS: frozenset[str] = NMObject._DEEPCOPY_SPECIAL_ATTRS | frozenset({
        "_NMDataSeries__channel_container",
        "_NMDataSeries__epoch_container",
    })

    def __init__(
        self,
        parent: object | None = None,
        name: str = "NMDataSeries0",  # dataseries name/prefix
    ) -> None:
        super().__init__(parent=parent, name=name)

        self.__channel_container: NMChannelContainer = NMChannelContainer(parent=self)
        self.__epoch_container: NMEpochContainer = NMEpochContainer(parent=self)
        self.__locked = False
        self.__notes = NMNotes()  # e.g. what the series recorded
        # Empty epoch sets to start with; SetX excludes its epochs from runs
        for set_name in DEFAULT_EPOCH_SETS:
            self.__epoch_container.sets.add(set_name, quiet=True, history=False)

    # override
    def __eq__(
        self,
        other: object
    ) -> bool:
        if not isinstance(other, NMDataSeries):
            return NotImplemented
        if not super().__eq__(other):
            return False
        if self.__channel_container != other.__channel_container:
            return False
        if self.__epoch_container != other.__epoch_container:
            return False
        if self.__notes != other.__notes:
            return False
        return True

    def __deepcopy__(self, memo: dict) -> NMDataSeries:
        """Support Python's copy.deepcopy() protocol.

        Creates a copy of this NMDataSeries by bypassing __init__ and directly
        setting attributes.

        Args:
            memo: Dictionary to track already copied objects (prevents cycles)

        Returns:
            A deep copy of this NMDataSeries
        """
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result

        # Use the class attribute for special attrs (includes NMObject's attrs)
        special_attrs = cls._DEEPCOPY_SPECIAL_ATTRS

        # Deep copy all attributes that aren't special
        for attr, value in self.__dict__.items():
            if attr not in special_attrs:
                setattr(result, attr, copy.deepcopy(value, memo))

        # Set NMObject's attributes with custom handling
        result._NMObject__created = datetime.datetime.now().isoformat(" ", "seconds")
        result._NMObject__parent = self._NMObject__parent
        result._NMObject__name = self._NMObject__name
        result._container = None
        result._NMObject__copy_of = self

        # Now handle NMDataSeries's special attributes

        # __channel_container: deep copy and update parent
        if isinstance(self._NMDataSeries__channel_container, NMChannelContainer):
            result._NMDataSeries__channel_container = copy.deepcopy(
                self._NMDataSeries__channel_container, memo
            )
            result._NMDataSeries__channel_container._parent = result
        else:
            result._NMDataSeries__channel_container = NMChannelContainer(parent=result)

        # __epoch_container: deep copy and update parent
        if isinstance(self._NMDataSeries__epoch_container, NMEpochContainer):
            result._NMDataSeries__epoch_container = copy.deepcopy(
                self._NMDataSeries__epoch_container, memo
            )
            result._NMDataSeries__epoch_container._parent = result
        else:
            result._NMDataSeries__epoch_container = NMEpochContainer(parent=result)

        return result

    # override
    @property
    def parameters(self) -> dict[str, object]:
        k = super().parameters
        k.update({"locked": self.__locked})
        return k

    @property
    def locked(self) -> bool:
        """True if this series' data must not be renamed or deleted.

        Series created by the file readers start locked, protecting raw
        recordings; series built from data in the folder start unlocked.
        """
        return self.__locked

    @locked.setter
    def locked(self, locked: bool) -> None:
        if not isinstance(locked, bool):
            raise TypeError(nmu.type_error_str(locked, "locked", "boolean"))
        self.__locked = locked
        nmh.history(
            "%s dataseries '%s'" % ("locked" if locked else "unlocked", self.name),
            path=self.history_path,
        )

    # override
    @property
    def content(self) -> dict[str, str]:
        k = super().content
        k.update(self.channels.content)
        k.update(self.epochs.content)
        return k

    @property
    def notes(self) -> NMNotes:
        """Return notes for this data series."""
        return self.__notes.set_owner(self)

    @property
    def channels(self) -> NMChannelContainer:
        return self.__channel_container

    @property
    def epochs(self) -> NMEpochContainer:
        return self.__epoch_container

    def get_selected(
        self,
        get_keys: bool = False
    ) -> list[NMData] | list[str]:
        """Get data at the intersection of selected channel and epoch.

        Returns:
            List of NMData objects (or their names if get_keys=True) that
            belong to both the selected channel and selected epoch.
        """
        if not self.channels.selected_name:
            return []
        c = self.channels.selected_value
        if c is None:
            return []
        if not self.epochs.selected_name:
            return []
        e = self.epochs.selected_value
        if e is None:
            return []

        dlist: list = []
        for d in e.data:
            if d in c.data:
                if get_keys:
                    dlist.append(d.name)
                else:
                    dlist.append(d)
        return dlist

    def get_data_for_epochs(
        self,
        epoch_names: list[str],
        channel: str | None = None,
        get_keys: bool = False,
    ) -> list["NMData"] | list[str]:
        """Get NMData for a list of epoch names and a channel.

        Args:
            epoch_names: List of epoch names (e.g. ["E0", "E2", "E5"]).
            channel: Channel name (e.g. "A"). If None, uses selected channel.
            get_keys: If True, return data names instead of NMData objects.

        Returns:
            List of NMData objects (or their names if get_keys=True), in the
            same order as epoch_names. Epochs with no data at the channel are
            silently skipped.

        Raises:
            TypeError: If epoch_names is not a list.
            KeyError: If channel is specified but does not exist.
        """
        if not isinstance(epoch_names, list):
            raise TypeError(nmu.type_error_str(epoch_names, "epoch_names", "list"))
        if channel is not None:
            c = self.channels.get(channel)
            if c is None:
                raise KeyError("channel '%s' does not exist" % channel)
        found = self.epoch_data_map(channel)
        result: list = []
        for epoch_name in epoch_names:
            key = self.epochs._getkey(epoch_name)
            d = found.get(key) if key is not None else None
            if d is not None:
                result.append(d.name if get_keys else d)
        return result

    def get_data(
        self,
        channel: str | None = None,
        epoch: str | None = None
    ) -> NMData | None:
        """Get data at the intersection of a channel and epoch.

        Args:
            channel: Channel name (e.g., "A"). If None, uses selected channel.
            epoch: Epoch name (e.g., "E0"). If None, uses selected epoch.

        Returns:
            NMData object at the intersection, or None if not found.
        """
        if channel is None:
            c = self.channels.selected_value
        else:
            c = self.channels.get(channel)
        if c is None:
            return None

        if epoch is None:
            e = self.epochs.selected_value
        else:
            e = self.epochs.get(epoch)
        if e is None:
            return None

        # Identity, not ==: NMData.__eq__ compares contents. Scan the epoch's
        # list (one array per channel), not the channel's (one per epoch)
        channel_ids = None
        for d in e.data:
            if channel_ids is None:
                if len(e.data) == 1:
                    return d if any(x is d for x in c.data) else None
                channel_ids = {id(x) for x in c.data}
            if id(d) in channel_ids:
                return d
        return None

    def epoch_data_map(self, channel: str | None = None) -> dict[str, "NMData"]:
        """Map each epoch name to its data for *channel*, in one pass.

        Much faster than calling :meth:`get_data` for every epoch of a long
        series. Epochs with no data at the channel are left out.

        Args:
            channel: Channel name (e.g. "A"). If None, uses selected channel.
        """
        c = self.channels.selected_value if channel is None else self.channels.get(channel)
        if c is None:
            return {}
        in_channel = {id(d) for d in c.data}
        result: dict[str, NMData] = {}
        for name, epoch in self.epochs.items():
            for d in epoch.data:
                if id(d) in in_channel:
                    result[name] = d
                    break
        return result

    # =========================================================================
    # Bulk scale utility methods
    #
    # These methods provide convenient ways to set scale properties across
    # multiple data objects. NMData remains the source of truth for scales.
    # =========================================================================

    @staticmethod
    def _channel_arg(channel: str | None) -> str:
        return "" if channel is None else ", channel=%r" % channel

    def _record_or_note(self, call: str, note: str, quiet: bool) -> None:
        """Record *call* (e.g. "set_xstart(-1.0)") on this series; when it
        can't be (not in a manager, or command recording off), write *note*
        instead (#441). One entry for the series, not one per array (#685)."""
        path = self._nm_obj_path
        if path is not None and nmch.get_command_history().enabled:
            nmch.add_nm_command("%s.%s" % (path, call))
        else:
            nmh.history(note, path=self.history_path, quiet=quiet)

    @nmch.records_command
    def set_scales(
        self,
        xstart: float | None = None,
        xdelta: float | None = None,
        xlabel: str | None = None,
        xunits: str | None = None,
        ylabel: str | None = None,
        yunits: str | None = None,
        channel: str | None = None,
    ) -> None:
        """Set any of the x and y scale values (None: unchanged) of this
        series' arrays, or of one *channel*'s (and that channel's own scale,
        the template for its new arrays), as Edit Scales does: one command."""
        values = {"xstart": xstart, "xdelta": xdelta, "xlabel": xlabel,
                  "xunits": xunits, "ylabel": ylabel, "yunits": yunits}
        given = {k: v for k, v in values.items() if v is not None}
        setters = {"xstart": self.set_xstart, "xdelta": self.set_xdelta,
                   "xlabel": self.set_xlabel, "xunits": self.set_xunits,
                   "ylabel": self.set_ylabel, "yunits": self.set_yunits}
        for key, value in given.items():
            setters[key](value, channel=channel)
            if channel is not None:  # the channel's own scale too
                ch = self.channels[channel]
                scale = ch.xscale if key[0] == "x" else ch.yscale
                getattr(scale, "_set_" + key[1:])(value, log=False)
        if given:
            self._record_or_note(
                "set_scales(%s%s)" % (", ".join("%s=%r" % kv for kv in given.items()),
                                      self._channel_arg(channel)),
                "set scales %s" % ", ".join("%s=%r" % kv for kv in given.items()), True)

    @nmch.records_command
    def set_xstart(
        self,
        value: float | int,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Set x-axis start value on data in this series.

        Args:
            value: The x-start value to set.
            channel: If specified, only set for this channel. If None, set for all.

        Returns:
            Number of data objects modified.
        """
        self._check_unlocked()
        if not isinstance(value, (float, int)) or isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "value", "number"))

        count = 0
        for ch in self._iter_channels(channel):
            for data in ch.data:
                data.xscale._set_start(value, log=False)
                count += 1
        if count > 0:
            ch_str = channel if channel else "all"
            self._record_or_note("set_xstart(%r%s)" % (value, self._channel_arg(channel)),
                                 "set xstart=%s, channel=%s, n=%d" % (value, ch_str, count), quiet)
        return count

    @nmch.records_command
    def set_xstart_continuous(
        self,
        gap: float | int = 0.0,
        start: float | int = 0.0,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Continuous x (#685): each epoch starts where the previous one
        ends, plus *gap*, so the epochs of a recording saved in chunks read
        as one recording (e.g. 1000 ms epochs: E0 at 0, E1 at 1000, E2 at
        2000...). Epochs in the series' order; an epoch ends at its start +
        its points × delta.

        Args:
            gap: The time between one epoch's end and the next one's start
                (x units; 0: none), e.g. a pause between chunks.
            start: The first epoch's start.
            channel: If specified, only this channel's arrays. If None, all.

        Returns:
            Number of data objects modified.

        Raises:
            ValueError: If *gap* is less than 0, or an array takes its x
                values from an x array (start isn't used).
        """
        self._check_unlocked()
        for key, value in (("gap", gap), ("start", start)):
            if not isinstance(value, (float, int)) or isinstance(value, bool):
                raise TypeError(nmu.type_error_str(value, key, "number"))
            if not math.isfinite(value):
                raise ValueError("%s must be a number, not %r" % (key, value))
        if gap < 0:
            raise ValueError("gap must be 0 or more, not %r" % gap)
        channels = list(self._iter_channels(channel))
        runs = [list(self.epoch_data_map(ch.name).values()) for ch in channels]
        for arrays in runs:  # all or nothing
            for data in arrays:
                if data.xarray is not None:
                    raise ValueError(
                        "'%s' takes its x values from an x array: no start to set"
                        % data.name)
        count = 0
        for arrays in runs:
            x = float(start)
            for data in arrays:
                data.xscale._set_start(x, log=False)
                n = data.nparray.size if data.nparray is not None else 0
                x = x + n * data.xscale.delta + gap
                count += 1
        if count > 0:
            ch_str = channel if channel else "all"
            args = ["%s=%r" % (k, v) for k, v in (("gap", gap), ("start", start)) if v != 0]
            if channel is not None:
                args.append("channel=%r" % channel)
            self._record_or_note(
                "set_xstart_continuous(%s)" % ", ".join(args),
                "set xstart continuous gap=%s, start=%s, channel=%s, n=%d"
                % (gap, start, ch_str, count), quiet)
        return count

    def xstart_gap(self, channel: str | None = None) -> float | None:
        """The gap between epochs if their x is continuous (#685): each
        epoch starts where the previous one ends, plus the same gap (0:
        none); else None (e.g. every epoch from 0). Within a thousandth of
        a sample interval. Needs two epochs or more (a channel with one
        doesn't count); every channel's alike, unless *channel* is given."""
        gaps: list[float] = []
        tolerance = 0.0
        for ch in self._iter_channels(channel):
            arrays = list(self.epoch_data_map(ch.name).values())
            for previous, data in zip(arrays, arrays[1:]):
                if previous.xarray is not None or data.xarray is not None \
                        or previous.nparray is None:
                    return None
                delta = previous.xscale.delta
                tolerance = max(tolerance, abs(delta) * 1e-3)
                end = previous.xscale.start + previous.nparray.size * delta
                gaps.append(data.xscale.start - end)
        if not gaps:
            return None
        gap = gaps[0]
        if gap < -tolerance or any(abs(g - gap) > tolerance for g in gaps):
            return None
        return 0.0 if abs(gap) <= tolerance else gap

    @nmch.records_command
    def set_xarray(
        self,
        source,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Use *source*'s values (an NMData) as the x values of this series'
        arrays, or of one *channel*; None goes back to x start and delta.

        A reference, not a copy: changing *source* changes the x values (no
        extra memory), and deleting it is refused while in use. Every array
        is checked before any is changed.

        Returns:
            Number of data objects modified.

        Raises:
            ValueError: If *source* has no numeric values, values that don't
                increase, or a different number of points than an array.
        """
        from pyneuromatic.core.nm_data import check_xarray

        self._check_unlocked()
        arrays = [d for ch in self._iter_channels(channel) for d in ch.data]
        if source is not None:
            for data in arrays:  # all or nothing
                if data is source:
                    raise ValueError("'%s' can't be its own x array" % data.name)
                check_xarray(source, data)
        for data in arrays:
            data.set_xarray_from(source)
        if arrays:
            from pyneuromatic.core.nm_data import nm_ref
            ch_str = channel if channel else "all"
            name = source.name if source is not None else None
            self._record_or_note("set_xarray(%s%s)" % (nm_ref(source), self._channel_arg(channel)),
                                 "set xarray=%s, channel=%s, n=%d" % (name, ch_str, len(arrays)),
                                 quiet)
        return len(arrays)

    @nmch.records_command
    def set_xdelta(
        self,
        value: float | int,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Set x-axis delta (sample interval) on data in this series.

        Args:
            value: The x-delta value to set.
            channel: If specified, only set for this channel. If None, set for all.

        Returns:
            Number of data objects modified.
        """
        self._check_unlocked()
        if not isinstance(value, (float, int)) or isinstance(value, bool):
            raise TypeError(nmu.type_error_str(value, "value", "number"))

        count = 0
        for ch in self._iter_channels(channel):
            for data in ch.data:
                data.xscale._set_delta(value, log=False)
                count += 1
        if count > 0:
            ch_str = channel if channel else "all"
            self._record_or_note("set_xdelta(%r%s)" % (value, self._channel_arg(channel)),
                                 "set xdelta=%s, channel=%s, n=%d" % (value, ch_str, count), quiet)
        return count

    @nmch.records_command
    def set_xlabel(
        self,
        label: str,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Set x-axis label on data in this series.

        Args:
            label: The x-axis label to set.
            channel: If specified, only set for this channel. If None, set for all.

        Returns:
            Number of data objects modified.
        """
        self._check_unlocked()
        if not isinstance(label, str):
            raise TypeError(nmu.type_error_str(label, "label", "string"))

        count = 0
        for ch in self._iter_channels(channel):
            for data in ch.data:
                data.xscale._set_label(label, log=False)
                count += 1
        if count > 0:
            ch_str = channel if channel else "all"
            self._record_or_note("set_xlabel(%r%s)" % (label, self._channel_arg(channel)),
                                 "set xlabel='%s', channel=%s, n=%d" % (label, ch_str, count), quiet)
        return count

    @nmch.records_command
    def set_xunits(
        self,
        units: str,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Set x-axis units on data in this series.

        Args:
            units: The x-axis units to set (e.g., "ms", "s").
            channel: If specified, only set for this channel. If None, set for all.

        Returns:
            Number of data objects modified.
        """
        self._check_unlocked()
        if not isinstance(units, str):
            raise TypeError(nmu.type_error_str(units, "units", "string"))

        count = 0
        for ch in self._iter_channels(channel):
            for data in ch.data:
                data.xscale._set_units(units, log=False)
                count += 1
        if count > 0:
            ch_str = channel if channel else "all"
            self._record_or_note("set_xunits(%r%s)" % (units, self._channel_arg(channel)),
                                 "set xunits='%s', channel=%s, n=%d" % (units, ch_str, count), quiet)
        return count

    @nmch.records_command
    def set_ylabel(
        self,
        label: str,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Set y-axis label on data in this series.

        Args:
            label: The y-axis label to set.
            channel: If specified, only set for this channel. If None, set for all.

        Returns:
            Number of data objects modified.
        """
        self._check_unlocked()
        if not isinstance(label, str):
            raise TypeError(nmu.type_error_str(label, "label", "string"))

        count = 0
        for ch in self._iter_channels(channel):
            for data in ch.data:
                data.yscale._set_label(label, log=False)
                count += 1
        if count > 0:
            ch_str = channel if channel else "all"
            self._record_or_note("set_ylabel(%r%s)" % (label, self._channel_arg(channel)),
                                 "set ylabel='%s', channel=%s, n=%d" % (label, ch_str, count), quiet)
        return count

    @nmch.records_command
    def set_yunits(
        self,
        units: str,
        channel: str | None = None,
        quiet: bool = nmc.QUIET,
    ) -> int:
        """Set y-axis units on data in this series.

        Args:
            units: The y-axis units to set (e.g., "pA", "mV").
            channel: If specified, only set for this channel. If None, set for all.

        Returns:
            Number of data objects modified.
        """
        self._check_unlocked()
        if not isinstance(units, str):
            raise TypeError(nmu.type_error_str(units, "units", "string"))

        count = 0
        for ch in self._iter_channels(channel):
            for data in ch.data:
                data.yscale._set_units(units, log=False)
                count += 1
        if count > 0:
            ch_str = channel if channel else "all"
            self._record_or_note("set_yunits(%r%s)" % (units, self._channel_arg(channel)),
                                 "set yunits='%s', channel=%s, n=%d" % (units, ch_str, count), quiet)
        return count

    def get_xscales_summary(self) -> dict[str, dict]:
        """Get a summary of x-scale values across all channels.

        Useful for checking if all data in a channel share the same x-scale,
        or for diagnostics after processing operations.

        Returns:
            Dict mapping channel names to their x-scale summary:
            {
                "A": {"start": {0.0}, "delta": {0.01}, "uniform": True},
                "B": {"start": {0.0, 0.5}, "delta": {0.02}, "uniform": False},
            }
        """
        result: dict[str, dict] = {}
        for ch_name, channel in self.channels.items():
            if not isinstance(channel, NMChannel):
                continue
            starts: set = set()
            deltas: set = set()
            for data in channel.data:
                starts.add(data.xscale.start)
                deltas.add(data.xscale.delta)
            result[ch_name] = {
                "start": starts,
                "delta": deltas,
                "uniform": len(starts) <= 1 and len(deltas) <= 1
            }
        return result

    def get_yscales_summary(self) -> dict[str, dict]:
        """Get a summary of y-scale values across all channels.

        Returns:
            Dict mapping channel names to their y-scale summary:
            {
                "A": {"label": {"current"}, "units": {"pA"}},
                "B": {"label": {"voltage"}, "units": {"mV"}},
            }
        """
        result: dict[str, dict] = {}
        for ch_name, channel in self.channels.items():
            if not isinstance(channel, NMChannel):
                continue
            labels: set = set()
            units: set = set()
            for data in channel.data:
                if data.yscale.label:
                    labels.add(data.yscale.label)
                if data.yscale.units:
                    units.add(data.yscale.units)
            result[ch_name] = {
                "label": labels,
                "units": units,
            }
        return result

    def _check_unlocked(self) -> None:
        """Raise RuntimeError if this series is locked."""
        if self.__locked:
            raise RuntimeError("dataseries %r is locked" % self.name)

    def _iter_channels(self, channel: str | None = None):
        """Iterate over channels, optionally filtering to a single channel.

        Args:
            channel: If specified, yield only this channel. If None, yield all.

        Yields:
            NMChannel objects.

        Raises:
            KeyError: If specified channel does not exist.
        """
        if channel is not None:
            c = self.channels.get(channel)
            if c is None:
                raise KeyError(f"channel '{channel}' does not exist")
            if isinstance(c, NMChannel):
                yield c
        else:
            for ch in self.channels.values():
                if isinstance(ch, NMChannel):
                    yield ch


class NMDataSeriesContainer(NMObjectContainer):
    """
    Container of NMDataSeries
    """

    def __init__(
        self,
        parent: object | None = None,
        name: str = "NMDataSeriesContainer0",
    ) -> None:
        super().__init__(
            parent=parent,
            name=name,
            rename_on=False,
            auto_name_prefix="",  # no prefix
            auto_name_seq_format="",
        )

    # override
    @property
    def _nm_cmd_path(self) -> str | None:
        from pyneuromatic.core.nm_folder import NMFolder
        if isinstance(self._parent, NMFolder):
            return '%s.dataseries' % self._parent._nm_cmd_path
        from pyneuromatic.tools.nm_tool_folder import NMToolFolder
        if isinstance(self._parent, NMToolFolder):  # e.g. a Stats subfolder's
            path = self._parent._nm_obj_path
            return None if path is None else '%s.dataseries' % path
        return None

    # override, no super
    def content_type(self) -> str:
        return NMDataSeries.__name__

    # override
    def new(
        self,
        name: str = "",  # dataseries name/prefix
        select: bool = False,
        quiet: bool = nmc.QUIET,
    ) -> NMDataSeries | None:
        name = self._newkey(name)
        # Use self._parent (NMFolder) to skip container in parent chain,
        # consistent with NMFolder, NMData, NMChannel, NMEpoch
        s = NMDataSeries(parent=self._parent, name=name)
        if super()._add(s, select=select, quiet=quiet):
            return s
        return None

    # override, no super
    def duplicate(self):
        raise RuntimeError("dataseries cannot be duplicated")
