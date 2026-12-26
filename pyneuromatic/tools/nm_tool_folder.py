# -*- coding: utf-8 -*-
"""
[Module description].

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

from pyneuromatic.core.nm_data import NMData, NMDataContainer
from pyneuromatic.core.nm_dataseries import NMDataSeries, NMDataSeriesContainer
from pyneuromatic.core.nm_notes import NMNotes
from pyneuromatic.core.nm_object import NMObject
from pyneuromatic.core.nm_object_container import NMObjectContainer
import pyneuromatic.core.nm_command_history as nmch
import pyneuromatic.core.nm_configurations as nmc
import pyneuromatic.core.nm_history as nmh
from pyneuromatic.core.nm_table_export import write_table
import pyneuromatic.core.nm_utilities as nmu


class NMToolFolder(NMObject):
    """
    NM Data Folder class
    """

    # Extend NMObject's special attrs with NMToolFolder's own
    _DEEPCOPY_SPECIAL_ATTRS: frozenset[str] = NMObject._DEEPCOPY_SPECIAL_ATTRS | frozenset({
        "_NMToolFolder__data_container",
        "_NMToolFolder__dataseries_container",
        "_NMToolFolder__dataseries",
        "_NMToolFolder__sources",
    })

    def __init__(
        self,
        parent: object | None = None,
        name: str = "NMToolFolder0",
    ) -> None:
        super().__init__(parent=parent, name=name)

        self.__data_container: NMDataContainer = NMDataContainer(parent=self)
        self.__dataseries: NMDataSeriesContainer = NMDataSeriesContainer(parent=self)
        # How the results were made (e.g. a tool's settings), as on a folder
        self.__notes = NMNotes()
        # The arrays each result was made from, by its name (e.g. a Main
        # average's epochs, to plot behind it, #553)
        self.__sources: dict[str, list[NMData]] = {}

    # override
    def __eq__(
        self,
        other: object
    ) -> bool:
        if not isinstance(other, NMToolFolder):
            return NotImplemented
        if not super().__eq__(other):
            return False
        if self.__data_container != other.data:
            return False
        if self.notes != other.notes:
            return False
        return True

    def __deepcopy__(self, memo: dict) -> NMToolFolder:
        """Support Python's copy.deepcopy() protocol.

        Creates a copy of this NMToolFolder by bypassing __init__ and directly
        setting attributes.

        Args:
            memo: Dictionary to track already copied objects (prevents cycles)

        Returns:
            A deep copy of this NMToolFolder
        """
        import datetime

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

        # Now handle NMToolFolder's special attributes

        # __data_container: deep copy and update parent
        if self._NMToolFolder__data_container is not None:
            result._NMToolFolder__data_container = copy.deepcopy(
                self._NMToolFolder__data_container, memo
            )
            result._NMToolFolder__data_container._parent = result
        else:
            result._NMToolFolder__data_container = NMDataContainer(parent=result)

        # __sources: the same arrays (references, not copies)
        result._NMToolFolder__sources = {
            name: list(arrays) for name, arrays in self.sources.items()}

        # __dataseries: deep copy and update parent
        if self._NMToolFolder__dataseries is not None:
            result._NMToolFolder__dataseries = copy.deepcopy(
                self._NMToolFolder__dataseries, memo
            )
            result._NMToolFolder__dataseries._parent = result
        else:
            result._NMToolFolder__dataseries = NMDataSeriesContainer(parent=result)

        return result

    @property
    def sources(self) -> dict[str, list[NMData]]:
        """The arrays each result was made from, by the result's name (e.g.
        ``{"MN_Avg_RecordA": [RecordA0, RecordA1, ...]}``, #553)."""
        sources = getattr(self, "_NMToolFolder__sources", None)
        if sources is None:  # e.g. made before tool folders kept them
            sources = self.__sources = {}
        return sources

    @property
    def notes(self) -> NMNotes:
        """Notes for this results folder (e.g. how a tool's run was made)."""
        notes = getattr(self, "_NMToolFolder__notes", None)
        if notes is None:  # e.g. made before tool folders kept notes
            notes = self.__notes = NMNotes()
        return notes.set_owner(self)  # for a command's path (#510)

    # override
    @property
    def content(self) -> dict[str, str]:
        k = super().content
        if self.__data_container is not None:
            k.update(self.__data_container.content)
        return k

    @property
    def data(self) -> NMDataContainer | None:
        return self.__data_container

    @property
    def dataseries(self) -> NMDataSeriesContainer:
        return self.__dataseries

    def build_dataseries(
        self,
        prefix: str,
        matches: dict[tuple[str, int], NMData],
    ) -> NMDataSeries | None:
        """Build or extend an :class:`~pyneuromatic.core.nm_dataseries.NMDataSeries`
        from an explicit matches mapping.

        Creates the dataseries if it does not yet exist, then creates any
        channels and epochs not already present, and links each NMData to its
        channel and epoch.  Already-linked data is silently skipped so this
        method is safe to call on an existing dataseries.

        Modelled on :meth:`~pyneuromatic.core.nm_folder.NMFolder.build_dataseries`.

        Args:
            prefix:  Dataseries name (e.g. ``"SPK_"``).
            matches: Mapping of ``(channel_char, epoch_num) -> NMData``.
                Channel chars must be single uppercase letters (e.g. ``"A"``);
                epoch numbers are zero-based integers.

        Returns:
            The :class:`~pyneuromatic.core.nm_dataseries.NMDataSeries` (new or
            updated), or ``None`` if *matches* is empty.
        """
        if not matches:
            return None

        is_new = prefix not in self.__dataseries
        if is_new:
            ds = self.__dataseries.new(name=prefix, quiet=True)
            if ds is None:
                return None
            channel_map: dict[str, object] = {}
            epoch_map: dict[int, object] = {}
        else:
            ds = self.__dataseries.get(prefix)
            channel_map = {
                ch_name: ds.channels.get(ch_name) for ch_name in ds.channels
            }
            epoch_map = {}
            for ep_name in ds.epochs:
                try:
                    epoch_map[int(ep_name[1:])] = ds.epochs.get(ep_name)
                except (ValueError, IndexError):
                    pass

        channel_chars = sorted(set(ch for ch, _ in matches.keys()))
        epoch_nums = sorted(set(ep for _, ep in matches.keys()))

        for ch_char in channel_chars:
            if ch_char not in channel_map:
                ch = ds.channels.new(quiet=True)
                if ch is not None:
                    channel_map[ch_char] = ch

        for ep_num in epoch_nums:
            if ep_num not in epoch_map:
                ep = ds.epochs.new(quiet=True)
                if ep is not None:
                    epoch_map[ep_num] = ep

        # Already linked: by identity, a set each (not `in` a list, which
        # compares arrays' contents one by one: slow for thousands, #530)
        linked: dict[int, set[int]] = {}

        def link(owner, data) -> None:
            ids = linked.get(id(owner))
            if ids is None:
                ids = linked[id(owner)] = {id(d) for d in owner.data}
            if id(data) not in ids:
                owner.data.append(data)
                ids.add(id(data))

        for (ch_char, ep_num), data in matches.items():
            ch = channel_map.get(ch_char)
            ep = epoch_map.get(ep_num)
            if ch is not None:
                link(ch, data)
            if ep is not None:
                link(ep, data)

        return ds

    def _array(self, name: str) -> NMData | None:
        """Array *name*: this subfolder's, else its folder's (e.g. Spike's
        waveforms, #617)."""
        data = self.data.get(name)
        if data is None:
            folder_data = getattr(self._parent, "data", None)
            data = folder_data.get(name) if folder_data is not None else None
        return data

    @nmch.records_command
    def export_table(self, path: str, names: list[str], rows: str | None = None,
                     fmt: str | None = None, quiet: bool = nmc.QUIET) -> tuple[int, int]:
        """Write arrays *names* as a table's columns to file *path* (#610):
        CSV, or tab-separated text (.tsv, .txt), as the Table's ⋯ ›
        Export… does for a tool's tables (Stats2, Spike2, Event2, Fit2).

        Args:
            path: The file (overwritten).
            names: The arrays, a column each: this subfolder's, else its
                folder's (e.g. waveforms).
            rows: The row column: "x" (the first array's x values), an
                array labelling the rows (e.g. "ST_data_names", a
                histogram's "H_..._edges"), or None.
            fmt: "csv" or "tsv"; None: by the suffix.

        Returns:
            (columns, rows) written.
        """
        arrays = []
        for name in names:
            data = self._array(name)
            if data is None:
                raise ValueError(f"{self.name}: no array {name!r}")
            arrays.append(data)
        shape = write_table(path, arrays, rows=rows, lookup=self._array, fmt=fmt)
        nmh.history("exported %d columns x %d rows to %s" % (*shape, path),
                    path=self.history_path, quiet=quiet)
        parent = getattr(self._parent, "_nm_cmd_path", None)
        if parent is not None:
            nmch.add_nm_command("%s.toolfolders[%r].export_table(%r, %r%s%s)" % (
                parent, self.name, str(path), list(names),
                f", rows={rows!r}" if rows is not None else "",
                f", fmt={fmt!r}" if fmt is not None else ""))
        return shape


class NMToolFolderContainer(NMObjectContainer):
    """
    Container of NMToolFolders
    """

    def __init__(
        self,
        parent: object | None = None,
        name: str = "NMToolFolderContainer0",
        rename_on: bool = True,
        name_prefix: str = "toolfolder",
        name_seq_format: str = "0",
    ) -> None:
        super().__init__(
            parent=parent,
            name=name,
            rename_on=rename_on,
            auto_name_prefix=name_prefix,
            auto_name_seq_format=name_seq_format,
        )

    # override, no super
    def content_type(self) -> str:
        return NMToolFolder.__name__

    # override
    @property
    def _nm_cmd_path(self) -> str | None:
        """e.g. "folders['Demo1'].toolfolders", so deleting a subfolder is
        a command (#448)."""
        from pyneuromatic.core.nm_folder import NMFolder
        if isinstance(self._parent, NMFolder):
            return '%s.toolfolders' % self._parent._nm_cmd_path
        return None

    # override
    def new(
        self,
        name: str | None = None,
        select: bool = False,
        quiet: bool = nmc.QUIET
    ) -> NMToolFolder | None:
        name = self._newkey(name)
        f = NMToolFolder(parent=self, name=name)
        if super()._add(f, select=select, quiet=quiet):
            if not select and len(self) == 1:
                # Base class auto-selects the first entry, but toolfolder
                # selection switches the data/dataseries/channel/epoch context,
                # so don't auto-select unless the caller explicitly asked.
                self._selected_name_set(None)
            return f
        return None

    def get_or_create(
        self,
        base: str,
        overwrite: bool = True,
    ) -> NMToolFolder:
        """Return a tool subfolder for *base*, respecting the overwrite flag.

        Args:
            base: Base name without trailing sequence number, e.g.
                ``"spike_Record_A"`` or ``"stats_Record_A"``.
            overwrite: If ``True`` (default), target ``{base}_0``.  If that
                subfolder already exists, it is cleared (its data, data series
                and notes: the earlier run's) and returned for reuse.  If it does not exist, it is created.
                If ``False``, find the first unused name ``{base}_0``,
                ``{base}_1``, … and create a new subfolder there.

        Returns:
            The target :class:`NMToolFolder`.
        """
        if overwrite:
            name = "%s_0" % base
            existing = self.get(name)
            if existing is not None:
                # The earlier run's results and its note go (#530)
                existing.data.clear(quiet=True)
                existing.dataseries.clear(quiet=True)
                existing.notes.clear()
                existing.sources.clear()
                return existing
            return self.new(name=name)
        i = 0
        f = None
        while f is None:
            try:
                f = self.new(name="%s_%d" % (base, i))
            except KeyError:
                i += 1
        return f