# -*- coding: utf-8 -*-
"""
Named sets of NMObjects within a container, with AND/OR set algebra.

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
import re
from typing import Callable, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from pyneuromatic.core.nm_object import NMObject

import pyneuromatic.core.nm_command_history as nmch
import pyneuromatic.core.nm_history as nmh
from pyneuromatic.core.nm_notes import NMNotes
import pyneuromatic.core.nm_configurations as nmc
import pyneuromatic.core.nm_utilities as nmu

# The set of epochs left out of analysis (nm_epoch's EXCLUDE_SET)
EXCLUDE_SET = "SetX"
_NUMBERED_SET = re.compile(r"set(\d+)", re.IGNORECASE)


def set_order(name: str) -> tuple:
    """Sort key of set *name* (#503): the numbered sets by their number
    (Set0, Set1, Set2, ..., Set10), then named sets (e.g. Big, Control; any
    numbers in them as numbers), then the exclude set, SetX, last."""
    if name.lower() == EXCLUDE_SET.lower():
        return (2,)
    match = _NUMBERED_SET.fullmatch(name)
    if match:
        return (0, int(match.group(1)), name.lower())
    parts = re.split(r"(\d+)", name.lower())
    return (1, tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in parts if p))


# Valid equation operators for set combinations
EQUATION_OPERATORS = ("and", "or")


class NMSet:
    """One set of an NMSets, as ``sets['Set0']`` gives it (#509), like
    ``epochs['E0']``: its name, its items (the epochs or data arrays) and its
    notes. A read-only list of its items: iterate, ``len``, ``in`` (by name or
    object); an equation set's (e.g. Set0 AND Set1) are worked out when read.
    Its items change through the sets' methods (``add``, ``remove``, or
    ``sets['Set0'] = [...]``), which are recorded.
    """

    def __init__(self, sets: NMSets, name: str) -> None:
        self._sets = sets
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def items(self) -> list:
        """Its items (the epochs or data arrays)."""
        return list(self._sets.get_items(self._name) or [])

    @property
    def names(self) -> list[str]:
        """Its items' names."""
        return list(self._sets.get_items(self._name, get_keys=True) or [])

    @property
    def notes(self) -> NMNotes:
        return self._sets.notes(self._name)

    @property
    def is_equation(self) -> bool:
        """True for a set defined from two others (AND, OR)."""
        return NMSets.tuple_is_equation(self._sets.get_items(self._name, get_equation=True))

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.names)

    def __contains__(self, item: object) -> bool:
        name = item if isinstance(item, str) else getattr(item, "name", None)
        return name in self.names

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NMSet):
            return NotImplemented
        return other._sets is self._sets and other._name == self._name

    def __hash__(self) -> int:
        return hash((id(self._sets), self._name))

    def __repr__(self) -> str:
        return "NMSet(%r, n=%d)" % (self._name, len(self))


class NMSets:
    """Named groups of items within a container, with AND/OR set algebra.

    Internally stores string keys (NMObject names), resolving to NMObject
    references on-demand via a resolve function.

    Sets can be combined using equations with AND/OR operators:
        sets.define_and("set3", "set1", "set2")  # set3 = set1 AND set2
        sets.define_or("set3", "set1", "set2")   # set3 = set1 OR set2

    Equations are evaluated dynamically - changes to source sets are
    automatically reflected when getting the equation set.
    """

    def __init__(
        self,
        name: str = "NMSets0",
        parent: object | None = None,
        nmobjects_fxnref: Callable | None = None,
        nmobjects: dict | None = None,
    ) -> None:
        self._name = name
        self._parent = parent
        # Names a set may not take, any case (e.g. a Data Set "All", #644)
        self.reserved: tuple[str, ...] = ()
        self._map: dict[str, list[str] | tuple[str, str, str]] = {}
        # Notes describing each set (e.g. what it contains), by set name
        self._notes: dict[str, NMNotes] = {}
        self._nmobjects: dict = {}
        self._resolve_fxn: Callable = self._nmobjects_default

        if nmobjects_fxnref is not None and nmobjects is not None:
            raise ValueError(
                "pass either 'nmobjects_fxnref' or 'nmobjects', not both"
            )
        if nmobjects_fxnref is not None:
            self._resolve_fxn = nmobjects_fxnref
        elif isinstance(nmobjects, dict):
            self._nmobjects = nmobjects  # reference, not copy
        else:
            raise ValueError(
                "expected argument for 'nmobjects_fxnref' or 'nmobjects'"
            )

    def _nmobjects_default(self) -> dict:
        return self._nmobjects

    @property
    def _nmobjects_dict(self) -> dict:
        return self._resolve_fxn()

    @property
    def name(self) -> str:
        return self._name

    @property
    def path_str(self) -> str:
        if self._parent is not None and hasattr(self._parent, "path_str"):
            return self._parent.path_str + ".sets"
        return self._name

    @property
    def history_path(self) -> str:
        parent = getattr(self._parent, "history_path", None)
        return parent + ".sets" if parent else self._name

    @property
    def _nm_cmd_path(self) -> str | None:
        """Command-history path for these sets: e.g. "folders['Demo'].data.sets"
        (data sets) or "folders['Demo'].dataseries['Rec'].epochs.sets"
        (epoch sets); None when they aren't in the manager (not recorded)."""
        parent = self._parent
        path = getattr(parent, "_nm_cmd_path", None)
        if path is None:  # an epoch container: through its data series
            path = getattr(parent, "_epochs_cmd_path", None)
            if path is None:
                return None
        return path + ".sets"

    def _record(self, call: str) -> None:
        """Record a command on these sets, e.g. "add('Set1', ['E0'])"."""
        path = self._nm_cmd_path
        if path is not None:
            nmch.add_nm_command("%s.%s" % (path, call))

    def _echo(self, message: str, quiet: bool = nmc.QUIET) -> None:
        """A history message that says only what its command does: written
        only when no command is recorded (#441)."""
        if self._nm_cmd_path is None:
            nmh.history(message, path=self.history_path, quiet=quiet)

    # Arrays named in a set message before the rest are counted
    _NOTE_NAMES = 6

    def _arrays_text(self, keys: list[str]) -> str:
        """The arrays of items *keys*, for a message: an epoch's arrays (its
        channels), e.g. "FRAPA0, FRAPB0", as they mean more than "E0"; at most
        _NOTE_NAMES, then "… (+N)"."""
        names: list[str] = []
        for key in keys:
            item = self._parent.get(key) if self._parent is not None else None
            arrays = getattr(item, "data", None)
            if isinstance(arrays, list):  # an epoch: its arrays
                names.extend(getattr(d, "name", str(d)) for d in arrays)
            else:
                names.append(key)
        if len(names) > self._NOTE_NAMES:
            more = len(names) - self._NOTE_NAMES
            return ", ".join(names[:self._NOTE_NAMES]) + ", … (+%d)" % more
        return ", ".join(names)

    def _count_note(self, key: str, what: str, quiet: bool = nmc.QUIET) -> None:
        """A message on set *key*: *what* happened (e.g. "added FRAPA0") and
        how many it now has, e.g. "Set0 added FRAPA0, FRAPB0; n=3"."""
        n = len(self.get_items(key, default=[], get_keys=True) or [])
        nmh.history("%s %s; n=%d" % (key, what, n), path=self.history_path, quiet=quiet)

    def _item_keys(self, olist: Any) -> list[str]:
        """The item names of *olist* (a name, an NMObject or a list)."""
        if olist is None:
            return []
        items = olist if isinstance(olist, (list, tuple)) else [olist]
        return [self._to_key(item) for item in items]

    def copy(self) -> NMSets:
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict) -> NMSets:
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        result._name = self._name
        result._parent = None
        result._map = copy.deepcopy(self._map, memo)
        result._notes = copy.deepcopy(self._notes, memo)
        result._nmobjects = {}
        result._resolve_fxn = result._nmobjects_default
        return result

    def __getitem__(self, key: str) -> NMSet:
        """Set *key* (:class:`NMSet`, #509), as ``epochs['E0']`` is an epoch."""
        actual = self._getkey(key) if isinstance(key, str) else None
        if actual is None:
            raise KeyError("key name '%s' does not exist" % key)
        return NMSet(self, actual)

    @nmch.records_command
    def __setitem__(
        self,
        key: str,
        olist: str | list[str] | tuple[str, str, str],
    ) -> None:
        self._setitem(key, olist, add=False)
        path = self._nm_cmd_path
        if path is not None:  # e.g. sets['Set1'] = ['RecordA0']
            value = (repr(olist) if NMSets.tuple_is_equation(olist)
                     else nmu.names_repr(self._item_keys(olist)))
            nmch.add_nm_command("%s[%r] = %s" % (path, key, value))

    def __delitem__(self, key: str) -> None:
        self.pop(key)

    # Listed in set order (#503): Set0, Set1, ..., Set10, then named sets,
    # then SetX; not the order they were made

    def _ordered(self) -> list[str]:
        return sorted(self._map, key=set_order)

    def __iter__(self):
        return iter(self._ordered())

    def __len__(self):
        return len(self._map)

    def keys(self):
        return self._ordered()

    def values(self):
        return [self._map[key] for key in self._ordered()]

    def items(self):
        return [(key, self._map[key]) for key in self._ordered()]

    def update(self, mapping: dict) -> None:
        """Add/replace sets from a dict of {set_name: item_list}."""
        for key, value in mapping.items():
            self.__setitem__(key, value)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self._getkey(key) is not None

    def get_items(
        self,
        key: str,
        default=None,
        get_equation: bool = False,
        get_keys: bool = False,
    ) -> Any:
        actual_key = self._getkey(key)
        if actual_key is None:
            return default

        value = self._map[actual_key]

        if NMSets.tuple_is_equation(value):
            if get_equation:
                return value

            assert isinstance(value, tuple)
            operator, set1_key, set2_key = value
            set1_items = self.get_items(set1_key, get_keys=True)
            set2_items = self.get_items(set2_key, get_keys=True)
            if not isinstance(set1_items, list) or not isinstance(set2_items, list):
                return []

            set1 = set(set1_items)
            set2 = set(set2_items)
            if operator == "and":
                result_set = set1 & set2
            elif operator == "or":
                result_set = set1 | set2
            else:
                return []

            klist = list(result_set)
            if klist:
                klist = self._match_keys(klist)

            if get_keys:
                return klist

            return self._resolve_keys(klist)

        # value is a list of string keys
        assert isinstance(value, list)
        if get_keys:
            return list(value)  # return a copy

        return self._resolve_keys(value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NMSets):
            return NotImplemented
        if self._name != other._name:
            return False
        s_keys = list(self.keys())
        if not nmu.keys_are_equal(s_keys, list(other.keys())):
            return False
        for s_key in s_keys:
            s_value = self._map[s_key]
            if NMSets.tuple_is_equation(s_value):
                o_eq = other.get_items(s_key, get_equation=True)
                if not NMSets.tuple_is_equation(o_eq):
                    return False
                assert isinstance(s_value, tuple) and isinstance(o_eq, tuple)
                if s_value[0] != o_eq[0]:
                    return False
                if s_value[1].lower() != o_eq[1].lower():
                    return False
                if s_value[2].lower() != o_eq[2].lower():
                    return False
            else:
                o_keys = other.get_items(s_key, get_keys=True)
                if not isinstance(o_keys, list):
                    return False
                assert isinstance(s_value, list)
                if not nmu.keys_are_equal(s_value, o_keys):
                    return False
            # Compared without creating empty notes
            o_notes = other._notes.get(other._getkey(s_key))
            if list(self._notes.get(s_key) or []) != list(o_notes or []):
                return False
        return True

    @nmch.records_command
    def pop(self, key: str, quiet: bool = nmc.QUIET) -> Any:  # type: ignore[override]
        key = self._getkey(key)
        value = self._map.pop(key)
        self._notes.pop(key, None)
        self._echo("removed set '%s'" % key, quiet)
        self._record("pop(%r)" % key)
        return value

    @nmch.records_command
    def clear(self, quiet: bool = nmc.QUIET) -> None:
        if len(self._map) == 0:
            return
        names = list(self._map.keys())
        self._map.clear()
        self._notes.clear()
        nmh.history(
            "cleared all sets: %s" % names, path=self.history_path, quiet=quiet
        )
        self._record("clear()")

    # Key lookup helpers

    def _getkey(self, key: str | None = None) -> str | None:
        if key is None:
            return None
        if not isinstance(key, str):
            raise TypeError(nmu.type_error_str(key, "key", "string or None"))
        for k in self._map.keys():
            if k.lower() == key.lower():
                return k
        return None

    def _newkey(self, newkey: str | None = None) -> str:
        if newkey is None:
            return self.auto_name_next()
        if not isinstance(newkey, str):
            raise TypeError(nmu.type_error_str(newkey, "newkey", "string"))
        if newkey.strip() == "":
            return self.auto_name_next()
        if not nmu.name_ok(newkey, ok_names=["all"]):
            raise ValueError("newkey: %s" % newkey)
        if newkey.lower() in (r.lower() for r in self.reserved):
            raise ValueError("%r is reserved (every array, as the strip's Data Set "
                             "All): choose another name" % newkey)
        for k in self._map.keys():
            if k.lower() == newkey.lower():
                raise KeyError("key '%s' already exists" % newkey)
        return newkey

    def auto_name_next(self, prefix: str = "Set", trials: int = 100) -> str:
        """The first unused name *prefix* + 0, 1, 2... (e.g. "Set0")."""
        for i in range(trials):
            newkey = prefix + str(i)
            if self._getkey(newkey) is None:
                return self._newkey(newkey)
        raise ValueError("failed to find next name for NMSets '%s'" % self._name)

    def _match_keys(self, keys: list[str]) -> list[str]:
        """Match keys to the canonical casing in _nmobjects_dict, preserving order."""
        nmobjects = self._nmobjects_dict
        matched = []
        remaining = list(keys)
        for canonical_key in nmobjects.keys():
            for k in keys:
                if canonical_key.lower() == k.lower():
                    if canonical_key not in matched:
                        matched.append(canonical_key)
                    if k in remaining:
                        remaining.remove(k)
        if remaining:
            raise KeyError(
                "nmobject_keys: the following keys do not exist: " + str(remaining)
            )
        return matched

    def _resolve_keys(self, keys: list[str]) -> list:
        """Resolve string keys to NMObject references."""
        nmobjects = self._nmobjects_dict
        result = []
        for k in keys:
            obj = nmobjects.get(k)
            if obj is not None and obj not in result:
                result.append(obj)
        return result

    def _to_key(self, item: Any) -> str:
        """Extract string key from a string or NMObject."""
        if isinstance(item, str):
            return item
        if hasattr(item, "name"):
            return item.name
        raise TypeError(
            nmu.type_error_str(item, "item", "string or NMObject")
        )

    # Core set operations

    def _setitem(
        self,
        key: str,
        olist: Any,
        add: bool = False,
    ) -> None:
        actual_key = self._getkey(key)
        if actual_key is None:
            actual_key = self._newkey(key)
            new = True
            old_keys: list[str] | None = None
            add = False
        else:
            new = False
            old_value = self._map[actual_key]
            if add:
                if NMSets.tuple_is_equation(old_value):
                    raise ValueError("cannot 'add' to an existing equation")
                assert isinstance(old_value, list)
                old_keys = list(old_value)
                if len(old_keys) == 0:
                    add = False
            else:
                old_keys = None

        # Handle equation tuples
        if NMSets.tuple_is_equation(olist):
            if not new:
                if add:
                    raise ValueError("cannot 'add' to an existing equation")
                old_value = self._map[actual_key]
                if not NMSets.tuple_is_equation(old_value):
                    raise ValueError("set '%s' exists and is not an equation" % key)
            assert isinstance(olist, tuple)
            operator, set1_name, set2_name = olist
            set1_key = self._getkey(set1_name)
            if set1_key is None:
                raise KeyError(f"equation set '{set1_name}' does not exist")
            set2_key = self._getkey(set2_name)
            if set2_key is None:
                raise KeyError(f"equation set '{set2_name}' does not exist")
            self._map[actual_key] = (operator, set1_key, set2_key)
            return

        # Normalize items to string keys
        items: list[str]
        if isinstance(olist, list):
            items = [self._to_key(o) for o in olist]
        elif isinstance(olist, str) or hasattr(olist, "name"):
            items = [self._to_key(olist)]
        else:
            raise TypeError(
                nmu.type_error_str(olist, "olist", "string or NMObject or list or equation tuple")
            )

        if add and old_keys:
            items = items + old_keys

        # Validate and match to canonical keys, dedup preserving order
        matched = self._match_keys(items)
        deduped: list[str] = []
        for k in matched:
            if k not in deduped:
                deduped.append(k)

        self._map[actual_key] = deduped

    @nmch.records_command
    def add(
        self,
        key: str,
        olist: Any = None,
        quiet: bool = nmc.QUIET,
        history: bool = True,
    ) -> None:
        """Add *olist* to set *key* (made if new). *history* False for no
        history (e.g. a series' default sets, made as it is built)."""
        if olist is None:
            olist = []
        self._setitem(key, olist, add=True)
        actual_key = self._getkey(key)
        if history:
            self._count_note(actual_key, "added " + self._arrays_text(
                self._item_keys(olist)), quiet)
            self._record("add(%r, %s)" % (actual_key, nmu.names_repr(self._item_keys(olist))))

    @nmch.records_command
    def define_and(
        self, name: str, set1: str, set2: str, quiet: bool = nmc.QUIET
    ) -> str:
        """Define an equation set as the AND (intersection) of two sets."""
        self._setitem(name, ("and", set1, set2), add=False)
        actual_key = self._getkey(name) or name
        self._count_note(actual_key, "= %s AND %s" % (set1, set2), quiet)
        self._record("define_and(%r, %r, %r)" % (actual_key, set1, set2))
        return actual_key

    @nmch.records_command
    def define_or(
        self, name: str, set1: str, set2: str, quiet: bool = nmc.QUIET
    ) -> str:
        """Define an equation set as the OR (union) of two sets."""
        self._setitem(name, ("or", set1, set2), add=False)
        actual_key = self._getkey(name) or name
        self._count_note(actual_key, "= %s OR %s" % (set1, set2), quiet)
        self._record("define_or(%r, %r, %r)" % (actual_key, set1, set2))
        return actual_key

    @nmch.records_command
    def remove(
        self,
        key: str,
        olist: Any,
        error: bool = True,
        quiet: bool = nmc.QUIET,
    ) -> list:
        key = self._getkey(key)
        items: list[str]
        if isinstance(olist, str) or hasattr(olist, "name"):
            items = [self._to_key(olist)]
        elif isinstance(olist, list):
            items = [self._to_key(o) for o in olist]
        else:
            if error:
                raise TypeError(
                    nmu.type_error_str(olist, "olist", "string or NMObject or list")
                )
            return []

        value = self._map[key]
        if NMSets.tuple_is_equation(value):
            if error:
                raise ValueError(
                    "cannot remove items from '%s' since it is an equation" % key
                )
            return []

        assert isinstance(value, list)
        removed = []
        for item_key in items:
            found = False
            for stored_key in value:
                if item_key.lower() == stored_key.lower():
                    removed.append(stored_key)
                    found = True
                    break
            if not found:
                if error:
                    raise ValueError("set '%s' does not contain '%s'" % (key, item_key))
                return []
        for r in removed:
            value.remove(r)

        self._count_note(key, "removed " + self._arrays_text(removed), quiet)
        self._record("remove(%r, %s)" % (key, nmu.names_repr(removed)))

        # Resolve removed keys to NMObjects for return value
        return self._resolve_keys(removed)

    def rename_item(self, old_name: str, new_name: str) -> None:
        """Rename an item across all sets (used when container renames an object)."""
        for key, value in self._map.items():
            if isinstance(value, list):
                self._map[key] = [
                    new_name if k.lower() == old_name.lower() else k
                    for k in value
                ]
            # Equations reference set names, not item names — no change needed

    def remove_from_all(
        self,
        olist: Any,
        error: bool = False,
    ) -> None:
        if isinstance(olist, str) or hasattr(olist, "name"):
            items = [self._to_key(olist)]
        elif isinstance(olist, list):
            items = [self._to_key(o) for o in olist]
        else:
            raise TypeError(
                nmu.type_error_str(olist, "olist", "string or NMObject or list")
            )
        for item_key in items:
            for map_key, map_val in self._map.items():
                if not NMSets.tuple_is_equation(map_val):
                    self.remove(map_key, item_key, error=error)

    def contains(self, key: str, olist: Any) -> bool:
        key = self._getkey(key)
        if key is None:
            return False
        if isinstance(olist, str) or hasattr(olist, "name"):
            items = [self._to_key(olist)]
        elif isinstance(olist, list):
            items = [self._to_key(o) for o in olist]
        else:
            return False
        klist = self.get_items(key, get_keys=True)
        if not isinstance(klist, list):
            return False
        for item_key in items:
            if not any(item_key.lower() == k.lower() for k in klist):
                return False
        return True

    @nmch.records_command
    def new(self, name: str | None = None, quiet: bool = nmc.QUIET) -> tuple[str, list]:
        key = self._newkey(name)
        self._map[key] = []
        self._echo("new set '%s'" % key, quiet)
        self._record("new(%r)" % key)
        return (key, [])

    @nmch.records_command
    def duplicate(
        self, name: str, newname: str | None = None, quiet: bool = nmc.QUIET
    ) -> tuple[str, Any]:
        """Duplicate a set with a new name."""
        if name is None:
            raise ValueError("key name cannot be None")
        key = self._getkey(name)
        if key is None:
            raise KeyError("key name '%s' does not exist" % name)
        newkey = self._newkey(newname)
        value = self._map[key]
        if NMSets.tuple_is_equation(value):
            self._map[newkey] = value
        else:
            assert isinstance(value, list)
            self._map[newkey] = list(value)
        if key in self._notes:
            self._notes[newkey] = copy.deepcopy(self._notes[key])
        self._echo("duplicated set '%s' as '%s'" % (key, newkey), quiet)
        self._record("duplicate(%r, %r)" % (key, newkey))
        return (newkey, self._map[newkey])

    @nmch.records_command
    def rename(self, name: str, newname: str | None = None, quiet: bool = nmc.QUIET) -> str:
        key = self._getkey(name)
        newkey = self._newkey(newname)
        new_map: dict[str, Any] = {}
        for k, v in self._map.items():
            if k.lower() == key.lower():
                new_map[newkey] = v
            else:
                new_map[k] = v
        # Update equation tuples that reference the old set name
        for k, v in new_map.items():
            if NMSets.tuple_is_equation(v):
                assert isinstance(v, tuple)
                op, s1, s2 = v
                s1 = newkey if s1.lower() == key.lower() else s1
                s2 = newkey if s2.lower() == key.lower() else s2
                new_map[k] = (op, s1, s2)
        self._map.clear()
        self._map.update(new_map)
        if key in self._notes:
            self._notes[newkey] = self._notes.pop(key)
        self._echo("renamed set '%s' as '%s'" % (key, newkey), quiet)
        self._record("rename(%r, %r)" % (key, newkey))
        return newkey

    @nmch.records_command
    def notes(self, key: str) -> NMNotes:
        """Notes for set *key* (e.g. what it contains); kept when the set is
        emptied, moved when it is renamed and dropped when it is removed.

        Raises:
            KeyError: If set *key* does not exist.
        """
        actual = self._getkey(key)
        if actual is None:
            raise KeyError("key name '%s' does not exist" % key)
        if actual not in self._notes:
            self._notes[actual] = NMNotes()
        return self._notes[actual].set_owner(self, actual)  # a command's path (#510)

    @nmch.records_command
    def empty(self, key: str, quiet: bool = nmc.QUIET) -> None:
        """Clear the contents of a set, converting equations to empty lists."""
        key = self._getkey(key)
        self._map[key] = []
        self._echo("emptied set '%s'" % key, quiet)
        self._record("empty(%r)" % key)

    def empty_all(self) -> None:
        """Clear all sets, converting equations to empty lists."""
        for key in list(self._map.keys()):
            self.empty(key)

    def is_equation(self, key: str) -> bool:
        key = self._getkey(key)
        if key is None:
            return False
        return NMSets.tuple_is_equation(self._map[key])

    @staticmethod
    def tuple_is_equation(value: object) -> bool:
        """Check if value is a valid equation tuple: (operator, set1, set2)."""
        if not isinstance(value, tuple):
            return False
        if len(value) != 3:
            return False
        operator, set1, set2 = value
        if not isinstance(operator, str) or operator not in EQUATION_OPERATORS:
            return False
        if not isinstance(set1, str) or not isinstance(set2, str):
            return False
        return True
