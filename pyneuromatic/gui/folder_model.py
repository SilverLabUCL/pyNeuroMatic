# -*- coding: utf-8 -*-
"""
FolderTreeModel - Qt tree model over an NMManager's folder hierarchy.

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

from PyQt6 import QtCore, QtGui

from pyneuromatic.core.nm_channel import NMChannel
from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_dataseries import NMDataSeries
from pyneuromatic.core.nm_epoch import NMEpoch
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.core.nm_object import NMObject
from pyneuromatic.tools.nm_tool_folder import NMToolFolder
from pyneuromatic.gui.transform_dialog import MARK_COLOR, steps_tooltip
from pyneuromatic.core.nm_group import group_name
from pyneuromatic.gui import list_order


# Lists in the list order (Settings › General, #619); the others (channels,
# epochs) keep their own
ORDERED_KINDS = ("folders", "toolfolders", "data", "dataseries")


class _GroupNode:
    """Synthetic, non-selectable row grouping one container's children.

    e.g. the "Data" row under an NMFolder, standing in for
    ``folder.data`` so a folder with thousands of flat NMData items
    doesn't interleave with the (usually much smaller) dataseries
    branch.  Not an NMObject — never passed to ``NMManager`` selection
    methods.

    Instances are cached by the model (one canonical ``_GroupNode`` per
    ``(kind, owner)`` — see ``FolderTreeModel._group_node``) rather than
    constructed fresh per call: ``QAbstractItemModel.createIndex()``
    does not keep an arbitrary Python ``internalPointer()`` object
    alive on its own, so an uncached, ephemeral node can be garbage
    collected while a ``QModelIndex`` still points at it, corrupting
    memory. The cache also lets sibling/parent lookups use plain
    identity (``is``) instead of a custom ``__eq__``.
    """

    __slots__ = ("kind", "label", "owner")

    def __init__(self, kind: str, label: str, owner: NMObject) -> None:
        self.kind = kind
        self.label = label
        self.owner = owner

    def children(self) -> list[NMObject]:
        container = getattr(self.owner, self.kind, None)
        if container is None:
            return []
        if self.kind in ORDERED_KINDS:  # in the list order (#619)
            return list_order.ordered(container.values())
        return list(container.values())  # channels, epochs: their own order


class _SetsNode:
    """Synthetic "Sets" row under a ``_GroupNode``, e.g. "Data" -> "Sets".

    Every ``NMObjectContainer`` has a ``.sets`` (``NMSets``); this exposes
    it as a browsable row. Cached the same way and for the same reason as
    ``_GroupNode`` (see its docstring) — one canonical instance per
    owning group, keyed by ``id(group)``.
    """

    __slots__ = ("group", "label")

    def __init__(self, group: _GroupNode) -> None:
        self.group = group
        self.label = "Sets"

    @property
    def container(self):
        """The NMObjectContainer whose .sets this represents."""
        return getattr(self.group.owner, self.group.kind, None)


class _SetNode:
    """One named set under a ``_SetsNode``, e.g. "Sets" -> "Set1".

    Cached per ``(id(sets_node), name)`` — see ``_GroupNode`` docstring.
    """

    __slots__ = ("sets_node", "name")

    def __init__(self, sets_node: _SetsNode, name: str) -> None:
        self.sets_node = sets_node
        self.name = name

    @property
    def label(self) -> str:
        return self.name

    @property
    def container(self):
        return self.sets_node.container


class _SetMemberNode:
    """One member of a set, as shown under "Sets" -> "Set1" -> member.

    A set's members are the *same* NMObjects already shown elsewhere in
    the tree (e.g. under "Data") — but a QAbstractItemModel node can only
    have one logical parent, and this member's parent here is the set,
    not "Data". Reusing the raw NMObject as internalPointer in both
    places would make ``parent()`` ambiguous for whichever wasn't
    hard-coded. This wrapper gives each (set, member) pairing its own
    distinct, unambiguous identity instead, the same way ``_GroupNode``
    gives "Data" its own identity separate from the NMFolder it groups.
    Cached per ``(id(set_node), id(obj))``.
    """

    __slots__ = ("set_node", "obj")

    def __init__(self, set_node: _SetNode, obj: NMObject) -> None:
        self.set_node = set_node
        self.obj = obj

    @property
    def label(self) -> str:
        return self.obj.name


class _GroupsNode:
    """Synthetic "Groups" row under a data series' "Epochs" row.

    Shown when the epochs have groups (``NMEpochContainer.groups``); its
    children are one row per group number. Cached per owning group node,
    like ``_SetsNode``.
    """

    __slots__ = ("group", "label")

    def __init__(self, group: _GroupNode) -> None:
        self.group = group
        self.label = "Groups"

    @property
    def container(self):
        """The NMEpochContainer whose .groups this represents."""
        return getattr(self.group.owner, self.group.kind, None)


class _GroupNumberNode:
    """One group under "Groups", e.g. "Groups" -> "Group 0".

    Cached per ``(id(groups_node), number)``.
    """

    __slots__ = ("groups_node", "number")

    def __init__(self, groups_node: _GroupsNode, number: int) -> None:
        self.groups_node = groups_node
        self.number = number

    @property
    def label(self) -> str:
        return group_name(self.number)

    @property
    def container(self):
        return self.groups_node.container


class _GroupMemberNode:
    """One epoch of a group, as shown under "Groups" -> "Group 0" -> epoch.

    A wrapper for the same reason as ``_SetMemberNode``: the epoch is also
    shown under "Epochs", and each row needs one unambiguous parent.
    Cached per ``(id(group_number_node), id(obj))``.
    """

    __slots__ = ("group_number_node", "obj")

    def __init__(self, group_number_node: _GroupNumberNode, obj: NMObject) -> None:
        self.group_number_node = group_number_node
        self.obj = obj

    @property
    def label(self) -> str:
        return self.obj.name


# (label, container attribute name) candidates, in display order, per owner type
_FOLDER_LIKE_GROUPS = (("Data", "data"), ("Data Series", "dataseries"))
_FOLDER_ONLY_GROUPS = (("Tool Folders", "toolfolders"),)
_DATASERIES_GROUPS = (("Channels", "channels"), ("Epochs", "epochs"))

# Kinds shown even when empty, so a brand-new folder always has a "Data"
# and "Data Series" row to right-click "New..." on — otherwise a freshly
# created, still-empty folder would show no children at all, with no way
# to add anything through the tree's context menu (see _group_children).
_ALWAYS_SHOWN_KINDS = frozenset({"data", "dataseries"})


class FolderTreeModel(QtCore.QAbstractItemModel):
    """Read-only Qt tree model over ``NMManager.folders``.

    Wraps the manager directly — no state is copied.  ``rowCount()`` /
    ``data()`` / ``index()`` read live from the underlying
    ``NMObjectContainer``s on every call, so the model scales to large
    folders the same way ``QTreeView`` already lazily requests only
    expanded/visible rows.

    Tree shape (identical per tool folder, since ``NMToolFolder``
    exposes the same ``.data`` / ``.dataseries`` containers)::

        "Folders"  (always shown) -> NMFolder
        |-- "Sets"          (only if non-empty) -> Set leaves -> member leaves
        |-- "Data"          (always shown) -> NMData leaves
        |   `-- "Sets"      (only if non-empty) -> Set leaves -> member leaves
        |-- "Data Series"   (always shown) -> NMDataSeries
        |   |-- "Sets"      (only if non-empty) -> Set leaves -> member leaves
        |   |-- "Channels"  (only if non-empty) -> NMChannel leaves
        |   |   `-- "Sets"  (only if non-empty) -> Set leaves -> member leaves
        |   `-- "Epochs"    (only if non-empty) -> NMEpoch leaves
        |       `-- "Sets"  (only if non-empty) -> Set leaves -> member leaves
        `-- "Tool Folders"  (only if non-empty) -> NMToolFolder

    Every group row (including the top-level "Folders" row) can have a
    "Sets" child, since every ``NMObjectContainer`` has a ``.sets``
    (``NMSets``) — e.g. "Data" -> "Sets" -> "Set1" -> the NMData objects
    in Set1. A set's members are the *same* objects shown elsewhere in
    the tree (e.g. under "Data" directly), wrapped in a distinct
    ``_SetMemberNode`` identity so each occurrence has an unambiguous
    parent (see its docstring) — required because a QAbstractItemModel
    node can only have one logical parent, but a member's own container
    location and its set membership are two different things.

    Unlike "Folders"/"Data"/"Data Series" (always shown so there's a row
    to bootstrap from nothing), "Sets" is hidden when the container has
    no sets defined yet — it appears under *every* group, potentially
    many times per folder (every dataseries, every channel, every
    epoch...), so always showing it added a lot of visual noise for a
    feature most groups never use. Creating the *first* set therefore
    doesn't go through "Sets" at all: "New Set..." is offered directly
    on the parent group's own context menu too (see
    ``FolderBrowserWidget._show_tree_context_menu``), and once that set
    exists, "Sets" appears to browse/manage it like any other.
    "Tool Folders" and "Channels"/"Epochs" (as groups, not their "Sets"
    child) stay hidden when empty too; nothing creates those manually
    through this UI the way folders/data/dataseries are.

    The top-level "Folders" group node exists so it can be selected in
    the tree (e.g. to show the flat list of folders in a detail pane),
    consistent with every other group node — folders are not bare
    top-level rows.

    There is no change-notification hookup from the core object model,
    so this model must be refreshed explicitly (:meth:`refresh`) after
    mutating actions elsewhere in the app.
    """

    def __init__(
        self,
        manager: NMManager,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._nm = manager
        self._group_nodes: dict[tuple[str, int], _GroupNode] = {}
        self._sets_nodes: dict[int, _SetsNode] = {}
        self._set_nodes: dict[tuple[int, str], _SetNode] = {}
        self._set_member_nodes: dict[tuple[int, int], _SetMemberNode] = {}
        self._groups_nodes: dict[int, _GroupsNode] = {}
        self._group_number_nodes: dict[tuple[int, int], _GroupNumberNode] = {}
        self._group_member_nodes: dict[tuple[int, int], _GroupMemberNode] = {}
        # Children of each node, computed once per refresh: Qt asks for rows
        # one at a time, and rebuilding a 1000-item list per row is quadratic
        self._children_cache: dict[int, list[object]] = {}

    # ------------------------------------------------------------------
    # Node traversal helpers

    def _group_node(self, kind: str, label: str, owner: NMObject) -> _GroupNode:
        """Return the canonical (cached) group node for (kind, owner).

        See ``_GroupNode``'s docstring for why this must be cached
        rather than constructed fresh on every call.
        """
        key = (kind, id(owner))
        node = self._group_nodes.get(key)
        if node is None:
            node = _GroupNode(kind=kind, label=label, owner=owner)
            self._group_nodes[key] = node
        return node

    def _sets_node(self, group: _GroupNode) -> _SetsNode:
        """Return the canonical (cached) "Sets" node for *group*."""
        key = id(group)
        node = self._sets_nodes.get(key)
        if node is None:
            node = _SetsNode(group)
            self._sets_nodes[key] = node
        return node

    def _set_node(self, sets_node: _SetsNode, name: str) -> _SetNode:
        """Return the canonical (cached) node for one named set."""
        key = (id(sets_node), name)
        node = self._set_nodes.get(key)
        if node is None:
            node = _SetNode(sets_node, name)
            self._set_nodes[key] = node
        return node

    def _set_member_node(self, set_node: _SetNode, obj: NMObject) -> _SetMemberNode:
        """Return the canonical (cached) wrapper for one set member."""
        key = (id(set_node), id(obj))
        node = self._set_member_nodes.get(key)
        if node is None:
            node = _SetMemberNode(set_node, obj)
            self._set_member_nodes[key] = node
        return node

    def _groups_node(self, group: _GroupNode) -> _GroupsNode:
        """Return the canonical (cached) "Groups" node for an Epochs row."""
        key = id(group)
        node = self._groups_nodes.get(key)
        if node is None:
            node = _GroupsNode(group)
            self._groups_nodes[key] = node
        return node

    def _group_number_node(self, groups_node: _GroupsNode, number: int) -> _GroupNumberNode:
        key = (id(groups_node), number)
        node = self._group_number_nodes.get(key)
        if node is None:
            node = _GroupNumberNode(groups_node, number)
            self._group_number_nodes[key] = node
        return node

    def _group_member_node(self, number_node: _GroupNumberNode, obj: NMObject) -> _GroupMemberNode:
        key = (id(number_node), id(obj))
        node = self._group_member_nodes.get(key)
        if node is None:
            node = _GroupMemberNode(number_node, obj)
            self._group_member_nodes[key] = node
        return node

    def _group_children(self, owner: NMObject) -> list[_GroupNode]:
        """Synthetic group rows for a folder-like or dataseries owner.

        Hidden when empty, except for ``_ALWAYS_SHOWN_KINDS`` ("Data",
        "Data Series") — those stay visible even on a brand-new,
        completely empty folder so there's always a row to right-click
        "New..." on.
        """
        if isinstance(owner, NMDataSeries):
            candidates = _DATASERIES_GROUPS
        else:
            candidates = _FOLDER_LIKE_GROUPS
            if isinstance(owner, NMFolder):
                candidates = candidates + _FOLDER_ONLY_GROUPS
        groups = []
        for label, kind in candidates:
            container = getattr(owner, kind, None)
            if container is None:
                continue
            if len(container) > 0 or kind in _ALWAYS_SHOWN_KINDS:
                groups.append(self._group_node(kind, label, owner))
        return groups

    def _children_of(self, node: object | None) -> list[object]:
        """Ordered Qt children of *node* (``None`` = invisible root).

        Cached until the next :meth:`refresh` (nodes are cached too, so
        ``id(node)`` is stable in between).
        """
        key = id(node)
        children = self._children_cache.get(key)
        if children is None:
            children = self._compute_children(node)
            self._children_cache[key] = children
        return children

    def _compute_children(self, node: object | None) -> list[object]:
        if node is None:
            # Always shown, even with zero folders — same reasoning as
            # _ALWAYS_SHOWN_KINDS: a brand-new, completely empty manager
            # still needs a row to right-click "New..." on to create the
            # first folder at all.
            return [self._group_node("folders", "Folders", self._nm)]
        if isinstance(node, _GroupNode):
            # "Sets" is hidden when the container has no sets defined
            # yet, same as Tool Folders/Channels/Epochs — unlike those,
            # it appears under *every* group (potentially many times per
            # folder: every dataseries, channel, epoch...), so always
            # showing it (as v1 did) added a lot of visual noise for a
            # feature most groups never use. Bootstrapping the first set
            # doesn't need "Sets" to be visible first: "New Set..." is
            # also offered directly on the parent group's own context
            # menu (see FolderBrowserWidget._show_tree_context_menu).
            children = node.children()
            container = getattr(node.owner, node.kind, None)
            # Epochs always show a Groups row, after the sets, so groups can
            # be created and filled from the browser
            groups = getattr(container, "groups", None) if node.kind == "epochs" else None
            if groups is not None:
                children = [self._groups_node(node)] + children
            # Data and Epochs always show their Sets row (where new sets are
            # made); other kinds only once they have sets
            sets = getattr(container, "sets", None)
            if sets is not None and (len(sets) > 0 or node.kind in ("data", "epochs")):
                children = [self._sets_node(node)] + children
            return children
        if isinstance(node, _GroupsNode):
            container = node.container
            if container is None:
                return []
            return [self._group_number_node(node, n) for n in container.groups.group_numbers]
        if isinstance(node, _GroupNumberNode):
            container = node.container
            if container is None:
                return []
            members = [container.get(name) for name in container.groups.get_items(node.number)]
            return [self._group_member_node(node, obj) for obj in members if obj is not None]
        if isinstance(node, _SetsNode):
            container = node.container
            if container is None:
                return []
            return [self._set_node(node, name) for name in container.sets.keys()]
        if isinstance(node, _SetNode):
            container = node.container
            if container is None:
                return []
            members = container.sets.get_items(node.name, default=[])
            if not isinstance(members, list):
                return []
            return [self._set_member_node(node, obj) for obj in members]
        if isinstance(node, (NMFolder, NMToolFolder, NMDataSeries)):
            return self._group_children(node)
        return []  # NMData, NMChannel, NMEpoch, _SetMemberNode, _GroupMemberNode are leaves

    def _logical_parent(self, node: object) -> object | None:
        """The node (``_GroupNode``, ``NMObject``, or ``None``) that owns *node*."""
        if isinstance(node, _GroupMemberNode):
            return node.group_number_node
        if isinstance(node, _GroupNumberNode):
            return node.groups_node
        if isinstance(node, _GroupsNode):
            return node.group
        if isinstance(node, _SetMemberNode):
            return node.set_node
        if isinstance(node, _SetNode):
            return node.sets_node
        if isinstance(node, _SetsNode):
            return node.group
        if isinstance(node, _GroupNode):
            return None if node.kind == "folders" else node.owner
        if isinstance(node, NMFolder):
            return self._group_node("folders", "Folders", self._nm)
        if isinstance(node, NMData):
            return self._group_node("data", "Data", node._parent)
        if isinstance(node, NMDataSeries):
            return self._group_node("dataseries", "Data Series", node._parent)
        if isinstance(node, NMToolFolder):
            return self._group_node("toolfolders", "Tool Folders", node._parent)
        if isinstance(node, NMChannel):
            return self._group_node("channels", "Channels", node._parent)
        if isinstance(node, NMEpoch):
            return self._group_node("epochs", "Epochs", node._parent)
        return None

    def _index_for(self, node: object | None) -> QtCore.QModelIndex:
        """Build the QModelIndex for *node* (``None`` -> invisible root)."""
        if node is None:
            return QtCore.QModelIndex()
        siblings = self._children_of(self._logical_parent(node))
        for row, sibling in enumerate(siblings):
            if sibling is node:
                return self.createIndex(row, 0, node)
        return QtCore.QModelIndex()

    # ------------------------------------------------------------------
    # QAbstractItemModel interface

    def index(
        self,
        row: int,
        column: int,
        parent: QtCore.QModelIndex = QtCore.QModelIndex(),
    ) -> QtCore.QModelIndex:
        if not self.hasIndex(row, column, parent):
            return QtCore.QModelIndex()
        parent_node = parent.internalPointer() if parent.isValid() else None
        children = self._children_of(parent_node)
        if row < 0 or row >= len(children):
            return QtCore.QModelIndex()
        return self.createIndex(row, column, children[row])

    def parent(self, index: QtCore.QModelIndex) -> QtCore.QModelIndex:  # type: ignore[override]
        if not index.isValid():
            return QtCore.QModelIndex()
        logical_parent = self._logical_parent(index.internalPointer())
        return self._index_for(logical_parent)

    def rowCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:
        if parent.column() > 0:
            return 0
        parent_node = parent.internalPointer() if parent.isValid() else None
        return len(self._children_of(parent_node))

    def columnCount(self, parent: QtCore.QModelIndex = QtCore.QModelIndex()) -> int:
        # Name, then Data: an epoch's arrays (the tree hides it; the second
        # column shows it when listing epochs)
        return 2

    @staticmethod
    def epoch_of(node: object) -> NMEpoch | None:
        """The epoch a row shows (also as a set or group member), or None."""
        if isinstance(node, (_SetMemberNode, _GroupMemberNode)):
            node = node.obj
        return node if isinstance(node, NMEpoch) else None

    @staticmethod
    def epoch_arrays_text(epoch: NMEpoch) -> str:
        """An epoch's data arrays, every channel: "RecordA0, RecordB0"."""
        return ", ".join(data.name for data in epoch.data)

    def data(self, index: QtCore.QModelIndex, role: int = QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        node = index.internalPointer()
        epoch = self.epoch_of(node)
        if index.column() == 1:
            if role == QtCore.Qt.ItemDataRole.DisplayRole and epoch is not None:
                return self.epoch_arrays_text(epoch)
            return None
        # A channel with filters or transforms on: red, its steps in the tooltip
        transformed = isinstance(node, NMChannel) and node.transform_on
        if role == QtCore.Qt.ItemDataRole.ToolTipRole:
            if transformed:
                return steps_tooltip(node)
            return self.epoch_arrays_text(epoch) if epoch is not None else None
        if role == QtCore.Qt.ItemDataRole.ForegroundRole:
            return QtGui.QBrush(QtGui.QColor(MARK_COLOR)) if transformed else None
        if role != QtCore.Qt.ItemDataRole.DisplayRole:
            return None
        if isinstance(node, (_GroupNode, _SetsNode, _SetNode, _SetMemberNode,
                             _GroupsNode, _GroupNumberNode, _GroupMemberNode)):
            return node.label
        if isinstance(node, NMChannel):
            return node.title  # with its label, "A Vm" (#413)
        if isinstance(node, NMObject):
            return node.name
        return None

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ):
        if orientation == QtCore.Qt.Orientation.Horizontal \
                and role == QtCore.Qt.ItemDataRole.DisplayRole:
            return {0: "Name", 1: "Data"}.get(section)
        return None

    def flags(self, index: QtCore.QModelIndex) -> QtCore.Qt.ItemFlag:
        if not index.isValid():
            return QtCore.Qt.ItemFlag.NoItemFlags
        # Group rows (Data, Data Series, Tool Folders, Channels, Epochs,
        # Folders) are selectable too: selecting one is what drives the
        # detail pane (see FolderBrowserWidget), so it needs the normal
        # Qt highlight/feedback like any other row, not just a silent
        # "current" move with nothing visibly selected.
        return QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable

    # ------------------------------------------------------------------
    # Refresh

    def refresh(self) -> None:
        """Re-read the hierarchy from ``NMManager``.

        The core object model has no change-notification hooks, so this
        must be called explicitly after mutating actions (adding data,
        running a tool, etc.) — it is not automatic. Uses a full
        model reset (loses expand/selection state); fine-grained
        updates can be added later if that proves annoying in practice.
        """
        self.beginResetModel()
        self._group_nodes.clear()
        self._sets_nodes.clear()
        self._set_nodes.clear()
        self._set_member_nodes.clear()
        self._groups_nodes.clear()
        self._group_number_nodes.clear()
        self._group_member_nodes.clear()
        self._children_cache.clear()
        self.endResetModel()
