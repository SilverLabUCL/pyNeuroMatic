"""Settings › General › List order (#619): the order of names in the lists
of folders, subfolders, arrays and data series (the strip's, the Browser's,
and Stats2's, Spike2's, Fit2's and Main2's).

Display only: a folder's own order of its arrays (the order they were added)
doesn't change, so commands, scripts and loops over a folder are unaffected.
Channels, epochs and sets keep their own order.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable, TypeVar

from pyneuromatic.core.nm_settings import LIST_ORDERS

ADDED, NEWEST, BY_NAME, BY_NAME_REVERSE = LIST_ORDERS  # the order added (as
# stored); the order added, reversed (a new array first); by name
# (case-insensitive, numbers in order: RecordA2, RecordA10); by name, reversed
ORDERS = LIST_ORDERS
LABELS = {ADDED: "Order added (old to new)", NEWEST: "Order added (new to old)",
          BY_NAME: "Name (A to Z)", BY_NAME_REVERSE: "Name (Z to A)"}

_order = ADDED
_DIGITS = re.compile(r"(\d+)")
T = TypeVar("T")


def set_order(order: str) -> None:
    """Lists from now on in *order* (one of :data:`ORDERS`)."""
    global _order
    if order not in ORDERS:
        raise ValueError("list order: %r; one of %s" % (order, ", ".join(ORDERS)))
    _order = order


def order() -> str:
    return _order


def name_key(name: str) -> tuple:
    """Sorts *name* case-insensitively with its numbers in order, e.g.
    RecordA2 before RecordA10; where one name has a number and the other
    doesn't, the one without first: a first run's Fit_ before Fit1_, Fit2_
    (#622), as Record before Record1."""
    key = []
    for i, part in enumerate(_DIGITS.split(str(name).casefold())):
        if i % 2:
            key.append((1, int(part), part))  # a number
        else:  # each character: a number after any at the same point
            key.extend((0, 0, char) for char in part)
    return tuple(key)


def ordered(items: Iterable[T], name: Callable[[T], str] | None = None,
            how: str | None = None) -> list[T]:
    """*items* (in the order added) in the list order (*how*, else the
    setting's); *name* gives an item's name (default: the item, or its
    ``name``)."""
    items = list(items)
    how = how or _order
    if how == NEWEST:
        return items[::-1]
    if how in (BY_NAME, BY_NAME_REVERSE):
        if name is None:
            def name(item):
                return item if isinstance(item, str) else getattr(item, "name", str(item))
        return sorted(items, key=lambda item: name_key(name(item)),
                      reverse=how == BY_NAME_REVERSE)
    return items


__all__ = ["ADDED", "BY_NAME", "BY_NAME_REVERSE", "LABELS", "NEWEST", "ORDERS", "name_key", "order",
           "ordered", "set_order"]
