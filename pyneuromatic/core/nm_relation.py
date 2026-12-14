"""Results arrays paired by epoch: Plot x (#613) and Make Relation (#614).

A results subfolder (Stats_, Spike_, Fit_) has a row per epoch, its epoch
numbers in an ``*_epoch_num`` array. Two of its arrays, or arrays of two
subfolders, are paired row by row by those numbers, e.g. an IV relation
(mean current in channel A against mean voltage in channel B) or an FI
relation (spike rate against mean current).
"""
from __future__ import annotations

import numpy as np


def epoch_array(toolfolder):
    """*toolfolder*'s rows' epoch numbers (ST_/SP_/FT_epoch_num), or None."""
    for name in toolfolder.data.keys():
        if name.endswith("_epoch_num"):
            data = toolfolder.data.get(name)
            if data is not None and data.nparray is not None:
                return data
    return None


def repeated_epoch(epochs) -> int | None:
    """The first epoch number found more than once in *epochs*, or None."""
    numbers = [int(e) for e in epochs]
    repeated = sorted({e for e in numbers if numbers.count(e) > 1})
    return repeated[0] if repeated else None


def pair_rows(y, y_epochs, x, x_epochs) -> dict:
    """*y* and *x* paired by their rows' epoch numbers, in x order, rows with
    a NaN left out: a dict of "y", "x", "epochs" (each pair's), "only_y" and
    "only_x" (epochs in one only) and "nans" (pairs left out).
    Raises ValueError for an epoch number repeated (which row is it?)."""
    for epochs in (y_epochs, x_epochs):
        repeated = repeated_epoch(epochs)
        if repeated is not None:
            raise ValueError("epoch %d more than once" % repeated)
    x_by_epoch = {int(e): float(v) for e, v in zip(x_epochs, x)}
    pairs, nans = [], 0
    for e, value in zip(y_epochs, y):
        if int(e) not in x_by_epoch:
            continue
        pair = (x_by_epoch[int(e)], float(value), int(e))
        if np.isnan(pair[:2]).any():
            nans += 1
            continue
        pairs.append(pair)
    pairs.sort()
    y_set = {int(e) for e in y_epochs}
    common = y_set & set(x_by_epoch)
    return {
        "x": np.array([p[0] for p in pairs], dtype=float),
        "y": np.array([p[1] for p in pairs], dtype=float),
        "epochs": [p[2] for p in pairs],
        "only_y": len(y_set - common),
        "only_x": len(set(x_by_epoch) - common),
        "nans": nans,
    }


def pair_by_epoch(y, y_epochs, x, x_epochs) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """:func:`pair_rows` as (y, x, epochs only in y, only in x, NaN)."""
    p = pair_rows(y, y_epochs, x, x_epochs)
    return p["y"], p["x"], p["only_y"], p["only_x"], p["nans"]


def pairing_text(n: int, only_y: int, only_x: int, nans: int,
                 y_name: str, x_name: str) -> str:
    """E.g. "4 epochs paired; 1 only in Stats_Record_A_All_0"; *n* counts
    the pairs with a NaN too."""
    text = f"{n} epoch{'s' * (n != 1)} paired"
    if only_y:
        text += f"; {only_y} only in {y_name}"
    if only_x:
        text += f"; {only_x} only in {x_name}"
    if nans:
        text += f"; {nans} with NaN left out"
    return text


def epochs_text(epochs) -> str:
    """Epoch numbers with runs shortened, e.g. [0, 1, 2, 3, 5] -> "0-3, 5"."""
    runs: list[list[int]] = []
    for e in sorted(int(e) for e in epochs):
        if runs and e == runs[-1][1] + 1:
            runs[-1][1] = e
        else:
            runs.append([e, e])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def repeated_x(xs, epochs) -> str | None:
    """Why *xs* (in order) can't be x values: a value more than once,
    e.g. "x has -60 more than once (epochs 3 and 7)"; else None."""
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1]:
            same = [e for v, e in zip(xs, epochs) if v == xs[i]]
            listed = ", ".join(str(e) for e in sorted(same)[:-1]) + " and " + str(max(same))
            return "x has %g more than once (epochs %s)" % (xs[i], listed)
    return None


# A unit's letter in a relation's suggested prefix (IV_, FI_, GV_...)
_UNIT_LETTERS = (("Hz", "F"), ("S", "G"), ("A", "I"), ("V", "V"), ("s", "T"))
_UNIT_SCALES = ("", "f", "p", "n", "u", "µ", "μ", "m", "k", "M", "G")


def unit_letter(units: str) -> str | None:
    """*units*' letter: I for A (pA, nA...), V for V (mV...), F for Hz, G for
    S (nS...), T for s (ms...); None for other units."""
    units = (units or "").strip()
    for base, letter in _UNIT_LETTERS:
        if units.endswith(base) and units[:-len(base)] in _UNIT_SCALES:
            return letter
    return None


def suggest_prefix(y_units: str, x_units: str) -> str:
    """Make Relation's prefix for y against x from their units, y's letter
    first: e.g. pA against mV: IV_; Hz against pA: FI_; else Rel_."""
    y, x = unit_letter(y_units), unit_letter(x_units)
    return f"{y}{x}_" if y and x else "Rel_"


def units_text(y_units: str, x_units: str) -> str:
    """E.g. "pA against mV" ("no units" for none)."""
    return f"{y_units or 'no units'} against {x_units or 'no units'}"


def made_by_relation(data) -> bool:
    """*data* was made by Make Relation (its note says so)."""
    return any(str(note.get("note", "")).startswith("Make Relation:")
               for note in getattr(data, "notes", None) or [])
