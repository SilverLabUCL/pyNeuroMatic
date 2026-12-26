"""Tables written to a file (#610): arrays as columns, as CSV or tab-separated
text, for Excel, Prism, R, pandas or Igor.

A row column first, as *rows* says: ``"x"`` (the first array's x values),
the name of an array labelling the rows (e.g. ``ST_data_names``: each row's
data name; a histogram's ``H_..._edges``: each bin's left edge), or None
(no row column). Values at full precision; NaN as ``NaN``, infinities as
``inf`` and ``-inf``; past an array's end, empty.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable

import numpy as np

# Format: its delimiter
TABLE_FORMATS = {"csv": ",", "tsv": "\t"}
_SUFFIX_FORMATS = {".csv": "csv", ".tsv": "tsv", ".txt": "tsv", ".tab": "tsv"}


def table_format_of(path: str | Path, fmt: str | None = None) -> str:
    """The format to write: *fmt* ("csv" or "tsv"), else by *path*'s
    suffix (.csv; .tsv, .txt, .tab: tab-separated), else CSV."""
    if fmt is not None:
        if fmt not in TABLE_FORMATS:
            raise ValueError(f"format: {fmt!r}; one of {', '.join(TABLE_FORMATS)}")
        return fmt
    return _SUFFIX_FORMATS.get(Path(path).suffix.lower(), "csv")


def value_text(value) -> str:
    """A value at full precision (the shortest text that reads back the
    same); NaN as "NaN", infinities as "inf" and "-inf"; None as ""."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return str(value)  # numpy: shortest for its precision (float32 0.1: 0.1)
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def _x_values(data, n: int) -> np.ndarray:
    if data.xarray is not None:
        return np.asarray(data.xarray)[:n]
    return data.xscale.start + data.xscale.delta * np.arange(n)


def _row_labels(rows: str, lookup: Callable, n: int) -> list:
    """The labels in array *rows*: data paths as their names ("nm.Demo.
    RecordA0": RecordA0); a blank one (an epoch not analysed) as its epoch
    (E2), from <prefix>_epoch_num beside <prefix>_data_names."""
    data = lookup(rows)
    if data is None or data.nparray is None:
        raise ValueError(f"rows: no array {rows!r}")
    values = list(data.nparray[:n])
    numbers = None
    if rows.endswith("_data_names"):
        epochs = lookup(rows[:-len("_data_names")] + "_epoch_num")
        numbers = list(epochs.nparray) if epochs is not None and epochs.nparray is not None \
            else None
    labels = []
    for index, value in enumerate(values):
        if isinstance(value, (str, bytes, np.str_)):
            text = value_text(value).rsplit(".", 1)[-1] if value else ""
            if not text and numbers is not None and index < len(numbers):
                text = f"E{int(numbers[index])}"
            labels.append(text)
        else:
            labels.append(value)
    return labels


def write_table(path: str | Path, arrays: list, rows: str | None = None,
                lookup: Callable | None = None, values: Callable | None = None,
                fmt: str | None = None) -> tuple[int, int]:
    """Write *arrays* (NMData) as columns, headed by their names, to *path*.

    Args:
        rows: The row column: "x" (the first array's x), an array's name
            (found with *lookup*), or None.
        lookup: name -> NMData (or None), for *rows*.
        values: NMData -> its values to write (e.g. transformed), else its
            own.
        fmt: "csv" or "tsv"; None: by the suffix (see :func:`table_format_of`).

    Returns:
        (columns, rows) written (not counting the row column or the header).
    """
    if not arrays:
        raise ValueError("no arrays to export")
    columns = [np.asarray(values(d) if values is not None else d.nparray) for d in arrays]
    n = max(len(c) for c in columns)
    header: list[str] = []
    labels: list | None = None
    if rows == "x":
        first = arrays[0]
        units = first.xscale.units
        header.append(f"x ({units})" if units else "x")
        labels = list(_x_values(first, len(columns[0])))
    elif rows is not None:
        header.append(rows)
        labels = _row_labels(rows, lookup or (lambda _name: None), n)
    header += [d.name for d in arrays]
    delimiter = TABLE_FORMATS[table_format_of(path, fmt)]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter=delimiter, lineterminator="\n")
        writer.writerow(header)
        for row in range(n):
            cells = []
            if labels is not None:
                cells.append(value_text(labels[row]) if row < len(labels) else "")
            cells += [value_text(c[row]) if row < len(c) else "" for c in columns]
            writer.writerow(cells)
    return len(columns), n


__all__ = ["TABLE_FORMATS", "table_format_of", "value_text", "write_table"]
