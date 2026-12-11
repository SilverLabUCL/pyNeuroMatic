#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for nm_main_op and NMToolMain.

Part of pyNeuroMatic, a Python implementation of NeuroMatic for analyzing,
acquiring and simulating electrophysiology data.
"""
import math
import unittest

import matplotlib
matplotlib.use("Agg")

import numpy as np

from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_main_op import (
    NMMainOp,
    NMMainOpAccumulate,
    _epochs_repr,
    NMMainOpArithmetic,
    NMMainOpArithmeticByArray,
    NMMainOpAverage,
    NMMainOpBaseline,
    NMMainOpDeleteNaNs,
    NMMainOpCrop,
    NMMainOpDeletePoints,
    NMMainOpDFOF,
    NMMainOpDifferentiate,
    NMMainOpFilter,
    NMMainOpHistogram,
    NMMainOpInequality,
    NMMainOpInsertPoints,
    NMMainOpIntegrate,
    NMMainOpMax,
    NMMainOpMin,
    NMMainOpNormalize,
    NMMainOpPlot,
    NMMainOpRedimension,
    NMMainOpReplaceValues,
    NMMainOpConcatenate,
    NMMainOpRescale,
    NMMainOpAlign,
    NMMainOpInterpolate,
    NMMainOpResample,
    NMMainOpRescaleX,
    NMMainOpReverse,
    NMMainOpRotate,
    NMMainOpSmooth,
    NMMainOpSum,
    NMMainOpSumSqr,
    op_from_name,
)
from pyneuromatic.tools.nm_tool_main import NMToolMain
import pyneuromatic.core.nm_history as nmh
from pyneuromatic.core.nm_command_history import runnable_numbers
from unittest.mock import patch

NM = NMManager(quiet=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(name, values, xstart=0.0, xdelta=1.0):
    """Return NMData with the given array values."""
    return NMData(
        NM,
        name=name,
        nparray=np.array(values, dtype=float),
        xscale={"start": xstart, "delta": xdelta, "label": "Time", "units": "ms"},
        yscale={"label": "Vm", "units": "mV"},
    )


def _make_folder_with_data(arrays_by_name):
    """Build NMFolder + direct-data target list from {name: array} dict.

    Returns (folder, targets) where targets is a list of
    {'folder': folder, 'data': nmdata} dicts.
    """
    folder = NMFolder(name="folder0")
    targets = []
    for name, arr in arrays_by_name.items():
        d = folder.data.new(
            name, nparray=np.array(arr, dtype=float)
        )
        targets.append({"folder": folder, "data": d})
    return folder, targets


def _op_run_all(op, arrays_by_name):
    """Build folder + data_items, call op.run_all(), return folder."""
    folder = NMFolder(name="folder0")
    data_items = []
    for name, arr in arrays_by_name.items():
        d = folder.data.new(name, nparray=np.array(arr, dtype=float))
        data_items.append((d, None))   # channel_name=None → parsed from name
    op.run_all(data_items, folder)
    return folder


# ===========================================================================
# TestEpochsRepr
# ===========================================================================

class TestEpochsRepr(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(_epochs_repr([]), "[]")

    def test_single(self):
        self.assertEqual(_epochs_repr([3]), "[3]")

    def test_two_elements(self):
        self.assertEqual(_epochs_repr([2, 5]), "[2, 5]")

    def test_contiguous_from_zero(self):
        self.assertEqual(_epochs_repr(list(range(500))), "list(range(0, 500))")

    def test_contiguous_offset(self):
        self.assertEqual(_epochs_repr([5, 6, 7, 8]), "list(range(5, 9))")

    def test_step_two(self):
        self.assertEqual(_epochs_repr([0, 2, 4, 6]), "list(range(0, 8, 2))")

    def test_non_arithmetic(self):
        self.assertEqual(_epochs_repr([0, 2, 5]), "[0, 2, 5]")

    def test_three_contiguous(self):
        # minimum length that triggers range compression
        self.assertEqual(_epochs_repr([1, 2, 3]), "list(range(1, 4))")


# ===========================================================================
# TestNMMainOpAverage
# ===========================================================================

class TestNMMainOpAverage(unittest.TestCase):
    """Test NMMainOpAverage directly (no NMToolMain machinery)."""

    def setUp(self):
        self.op = NMMainOpAverage()
        # Three A-channel arrays; expected average = [4, 4, 4]
        self.arrays = {
            "RecordA0": [2.0, 2.0, 2.0],
            "RecordA1": [4.0, 4.0, 4.0],
            "RecordA2": [6.0, 6.0, 6.0],
        }

    def _run(self, arrays=None):
        if arrays is None:
            arrays = self.arrays
        return _op_run_all(self.op, arrays)

    # --- correct values ---

    def test_correct_values(self):
        folder = self._run()
        out = folder.data.get("Avg_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [4.0, 4.0, 4.0])

    # --- output naming and results dict ---

    def test_output_name_in_results(self):
        self._run()
        self.assertIn("A", self.op.results)
        self.assertEqual(self.op.results["A"], "Avg_RecordA")

    def test_results_populated_after_run(self):
        self._run()
        self.assertTrue(len(self.op.results) > 0)

    # --- NaN handling ---

    def test_nanmean_ignores_nan(self):
        # self.op.ignore_nans = True by default
        arrays = {
            "RecordA0": [2.0, math.nan, 2.0],
            "RecordA1": [4.0, 4.0,      4.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("Avg_RecordA")
        self.assertIsNotNone(out)
        # nanmean of [2, nan, 2] and [4, 4, 4] at index 1 = mean([nan, 4]) = 4.0
        self.assertTrue(np.isfinite(out.nparray[1]))
        np.testing.assert_array_almost_equal(out.nparray, [3.0, 4.0, 3.0])

    def test_mean_nan_propagates(self):
        self.op.ignore_nans = False
        arrays = {
            "RecordA0": [2.0, math.nan, 2.0],
            "RecordA1": [4.0, 4.0,      4.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("Avg_RecordA")
        self.assertIsNotNone(out)
        self.assertTrue(math.isnan(out.nparray[1]))

    # --- unequal lengths ---

    def test_unequal_lengths_truncates(self):
        arrays = {
            "RecordA0": [1.0, 2.0, 3.0],
            "RecordA1": [1.0, 2.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("Avg_RecordA")
        self.assertIsNotNone(out)
        self.assertEqual(len(out.nparray), 2)

    # --- two channels ---

    def test_two_channels(self):
        arrays = {
            "RecordA0": [1.0, 2.0],
            "RecordA1": [3.0, 4.0],
            "RecordB0": [5.0, 6.0],
            "RecordB1": [7.0, 8.0],
        }
        folder = self._run(arrays)
        self.assertIsNotNone(folder.data.get("Avg_RecordA"))
        self.assertIsNotNone(folder.data.get("Avg_RecordB"))

    # --- state reset ---

    def test_run_all_clears_previous_results(self):
        self._run()   # Avg_RecordA
        # Second run with different prefix — results should reflect new output name
        arrays2 = {"StimulusA0": [10.0], "StimulusA1": [20.0]}
        _op_run_all(self.op, arrays2)
        # Channel is still "A" but prefix changed → output name differs
        self.assertEqual(self.op.results.get("A"), "Avg_StimulusA")

    # --- ignore_nans property ---

    def test_ignore_nans_default_true(self):
        self.assertTrue(self.op.ignore_nans)

    def test_ignore_nans_setter(self):
        self.op.ignore_nans = False
        self.assertFalse(self.op.ignore_nans)

    def test_ignore_nans_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.op.ignore_nans = 1

    def test_ignore_nans_rejects_in_init(self):
        with self.assertRaises(TypeError):
            NMMainOpAverage(ignore_nans="yes")

    # --- no folder / no data ---

    def test_no_folder_is_graceful(self):
        # run_all with folder=None → no crash, no results
        data_items = [(_make_data("RecordA0", [1.0, 2.0]), None)]
        self.op.run_all(data_items, None)
        self.assertEqual(self.op.results, {})

    def test_data_without_nparray_is_skipped(self):
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0")   # no nparray
        self.op.run_all([(d, None)], folder)
        self.assertEqual(self.op.results, {})

    # --- notes ---

    def test_note_on_output_array(self):
        # consecutive epochs → range notation
        folder = self._run({"RecordA0": [1.0, 2.0], "RecordA1": [3.0, 4.0], "RecordA2": [5.0, 6.0]})
        out = folder.data.get("Avg_RecordA")
        self.assertIsNotNone(out)
        self.assertEqual(len(out.notes), 1)
        note = out.notes[0]["note"]
        self.assertIn("folder=folder0", note)
        self.assertIn("channel=A", note)
        self.assertIn("epochs=0-2", note)
        self.assertIn("n_epochs=3", note)

    def test_note_non_consecutive_epochs(self):
        # non-consecutive epochs → list notation
        folder = self._run({"RecordA0": [1.0], "RecordA2": [2.0], "RecordA5": [3.0]})
        out = folder.data.get("Avg_RecordA")
        note = out.notes[0]["note"]
        self.assertIn("epochs=[0,2,5]", note)

    # --- compute_stdv / compute_var / compute_sem ---

    def test_compute_stdv_default_false(self):
        self.assertFalse(self.op.compute_stdv)

    def test_compute_var_default_false(self):
        self.assertFalse(self.op.compute_var)

    def test_compute_sem_default_false(self):
        self.assertFalse(self.op.compute_sem)

    def test_compute_stdv_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.op.compute_stdv = 1

    def test_compute_var_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.op.compute_var = "yes"

    def test_compute_sem_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.op.compute_sem = 0

    def test_compute_stdv_writes_array(self):
        self.op.compute_stdv = True
        folder = self._run()
        self.assertIsNotNone(folder.data.get("Stdv_Avg_RecordA"))

    def test_compute_stdv_values(self):
        # [2,2,2], [4,4,4], [6,6,6] → stdv (ddof=1) = 2.0 at each point
        self.op.compute_stdv = True
        folder = self._run()
        out = folder.data.get("Stdv_Avg_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [2.0, 2.0, 2.0])

    def test_compute_var_values(self):
        self.op.compute_var = True
        folder = self._run()
        out = folder.data.get("Var_Avg_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [4.0, 4.0, 4.0])

    def test_compute_sem_values(self):
        import math
        self.op.compute_sem = True
        folder = self._run()
        out = folder.data.get("SEM_Avg_RecordA")
        self.assertIsNotNone(out)
        # stdv=2.0, n=3, sem=2/sqrt(3)
        expected = 2.0 / math.sqrt(3)
        np.testing.assert_array_almost_equal(out.nparray, [expected, expected, expected])

    def test_all_three_writes_three_extra_arrays(self):
        self.op.compute_stdv = True
        self.op.compute_var = True
        self.op.compute_sem = True
        folder = self._run()
        self.assertIsNotNone(folder.data.get("Stdv_Avg_RecordA"))
        self.assertIsNotNone(folder.data.get("Var_Avg_RecordA"))
        self.assertIsNotNone(folder.data.get("SEM_Avg_RecordA"))

    def test_stdv_note_on_output_array(self):
        self.op.compute_stdv = True
        folder = self._run({"RecordA0": [2.0, 2.0], "RecordA1": [4.0, 4.0], "RecordA2": [6.0, 6.0]})
        out = folder.data.get("Stdv_Avg_RecordA")
        self.assertIsNotNone(out)
        self.assertEqual(len(out.notes), 1)
        note = out.notes[0]["note"]
        self.assertIn("NMStdv(folder=folder0", note)
        self.assertIn("channel=A", note)
        self.assertIn("n_epochs=3", note)


# ===========================================================================
# TestNMMainOpSum
# ===========================================================================

class TestNMMainOpSum(unittest.TestCase):
    """Test NMMainOpSum directly."""

    def setUp(self):
        self.op = NMMainOpSum()
        self.arrays = {
            "RecordA0": [1.0, 2.0, 3.0],
            "RecordA1": [4.0, 5.0, 6.0],
        }

    def _run(self, arrays=None):
        if arrays is None:
            arrays = self.arrays
        return _op_run_all(self.op, arrays)

    def test_correct_values(self):
        folder = self._run()
        out = folder.data.get("Sum_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [5.0, 7.0, 9.0])

    def test_output_name(self):
        folder = self._run()
        self.assertIsNotNone(folder.data.get("Sum_RecordA"))

    def test_nan_handling_ignore_nans(self):
        # self.op.ignore_nans = True by default
        arrays = {
            "RecordA0": [math.nan, 2.0],
            "RecordA1": [4.0, 5.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("Sum_RecordA")
        self.assertIsNotNone(out)
        # nansum treats nan as 0, so [nan+4, 2+5] = [4, 7]
        np.testing.assert_array_almost_equal(out.nparray, [4.0, 7.0])

    def test_nan_propagates_when_ignore_nans_false(self):
        self.op.ignore_nans = False
        arrays = {
            "RecordA0": [math.nan, 2.0],
            "RecordA1": [4.0, 5.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("Sum_RecordA")
        self.assertTrue(math.isnan(out.nparray[0]))
        self.assertEqual(out.nparray[1], 7.0)

    def test_two_channels(self):
        arrays = {
            "RecordA0": [1.0, 2.0],
            "RecordA1": [3.0, 4.0],
            "RecordB0": [5.0, 6.0],
            "RecordB1": [7.0, 8.0],
        }
        folder = self._run(arrays)
        self.assertIsNotNone(folder.data.get("Sum_RecordA"))
        self.assertIsNotNone(folder.data.get("Sum_RecordB"))

    def test_no_folder_graceful(self):
        data_items = [(_make_data("RecordA0", [1.0, 2.0]), None)]
        self.op.run_all(data_items, None)
        self.assertEqual(self.op.results, {})

    def test_note_written(self):
        folder = self._run({"RecordA0": [1.0], "RecordA1": [2.0]})
        out = folder.data.get("Sum_RecordA")
        self.assertIsNotNone(out)
        self.assertEqual(len(out.notes), 1)
        note = out.notes[0]["note"]
        self.assertIn("NMSum(folder=folder0", note)
        self.assertIn("channel=A", note)
        self.assertIn("n_epochs=2", note)


# ===========================================================================
# TestNMMainOpSumSqr
# ===========================================================================

class TestNMMainOpSumSqr(unittest.TestCase):
    """Test NMMainOpSumSqr directly."""

    def setUp(self):
        self.op = NMMainOpSumSqr()

    def _run(self, arrays):
        return _op_run_all(self.op, arrays)

    def test_correct_values(self):
        # [1,2] and [3,4] → [1²+3², 2²+4²] = [10, 20]
        folder = self._run({"RecordA0": [1.0, 2.0], "RecordA1": [3.0, 4.0]})
        out = folder.data.get("SumSqr_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [10.0, 20.0])

    def test_output_name(self):
        folder = self._run({"RecordA0": [1.0], "RecordA1": [2.0]})
        self.assertIsNotNone(folder.data.get("SumSqr_RecordA"))

    def test_nan_handling_ignore_nans(self):
        arrays = {
            "RecordA0": [math.nan, 2.0],
            "RecordA1": [3.0, 4.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("SumSqr_RecordA")
        self.assertIsNotNone(out)
        # nansum: [nan²+9, 4+16] = [9, 20]
        np.testing.assert_array_almost_equal(out.nparray, [9.0, 20.0])

    def test_note_written(self):
        folder = self._run({"RecordA0": [1.0], "RecordA1": [2.0]})
        out = folder.data.get("SumSqr_RecordA")
        self.assertIsNotNone(out)
        note = out.notes[0]["note"]
        self.assertIn("NMSumSqr(folder=folder0", note)
        self.assertIn("channel=A", note)


# ===========================================================================
# TestNMMainOpMin
# ===========================================================================

class TestNMMainOpMin(unittest.TestCase):
    """Test NMMainOpMin directly."""

    def setUp(self):
        self.op = NMMainOpMin()

    def _run(self, arrays):
        return _op_run_all(self.op, arrays)

    def test_correct_values(self):
        # [1,5] and [3,2] → point-by-point min = [1, 2]
        folder = self._run({"RecordA0": [1.0, 5.0], "RecordA1": [3.0, 2.0]})
        out = folder.data.get("Min_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [1.0, 2.0])

    def test_output_name(self):
        folder = self._run({"RecordA0": [1.0], "RecordA1": [2.0]})
        self.assertIsNotNone(folder.data.get("Min_RecordA"))

    def test_nan_handling_ignore_nans(self):
        arrays = {
            "RecordA0": [math.nan, 5.0],
            "RecordA1": [3.0, 2.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("Min_RecordA")
        self.assertIsNotNone(out)
        # nanmin ignores nan: [3.0, 2.0]
        np.testing.assert_array_almost_equal(out.nparray, [3.0, 2.0])

    def test_note_written(self):
        folder = self._run({"RecordA0": [1.0], "RecordA1": [2.0]})
        out = folder.data.get("Min_RecordA")
        self.assertIsNotNone(out)
        note = out.notes[0]["note"]
        self.assertIn("NMMin(folder=folder0", note)
        self.assertIn("channel=A", note)


# ===========================================================================
# TestNMMainOpMax
# ===========================================================================

class TestNMMainOpMax(unittest.TestCase):
    """Test NMMainOpMax directly."""

    def setUp(self):
        self.op = NMMainOpMax()

    def _run(self, arrays):
        return _op_run_all(self.op, arrays)

    def test_correct_values(self):
        # [1,5] and [3,2] → point-by-point max = [3, 5]
        folder = self._run({"RecordA0": [1.0, 5.0], "RecordA1": [3.0, 2.0]})
        out = folder.data.get("Max_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [3.0, 5.0])

    def test_output_name(self):
        folder = self._run({"RecordA0": [1.0], "RecordA1": [2.0]})
        self.assertIsNotNone(folder.data.get("Max_RecordA"))

    def test_nan_handling_ignore_nans(self):
        arrays = {
            "RecordA0": [math.nan, 5.0],
            "RecordA1": [3.0, 2.0],
        }
        folder = self._run(arrays)
        out = folder.data.get("Max_RecordA")
        self.assertIsNotNone(out)
        # nanmax ignores nan: [3.0, 5.0]
        np.testing.assert_array_almost_equal(out.nparray, [3.0, 5.0])

    def test_note_written(self):
        folder = self._run({"RecordA0": [1.0], "RecordA1": [2.0]})
        out = folder.data.get("Max_RecordA")
        self.assertIsNotNone(out)
        note = out.notes[0]["note"]
        self.assertIn("NMMax(folder=folder0", note)
        self.assertIn("channel=A", note)


# ===========================================================================
# TestNMMainOpRedimension
# ===========================================================================

class TestNMMainOpRedimension(unittest.TestCase):
    """Test NMMainOpRedimension directly."""

    def setUp(self):
        self.op = NMMainOpRedimension()
        self.data = _make_data("RecordA0", [1.0, 2.0, 3.0, 4.0, 5.0])

    def _run(self):
        self.op.run(self.data)

    # --- truncate ---

    def test_truncate(self):
        self.op.n_points = 3
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0])

    # --- extend ---

    def test_extend_with_zeros(self):
        self.op.n_points = 7
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0])

    def test_extend_with_fill(self):
        self.op.n_points = 7
        self.op.fill = 9.0
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 9.0])

    # --- edge cases ---

    def test_noop_when_n_points_zero(self):
        self.op.n_points = 0
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_same_length_no_change(self):
        self.op.n_points = 5
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        self.op.n_points = 3
        self.op.run(d)   # should not raise

    # --- validation ---

    def test_n_points_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.op.n_points = True

    def test_n_points_rejects_float(self):
        with self.assertRaises(TypeError):
            self.op.n_points = 3.0

    def test_n_points_rejects_negative(self):
        with self.assertRaises(ValueError):
            self.op.n_points = -1

    def test_fill_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.op.fill = True

    def test_fill_accepts_int(self):
        self.op.fill = 2
        self.assertEqual(self.op.fill, 2.0)
        self.assertIsInstance(self.op.fill, float)

    # --- notes ---

    def test_note_truncate(self):
        self.op.n_points = 3
        self.op.run(self.data)
        self.assertEqual(len(self.data.notes), 1)
        note = self.data.notes[0]["note"]
        self.assertIn("NMRedimension(n_points=3, fill=0.0)", note)

    def test_note_pad(self):
        self.op.n_points = 7
        self.op.fill = 9.0
        self.op.run(self.data)
        self.assertEqual(len(self.data.notes), 1)
        note = self.data.notes[0]["note"]
        self.assertIn("NMRedimension(n_points=7, fill=9.0)", note)


# ===========================================================================
# TestNMMainOpInsertPoints
# ===========================================================================

class TestNMMainOpInsertPoints(unittest.TestCase):
    """Test NMMainOpInsertPoints directly."""

    def setUp(self):
        self.op = NMMainOpInsertPoints()
        self.data = _make_data("RecordA0", [1.0, 2.0, 3.0])

    def _run(self):
        self.op.run(self.data)

    # --- insertion ---

    def test_insert_at_start(self):
        self.op.index = 0
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [0.0, 1.0, 2.0, 3.0])

    def test_insert_at_end(self):
        self.op.index = 3
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 0.0])

    def test_insert_in_middle(self):
        self.op.index = 1
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 0.0, 2.0, 3.0])

    def test_insert_multiple(self):
        self.op.index = 1
        self.op.n_points = 2
        self.op.fill = 9.0
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 9.0, 9.0, 2.0, 3.0])

    def test_insert_with_fill(self):
        self.op.fill = 7.0
        self._run()
        self.assertEqual(self.data.nparray[0], 7.0)

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        self.op.run(d)   # should not raise

    # --- validation ---

    def test_index_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.op.index = True

    def test_index_rejects_negative(self):
        with self.assertRaises(ValueError):
            self.op.index = -1

    def test_n_points_rejects_zero(self):
        with self.assertRaises(ValueError):
            self.op.n_points = 0

    def test_fill_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.op.fill = False

    # --- notes ---

    def test_note_written(self):
        self.op.index = 1
        self.op.n_points = 2
        self.op.fill = 0.0
        self.op.run(self.data)
        self.assertEqual(len(self.data.notes), 1)
        note = self.data.notes[0]["note"]
        self.assertIn("NMInsertPoints(index=1, n_points=2, fill=0.0)", note)


# ===========================================================================
# TestNMMainOpDeletePoints
# ===========================================================================

class TestNMMainOpCrop(unittest.TestCase):
    """Crop to an x range (#611): the points from X begin to X end kept."""

    def _crop(self, values, xbgn, xend, xstart=0.0, xdelta=0.5):
        d = _make_data("RecordA0", values, xstart=xstart, xdelta=xdelta)
        NMMainOpCrop(xbgn=xbgn, xend=xend).run_all([(d, None)], folder=None)
        return d

    def test_keeps_x_begin_to_x_end(self):
        d = self._crop(np.arange(10.0), 2.0, 5.0, xdelta=0.5)  # x 0 to 4.5
        np.testing.assert_array_equal(d.nparray, np.arange(4.0, 10.0))  # x 2 to 4.5
        self.assertEqual((d.xscale.start, d.xscale.delta), (2.0, 0.5))
        d = self._crop(np.arange(10.0), 1.0, 2.0, xdelta=0.5)
        np.testing.assert_array_equal(d.nparray, [2.0, 3.0, 4.0])  # inclusive
        self.assertEqual(d.xscale.start, 1.0)

    def test_open_ends(self):
        d = self._crop(np.arange(10.0), -math.inf, 1.0)
        np.testing.assert_array_equal(d.nparray, [0.0, 1.0, 2.0])
        self.assertEqual(d.xscale.start, 0.0)
        d = self._crop(np.arange(10.0), 3.5, math.inf)
        np.testing.assert_array_equal(d.nparray, [7.0, 8.0, 9.0])
        d = self._crop(np.arange(4.0), -math.inf, math.inf)  # all kept
        np.testing.assert_array_equal(d.nparray, np.arange(4.0))
        self.assertEqual(len(d.notes), 0)  # nothing done, nothing noted

    def test_between_points(self):
        """A range between points: the points inside it."""
        d = self._crop(np.arange(10.0), 1.2, 2.7)  # points at x 1.5, 2, 2.5
        np.testing.assert_array_equal(d.nparray, [3.0, 4.0, 5.0])
        self.assertEqual(d.xscale.start, 1.5)

    def test_x_start_not_zero(self):
        d = self._crop(np.arange(10.0), 12.0, 13.0, xstart=10.0, xdelta=1.0)
        np.testing.assert_array_equal(d.nparray, [2.0, 3.0])
        self.assertEqual(d.xscale.start, 12.0)

    def test_outside_refused_before_any_change(self):
        a = _make_data("RecordA0", np.arange(4.0))
        b = _make_data("RecordA1", np.arange(4.0), xstart=100.0)
        with self.assertRaisesRegex(ValueError, "none of RecordA1's points"):
            NMMainOpCrop(xbgn=0.0, xend=2.0).run_all([(a, None), (b, None)], folder=None)
        np.testing.assert_array_equal(a.nparray, np.arange(4.0))  # unchanged

    def test_x_array_refused(self):
        d = _make_data("RecordA0", np.arange(4.0))
        d.set_xarray_from(_make_data("Xs", [0.0, 1.0, 4.0, 9.0]))
        with self.assertRaisesRegex(ValueError, "has an x array"):
            NMMainOpCrop(xbgn=0.0, xend=2.0).run_all([(d, None)], folder=None)
        self.assertEqual(len(d.nparray), 4)

    def test_bad_ranges(self):
        for xbgn, xend in ((2.0, 1.0), (1.0, 1.0), (math.nan, 1.0)):
            with self.assertRaises(ValueError):
                NMMainOpCrop(xbgn=xbgn, xend=xend)
        with self.assertRaises(TypeError):
            NMMainOpCrop(xbgn="0", xend=1.0)

    def test_note_and_registry(self):
        d = self._crop(np.arange(10.0), 1.0, 2.0)
        self.assertIn("NMCrop(xbgn=1.0, xend=2.0, points=2 to 4 of 10)", d.notes[-1]["note"])
        self.assertIsInstance(op_from_name("crop"), NMMainOpCrop)

    def test_command_runs_again(self):
        nm = NMManager(quiet=True, command_history=True)
        series = nm.folders.new("Demo").new_dataseries("Rec", n_epochs=2, n_points=10)
        nm.main.op = NMMainOpCrop(xbgn=-math.inf, xend=3.0)
        nm.main.run_selection(series, channel="A", epochs="all")
        commands = [e["command"] for e in nm.command_history.buffer]
        self.assertIn("nm.main.op = NMMainOpCrop(xbgn=float('-inf'), xend=3.0)", commands)
        other = NMManager(quiet=True)
        for command in commands:
            if command.startswith("nm."):
                exec(command, {"nm": other, "NMMainOpCrop": NMMainOpCrop})
        again = other.folders["Demo"].dataseries["Rec"]
        self.assertEqual(len(again.get_data("A", "E1").nparray), 4)  # x 0 to 3
        self.assertEqual(series.channels["A"].xscale.start, 0.0)


class TestNMMainOpDeletePoints(unittest.TestCase):
    """Test NMMainOpDeletePoints directly."""

    def setUp(self):
        self.op = NMMainOpDeletePoints()
        self.data = _make_data("RecordA0", [1.0, 2.0, 3.0, 4.0, 5.0])

    def _run(self):
        self.op.run(self.data)

    # --- deletion ---

    def test_delete_at_start(self):
        self.op.index = 0
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [2.0, 3.0, 4.0, 5.0])

    def test_delete_at_end(self):
        self.op.index = 4
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0])

    def test_delete_in_middle(self):
        self.op.index = 2
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 4.0, 5.0])

    def test_delete_multiple(self):
        self.op.index = 1
        self.op.n_points = 3
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 5.0])

    def test_index_out_of_range_no_change(self):
        self.op.index = 10
        self._run()
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0, 5.0])

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        self.op.run(d)   # should not raise

    # --- validation ---

    def test_index_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.op.index = True

    def test_index_rejects_negative(self):
        with self.assertRaises(ValueError):
            self.op.index = -1

    def test_n_points_rejects_zero(self):
        with self.assertRaises(ValueError):
            self.op.n_points = 0

    def test_n_points_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.op.n_points = True

    # --- notes ---

    def test_note_written(self):
        self.op.index = 2
        self.op.n_points = 3
        self.op.run(self.data)
        self.assertEqual(len(self.data.notes), 1)
        note = self.data.notes[0]["note"]
        self.assertIn("NMDeletePoints(index=2, n_points=3)", note)


# ===========================================================================
# TestOpFromName (registry)
# ===========================================================================

class TestOpFromName(unittest.TestCase):

    def test_average_by_name(self):
        op = op_from_name("average")
        self.assertIsInstance(op, NMMainOpAverage)

    def test_scale_name_raises(self):
        with self.assertRaises(ValueError):
            op_from_name("scale")

    def test_redimension_by_name(self):
        op = op_from_name("redimension")
        self.assertIsInstance(op, NMMainOpRedimension)

    def test_insert_points_by_name(self):
        op = op_from_name("insert_points")
        self.assertIsInstance(op, NMMainOpInsertPoints)

    def test_delete_points_by_name(self):
        op = op_from_name("delete_points")
        self.assertIsInstance(op, NMMainOpDeletePoints)

    def test_baseline_by_name(self):
        op = op_from_name("baseline")
        self.assertIsInstance(op, NMMainOpBaseline)

    def test_reverse_by_name(self):
        op = op_from_name("reverse")
        self.assertIsInstance(op, NMMainOpReverse)

    def test_rotate_by_name(self):
        op = op_from_name("rotate")
        self.assertIsInstance(op, NMMainOpRotate)

    def test_integrate_by_name(self):
        op = op_from_name("integrate")
        self.assertIsInstance(op, NMMainOpIntegrate)

    def test_differentiate_by_name(self):
        op = op_from_name("differentiate")
        self.assertIsInstance(op, NMMainOpDifferentiate)

    def test_replace_values_by_name(self):
        op = op_from_name("replace_values")
        self.assertIsInstance(op, NMMainOpReplaceValues)

    def test_delete_nans_by_name(self):
        op = op_from_name("delete_nans")
        self.assertIsInstance(op, NMMainOpDeleteNaNs)

    def test_normalize_by_name(self):
        op = op_from_name("normalize")
        self.assertIsInstance(op, NMMainOpNormalize)

    def test_sum_by_name(self):
        op = op_from_name("sum")
        self.assertIsInstance(op, NMMainOpSum)

    def test_sum_sqr_by_name(self):
        op = op_from_name("sum_sqr")
        self.assertIsInstance(op, NMMainOpSumSqr)

    def test_min_by_name(self):
        op = op_from_name("min")
        self.assertIsInstance(op, NMMainOpMin)

    def test_max_by_name(self):
        op = op_from_name("max")
        self.assertIsInstance(op, NMMainOpMax)

    def test_arithmetic_by_name(self):
        op = op_from_name("arithmetic")
        self.assertIsInstance(op, NMMainOpArithmetic)

    def test_arithmetic_by_array_by_name(self):
        op = op_from_name("arithmetic_by_array")
        self.assertIsInstance(op, NMMainOpArithmeticByArray)

    def test_case_insensitive(self):
        op = op_from_name("AVERAGE")
        self.assertIsInstance(op, NMMainOpAverage)

    def test_unknown_name_raises(self):
        with self.assertRaises(ValueError):
            op_from_name("badop")

    def test_non_string_raises(self):
        with self.assertRaises(TypeError):
            op_from_name(42)


# ===========================================================================
# TestNMMainOpBaseline
# ===========================================================================


class TestNMMainOpBaseline(unittest.TestCase):
    """Tests for NMMainOpBaseline (per_array and average modes)."""

    # ------------------------------------------------------------------
    # per_array mode

    def test_per_array_subtracts_correct_baseline(self):
        # window [0,1] covers first 2 points [2,2] → baseline=2
        op = NMMainOpBaseline(xbgn=0.0, xend=1.0, mode="per_array")
        d = _make_data("RecordA0", [2.0, 2.0, 4.0, 4.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [0.0, 0.0, 2.0, 2.0])

    def test_per_array_different_baselines(self):
        # Two arrays with different values in baseline window → independent shifts
        op = NMMainOpBaseline(xbgn=0.0, xend=0.0, mode="per_array")
        d1 = _make_data("RecordA0", [1.0, 5.0], xstart=0.0, xdelta=1.0)
        d2 = _make_data("RecordA1", [3.0, 7.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d1)
        op.run(d2)
        np.testing.assert_array_almost_equal(d1.nparray, [0.0, 4.0])
        np.testing.assert_array_almost_equal(d2.nparray, [0.0, 4.0])

    def test_per_array_nan_ignored(self):
        op = NMMainOpBaseline(xbgn=0.0, xend=1.0, mode="per_array", ignore_nans=True)
        d = _make_data("RecordA0", [np.nan, 2.0, 5.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        # nanmean([nan, 2.0]) = 2.0 → subtracted
        self.assertTrue(math.isfinite(float(d.nparray[2])))
        self.assertAlmostEqual(float(d.nparray[2]), 3.0)

    def test_per_array_nan_propagates(self):
        op = NMMainOpBaseline(xbgn=0.0, xend=1.0, mode="per_array", ignore_nans=False)
        d = _make_data("RecordA0", [np.nan, 2.0, 5.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        # mean([nan, 2.0]) = nan → all points become nan
        self.assertTrue(np.all(np.isnan(d.nparray)))

    def test_window_out_of_range_no_subtraction(self):
        # Window is past end of array → empty slice → baseline=0 → no change
        op = NMMainOpBaseline(xbgn=100.0, xend=200.0, mode="per_array")
        d = _make_data("RecordA0", [5.0, 6.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [5.0, 6.0])

    def test_window_partial_clip(self):
        # Window extends beyond array end — only existing samples used
        op = NMMainOpBaseline(xbgn=1.0, xend=10.0, mode="per_array")
        # xdelta=1, array=[0,1,2,3]; window 1..10 clips to indices 1..4
        d = _make_data("RecordA0", [0.0, 2.0, 4.0, 6.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        # baseline = mean([2,4,6]) = 4.0
        np.testing.assert_array_almost_equal(d.nparray, [-4.0, -2.0, 0.0, 2.0])

    # ------------------------------------------------------------------
    # average mode

    def test_average_mode_shared_baseline(self):
        # 3 arrays [2,2], [4,4], [6,6]; window covers full array → baselines 2,4,6
        # avg baseline = 4; all shifted by -4
        op = NMMainOpBaseline(xbgn=0.0, xend=1.0, mode="average")
        d1 = _make_data("RecordA0", [2.0, 2.0], xstart=0.0, xdelta=1.0)
        d2 = _make_data("RecordA1", [4.0, 4.0], xstart=0.0, xdelta=1.0)
        d3 = _make_data("RecordA2", [6.0, 6.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d1, "A")
        op.run(d2, "A")
        op.run(d3, "A")
        op.run_finish()
        np.testing.assert_array_almost_equal(d1.nparray, [-2.0, -2.0])
        np.testing.assert_array_almost_equal(d2.nparray, [0.0, 0.0])
        np.testing.assert_array_almost_equal(d3.nparray, [2.0, 2.0])

    def test_average_mode_per_channel(self):
        # Channel A: baselines 2,4 → avg=3; Channel B: baseline 10 → avg=10
        op = NMMainOpBaseline(xbgn=0.0, xend=0.0, mode="average")
        a0 = _make_data("RecordA0", [2.0, 8.0], xstart=0.0, xdelta=1.0)
        a1 = _make_data("RecordA1", [4.0, 8.0], xstart=0.0, xdelta=1.0)
        b0 = _make_data("RecordB0", [10.0, 5.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(a0, "A")
        op.run(a1, "A")
        op.run(b0, "B")
        op.run_finish()
        # A: avg baseline = (2+4)/2 = 3
        np.testing.assert_array_almost_equal(a0.nparray, [-1.0, 5.0])
        np.testing.assert_array_almost_equal(a1.nparray, [1.0, 5.0])
        # B: avg baseline = 10
        np.testing.assert_array_almost_equal(b0.nparray, [0.0, -5.0])

    def test_average_mode_nan_ignored(self):
        # NaN in baseline window → nanmean used, result finite
        op = NMMainOpBaseline(xbgn=0.0, xend=1.0, mode="average", ignore_nans=True)
        d = _make_data("RecordA0", [np.nan, 4.0, 10.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d, "A")
        op.run_finish()
        # nanmean([nan, 4]) = 4 → subtract 4
        self.assertAlmostEqual(float(d.nparray[2]), 6.0)

    # ------------------------------------------------------------------
    # validation

    def test_mode_rejects_unknown(self):
        with self.assertRaises(ValueError):
            NMMainOpBaseline(mode="median")

    def test_mode_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpBaseline(mode=1)

    def test_xend_before_xbgn_raises(self):
        op = NMMainOpBaseline(xbgn=5.0, xend=2.0)
        with self.assertRaises(ValueError):
            op.run_init()  # calls _validate_window → raises

    def test_xbgn_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpBaseline(xbgn=True)

    def test_xend_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpBaseline(xend=True)

    def test_xbgn_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpBaseline(xbgn=float("nan"))

    def test_xend_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpBaseline(xend=float("nan"))

    def test_ignore_nans_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpBaseline(ignore_nans=1)

    def test_skips_non_ndarray(self):
        op = NMMainOpBaseline()
        d = NMData(NM, name="RecordA0")  # no nparray
        op.run_init()
        op.run(d)  # should not raise

    # --- notes ---

    def test_per_array_note_written(self):
        op = NMMainOpBaseline(xbgn=0.0, xend=0.0, mode="per_array")
        d = _make_data("RecordA0", [3.0, 5.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertEqual(len(d.notes), 1)
        note = d.notes[0]["note"]
        self.assertIn("NMBaseline(", note)
        self.assertIn("xbgn=0.0", note)
        self.assertIn("mode='per_array'", note)
        self.assertIn("baseline=3", note)

    def test_average_note_written(self):
        op = NMMainOpBaseline(xbgn=0.0, xend=0.0, mode="average")
        d1 = _make_data("RecordA0", [2.0, 8.0], xstart=0.0, xdelta=1.0)
        d2 = _make_data("RecordA1", [4.0, 6.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d1, "A")
        op.run(d2, "A")
        op.run_finish()
        # avg baseline = (2+4)/2 = 3
        for d in (d1, d2):
            self.assertEqual(len(d.notes), 1)
            note = d.notes[0]["note"]
            self.assertIn("NMBaseline(", note)
            self.assertIn("xbgn=0.0", note)
            self.assertIn("mode='average'", note)
            self.assertIn("channel=A", note)
            self.assertIn("baseline=3", note)


# ===========================================================================
# TestNMMainOpReverse
# ===========================================================================


class TestNMMainOpReverse(unittest.TestCase):
    """Test NMMainOpReverse directly."""

    def setUp(self):
        self.op = NMMainOpReverse()
        self.data = _make_data("RecordA0", [1.0, 2.0, 3.0, 4.0])

    # --- correct values ---

    def test_reverse(self):
        self.op.run(self.data)
        np.testing.assert_array_equal(self.data.nparray, [4.0, 3.0, 2.0, 1.0])

    def test_reverse_twice_is_identity(self):
        self.op.run(self.data)
        self.op.run(self.data)
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0])

    def test_single_element(self):
        d = _make_data("RecordA0", [5.0])
        self.op.run(d)
        np.testing.assert_array_equal(d.nparray, [5.0])

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        self.op.run(d)  # should not raise

    # --- notes ---

    def test_note_written(self):
        self.op.run(self.data)
        self.assertEqual(len(self.data.notes), 1)
        self.assertEqual(self.data.notes[0]["note"], "NMReverse()")


# ===========================================================================
# TestNMMainOpRotate
# ===========================================================================


class TestNMMainOpRotate(unittest.TestCase):
    """Test NMMainOpRotate directly."""

    def setUp(self):
        self.op = NMMainOpRotate()
        self.data = _make_data("RecordA0", [1.0, 2.0, 3.0, 4.0])

    # --- correct values ---

    def test_rotate_right(self):
        self.op.n_points = 1
        self.op.run(self.data)
        np.testing.assert_array_equal(self.data.nparray, [4.0, 1.0, 2.0, 3.0])

    def test_rotate_left(self):
        self.op.n_points = -1
        self.op.run(self.data)
        np.testing.assert_array_equal(self.data.nparray, [2.0, 3.0, 4.0, 1.0])

    def test_rotate_by_length_is_identity(self):
        self.op.n_points = 4
        self.op.run(self.data)
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0])

    def test_rotate_zero(self):
        self.op.n_points = 0
        self.op.run(self.data)
        np.testing.assert_array_equal(self.data.nparray, [1.0, 2.0, 3.0, 4.0])

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        self.op.run(d)  # should not raise

    # --- validation ---

    def test_n_points_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.op.n_points = True

    def test_n_points_rejects_float(self):
        with self.assertRaises(TypeError):
            self.op.n_points = 1.0

    # --- notes ---

    def test_note_written(self):
        self.op.n_points = 3
        self.op.run(self.data)
        self.assertEqual(len(self.data.notes), 1)
        self.assertEqual(self.data.notes[0]["note"], "NMRotate(n_points=3)")

    def test_note_negative(self):
        self.op.n_points = -2
        self.op.run(self.data)
        self.assertIn("n_points=-2", self.data.notes[0]["note"])


# ===========================================================================
# TestNMMainOpIntegrate
# ===========================================================================


class TestNMMainOpIntegrate(unittest.TestCase):
    """Test NMMainOpIntegrate directly."""

    # --- rectangular ---

    def test_rectangular_correct_values(self):
        # [1,1,1,1] with delta=1 → cumsum=[1,2,3,4] * 1 = [1,2,3,4]
        d = _make_data("RecordA0", [1.0, 1.0, 1.0, 1.0], xdelta=1.0)
        NMMainOpIntegrate(method="rectangular").run(d)
        np.testing.assert_array_almost_equal(d.nparray, [1.0, 2.0, 3.0, 4.0])

    def test_rectangular_uses_delta(self):
        # [1,1,1,1] with delta=0.5 → cumsum=[1,2,3,4] * 0.5 = [0.5,1.0,1.5,2.0]
        d = _make_data("RecordA0", [1.0, 1.0, 1.0, 1.0], xdelta=0.5)
        NMMainOpIntegrate(method="rectangular").run(d)
        np.testing.assert_array_almost_equal(d.nparray, [0.5, 1.0, 1.5, 2.0])

    # --- trapezoid ---

    def test_trapezoid_correct_values(self):
        # [0,2,4] with delta=1:
        #   step0 = 0.5*(0+2)*1 = 1
        #   step1 = 0.5*(2+4)*1 = 3
        # result = [0, 1, 4]
        d = _make_data("RecordA0", [0.0, 2.0, 4.0], xdelta=1.0)
        NMMainOpIntegrate(method="trapezoid").run(d)
        np.testing.assert_array_almost_equal(d.nparray, [0.0, 1.0, 4.0])

    def test_trapezoid_uses_delta(self):
        # [0,2,4] with delta=2:
        #   step0 = 0.5*(0+2)*2 = 2
        #   step1 = 0.5*(2+4)*2 = 6
        # result = [0, 2, 8]
        d = _make_data("RecordA0", [0.0, 2.0, 4.0], xdelta=2.0)
        NMMainOpIntegrate(method="trapezoid").run(d)
        np.testing.assert_array_almost_equal(d.nparray, [0.0, 2.0, 8.0])

    def test_trapezoid_preserves_length(self):
        arr = [1.0, 2.0, 3.0, 4.0, 5.0]
        d = _make_data("RecordA0", arr, xdelta=1.0)
        NMMainOpIntegrate(method="trapezoid").run(d)
        self.assertEqual(len(d.nparray), len(arr))

    # --- defaults and validation ---

    def test_method_default_is_rectangular(self):
        op = NMMainOpIntegrate()
        self.assertEqual(op.method, "rectangular")

    def test_method_rejects_unknown(self):
        with self.assertRaises(ValueError):
            NMMainOpIntegrate(method="simpson")

    def test_method_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpIntegrate(method=1)

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        NMMainOpIntegrate().run(d)  # should not raise

    # --- notes ---

    def test_note_rectangular(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        NMMainOpIntegrate(method="rectangular").run(d)
        self.assertEqual(len(d.notes), 1)
        self.assertIn("NMIntegrate(method='rectangular')", d.notes[0]["note"])

    def test_note_trapezoid(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        NMMainOpIntegrate(method="trapezoid").run(d)
        self.assertEqual(len(d.notes), 1)
        self.assertIn("NMIntegrate(method='trapezoid')", d.notes[0]["note"])


# ===========================================================================
# TestNMMainOpDifferentiate
# ===========================================================================


class TestNMMainOpDifferentiate(unittest.TestCase):
    """Test NMMainOpDifferentiate directly."""

    # --- correct values ---

    def test_correct_values(self):
        # [0,1,4,9] with delta=1 → np.gradient([0,1,4,9], 1) = [1,2,4,5]
        arr = [0.0, 1.0, 4.0, 9.0]
        d = _make_data("RecordA0", arr, xdelta=1.0)
        NMMainOpDifferentiate().run(d)
        expected = np.gradient(arr, 1.0)
        np.testing.assert_array_almost_equal(d.nparray, expected)

    def test_uses_delta(self):
        # same array with delta=0.5 → result scaled by 1/0.5
        arr = [0.0, 1.0, 4.0, 9.0]
        d = _make_data("RecordA0", arr, xdelta=0.5)
        NMMainOpDifferentiate().run(d)
        expected = np.gradient(np.array(arr), 0.5)
        np.testing.assert_array_almost_equal(d.nparray, expected)

    def test_constant_array_is_zero(self):
        d = _make_data("RecordA0", [5.0, 5.0, 5.0, 5.0], xdelta=1.0)
        NMMainOpDifferentiate().run(d)
        np.testing.assert_array_almost_equal(d.nparray, [0.0, 0.0, 0.0, 0.0])

    def test_preserves_length(self):
        arr = [1.0, 3.0, 6.0, 10.0, 15.0]
        d = _make_data("RecordA0", arr, xdelta=1.0)
        NMMainOpDifferentiate().run(d)
        self.assertEqual(len(d.nparray), len(arr))

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        NMMainOpDifferentiate().run(d)  # should not raise

    # --- notes ---

    def test_note_written(self):
        d = _make_data("RecordA0", [0.0, 1.0, 4.0])
        NMMainOpDifferentiate().run(d)
        self.assertEqual(len(d.notes), 1)
        self.assertEqual(d.notes[0]["note"], "NMDifferentiate()")


# ===========================================================================
# TestNMMainOpReplaceValues
# ===========================================================================


class TestNMMainOpReplaceValues(unittest.TestCase):
    """Test NMMainOpReplaceValues directly."""

    # --- correct values ---

    def test_replaces_exact_value(self):
        d = _make_data("RecordA0", [1.0, 2.0, 3.0, 2.0, 1.0])
        NMMainOpReplaceValues(old_value=2.0, new_value=99.0).run(d)
        np.testing.assert_array_equal(d.nparray, [1.0, 99.0, 3.0, 99.0, 1.0])

    def test_replaces_nan(self):
        d = _make_data("RecordA0", [1.0, float("nan"), 3.0])
        NMMainOpReplaceValues(old_value=float("nan"), new_value=0.0).run(d)
        np.testing.assert_array_equal(d.nparray, [1.0, 0.0, 3.0])

    def test_no_match_unchanged(self):
        d = _make_data("RecordA0", [1.0, 2.0, 3.0])
        NMMainOpReplaceValues(old_value=9.0, new_value=0.0).run(d)
        np.testing.assert_array_equal(d.nparray, [1.0, 2.0, 3.0])

    # --- defaults ---

    def test_old_value_default_is_zero(self):
        self.assertEqual(NMMainOpReplaceValues().old_value, 0.0)

    def test_new_value_default_is_zero(self):
        self.assertEqual(NMMainOpReplaceValues().new_value, 0.0)

    # --- validation ---

    def test_old_value_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpReplaceValues(old_value=True)

    def test_new_value_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpReplaceValues(new_value=True)

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        NMMainOpReplaceValues().run(d)  # should not raise

    # --- notes ---

    def test_note_written(self):
        d = _make_data("RecordA0", [1.0, 2.0, 3.0, 2.0, 1.0])
        NMMainOpReplaceValues(old_value=2.0, new_value=99.0).run(d)
        self.assertEqual(len(d.notes), 1)
        self.assertIn("NMReplaceValues(old_value=2.0, new_value=99.0, n=2)", d.notes[0]["note"])

    def test_note_nan_old(self):
        d = _make_data("RecordA0", [1.0, float("nan"), 3.0])
        NMMainOpReplaceValues(old_value=float("nan"), new_value=0.0).run(d)
        self.assertIn("NMReplaceValues(old_value=nan, new_value=0.0, n=1)", d.notes[0]["note"])

    def test_note_written_when_no_match(self):
        d = _make_data("RecordA0", [1.0, 2.0, 3.0])
        NMMainOpReplaceValues(old_value=9.0, new_value=0.0).run(d)
        self.assertEqual(len(d.notes), 1)
        self.assertIn("n=0", d.notes[0]["note"])


# ===========================================================================
# TestNMMainOpDeleteNaNs
# ===========================================================================


class TestNMMainOpDeleteNaNs(unittest.TestCase):
    """Test NMMainOpDeleteNaNs directly."""

    # --- correct values ---

    def test_deletes_nan_only(self):
        # default: delete_nans=True, delete_infs=False → Inf is kept
        d = _make_data("RecordA0", [1.0, float("nan"), float("inf"), 3.0])
        NMMainOpDeleteNaNs().run(d)
        self.assertEqual(len(d.nparray), 3)
        self.assertTrue(math.isinf(d.nparray[1]))

    def test_deletes_inf_only(self):
        d = _make_data("RecordA0", [1.0, float("nan"), float("inf"), 3.0])
        NMMainOpDeleteNaNs(delete_nans=False, delete_infs=True).run(d)
        self.assertEqual(len(d.nparray), 3)
        self.assertTrue(math.isnan(d.nparray[1]))

    def test_deletes_both(self):
        d = _make_data("RecordA0", [float("nan"), 1.0, float("inf"), 2.0, float("-inf")])
        NMMainOpDeleteNaNs(delete_nans=True, delete_infs=True).run(d)
        np.testing.assert_array_equal(d.nparray, [1.0, 2.0])

    def test_no_nans_unchanged(self):
        d = _make_data("RecordA0", [1.0, 2.0, 3.0])
        NMMainOpDeleteNaNs().run(d)
        np.testing.assert_array_equal(d.nparray, [1.0, 2.0, 3.0])

    def test_all_nans_empty_array(self):
        d = _make_data("RecordA0", [float("nan"), float("nan")])
        NMMainOpDeleteNaNs().run(d)
        self.assertEqual(len(d.nparray), 0)

    # --- defaults ---

    def test_default_delete_nans_true(self):
        self.assertTrue(NMMainOpDeleteNaNs().delete_nans)

    def test_default_delete_infs_false(self):
        self.assertFalse(NMMainOpDeleteNaNs().delete_infs)

    # --- validation ---

    def test_both_false_raises(self):
        with self.assertRaises(ValueError):
            NMMainOpDeleteNaNs(delete_nans=False, delete_infs=False)

    def test_delete_nans_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpDeleteNaNs(delete_nans=1)

    def test_delete_infs_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpDeleteNaNs(delete_infs=1)

    # --- edge cases ---

    def test_skips_non_ndarray(self):
        d = NMData(NM, name="RecordA0")
        NMMainOpDeleteNaNs().run(d)  # should not raise

    # --- notes ---

    def test_note_written(self):
        d = _make_data("RecordA0", [1.0, float("nan"), 3.0])
        NMMainOpDeleteNaNs().run(d)
        self.assertEqual(len(d.notes), 1)
        self.assertIn("NMDeleteNaNs(delete_nans=True, delete_infs=False, n=1)", d.notes[0]["note"])

    def test_note_no_deletions(self):
        d = _make_data("RecordA0", [1.0, 2.0, 3.0])
        NMMainOpDeleteNaNs().run(d)
        self.assertEqual(len(d.notes), 1)
        self.assertIn("n=0", d.notes[0]["note"])


# ===========================================================================
# TestNMMainOpNormalize
# ===========================================================================


class TestNMMainOpNormalize(unittest.TestCase):
    """Tests for NMMainOpNormalize (per_array and average modes)."""

    # ------------------------------------------------------------------
    # per_array mode — correct values

    def test_per_array_min_max(self):
        # [0,5,10], min_fxn=min→0, max_fxn=max→10, range=10 → [0.0, 0.5, 1.0]
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=2.0, min_fxn="min",
            max_xbgn=0.0, max_xend=2.0, max_fxn="max",
        )
        data = _make_data("RecordA0", [0.0, 5.0, 10.0])
        op.run_init()
        op.run(data, "A")
        np.testing.assert_array_almost_equal(data.nparray, [0.0, 0.5, 1.0])

    def test_per_array_mean_zero_range(self):
        # min_fxn=mean and max_fxn=mean over same window → ref_min==ref_max → norm_min everywhere
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=4.0, min_fxn="mean",
            max_xbgn=0.0, max_xend=4.0, max_fxn="mean",
            norm_min=-99.0,
        )
        data = _make_data("RecordA0", [0.0, 2.0, 4.0, 6.0, 8.0])
        op.run_init()
        op.run(data, "A")
        np.testing.assert_array_equal(data.nparray, [-99.0] * 5)

    def test_per_array_uses_windows(self):
        # [0,1,2,3,4] xdelta=1; window1=[0,0]→first point(0), window2=[4,4]→last point(4)
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=0.0, min_fxn="mean",
            max_xbgn=4.0, max_xend=4.0, max_fxn="mean",
        )
        data = _make_data("RecordA0", [0.0, 1.0, 2.0, 3.0, 4.0])
        op.run_init()
        op.run(data, "A")
        np.testing.assert_array_almost_equal(data.nparray, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_per_array_custom_norm_range(self):
        # norm_min=-1, norm_max=1; [0,5,10]→ref_min=0,ref_max=10 → [-1,0,1]
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=2.0, min_fxn="min",
            max_xbgn=0.0, max_xend=2.0, max_fxn="max",
            norm_min=-1.0, norm_max=1.0,
        )
        data = _make_data("RecordA0", [0.0, 5.0, 10.0])
        op.run_init()
        op.run(data, "A")
        np.testing.assert_array_almost_equal(data.nparray, [-1.0, 0.0, 1.0])

    def test_per_array_mean_at_min(self):
        # [3,1,2], min_fxn=mean@min, min_mean_n=3; min at i=1, mean of [3,1,2]=2.0 → ref_min=2.0
        # max_fxn=max → ref_max=3.0; range=1; normalized: arr-2.0 → [1,-1,0]
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=2.0, min_fxn="mean@min", min_mean_n=3,
            max_xbgn=0.0, max_xend=2.0, max_fxn="max",
        )
        data = _make_data("RecordA0", [3.0, 1.0, 2.0])
        op.run_init()
        op.run(data, "A")
        np.testing.assert_array_almost_equal(data.nparray, [1.0, -1.0, 0.0])

    def test_per_array_mean_at_max(self):
        # [1,5,3], max_fxn=mean@max, max_mean_n=3; max at i=1, mean of [1,5,3]=3.0 → ref_max=3.0
        # min_fxn=min → ref_min=1.0; range=2; normalized: (arr-1)/2 → [0,2,1]
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=2.0, min_fxn="min",
            max_xbgn=0.0, max_xend=2.0, max_fxn="mean@max", max_mean_n=3,
        )
        data = _make_data("RecordA0", [1.0, 5.0, 3.0])
        op.run_init()
        op.run(data, "A")
        np.testing.assert_array_almost_equal(data.nparray, [0.0, 2.0, 1.0])

    def test_per_array_preserves_length(self):
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=99.0, min_fxn="min",
            max_xbgn=0.0, max_xend=99.0, max_fxn="max",
        )
        data = _make_data("RecordA0", list(range(100)))
        op.run_init()
        op.run(data, "A")
        self.assertEqual(len(data.nparray), 100)

    # ------------------------------------------------------------------
    # average mode

    def test_average_mode_shared_refs(self):
        # 2 arrays same channel; ref_mins=[0,2]→avg=1, ref_maxes=[4,6]→avg=5, range=4
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=1.0, min_fxn="min",
            max_xbgn=0.0, max_xend=1.0, max_fxn="max",
            mode="average",
        )
        d0 = _make_data("RecordA0", [0.0, 4.0])
        d1 = _make_data("RecordA1", [2.0, 6.0])
        op.run_all([(d0, "A"), (d1, "A")], folder=None)
        np.testing.assert_array_almost_equal(d0.nparray, [-0.25, 0.75])
        np.testing.assert_array_almost_equal(d1.nparray, [0.25, 1.25])

    def test_average_mode_per_channel(self):
        # Channel A ref_max=10, channel B ref_max=5 — independent
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=1.0, min_fxn="min",
            max_xbgn=0.0, max_xend=1.0, max_fxn="max",
            mode="average",
        )
        dA = _make_data("RecordA0", [0.0, 10.0])
        dB = _make_data("RecordB0", [0.0, 5.0])
        op.run_all([(dA, "A"), (dB, "B")], folder=None)
        np.testing.assert_array_almost_equal(dA.nparray, [0.0, 1.0])
        np.testing.assert_array_almost_equal(dB.nparray, [0.0, 1.0])
        # Verify each channel's note has its own ref_max
        note_A = dA.notes[0]["note"]
        note_B = dB.notes[0]["note"]
        self.assertIn("ref_max=10", note_A)
        self.assertIn("ref_max=5", note_B)

    # ------------------------------------------------------------------
    # validation

    def test_min_fxn_rejects_unknown(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(min_fxn="bad")

    def test_min_fxn_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpNormalize(min_fxn=42)

    def test_max_fxn_rejects_unknown(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(max_fxn="bad")

    def test_min_mean_n_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpNormalize(min_mean_n=True)

    def test_min_mean_n_rejects_zero(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(min_mean_n=0)

    def test_norm_min_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpNormalize(norm_min=True)

    def test_norm_max_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpNormalize(norm_max=False)

    def test_mode_rejects_unknown(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(mode="bad")

    def test_min_xend_before_min_xbgn_raises(self):
        op = NMMainOpNormalize(min_xbgn=5.0, min_xend=0.0)
        with self.assertRaises(ValueError):
            op.run_init()

    def test_min_xbgn_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(min_xbgn=float("nan"))

    def test_min_xend_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(min_xend=float("nan"))

    def test_max_xbgn_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(max_xbgn=float("nan"))

    def test_max_xend_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpNormalize(max_xend=float("nan"))

    # ------------------------------------------------------------------
    # edge cases / notes

    def test_skips_non_ndarray(self):
        op = NMMainOpNormalize()
        d = NMData(NM, name="RecordA0")  # no nparray
        op.run_init()
        op.run(d, "A")  # should not raise
        self.assertEqual(len(d.notes), 0)

    def test_note_per_array(self):
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=2.0, min_fxn="min",
            max_xbgn=0.0, max_xend=2.0, max_fxn="max",
            mode="per_array",
        )
        data = _make_data("RecordA0", [0.0, 5.0, 10.0])
        op.run_init()
        op.run(data, "A")
        self.assertEqual(len(data.notes), 1)
        note = data.notes[0]["note"]
        self.assertIn("NMNormalize", note)
        self.assertIn("mode='per_array'", note)
        self.assertIn("ref_min=", note)
        self.assertIn("ref_max=", note)

    def test_note_average(self):
        op = NMMainOpNormalize(
            min_xbgn=0.0, min_xend=1.0, min_fxn="min",
            max_xbgn=0.0, max_xend=1.0, max_fxn="max",
            mode="average",
        )
        data = _make_data("RecordA0", [0.0, 10.0])
        op.run_all([(data, "A")], folder=None)
        self.assertEqual(len(data.notes), 1)
        note = data.notes[0]["note"]
        self.assertIn("NMNormalize", note)
        self.assertIn("mode='average'", note)
        self.assertIn("channel=A", note)
        self.assertIn("ref_min=", note)
        self.assertIn("ref_max=", note)


# ===========================================================================
# TestNMToolMain
# ===========================================================================


class TestNMToolMain(unittest.TestCase):
    """Test NMToolMain.op property and end-to-end run_all()."""

    def setUp(self):
        self.tool = NMToolMain()

    # --- op property defaults ---

    def test_op_default_is_average(self):
        self.assertIsInstance(self.tool.op, NMMainOpAverage)

    # --- op setter ---

    def test_op_setter_accepts_instance(self):
        self.tool.op = NMMainOpArithmetic()
        self.assertIsInstance(self.tool.op, NMMainOpArithmetic)

    def test_op_setter_accepts_string_average(self):
        self.tool.op = "average"
        self.assertIsInstance(self.tool.op, NMMainOpAverage)

    def test_op_setter_accepts_string_arithmetic(self):
        self.tool.op = "arithmetic"
        self.assertIsInstance(self.tool.op, NMMainOpArithmetic)

    def test_op_setter_rejects_unknown_string(self):
        with self.assertRaises(ValueError):
            self.tool.op = "badopname"

    def test_op_setter_rejects_bad_type(self):
        with self.assertRaises(TypeError):
            self.tool.op = 42

    # --- end-to-end: average ---

    def test_run_all_average_end_to_end(self):
        folder, targets = _make_folder_with_data({
            "RecordA0": [2.0, 4.0],
            "RecordA1": [4.0, 8.0],
        })
        self.tool.op = NMMainOpAverage()
        self.tool.run_all(targets)
        # In a Main subfolder (#553), not the folder
        self.assertIsNone(folder.data.get("Avg_RecordA"))
        sub = self.tool.toolfolder
        self.assertIs(sub, folder.toolfolders.get(sub.name))
        self.assertTrue(sub.name.startswith("Main_"))
        out = sub.data.get("Avg_RecordA")  # , as Stats' ST_
        np.testing.assert_array_almost_equal(out.nparray, [3.0, 6.0])

    # --- end-to-end: arithmetic ---

    def test_run_all_arithmetic_end_to_end(self):
        folder, targets = _make_folder_with_data({
            "RecordA0": [1.0, 2.0, 3.0],
        })
        self.tool.op = NMMainOpArithmetic(factor=3.0)
        self.tool.run_all(targets)
        d = folder.data.get("RecordA0")
        np.testing.assert_array_almost_equal(d.nparray, [3.0, 6.0, 9.0])

    # --- end-to-end: plot ---

    def test_run_all_plot_end_to_end(self):
        _, targets = _make_folder_with_data({
            "RecordA0": [1.0, 2.0],
            "RecordA1": [3.0, 4.0],
        })
        self.tool.op = NMMainOpPlot(show=False)
        self.tool.run_all(targets)
        self.assertIsNotNone(self.tool.op.fig)
        self.assertEqual(len(self.tool.op.axes), 1)

    # --- run_meta populated ---

    def test_run_meta_populated_after_run(self):
        _, targets = _make_folder_with_data({"RecordA0": [1.0]})
        self.tool.run_all(targets)
        meta = self.tool.run_meta
        self.assertIn("date", meta)
        self.assertIn("folders", meta)

    # --- NMHistory ---

    def test_history_logged_after_run(self):
        # Create a fresh NMHistory and register it so we own the buffer handler
        # on the shared logger (other test modules may have replaced it).
        fresh_history = nmh.NMHistory(quiet=True)
        nmh.set_history(fresh_history)
        before = len(fresh_history.buffer)
        _, targets = _make_folder_with_data({"RecordA0": [1.0, 2.0]})
        self.tool.op = NMMainOpArithmetic(factor=2.0)
        self.tool.run_all(targets)
        after = len(fresh_history.buffer)
        self.assertGreater(after, before)
        # Most recent entry should contain the op class name
        last_msg = fresh_history.buffer[-1]["message"]
        self.assertIn("NMMainOpArithmetic", last_msg)


# ===========================================================================
# TestNMMainOpArithmetic
# ===========================================================================


class TestNMMainOpArithmetic(unittest.TestCase):
    """Tests for NMMainOpArithmetic (scalar, list, and dict factor modes)."""

    def _make_items(self, names, arrays):
        return [(_make_data(n, a), None) for n, a in zip(names, arrays)]

    # ------------------------------------------------------------------
    # scalar mode

    def _run_scalar(self, arr, factor, op):
        op_obj = NMMainOpArithmetic(factor=factor, op=op)
        d = _make_data("RecordA0", arr)
        op_obj.run_all([(d, None)], folder=None)
        return d.nparray

    def test_scalar_multiply(self):
        result = self._run_scalar([1.0, 2.0, 3.0], factor=2.0, op="x")
        np.testing.assert_array_almost_equal(result, [2.0, 4.0, 6.0])

    def test_scalar_add(self):
        result = self._run_scalar([1.0, 2.0, 3.0], factor=10.0, op="+")
        np.testing.assert_array_almost_equal(result, [11.0, 12.0, 13.0])

    def test_scalar_subtract(self):
        result = self._run_scalar([5.0, 6.0, 7.0], factor=2.0, op="-")
        np.testing.assert_array_almost_equal(result, [3.0, 4.0, 5.0])

    def test_scalar_divide(self):
        result = self._run_scalar([4.0, 6.0, 8.0], factor=2.0, op="/")
        np.testing.assert_array_almost_equal(result, [2.0, 3.0, 4.0])

    def test_scalar_assign(self):
        result = self._run_scalar([1.0, 2.0, 3.0], factor=99.0, op="=")
        np.testing.assert_array_almost_equal(result, [99.0, 99.0, 99.0])

    def test_scalar_exponentiate(self):
        result = self._run_scalar([2.0, 3.0, 4.0], factor=2.0, op="**")
        np.testing.assert_array_almost_equal(result, [4.0, 9.0, 16.0])

    # ------------------------------------------------------------------
    # list mode

    def test_list_multiply(self):
        items = self._make_items(
            ["RecordA0", "RecordA1", "RecordA2"],
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        )
        op = NMMainOpArithmetic(factor=[2.0, 3.0, 4.0], op="x")
        op.run_all(items, folder=None)
        np.testing.assert_array_almost_equal(items[0][0].nparray, [2.0, 4.0])
        np.testing.assert_array_almost_equal(items[1][0].nparray, [9.0, 12.0])
        np.testing.assert_array_almost_equal(items[2][0].nparray, [20.0, 24.0])

    def test_list_add(self):
        items = self._make_items(["RecordA0", "RecordA1"], [[1.0], [2.0]])
        op = NMMainOpArithmetic(factor=[10.0, 20.0], op="+")
        op.run_all(items, folder=None)
        np.testing.assert_array_almost_equal(items[0][0].nparray, [11.0])
        np.testing.assert_array_almost_equal(items[1][0].nparray, [22.0])

    def test_list_length_mismatch_raises_before_any_run(self):
        items = self._make_items(["RecordA0", "RecordA1"], [[1.0], [2.0]])
        op = NMMainOpArithmetic(factor=[2.0])  # 1 factor for 2 items
        with self.assertRaises(IndexError):
            op.run_all(items, folder=None)
        # error raised in run_init — no items should have been modified
        np.testing.assert_array_almost_equal(items[0][0].nparray, [1.0])
        np.testing.assert_array_almost_equal(items[1][0].nparray, [2.0])

    def test_list_too_long_raises(self):
        items = self._make_items(["RecordA0"], [[1.0]])
        op = NMMainOpArithmetic(factor=[2.0, 3.0])  # 2 factors for 1 item
        with self.assertRaises(IndexError):
            op.run_all(items, folder=None)

    def test_list_state_reset_between_runs(self):
        items = self._make_items(["RecordA0"], [[1.0]])
        op = NMMainOpArithmetic(factor=[5.0], op="x")
        op.run_all(items, folder=None)
        np.testing.assert_array_almost_equal(items[0][0].nparray, [5.0])
        items2 = self._make_items(["RecordA0"], [[2.0]])
        op.run_all(items2, folder=None)
        np.testing.assert_array_almost_equal(items2[0][0].nparray, [10.0])

    def test_list_element_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpArithmetic(factor=[1.0, True])

    # ------------------------------------------------------------------
    # dict mode

    def test_dict_multiply(self):
        items = self._make_items(
            ["RecordA0", "RecordA1"], [[2.0, 3.0], [4.0, 5.0]]
        )
        op = NMMainOpArithmetic(factor={"RecordA0": 10.0, "RecordA1": 0.5}, op="x")
        op.run_all(items, folder=None)
        np.testing.assert_array_almost_equal(items[0][0].nparray, [20.0, 30.0])
        np.testing.assert_array_almost_equal(items[1][0].nparray, [2.0, 2.5])

    def test_dict_missing_key_skips(self):
        d = _make_data("RecordA0", [3.0, 4.0])
        op = NMMainOpArithmetic(factor={"RecordA1": 2.0}, op="x")
        op.run_all([(d, None)], folder=None)
        np.testing.assert_array_almost_equal(d.nparray, [3.0, 4.0])

    def test_factor_rejects_tuple(self):
        with self.assertRaises(TypeError):
            NMMainOpArithmetic(factor=(1.0, 2.0))

    # ------------------------------------------------------------------
    # validation

    def test_op_default_is_multiply(self):
        op = NMMainOpArithmetic(factor=3.0)
        self.assertEqual(op.op, "x")

    def test_op_rejects_unknown(self):
        with self.assertRaises(ValueError):
            NMMainOpArithmetic(factor=1.0, op="^")

    def test_op_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpArithmetic(factor=1.0, op=2)

    def test_factor_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpArithmetic(factor=True)

    def test_factor_rejects_str(self):
        with self.assertRaises(TypeError):
            NMMainOpArithmetic(factor="2")

    def test_skips_non_ndarray(self):
        op = NMMainOpArithmetic(factor=2.0)
        d = NMData("RecordA0")
        op.run(d)

    def test_note_written(self):
        op = NMMainOpArithmetic(factor=2.0, op="x")
        d = _make_data("RecordA0", [1.0, 2.0])
        op.run(d)
        notes = [e["note"] for e in d.notes._entries]
        self.assertTrue(any("NMArithmetic(factor=2, op='x')" in n for n in notes))

    # NaN, inf, -inf: only "= set to" (#577)

    def test_assign_nan_and_inf(self):
        for value in (math.nan, math.inf, -math.inf):
            result = self._run_scalar([1.0, 2.0, 3.0], factor=value, op="=")
            np.testing.assert_array_equal(result, [value] * 3)

    def test_nonfinite_refused_with_other_ops(self):
        for op in ("x", "/", "+", "-", "**"):
            for factor in (math.nan, math.inf, -math.inf, [1.0, math.nan],
                           {"RecordA0": math.inf}):
                with self.assertRaisesRegex(ValueError, "only with = set to"):
                    NMMainOpArithmetic(factor=factor, op=op)

    def test_nonfinite_refused_when_op_or_factor_changes(self):
        op = NMMainOpArithmetic(factor=math.nan, op="=")
        with self.assertRaisesRegex(ValueError, "only with = set to"):
            op.op = "+"
        self.assertEqual(op.op, "=")  # unchanged
        op = NMMainOpArithmetic(factor=2.0, op="x")
        with self.assertRaisesRegex(ValueError, "only with = set to"):
            op.factor = math.inf

    def test_nan_command_runs_again(self):
        """float('nan'), not a bare nan Python can't run."""
        for factor, written in ((math.nan, "float('nan')"), (-math.inf, "float('-inf')"),
                                ([math.inf, 2.0], "[float('inf'), 2.0]"),
                                ({"RecA0": math.nan}, "{'RecA0': float('nan')}")):
            text = runnable_numbers(NMMainOpArithmetic(factor=factor, op="=")._op_params_str())
            self.assertEqual(text, "factor=%s, op='='" % written)  # as recorded (#607)
            again = eval("NMMainOpArithmetic(%s)" % text)
            self.assertEqual(repr(again.factor), repr(factor))


# ===========================================================================
# TestNMMainOpArithmeticByArray
# ===========================================================================


def _make_folder_with_ref(folder_name, data_name, arr):
    """Return (folder, NMData) with a data item pre-loaded."""
    folder = NMFolder(name=folder_name)
    folder.data.new(data_name, nparray=np.array(arr, dtype=float))
    return folder, folder.data.get(data_name)


class TestNMMainOpArithmeticByArray(unittest.TestCase):
    """Tests for NMMainOpArithmeticByArray (element-wise reference arithmetic)."""

    def _run(self, data_arr, ref_arr, op):
        d = _make_data("RecordA0", data_arr)
        ref = np.array(ref_arr, dtype=float)
        op_obj = NMMainOpArithmeticByArray(ref=ref, op=op)
        op_obj.run_all([(d, None)], folder=None)
        return d.nparray

    def test_multiply_by_array(self):
        result = self._run([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], "x")
        np.testing.assert_array_almost_equal(result, [2.0, 6.0, 12.0])

    def test_subtract_array(self):
        result = self._run([5.0, 6.0, 7.0], [1.0, 2.0, 3.0], "-")
        np.testing.assert_array_almost_equal(result, [4.0, 4.0, 4.0])

    def test_assign_array(self):
        result = self._run([1.0, 2.0, 3.0], [9.0, 8.0, 7.0], "=")
        np.testing.assert_array_almost_equal(result, [9.0, 8.0, 7.0])

    def test_ref_by_name(self):
        folder, _ = _make_folder_with_ref("Folder1", "RefArray", [2.0, 4.0, 6.0])
        d = _make_data("RecordA0", [1.0, 2.0, 3.0])
        items = [(d, None)]
        op = NMMainOpArithmeticByArray(ref="RefArray", op="x")
        op.run_all(items, folder=folder)
        np.testing.assert_array_almost_equal(d.nparray, [2.0, 8.0, 18.0])

    def test_ref_array_not_found_raises(self):
        folder = NMFolder(name="Folder1")
        d = _make_data("RecordA0", [1.0, 2.0])
        op = NMMainOpArithmeticByArray(ref="NoSuchArray", op="x")
        with self.assertRaises(ValueError):
            op.run_all([(d, None)], folder=folder)

    def test_no_folder_with_string_ref_raises(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        op = NMMainOpArithmeticByArray(ref="RefArray", op="x")
        with self.assertRaises(ValueError):
            op.run_all([(d, None)], folder=None)

    def test_length_mismatch_short_ref_raises_before_any_run(self):
        d = _make_data("RecordA0", [1.0, 2.0, 3.0, 4.0])
        ref = np.array([10.0, 10.0], dtype=float)
        op = NMMainOpArithmeticByArray(ref=ref, op="x")
        with self.assertRaises(ValueError):
            op.run_all([(d, None)], folder=None)
        # error raised in run_init — data should be unchanged
        np.testing.assert_array_almost_equal(d.nparray, [1.0, 2.0, 3.0, 4.0])

    def test_length_mismatch_long_ref_raises_before_any_run(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        ref = np.array([3.0, 4.0, 5.0, 6.0], dtype=float)
        op = NMMainOpArithmeticByArray(ref=ref, op="x")
        with self.assertRaises(ValueError):
            op.run_all([(d, None)], folder=None)
        # error raised in run_init — data should be unchanged
        np.testing.assert_array_almost_equal(d.nparray, [1.0, 2.0])

    # --- a value per array (#566) ------------------------------------------

    def _stats_folder(self, rows, values):
        """A folder with a Stats subfolder: ST_w0_mean_y (*values*), its
        rows named by ST_data_names (*rows*)."""
        folder = NMFolder(name="Folder1")
        sub = folder.toolfolders.new(name="Stats_Record_A_All_0")
        sub.data.new("ST_data_names", nparray=np.array(rows, dtype=object))
        sub.data.new("ST_w0_mean_y", nparray=np.array(values, dtype=float))
        return folder

    def test_value_per_array_matched_by_name(self):
        # Rows in another order than the arrays, by path or by name
        folder = self._stats_folder(["nm.Folder1.RecordA1", "RecordA0"], [5.0, 2.0])
        a0 = _make_data("RecordA0", [10.0, 11.0])
        a1 = _make_data("RecordA1", [20.0, 21.0, 22.0])  # lengths needn't match
        op = NMMainOpArithmeticByArray(
            ref="Stats_Record_A_All_0/ST_w0_mean_y", op="-", apply="arrays")
        op.run_all([(a0, "A"), (a1, "A")], folder=folder)
        np.testing.assert_array_almost_equal(a0.nparray, [8.0, 9.0])
        np.testing.assert_array_almost_equal(a1.nparray, [15.0, 16.0, 17.0])
        self.assertIn("apply='arrays', value=2", a0.notes[-1]["note"])

    def test_value_per_array_missing_row_refused_before_any_run(self):
        folder = self._stats_folder(["RecordA0"], [2.0])
        a0 = _make_data("RecordA0", [10.0])
        b0 = _make_data("RecordB0", [30.0])
        op = NMMainOpArithmeticByArray(
            ref="Stats_Record_A_All_0/ST_w0_mean_y", op="-", apply="arrays")
        with self.assertRaisesRegex(ValueError, "no row for RecordB0"):
            op.run_all([(a0, "A"), (b0, "B")], folder=folder)
        np.testing.assert_array_almost_equal(a0.nparray, [10.0])  # unchanged

    def test_value_per_array_nan_row_left_unchanged(self):
        folder = self._stats_folder(["RecordA0", "RecordA1"], [np.nan, 1.0])
        a0 = _make_data("RecordA0", [10.0])
        a1 = _make_data("RecordA1", [20.0])
        op = NMMainOpArithmeticByArray(
            ref="Stats_Record_A_All_0/ST_w0_mean_y", op="x", apply="arrays")
        with patch.object(nmh, "history") as history:
            op.run_all([(a0, "A"), (a1, "A")], folder=folder)
        np.testing.assert_array_almost_equal(a0.nparray, [10.0])
        np.testing.assert_array_almost_equal(a1.nparray, [20.0])
        self.assertIn("RecordA0 left as it is", history.call_args[0][0])

    def test_value_per_array_needs_stats_rows(self):
        folder, _ = _make_folder_with_ref("Folder1", "RefArray", [1.0])
        a0 = _make_data("RecordA0", [10.0])
        op = NMMainOpArithmeticByArray(ref="RefArray", op="-", apply="arrays")
        with self.assertRaisesRegex(ValueError, "no rows to match"):
            op.run_all([(a0, "A")], folder=folder)

    def test_value_per_array_np_ref_in_order(self):
        a0 = _make_data("RecordA0", [10.0])
        a1 = _make_data("RecordA1", [20.0])
        op = NMMainOpArithmeticByArray(ref=np.array([1.0, 2.0]), op="+", apply="arrays")
        op.run_all([(a0, None), (a1, None)], folder=None)
        np.testing.assert_array_almost_equal(a1.nparray, [22.0])
        with self.assertRaises(ValueError):  # a value per array: as many
            NMMainOpArithmeticByArray(ref=np.array([1.0]), apply="arrays").run_all(
                [(a0, None), (a1, None)], folder=None)

    def test_apply_must_be_points_or_arrays(self):
        with self.assertRaises(ValueError):
            NMMainOpArithmeticByArray(apply="rows")
        with self.assertRaises(TypeError):
            NMMainOpArithmeticByArray(apply=1)

    def test_ref_rejects_non_array_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpArithmeticByArray(ref=42)

    def test_note_with_name_ref(self):
        folder, _ = _make_folder_with_ref("Folder1", "RefArray", [1.0, 1.0])
        d = _make_data("RecordA0", [2.0, 3.0])
        op = NMMainOpArithmeticByArray(ref="RefArray", op="x")
        op.run_all([(d, None)], folder=folder)
        notes = [e["note"] for e in d.notes._entries]
        self.assertTrue(any("NMArithmeticByArray(ref='RefArray', op='x')" in n for n in notes))

    def test_note_with_array_ref(self):
        d = _make_data("RecordA0", [2.0, 3.0])
        ref = np.array([1.0, 1.0])
        op = NMMainOpArithmeticByArray(ref=ref, op="+")
        op.run_all([(d, None)], folder=None)
        notes = [e["note"] for e in d.notes._entries]
        self.assertTrue(any("NMArithmeticByArray(ref=np.array([...]), op='+')" in n for n in notes))


# ===========================================================================
# TestNMMainOpInequality
# ===========================================================================


class TestNMMainOpInequality(unittest.TestCase):

    def _run(self, op, arrays_by_name):
        """Run op and return the folder."""
        return _op_run_all(op, arrays_by_name)

    # --- basic output ---

    def test_gt_binary(self):
        op = NMMainOpInequality(op=">", a=2.0, binary_output=True)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = folder.data.get("IQ_RecordA0")
        self.assertIsNotNone(out)
        np.testing.assert_array_equal(out.nparray, [0.0, 0.0, 1.0, 1.0, 1.0])

    def test_lt_non_binary(self):
        op = NMMainOpInequality(op="<", a=4.0, binary_output=False)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = folder.data.get("IQ_RecordA0")
        self.assertIsNotNone(out)
        arr = out.nparray
        np.testing.assert_array_equal(arr[:3], [1.0, 2.0, 3.0])
        self.assertTrue(math.isnan(arr[3]))
        self.assertTrue(math.isnan(arr[4]))

    def test_range_op(self):
        op = NMMainOpInequality(op="<=<=", a=2.0, b=4.0, binary_output=True)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = folder.data.get("IQ_RecordA0")
        np.testing.assert_array_equal(out.nparray, [0.0, 1.0, 1.0, 1.0, 0.0])

    # --- output array in folder ---

    def test_output_array_created_in_folder(self):
        op = NMMainOpInequality(op=">", a=0.0)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0]})
        self.assertIsNotNone(folder.data.get("IQ_RecordA0"))

    def test_output_array_values(self):
        op = NMMainOpInequality(op=">=", a=3.0, binary_output=True)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0]})
        out = folder.data.get("IQ_RecordA0")
        np.testing.assert_array_equal(out.nparray, [0.0, 0.0, 1.0, 1.0])

    def test_xscale_copied(self):
        folder = NMFolder(name="folder0")
        folder.data.new(
            "RecordA0",
            nparray=np.array([1.0, 2.0, 3.0], dtype=float),
            xscale={"start": 0.5, "delta": 0.1, "label": "Time", "units": "ms"},
            yscale={"label": "Vm", "units": "mV"},
        )
        src = folder.data.get("RecordA0")
        op = NMMainOpInequality(op=">", a=1.5)
        op.run_all([(src, None)], folder=folder)
        out = folder.data.get("IQ_RecordA0")
        self.assertAlmostEqual(out.xscale.start, 0.5)
        self.assertAlmostEqual(out.xscale.delta, 0.1)

    # --- results dict ---

    def test_results_populated(self):
        op = NMMainOpInequality(op=">", a=2.0)
        self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0]})
        r = op.results["IQ_RecordA0"]
        self.assertEqual(r["successes"], 3)
        self.assertEqual(r["failures"], 2)
        self.assertEqual(r["condition"], "y > 2")

    def test_multiple_arrays(self):
        op = NMMainOpInequality(op=">", a=0.0)
        folder = self._run(op, {
            "RecordA0": [1.0],
            "RecordA1": [2.0],
            "RecordA2": [3.0],
        })
        self.assertIsNotNone(folder.data.get("IQ_RecordA0"))
        self.assertIsNotNone(folder.data.get("IQ_RecordA1"))
        self.assertIsNotNone(folder.data.get("IQ_RecordA2"))
        self.assertEqual(len(op.results), 3)

    # --- validation ---

    def test_range_op_without_b_raises_in_run_init(self):
        op = NMMainOpInequality(op="<<", a=1.0)   # b=None
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0", nparray=np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            op.run_all([(d, None)], folder=folder)

    def test_unknown_op_raises_in_setter(self):
        with self.assertRaises(ValueError):
            NMMainOpInequality(op="^", a=1.0)

    def test_a_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpInequality(op=">", a=True)

    def test_b_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpInequality(op="<<", a=1.0, b=True)

    def test_b_none_valid(self):
        op = NMMainOpInequality(op=">", a=1.0, b=None)
        self.assertIsNone(op.b)

    def test_skips_non_ndarray(self):
        op = NMMainOpInequality(op=">", a=0.0)
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0")   # no nparray
        op.run_all([(d, None)], folder=folder)
        # no output array created, no error
        self.assertIsNone(folder.data.get("IQ_RecordA0"))

    # --- note ---

    def test_note_written(self):
        op = NMMainOpInequality(op=">", a=2.0)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0]})
        out = folder.data.get("IQ_RecordA0")
        notes = [e["note"] for e in out.notes._entries]
        self.assertTrue(any("NMInequality(y > 2)" in n for n in notes))

    # --- registry ---

    def test_inequality_by_name(self):
        op = op_from_name("inequality")
        self.assertIsInstance(op, NMMainOpInequality)


# ===========================================================================
# TestNMMainOpHistogram
# ===========================================================================


class TestNMMainOpHistogram(unittest.TestCase):
    """Tests for NMMainOpHistogram."""

    def _run(self, op, arrays_by_name):
        return _op_run_all(op, arrays_by_name)

    def _run_with_yscale(self, op, arrays_by_name, yscale):
        """Like _run_op_directly but sets yscale on each NMData array."""
        folder = NMFolder(name="folder0")
        data_items = []
        for name, arr in arrays_by_name.items():
            d = folder.data.new(name, nparray=np.array(arr, dtype=float),
                                yscale=yscale)
            data_items.append((d, None))
        op.run_all(data_items, folder)
        return folder

    # --- output array created ---

    def test_output_array_created(self):
        op = NMMainOpHistogram()
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0]})
        self.assertIsNotNone(folder.data.get("H_RecordA0"))

    def test_counts_length_equals_bins(self):
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": list(range(20))})
        out = folder.data.get("H_RecordA0")
        self.assertEqual(len(out.nparray), 5)

    def test_counts_sum_equals_n_finite(self):
        arr = [1.0, 2.0, 3.0, 4.0, 5.0]
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": arr})
        out = folder.data.get("H_RecordA0")
        self.assertEqual(int(out.nparray.sum()), len(arr))

    # --- default and custom bins ---

    def test_default_bins_is_10(self):
        self.assertEqual(NMMainOpHistogram().bins, 10)

    def test_custom_bins(self):
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": list(range(10))})
        out = folder.data.get("H_RecordA0")
        self.assertEqual(len(out.nparray), 5)

    def test_list_bins(self):
        op = NMMainOpHistogram(bins=[0.0, 2.0, 4.0, 6.0])
        folder = self._run(op, {"RecordA0": [1.0, 3.0, 5.0]})
        out = folder.data.get("H_RecordA0")
        # 3 bin edges → 3 bins, all values land in one of them
        self.assertEqual(len(out.nparray), 3)

    # --- xrange ---

    def test_xrange(self):
        op = NMMainOpHistogram(bins=3, xrange=(1.0, 4.0))
        folder = self._run(op, {"RecordA0": [0.0, 1.5, 2.5, 3.5, 5.0]})
        out = folder.data.get("H_RecordA0")
        # values outside [1,4] are not counted
        self.assertEqual(int(out.nparray.sum()), 3)

    # --- density ---

    def test_density_output(self):
        arr = list(range(100))
        op = NMMainOpHistogram(bins=10, density=True)
        folder = self._run(op, {"RecordA0": arr})
        out = folder.data.get("H_RecordA0")
        counts = out.nparray
        bin_width = out.xscale.delta
        self.assertAlmostEqual(float((counts * bin_width).sum()), 1.0, places=10)

    # --- xscale ---

    def test_xscale_start(self):
        arr = [1.0, 2.0, 3.0, 4.0, 5.0]
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": arr})
        out = folder.data.get("H_RecordA0")
        import numpy as _np
        _, edges = _np.histogram(arr, bins=5)
        self.assertAlmostEqual(out.xscale.start, float(edges[0]))

    def test_xscale_delta(self):
        arr = [1.0, 2.0, 3.0, 4.0, 5.0]
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": arr})
        out = folder.data.get("H_RecordA0")
        import numpy as _np
        _, edges = _np.histogram(arr, bins=5)
        self.assertAlmostEqual(out.xscale.delta, float(edges[1] - edges[0]))

    def test_xscale_label_from_yscale(self):
        op = NMMainOpHistogram(bins=5)
        yscale = {"label": "Vm", "units": "mV"}
        folder = self._run_with_yscale(op, {"RecordA0": [1.0, 2.0, 3.0]}, yscale)
        out = folder.data.get("H_RecordA0")
        self.assertEqual(out.xscale.label, "Vm")
        self.assertEqual(out.xscale.units, "mV")

    # --- yscale of output ---

    def test_yscale_counts_label(self):
        op = NMMainOpHistogram(density=False)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0]})
        out = folder.data.get("H_RecordA0")
        self.assertEqual(out.yscale.label, "counts")

    def test_yscale_density_label(self):
        op = NMMainOpHistogram(density=True)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0]})
        out = folder.data.get("H_RecordA0")
        self.assertEqual(out.yscale.label, "density")

    # --- NaN / Inf exclusion ---

    def test_nan_inf_excluded(self):
        arr = [1.0, float("nan"), 3.0, float("inf"), 5.0]
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": arr})
        out = folder.data.get("H_RecordA0")
        # 3 finite values should be counted
        self.assertEqual(int(out.nparray.sum()), 3)

    def test_n_excluded_in_results(self):
        arr = [1.0, float("nan"), 3.0, float("inf")]
        op = NMMainOpHistogram(bins=3)
        folder = self._run(op, {"RecordA0": arr})
        r = op.results["H_RecordA0"]
        self.assertEqual(r["n_excluded"], 2)

    # --- results dict ---

    def test_results_populated(self):
        op = NMMainOpHistogram(bins=5)
        self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0]})
        r = op.results["H_RecordA0"]
        self.assertIn("counts", r)
        self.assertIn("edges", r)
        self.assertIn("n_excluded", r)

    def test_multiple_arrays(self):
        op = NMMainOpHistogram(bins=5)
        arrays = {"RecordA0": [1.0, 2.0], "RecordA1": [3.0, 4.0],
                  "RecordA2": [5.0, 6.0]}
        folder = self._run(op, arrays)
        self.assertEqual(len(op.results), 3)
        for name in ("RecordA0", "RecordA1", "RecordA2"):
            self.assertIsNotNone(folder.data.get("H_" + name))

    # --- skips non-nparray ---

    def test_skips_non_nparray(self):
        op = NMMainOpHistogram()
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0")  # no nparray
        op.run_all([(d, None)], folder)
        self.assertIsNone(folder.data.get("H_RecordA0"))

    # --- note ---

    def test_note_written(self):
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0]})
        out = folder.data.get("H_RecordA0")
        notes = [e["note"] for e in out.notes._entries]
        self.assertTrue(any("NMHistogram" in n for n in notes))

    # --- time window (xbgn / xend) ---

    def test_default_xbgn_is_neg_inf(self):
        self.assertTrue(math.isinf(NMMainOpHistogram().xbgn))
        self.assertLess(NMMainOpHistogram().xbgn, 0)

    def test_default_xend_is_pos_inf(self):
        self.assertTrue(math.isinf(NMMainOpHistogram().xend))
        self.assertGreater(NMMainOpHistogram().xend, 0)

    def test_xbgn_xend_window(self):
        # 10 samples at x=0..9; window xbgn=2, xend=4 → 3 samples (indices 2,3,4)
        op = NMMainOpHistogram(bins=3, xbgn=2.0, xend=4.0)
        folder = NMFolder(name="folder0")
        d = folder.data.new(
            "RecordA0",
            nparray=np.arange(10, dtype=float),
            xscale={"start": 0.0, "delta": 1.0},
        )
        op.run_all([(d, None)], folder)
        out = folder.data.get("H_RecordA0")
        self.assertEqual(int(out.nparray.sum()), 3)

    def test_xend_only(self):
        # window = -inf..4 → samples at x=0..4 = 5 samples
        op = NMMainOpHistogram(bins=5, xend=4.0)
        folder = NMFolder(name="folder0")
        d = folder.data.new(
            "RecordA0",
            nparray=np.arange(10, dtype=float),
            xscale={"start": 0.0, "delta": 1.0},
        )
        op.run_all([(d, None)], folder)
        out = folder.data.get("H_RecordA0")
        self.assertEqual(int(out.nparray.sum()), 5)

    def test_xbgn_only(self):
        # window = 7.0..+inf → samples at x=7,8,9 = 3 samples
        op = NMMainOpHistogram(bins=3, xbgn=7.0)
        folder = NMFolder(name="folder0")
        d = folder.data.new(
            "RecordA0",
            nparray=np.arange(10, dtype=float),
            xscale={"start": 0.0, "delta": 1.0},
        )
        op.run_all([(d, None)], folder)
        out = folder.data.get("H_RecordA0")
        self.assertEqual(int(out.nparray.sum()), 3)

    def test_xbgn_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpHistogram(xbgn=True)

    def test_xend_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpHistogram(xend=True)

    def test_xbgn_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpHistogram(xbgn=float("nan"))

    def test_xend_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpHistogram(xend=float("nan"))

    def test_xend_before_xbgn_raises(self):
        op = NMMainOpHistogram(xbgn=5.0, xend=2.0)
        with self.assertRaises(ValueError):
            op.run_init()

    # --- validation ---

    def test_bins_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpHistogram(bins=True)

    def test_bins_rejects_zero(self):
        with self.assertRaises(ValueError):
            NMMainOpHistogram(bins=0)

    def test_density_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpHistogram(density=1)

    # --- registry ---

    def test_histogram_by_name(self):
        op = op_from_name("histogram")
        self.assertIsInstance(op, NMMainOpHistogram)

    # --- out_prefix ---

    def test_default_out_prefix(self):
        self.assertEqual(NMMainOpHistogram().out_prefix, "H_")

    def test_custom_out_prefix(self):
        op = NMMainOpHistogram(bins=5)
        op.out_prefix = "Histo_"
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0]})
        self.assertIsNotNone(folder.data.get("Histo_RecordA0"))
        self.assertIsNone(folder.data.get("H_RecordA0"))

    def test_out_prefix_rejects_non_string(self):
        op = NMMainOpHistogram()
        with self.assertRaises(TypeError):
            op.out_prefix = 123

    # --- overwrite ---

    def test_overwrite_default_is_true(self):
        self.assertTrue(NMMainOpHistogram().overwrite)

    def test_overwrite_true_replaces_existing(self):
        op = NMMainOpHistogram(bins=5)
        folder = self._run(op, {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out_first = folder.data.get("H_RecordA0")
        first_sum = float(out_first.nparray.sum())
        # run again with different data → same name, updated content
        d2 = folder.data.new("RecordA1", nparray=np.array([10.0, 20.0, 30.0]))
        d2.name  # confirm created
        op2 = NMMainOpHistogram(bins=5)
        op2.overwrite = True
        folder2 = NMFolder(name="folder0")
        d_new = folder2.data.new("RecordA0",
                                 nparray=np.array([10.0, 20.0, 30.0, 40.0, 50.0]))
        op2.run_all([(d_new, None)], folder2)
        op2.run_all([(d_new, None)], folder2)  # second run: same name
        out = folder2.data.get("H_RecordA0")
        self.assertIsNotNone(out)  # still one array, not two

    def test_overwrite_false_sequences_from_zero(self):
        op = NMMainOpHistogram(bins=5)
        op.overwrite = False
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0",
                            nparray=np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        op.run_all([(d, None)], folder)  # → H_RecordA0_0
        op.run_all([(d, None)], folder)  # → H_RecordA0_1
        op.run_all([(d, None)], folder)  # → H_RecordA0_2
        self.assertIsNotNone(folder.data.get("H_RecordA0_0"))
        self.assertIsNotNone(folder.data.get("H_RecordA0_1"))
        self.assertIsNotNone(folder.data.get("H_RecordA0_2"))
        self.assertIsNone(folder.data.get("H_RecordA0"))  # bare name never created

    def test_overwrite_false_sequence_starts_at_zero(self):
        op = NMMainOpHistogram(bins=5)
        op.overwrite = False
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0",
                            nparray=np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        op.run_all([(d, None)], folder)  # first run → H_RecordA0_0
        self.assertIsNotNone(folder.data.get("H_RecordA0_0"))
        self.assertIsNone(folder.data.get("H_RecordA0"))   # bare name not used
        self.assertIsNone(folder.data.get("H_RecordA0_1"))

    def test_overwrite_rejects_non_bool(self):
        op = NMMainOpHistogram()
        with self.assertRaises(TypeError):
            op.overwrite = 1


# ===========================================================================
# TestOverwriteAndPrefixInequality
# ===========================================================================


class TestOverwriteAndPrefixInequality(unittest.TestCase):
    """overwrite / out_prefix behaviour for NMMainOpInequality."""

    def test_default_out_prefix(self):
        self.assertEqual(NMMainOpInequality(op=">", a=0.0).out_prefix, "IQ_")

    def test_custom_out_prefix(self):
        op = NMMainOpInequality(op=">", a=2.0)
        op.out_prefix = "MyIQ_"
        folder = _op_run_all(op, {"RecordA0": [1.0, 3.0]})
        self.assertIsNotNone(folder.data.get("MyIQ_RecordA0"))
        self.assertIsNone(folder.data.get("IQ_RecordA0"))

    def test_overwrite_false_sequences(self):
        op = NMMainOpInequality(op=">", a=0.0)
        op.overwrite = False
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0", nparray=np.array([1.0, 2.0]))
        op.run_all([(d, None)], folder)  # → IQ_RecordA0_0
        op.run_all([(d, None)], folder)  # → IQ_RecordA0_1
        self.assertIsNotNone(folder.data.get("IQ_RecordA0_0"))
        self.assertIsNotNone(folder.data.get("IQ_RecordA0_1"))
        self.assertIsNone(folder.data.get("IQ_RecordA0"))  # bare name never created


# ===========================================================================
# TestOverwriteAndPrefixAccumulate
# ===========================================================================


class TestOverwriteAndPrefixAccumulate(unittest.TestCase):
    """overwrite / out_prefix behaviour for NMMainOpAccumulate subclasses."""

    def _run_average(self, op, arrays_by_name):
        return _op_run_all(op, arrays_by_name)

    def test_default_out_prefix_average(self):
        self.assertEqual(NMMainOpAverage().out_prefix, "Avg_")

    def test_custom_out_prefix_average(self):
        op = NMMainOpAverage()
        op.out_prefix = "Mean_"
        folder = _op_run_all(op, {"RecordA0": [1.0, 2.0],
                                       "RecordA1": [3.0, 4.0]})
        self.assertIsNotNone(folder.data.get("Mean_RecordA"))
        self.assertIsNone(folder.data.get("Avg_RecordA"))

    def test_overwrite_false_sequences_accumulate(self):
        op = NMMainOpSum()
        op.overwrite = False
        folder = NMFolder(name="folder0")
        d = folder.data.new("RecordA0", nparray=np.array([1.0, 2.0]))
        op.run_all([(d, None)], folder)  # → Sum_RecordA_0
        op.run_all([(d, None)], folder)  # → Sum_RecordA_1
        self.assertIsNotNone(folder.data.get("Sum_RecordA_0"))
        self.assertIsNotNone(folder.data.get("Sum_RecordA_1"))
        self.assertIsNone(folder.data.get("Sum_RecordA"))  # bare name never created

    def test_companion_arrays_share_suffix(self):
        # overwrite=False: companions (Stdv_) always get same suffix as Avg_
        op = NMMainOpAverage(compute_stdv=True)
        op.overwrite = False
        folder = NMFolder(name="folder0")
        d0 = folder.data.new("RecordA0", nparray=np.array([1.0, 2.0]))
        d1 = folder.data.new("RecordA1", nparray=np.array([3.0, 4.0]))
        op.run_all([(d0, None), (d1, None)], folder)  # → Avg_RecordA_0, Stdv_Avg_RecordA_0
        op.run_all([(d0, None), (d1, None)], folder)  # → Avg_RecordA_1, Stdv_Avg_RecordA_1
        self.assertIsNotNone(folder.data.get("Avg_RecordA_0"))
        self.assertIsNotNone(folder.data.get("Stdv_Avg_RecordA_0"))
        self.assertIsNotNone(folder.data.get("Avg_RecordA_1"))
        self.assertIsNotNone(folder.data.get("Stdv_Avg_RecordA_1"))
        self.assertIsNone(folder.data.get("Avg_RecordA"))  # bare name never created


class TestNMMainOpDFOF(unittest.TestCase):
    """Tests for NMMainOpDFOF (per_array and average modes)."""

    # ------------------------------------------------------------------
    # per_array mode — basic behaviour

    def test_in_place_modification(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0)
        d = _make_data("RecordA0", [2.0, 2.0, 4.0], xstart=0.0, xdelta=1.0)
        original_id = id(d)
        op.run_init()
        op.run(d)
        self.assertEqual(id(d), original_id)  # same NMData object
        self.assertFalse(np.array_equal(d.nparray, [2.0, 2.0, 4.0]))

    def test_basic_computation(self):
        # window [0,1] → F0 = mean([1.0, 3.0]) = 2.0
        # dF/F = ([1,3,5] - 2) / 2 = [-0.5, 0.5, 1.5]
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0)
        d = _make_data("RecordA0", [1.0, 3.0, 5.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [-0.5, 0.5, 1.5])

    def test_f0_zero_sets_nan(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0)
        d = _make_data("RecordA0", [0.0, 0.0, 1.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertTrue(np.all(np.isnan(d.nparray)))

    def test_default_window_uses_full_array(self):
        # xbgn=-inf, xend=+inf → F0 = mean of entire array = 3.0
        op = NMMainOpDFOF()
        d = _make_data("RecordA0", [1.0, 2.0, 3.0, 4.0, 5.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        # (arr - 3) / 3
        f0 = 3.0
        np.testing.assert_array_almost_equal(
            d.nparray, [(1-f0)/f0, (2-f0)/f0, (3-f0)/f0, (4-f0)/f0, (5-f0)/f0]
        )

    def test_xbgn_xend_window(self):
        # window [2,3] → indices 2,3 → values [3,4] → F0 = 3.5
        op = NMMainOpDFOF(xbgn=2.0, xend=3.0)
        d = _make_data("RecordA0", [1.0, 2.0, 3.0, 4.0, 5.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        f0 = 3.5
        np.testing.assert_array_almost_equal(
            d.nparray, [(1-f0)/f0, (2-f0)/f0, (3-f0)/f0, (4-f0)/f0, (5-f0)/f0]
        )

    def test_mode_per_array_independent_f0(self):
        # Two arrays with different baselines → independent F0 per array
        op = NMMainOpDFOF(xbgn=0.0, xend=0.0)
        d1 = _make_data("RecordA0", [2.0, 4.0], xstart=0.0, xdelta=1.0)
        d2 = _make_data("RecordA1", [4.0, 8.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d1)
        op.run(d2)
        # d1: F0=2 → [0, 1]; d2: F0=4 → [0, 1]
        np.testing.assert_array_almost_equal(d1.nparray, [0.0, 1.0])
        np.testing.assert_array_almost_equal(d2.nparray, [0.0, 1.0])

    # ------------------------------------------------------------------
    # average mode

    def test_mode_average_shared_f0(self):
        # F0 values: 2, 4, 6 → mean F0 = 4 per channel
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0, mode="average")
        d1 = _make_data("RecordA0", [2.0, 2.0], xstart=0.0, xdelta=1.0)
        d2 = _make_data("RecordA1", [4.0, 4.0], xstart=0.0, xdelta=1.0)
        d3 = _make_data("RecordA2", [6.0, 6.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d1, "A")
        op.run(d2, "A")
        op.run(d3, "A")
        op.run_finish()
        # mean_f0 = 4; dF/F = (val - 4) / 4
        np.testing.assert_array_almost_equal(d1.nparray, [-0.5, -0.5])
        np.testing.assert_array_almost_equal(d2.nparray, [0.0, 0.0])
        np.testing.assert_array_almost_equal(d3.nparray, [0.5, 0.5])

    def test_mode_average_per_channel(self):
        # Channel A: F0 values 2, 4 → mean=3; Channel B: F0=10 → mean=10
        op = NMMainOpDFOF(xbgn=0.0, xend=0.0, mode="average")
        a0 = _make_data("RecordA0", [2.0, 6.0], xstart=0.0, xdelta=1.0)
        a1 = _make_data("RecordA1", [4.0, 6.0], xstart=0.0, xdelta=1.0)
        b0 = _make_data("RecordB0", [10.0, 20.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(a0, "A")
        op.run(a1, "A")
        op.run(b0, "B")
        op.run_finish()
        # A: mean_f0=3 → (2-3)/3=-1/3, (6-3)/3=1
        np.testing.assert_array_almost_equal(a0.nparray, [-1/3, 1.0])
        np.testing.assert_array_almost_equal(a1.nparray, [1/3, 1.0])
        # B: mean_f0=10 → (10-10)/10=0, (20-10)/10=1
        np.testing.assert_array_almost_equal(b0.nparray, [0.0, 1.0])

    # ------------------------------------------------------------------
    # NaN handling

    def test_ignore_nans_true(self):
        # NaN in baseline window excluded → nanmean([nan, 4]) = 4
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0, ignore_nans=True)
        d = _make_data("RecordA0", [np.nan, 4.0, 8.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        # F0=4 → (8-4)/4 = 1.0
        self.assertAlmostEqual(float(d.nparray[2]), 1.0)

    def test_ignore_nans_false(self):
        # NaN in window → F0=nan → all-NaN result
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0, ignore_nans=False)
        d = _make_data("RecordA0", [np.nan, 4.0, 8.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertTrue(np.all(np.isnan(d.nparray)))

    # ------------------------------------------------------------------
    # yscale update

    def test_yscale_label_updated(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0)
        d = _make_data("RecordA0", [1.0, 2.0, 3.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertEqual(d.yscale.label, "dF/F")

    def test_yscale_units_cleared(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0)
        d = _make_data("RecordA0", [1.0, 2.0, 3.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertEqual(d.yscale.units, "")

    # ------------------------------------------------------------------
    # Notes

    def test_note_written(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0)
        d = _make_data("RecordA0", [2.0, 2.0, 4.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertGreater(len(d.notes), 0)
        self.assertIn("NMDFOF", d.notes[0]["note"])

    def test_note_contains_f0(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0)
        d = _make_data("RecordA0", [2.0, 2.0, 4.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertIn("F0=", d.notes[0]["note"])

    def test_note_mode_per_array(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0, mode="per_array")
        d = _make_data("RecordA0", [2.0, 2.0, 4.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d)
        self.assertIn("per_array", d.notes[0]["note"])

    def test_note_mode_average(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=1.0, mode="average")
        d = _make_data("RecordA0", [2.0, 2.0, 4.0], xstart=0.0, xdelta=1.0)
        op.run_init()
        op.run(d, "A")
        op.run_finish()
        self.assertGreater(len(d.notes), 0)
        self.assertIn("average", d.notes[0]["note"])

    # ------------------------------------------------------------------
    # Edge cases

    def test_skips_non_ndarray(self):
        op = NMMainOpDFOF()
        d = NMData(NM, name="RecordA0")  # no nparray
        op.run_init()
        op.run(d)  # should not raise

    def test_multiple_records(self):
        op = NMMainOpDFOF(xbgn=0.0, xend=0.0)
        records = [
            _make_data("RecordA0", [1.0, 5.0], xstart=0.0, xdelta=1.0),
            _make_data("RecordA1", [2.0, 6.0], xstart=0.0, xdelta=1.0),
            _make_data("RecordA2", [4.0, 8.0], xstart=0.0, xdelta=1.0),
        ]
        op.run_init()
        for r in records:
            op.run(r)
        # Each record transformed independently
        np.testing.assert_array_almost_equal(records[0].nparray, [0.0, 4.0])
        np.testing.assert_array_almost_equal(records[1].nparray, [0.0, 2.0])
        np.testing.assert_array_almost_equal(records[2].nparray, [0.0, 1.0])

    # ------------------------------------------------------------------
    # Validation

    def test_xbgn_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpDFOF(xbgn=True)

    def test_xend_rejects_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpDFOF(xend=True)

    def test_xbgn_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpDFOF(xbgn=float("nan"))

    def test_xend_rejects_nan(self):
        with self.assertRaises(ValueError):
            NMMainOpDFOF(xend=float("nan"))

    def test_xend_before_xbgn_raises(self):
        op = NMMainOpDFOF(xbgn=5.0, xend=2.0)
        with self.assertRaises(ValueError):
            op.run_init()

    def test_mode_rejects_invalid(self):
        with self.assertRaises(ValueError):
            NMMainOpDFOF(mode="median")

    def test_mode_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpDFOF(mode=1)

    def test_ignore_nans_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpDFOF(ignore_nans=1)

    def test_dfof_by_name(self):
        op = op_from_name("dfof")
        self.assertIsInstance(op, NMMainOpDFOF)


# ---------------------------------------------------------------------------
# TestNMMainOpRescale
# ---------------------------------------------------------------------------


class TestNMMainOpRescale(unittest.TestCase):
    """Tests for NMMainOpRescale."""

    # ------------------------------------------------------------------
    # Basic rescaling

    def test_basic_rescale(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        d.yscale.units = "pA"
        op = NMMainOpRescale(to_units="nA")
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [1e-3, 2e-3])

    def test_scale_factor_up(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        d.yscale.units = "V"
        op = NMMainOpRescale(to_units="mV")
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [1e3, 2e3])

    def test_same_units_factor_one(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        d.yscale.units = "pA"
        op = NMMainOpRescale(to_units="pA")
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [1.0, 2.0])

    # ------------------------------------------------------------------
    # yscale update

    def test_yscale_units_updated(self):
        d = _make_data("RecordA0", [1.0])
        d.yscale.units = "pA"
        op = NMMainOpRescale(to_units="nA")
        op.run_init()
        op.run(d)
        self.assertEqual(d.yscale.units, "nA")

    # ------------------------------------------------------------------
    # from_units

    def test_from_units_auto_detected(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        d.yscale.units = "mV"
        op = NMMainOpRescale(to_units="V")
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [1e-3, 2e-3])

    def test_from_units_explicit(self):
        d = _make_data("RecordA0", [1.0, 2.0])
        d.yscale.units = ""   # yscale empty — explicit from_units overrides
        op = NMMainOpRescale(to_units="nA", from_units="pA")
        op.run_init()
        op.run(d)
        np.testing.assert_array_almost_equal(d.nparray, [1e-3, 2e-3])

    def test_from_units_empty_raises(self):
        d = _make_data("RecordA0", [1.0])
        d.yscale.units = ""
        op = NMMainOpRescale(to_units="nA")  # from_units=None, yscale empty
        op.run_init()
        with self.assertRaises(ValueError):
            op.run(d)

    # ------------------------------------------------------------------
    # Validation

    def test_to_units_empty_raises(self):
        op = NMMainOpRescale(to_units="")
        with self.assertRaises(ValueError):
            op.run_init()

    def test_base_mismatch_raises(self):
        d = _make_data("RecordA0", [1.0])
        d.yscale.units = "pA"
        op = NMMainOpRescale(to_units="mV")
        op.run_init()
        with self.assertRaises(ValueError):
            op.run(d)

    def test_to_units_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpRescale(to_units=123)

    def test_from_units_rejects_non_string_non_none(self):
        with self.assertRaises(TypeError):
            NMMainOpRescale(to_units="nA", from_units=123)

    # ------------------------------------------------------------------
    # Notes

    def test_note_written(self):
        d = _make_data("RecordA0", [1.0])
        d.yscale.units = "pA"
        op = NMMainOpRescale(to_units="nA")
        op.run_init()
        op.run(d)
        self.assertGreater(len(d.notes), 0)
        note = d.notes[0]["note"]
        self.assertIn("NMRescale", note)

    def test_note_contains_factor(self):
        d = _make_data("RecordA0", [1.0])
        d.yscale.units = "pA"
        op = NMMainOpRescale(to_units="nA")
        op.run_init()
        op.run(d)
        note = d.notes[0]["note"]
        self.assertIn("factor=", note)

    # ------------------------------------------------------------------
    # Edge cases

    def test_skips_non_ndarray(self):
        d = _make_data("RecordA0", [1.0])
        d.yscale.units = "pA"
        d.nparray = None   # not an ndarray
        op = NMMainOpRescale(to_units="nA")
        op.run_init()
        op.run(d)   # should not raise

    def test_multiple_records(self):
        records = [
            _make_data("RecordA0", [1.0, 2.0]),
            _make_data("RecordA1", [3.0, 4.0]),
            _make_data("RecordA2", [5.0, 6.0]),
        ]
        for r in records:
            r.yscale.units = "mV"
        op = NMMainOpRescale(to_units="V")
        op.run_init()
        for r in records:
            op.run(r)
        np.testing.assert_array_almost_equal(records[0].nparray, [1e-3, 2e-3])
        np.testing.assert_array_almost_equal(records[1].nparray, [3e-3, 4e-3])
        np.testing.assert_array_almost_equal(records[2].nparray, [5e-3, 6e-3])
        for r in records:
            self.assertEqual(r.yscale.units, "V")

    def test_rescale_by_name(self):
        op = op_from_name("rescale")
        self.assertIsInstance(op, NMMainOpRescale)


# ---------------------------------------------------------------------------
# TestNMMainOpRescaleX
# ---------------------------------------------------------------------------


class TestNMMainOpRescaleX(unittest.TestCase):
    """Tests for NMMainOpRescaleX."""

    # ------------------------------------------------------------------
    # Basic rescaling

    def test_basic_rescale(self):
        d = _make_data("RecordA0", [1.0, 2.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        op.run(d)
        self.assertAlmostEqual(d.xscale.start, 0.0)
        self.assertAlmostEqual(d.xscale.delta, 1e-3)

    def test_scale_factor_up(self):
        d = _make_data("RecordA0", [1.0, 2.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "s"
        op = NMMainOpRescaleX(to_units="ms")
        op.run_init()
        op.run(d)
        self.assertAlmostEqual(d.xscale.start, 0.0)
        self.assertAlmostEqual(d.xscale.delta, 1e3)

    def test_same_units_factor_one(self):
        d = _make_data("RecordA0", [1.0, 2.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="ms")
        op.run_init()
        op.run(d)
        self.assertAlmostEqual(d.xscale.start, 0.0)
        self.assertAlmostEqual(d.xscale.delta, 1.0)

    # ------------------------------------------------------------------
    # xscale field updates

    def test_xscale_start_updated(self):
        d = _make_data("RecordA0", [1.0], xstart=10.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        op.run(d)
        self.assertAlmostEqual(d.xscale.start, 10e-3)

    def test_xscale_delta_updated(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=0.1)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        op.run(d)
        self.assertAlmostEqual(d.xscale.delta, 0.1e-3)

    def test_xscale_units_updated(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        op.run(d)
        self.assertEqual(d.xscale.units, "s")

    # ------------------------------------------------------------------
    # from_units

    def test_from_units_auto_detected(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        op.run(d)
        self.assertAlmostEqual(d.xscale.delta, 1e-3)

    def test_from_units_explicit(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = ""   # empty — explicit from_units overrides
        op = NMMainOpRescaleX(to_units="s", from_units="ms")
        op.run_init()
        op.run(d)
        self.assertAlmostEqual(d.xscale.delta, 1e-3)

    def test_from_units_empty_raises(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = ""
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        with self.assertRaises(ValueError):
            op.run(d)

    # ------------------------------------------------------------------
    # Validation

    def test_to_units_empty_raises(self):
        op = NMMainOpRescaleX(to_units="")
        with self.assertRaises(ValueError):
            op.run_init()

    def test_base_mismatch_raises(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="V")
        op.run_init()
        with self.assertRaises(ValueError):
            op.run(d)

    def test_to_units_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpRescaleX(to_units=123)

    def test_from_units_rejects_non_string_non_none(self):
        with self.assertRaises(TypeError):
            NMMainOpRescaleX(to_units="s", from_units=123)

    # ------------------------------------------------------------------
    # Notes

    def test_note_written(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        op.run(d)
        self.assertGreater(len(d.notes), 0)
        note = d.notes[0]["note"]
        self.assertIn("NMRescaleX", note)

    def test_note_contains_factor(self):
        d = _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0)
        d.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        op.run(d)
        note = d.notes[0]["note"]
        self.assertIn("factor=", note)

    # ------------------------------------------------------------------
    # Other

    def test_multiple_records(self):
        records = [
            _make_data("RecordA0", [1.0], xstart=0.0, xdelta=1.0),
            _make_data("RecordA1", [2.0], xstart=0.0, xdelta=2.0),
            _make_data("RecordA2", [3.0], xstart=10.0, xdelta=0.5),
        ]
        for w in records:
            w.xscale.units = "ms"
        op = NMMainOpRescaleX(to_units="s")
        op.run_init()
        for w in records:
            op.run(w)
        self.assertAlmostEqual(records[0].xscale.delta, 1e-3)
        self.assertAlmostEqual(records[1].xscale.delta, 2e-3)
        self.assertAlmostEqual(records[2].xscale.start, 10e-3)
        self.assertAlmostEqual(records[2].xscale.delta, 0.5e-3)
        for w in records:
            self.assertEqual(w.xscale.units, "s")

    def test_rescale_x_by_name(self):
        op = op_from_name("rescale_x")
        self.assertIsInstance(op, NMMainOpRescaleX)


# ---------------------------------------------------------------------------
# TestNMMainOpConcatenate
# ---------------------------------------------------------------------------


class TestNMMainOpConcatenate(unittest.TestCase):
    """Tests for NMMainOpConcatenate (1d and 2d modes)."""

    def setUp(self):
        self.op = NMMainOpConcatenate()
        self.arrays = {
            "RecordA0": [1.0, 2.0, 3.0],
            "RecordA1": [4.0, 5.0, 6.0],
        }

    def _run(self, arrays=None, op=None):
        if arrays is None:
            arrays = self.arrays
        if op is None:
            op = self.op
        return _op_run_all(op, arrays)

    # ------------------------------------------------------------------
    # 1D mode — basic

    def test_1d_values(self):
        folder = self._run()
        out = folder.data.get("Cat_RecordA")
        self.assertIsNotNone(out)
        np.testing.assert_array_almost_equal(out.nparray, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_1d_unequal_lengths(self):
        arrays = {"RecordA0": [1.0, 2.0, 3.0], "RecordA1": [4.0, 5.0]}
        folder = self._run(arrays)
        out = folder.data.get("Cat_RecordA")
        np.testing.assert_array_almost_equal(out.nparray, [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_1d_output_length(self):
        folder = self._run()
        out = folder.data.get("Cat_RecordA")
        self.assertEqual(len(out.nparray), 6)  # 3 + 3

    # ------------------------------------------------------------------
    # 2D mode — basic

    def test_2d_shape(self):
        op = NMMainOpConcatenate(mode="2d")
        arrays = {
            "RecordA0": [1.0, 2.0, 3.0, 4.0],
            "RecordA1": [5.0, 6.0, 7.0, 8.0],
            "RecordA2": [9.0, 10.0, 11.0, 12.0],
        }
        folder = self._run(arrays, op)
        out = folder.data.get("Cat_RecordA")
        self.assertIsNotNone(out)
        self.assertEqual(out.nparray.shape, (3, 4))

    def test_2d_values(self):
        op = NMMainOpConcatenate(mode="2d")
        arrays = {"RecordA0": [1.0, 2.0], "RecordA1": [3.0, 4.0]}
        folder = self._run(arrays, op)
        out = folder.data.get("Cat_RecordA")
        np.testing.assert_array_almost_equal(out.nparray[0], [1.0, 2.0])
        np.testing.assert_array_almost_equal(out.nparray[1], [3.0, 4.0])

    def test_2d_unequal_lengths_pads_nan(self):
        op = NMMainOpConcatenate(mode="2d")
        arrays = {"RecordA0": [1.0, 2.0, 3.0], "RecordA1": [4.0, 5.0]}
        folder = self._run(arrays, op)
        out = folder.data.get("Cat_RecordA")
        self.assertEqual(out.nparray.shape, (2, 3))
        np.testing.assert_array_almost_equal(out.nparray[0], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(out.nparray[1, 0], 4.0)
        self.assertAlmostEqual(out.nparray[1, 1], 5.0)
        self.assertTrue(np.isnan(out.nparray[1, 2]))

    def test_2d_equal_lengths_no_nan(self):
        op = NMMainOpConcatenate(mode="2d")
        arrays = {"RecordA0": [1.0, 2.0], "RecordA1": [3.0, 4.0]}
        folder = self._run(arrays, op)
        out = folder.data.get("Cat_RecordA")
        self.assertFalse(np.any(np.isnan(out.nparray)))

    # ------------------------------------------------------------------
    # Output naming and metadata

    def test_output_name(self):
        folder = self._run()
        self.assertIsNotNone(folder.data.get("Cat_RecordA"))

    def test_output_name_in_results(self):
        self._run()
        self.assertIn("A", self.op.results)
        self.assertEqual(self.op.results["A"], "Cat_RecordA")

    def test_yscale_copied_from_first(self):
        folder = self._run()
        out = folder.data.get("Cat_RecordA")
        self.assertIsNotNone(out.yscale)

    def test_xscale_copied_from_first(self):
        folder = self._run()
        out = folder.data.get("Cat_RecordA")
        self.assertIsNotNone(out.xscale)

    # ------------------------------------------------------------------
    # Multi-channel

    def test_two_channels(self):
        arrays = {
            "RecordA0": [1.0, 2.0],
            "RecordA1": [3.0, 4.0],
            "RecordB0": [5.0, 6.0],
            "RecordB1": [7.0, 8.0],
        }
        folder = self._run(arrays)
        self.assertIsNotNone(folder.data.get("Cat_RecordA"))
        self.assertIsNotNone(folder.data.get("Cat_RecordB"))

    # ------------------------------------------------------------------
    # Notes

    def test_note_written_1d(self):
        folder = self._run()
        out = folder.data.get("Cat_RecordA")
        note = out.notes[0]["note"]
        self.assertIn("NMConcatenate_1d", note)

    def test_note_written_2d(self):
        op = NMMainOpConcatenate(mode="2d")
        folder = self._run(op=op)
        out = folder.data.get("Cat_RecordA")
        note = out.notes[0]["note"]
        self.assertIn("NMConcatenate_2d", note)

    # ------------------------------------------------------------------
    # Validation

    def test_mode_rejects_invalid(self):
        with self.assertRaises(ValueError):
            NMMainOpConcatenate(mode="3d")

    def test_mode_rejects_non_string(self):
        with self.assertRaises(TypeError):
            NMMainOpConcatenate(mode=1)

    def test_default_mode_is_1d(self):
        self.assertEqual(NMMainOpConcatenate().mode, "1d")

    # ------------------------------------------------------------------
    # Registry

    def test_concatenate_by_name(self):
        op = op_from_name("concatenate")
        self.assertIsInstance(op, NMMainOpConcatenate)

    # ------------------------------------------------------------------
    # Overwrite

    def test_overwrite_false_creates_new(self):
        op = NMMainOpConcatenate(mode="1d")
        op.overwrite = False
        _op_run_all(op, self.arrays)   # creates Cat_RecordA_0
        _op_run_all(op, self.arrays)   # creates Cat_RecordA_1
        # Both _0 and _1 must exist (fresh folder each call, but op tracks state)
        # Verify second run produced a _0-suffixed name
        self.assertIn("A", op.results)
        self.assertTrue(op.results["A"].startswith("Cat_RecordA"))


# ===========================================================================
# TestToolMainOpLogging
# ===========================================================================

class TestToolMainOpLogging(unittest.TestCase):
    """Tests for command history logging of NMToolMain.op setter."""

    def setUp(self):
        from pyneuromatic.core.nm_command_history import (
            NMCommandHistory, set_command_history, get_command_history,
        )
        self._ch = NMCommandHistory(enabled=True, quiet=True, log_to_nm_history=False)
        set_command_history(self._ch)

    def test_op_setter_logs_command(self):
        tool = NMToolMain()
        self._ch.clear()
        tool.op = NMMainOpBaseline(xbgn=0.0, xend=10.0)
        buf = self._ch.buffer
        self.assertEqual(len(buf), 1)
        self.assertIn("NMMainOpBaseline", buf[0]["command"])
        self.assertIn("main.op", buf[0]["command"])  # nm.main.op (#553)

    def test_op_setter_includes_params(self):
        tool = NMToolMain()
        self._ch.clear()
        tool.op = NMMainOpBaseline(xbgn=0.0, xend=10.0, mode='per_array')
        cmd = self._ch.buffer[0]["command"]
        self.assertIn("xbgn=0.0", cmd)
        self.assertIn("xend=10.0", cmd)
        self.assertIn("mode='per_array'", cmd)

    def test_op_setter_string_name_logs_resolved_class(self):
        tool = NMToolMain()
        self._ch.clear()
        tool.op = "average"
        cmd = self._ch.buffer[0]["command"]
        self.assertIn("NMMainOpAverage", cmd)


# =============================================================================
# NMMainOpSmooth
# =============================================================================


class TestNMMainOpSmooth(unittest.TestCase):
    """Tests for NMMainOpSmooth."""

    def test_default_params(self):
        op = NMMainOpSmooth()
        self.assertEqual(op.method, "boxcar")
        self.assertEqual(op.window, 5)
        self.assertEqual(op.passes, 1)
        self.assertEqual(op.polyorder, 2)

    def test_rejects_invalid_method(self):
        with self.assertRaises(ValueError):
            NMMainOpSmooth(method="unknown")

    def test_rejects_even_window(self):
        with self.assertRaises(ValueError):
            NMMainOpSmooth(window=4)

    def test_rejects_window_lt3(self):
        with self.assertRaises(ValueError):
            NMMainOpSmooth(window=1)

    def test_rejects_passes_zero(self):
        with self.assertRaises(ValueError):
            NMMainOpSmooth(passes=0)

    def test_rejects_bool_window(self):
        with self.assertRaises(TypeError):
            NMMainOpSmooth(window=True)

    def test_op_params_str(self):
        op = NMMainOpSmooth(method="savgol", window=7, passes=2, polyorder=3)
        s = op._op_params_str()
        self.assertIn("'savgol'", s)
        self.assertIn("7", s)
        self.assertIn("3", s)
        # passes is forced to 1 in the note for savgol
        self.assertIn("passes=1", s)

    def test_op_params_str_boxcar_passes(self):
        op = NMMainOpSmooth(method="boxcar", window=5, passes=3)
        s = op._op_params_str()
        self.assertIn("passes=3", s)

    def test_savgol_passes_gt1_runs_without_error(self):
        # passes > 1 is silently ignored for savgol (nmh.history ALERT issued)
        folder, _ = _make_folder_with_data({"RecordA0": list(np.linspace(0.0, 1.0, 20))})
        d = folder.data.get("RecordA0")
        op = NMMainOpSmooth(method="savgol", window=5, passes=3)
        op.run(d)  # should not raise
        self.assertEqual(len(d.nparray), 20)

    def test_boxcar_run_modifies_in_place(self):
        folder, _ = _make_folder_with_data({"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]})
        d = folder.data.get("RecordA0")
        original = d.nparray.copy()
        op = NMMainOpSmooth(method="boxcar", window=3)
        op.run(d)
        self.assertEqual(len(d.nparray), len(original))
        # centre points should be averaged
        self.assertAlmostEqual(d.nparray[3], np.mean(original[2:5]))

    def test_binomial_run_preserves_length(self):
        folder, _ = _make_folder_with_data({"RecordA0": list(range(20))})
        d = folder.data.get("RecordA0")
        op = NMMainOpSmooth(method="binomial", passes=3)
        op.run(d)
        self.assertEqual(len(d.nparray), 20)

    def test_savgol_run_preserves_linear(self):
        y = list(np.linspace(0.0, 1.0, 20))
        folder, _ = _make_folder_with_data({"RecordA0": y})
        d = folder.data.get("RecordA0")
        op = NMMainOpSmooth(method="savgol", window=5, polyorder=1)
        op.run(d)
        np.testing.assert_allclose(d.nparray, np.linspace(0.0, 1.0, 20), atol=1e-10)

    def test_run_skips_none_array(self):
        d = NMData(NM, name="empty")
        op = NMMainOpSmooth()
        op.run(d)  # should not raise

    def test_run_adds_note(self):
        folder, _ = _make_folder_with_data({"RecordA0": list(range(10))})
        d = folder.data.get("RecordA0")
        op = NMMainOpSmooth(method="boxcar", window=3)
        op.run(d)
        self.assertTrue(len(d.notes) > 0)

    def test_op_from_name_smooth(self):
        op = op_from_name("smooth")
        self.assertIsInstance(op, NMMainOpSmooth)

    def test_run_all_via_op_run_all(self):
        folder = _op_run_all(
            NMMainOpSmooth(method="boxcar", window=3),
            {"RecordA0": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
             "RecordA1": [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]},
        )
        # index 3: mean([3,4,5]) = 4.0
        np.testing.assert_allclose(folder.data.get("RecordA0").nparray[3], 4.0)
        np.testing.assert_allclose(folder.data.get("RecordA1").nparray[3], 4.0)



# ===========================================================================
# TestNMMainOpResample
# ===========================================================================


class TestNMMainOpResample(unittest.TestCase):

    # --- constructor validation ---

    def test_rejects_no_args(self):
        with self.assertRaises(TypeError):
            NMMainOpResample()

    def test_rejects_zero_delta(self):
        with self.assertRaises(ValueError):
            NMMainOpResample(delta=0.0)

    def test_rejects_negative_delta(self):
        with self.assertRaises(ValueError):
            NMMainOpResample(delta=-0.1)

    def test_rejects_bool_delta(self):
        with self.assertRaises(TypeError):
            NMMainOpResample(delta=True)

    def test_rejects_string_delta(self):
        with self.assertRaises(TypeError):
            NMMainOpResample(delta="0.1")

    # --- run: downsample ---

    def test_downsample_halves_length(self):
        d = _make_data("RecordA0", np.ones(100), xdelta=0.1)
        op = NMMainOpResample(delta=0.2)
        op.run(d)
        self.assertEqual(len(d.nparray), 50)

    def test_downsample_updates_xscale_delta(self):
        d = _make_data("RecordA0", np.ones(100), xdelta=0.1)
        op = NMMainOpResample(delta=0.2)
        op.run(d)
        self.assertAlmostEqual(d.xscale.delta, 0.2)

    def test_upsample_doubles_length(self):
        d = _make_data("RecordA0", np.ones(50), xdelta=0.2)
        op = NMMainOpResample(delta=0.1)
        op.run(d)
        self.assertEqual(len(d.nparray), 100)

    def test_constant_signal_preserved(self):
        # Use a long signal; polyphase resampling has edge transients, so
        # check only the interior where the filter has fully settled.
        y = np.ones(1000) * 5.0
        d = _make_data("RecordA0", y, xdelta=0.1)
        op = NMMainOpResample(delta=0.2)
        op.run(d)
        np.testing.assert_allclose(d.nparray[50:-50], 5.0, atol=1e-4)

    def test_run_skips_none_array(self):
        d = NMData(NM, name="empty")
        op = NMMainOpResample(delta=0.2)
        op.run(d)  # should not raise

    def test_run_note_contains_op_name(self):
        d = _make_data("RecordA0", np.ones(100), xdelta=0.1)
        NMMainOpResample(delta=0.2).run(d)
        self.assertIn("NMResample(", d.notes[0]["note"])

    def test_run_note_contains_delta(self):
        d = _make_data("RecordA0", np.ones(100), xdelta=0.1)
        NMMainOpResample(delta=0.2).run(d)
        self.assertIn("delta=0.2", d.notes[0]["note"])

    def test_op_from_name_resample(self):
        with self.assertRaises(TypeError):
            # registry entry exists but delta is required
            op_from_name("resample")

    def test_run_all_downsample(self):
        folder = NMFolder(name="folder0")
        data_items = []
        for name in ["RecordA0", "RecordA1"]:
            d = folder.data.new(
                name,
                nparray=np.ones(100),
                xscale={"start": 0.0, "delta": 0.1},
            )
            data_items.append((d, None))
        op = NMMainOpResample(delta=0.2)
        op.run_all(data_items, folder)
        for name in ["RecordA0", "RecordA1"]:
            self.assertEqual(len(folder.data.get(name).nparray), 50)


# ===========================================================================
# TestNMMainOpInterpolate
# ===========================================================================


class TestNMMainOpInterpolate(unittest.TestCase):

    # --- constructor validation ---

    def test_rejects_invalid_method(self):
        with self.assertRaises(ValueError):
            NMMainOpInterpolate(method="spline")

    def test_rejects_non_string_method(self):
        with self.assertRaises(TypeError):
            NMMainOpInterpolate(method=42)

    def test_rejects_invalid_x_source(self):
        with self.assertRaises(ValueError):
            NMMainOpInterpolate(x_source="auto")

    def test_rejects_invalid_x_extent(self):
        with self.assertRaises(ValueError):
            NMMainOpInterpolate(x_extent="union")

    def test_rejects_non_string_x_extent(self):
        with self.assertRaises(TypeError):
            NMMainOpInterpolate(x_extent=1)

    def test_rejects_non_string_template_name(self):
        with self.assertRaises(TypeError):
            NMMainOpInterpolate(template_name=123)

    def test_template_name_none_ok(self):
        op = NMMainOpInterpolate(x_source="template", template_name=None)
        self.assertIsNone(op.template_name)

    # --- run (common x-axis) ---

    def test_same_x_axis_length_unchanged(self):
        """Two records on identical x-axes: common grid matches, length unchanged."""
        folder = NMFolder(name="folder0")
        data_items = []
        for name in ["RecordA0", "RecordA1"]:
            d = folder.data.new(
                name,
                nparray=np.ones(101),
                xscale={"start": 0.0, "delta": 0.01},
            )
            data_items.append((d, None))
        # common grid: start=0, end=1, delta=0.01 → 101 points (unchanged)
        op = NMMainOpInterpolate(method="linear", x_source="common")
        op.run_all(data_items, folder)
        for name in ["RecordA0", "RecordA1"]:
            self.assertEqual(len(folder.data.get(name).nparray), 101)

    def test_run_updates_xscale_start(self):
        folder = NMFolder(name="folder0")
        # record 0: starts at 0, record 1: starts at 0.5 → common start = 0.5
        d0 = folder.data.new(
            "RecordA0",
            nparray=np.ones(11),
            xscale={"start": 0.0, "delta": 0.1},
        )
        d1 = folder.data.new(
            "RecordA1",
            nparray=np.ones(11),
            xscale={"start": 0.5, "delta": 0.1},
        )
        data_items = [(d0, None), (d1, None)]
        op = NMMainOpInterpolate(method="linear", x_source="common")
        op.run_all(data_items, folder)
        # common start = max(0.0, 0.5) = 0.5
        # x_extent="overlap" → x_start updated to common start
        self.assertAlmostEqual(d0.xscale.start, 0.5, places=5)

    def test_run_skips_none_array(self):
        d = NMData(NM, name="empty")
        op = NMMainOpInterpolate(method="linear", x_source="common")
        # run_init with no data_items set → _x_new stays None
        op.run_init()
        # run() with None array should return early without raising
        op._x_new = np.linspace(0, 1, 11)
        op.run(d)

    def test_run_raises_when_x_new_not_set(self):
        folder = NMFolder(name="folder0")
        d = folder.data.new(
            "RecordA0",
            nparray=np.ones(11),
            xscale={"start": 0.0, "delta": 0.1},
        )
        op = NMMainOpInterpolate(method="linear", x_source="common")
        # x_new is None (run_init never called)
        with self.assertRaises(ValueError):
            op.run(d)

    def test_template_x_source(self):
        folder = NMFolder(name="folder0")
        tmpl = folder.data.new(
            "template",
            nparray=np.zeros(6),
            xscale={"start": 0.0, "delta": 0.2},
        )
        d = folder.data.new(
            "RecordA0",
            nparray=np.ones(11),
            xscale={"start": 0.0, "delta": 0.1},
        )
        data_items = [(d, None)]
        op = NMMainOpInterpolate(
            method="linear",
            x_source="template",
            template_name="template",
        )
        op.run_all(data_items, folder)
        # template has 6 points at delta=0.2 → new array length = 6
        self.assertEqual(len(d.nparray), 6)

    def test_run_note_contains_op_name(self):
        folder = NMFolder(name="folder0")
        d = folder.data.new(
            "RecordA0",
            nparray=np.ones(11),
            xscale={"start": 0.0, "delta": 0.1},
        )
        op = NMMainOpInterpolate(method="linear", x_source="common")
        op.run_all([(d, None)], folder)
        self.assertIn("NMInterpolate(", d.notes[0]["note"])

    def test_run_note_contains_method(self):
        folder = NMFolder(name="folder0")
        d = folder.data.new(
            "RecordA0",
            nparray=np.ones(11),
            xscale={"start": 0.0, "delta": 0.1},
        )
        op = NMMainOpInterpolate(method="cubic", x_source="common")
        op.run_all([(d, None)], folder)
        self.assertIn("method='cubic'", d.notes[0]["note"])

    # --- x_extent="expand" ---

    def test_expand_uses_union_x_range(self):
        # record 0: x 0.0 .. 0.5 (6 pts, delta=0.1)
        # record 1: x 0.3 .. 1.0 (8 pts, delta=0.1)
        # expand → x_start=0.0, x_end=1.0 → 11 points
        folder = NMFolder(name="folder0")
        d0 = folder.data.new(
            "RecordA0",
            nparray=np.ones(6),
            xscale={"start": 0.0, "delta": 0.1},
        )
        d1 = folder.data.new(
            "RecordA1",
            nparray=np.ones(8),
            xscale={"start": 0.3, "delta": 0.1},
        )
        data_items = [(d0, None), (d1, None)]
        op = NMMainOpInterpolate(method="linear", x_source="common",
                                 x_extent="expand")
        op.run_all(data_items, folder)
        self.assertEqual(len(d0.nparray), 11)
        self.assertEqual(len(d1.nparray), 11)

    def test_expand_fills_nan_outside_range(self):
        # record 0 covers 0.0..0.5; after expand to 0.0..1.0
        # points beyond 0.5 should be NaN for record 0
        folder = NMFolder(name="folder0")
        d0 = folder.data.new(
            "RecordA0",
            nparray=np.ones(6),
            xscale={"start": 0.0, "delta": 0.1},
        )
        d1 = folder.data.new(
            "RecordA1",
            nparray=np.ones(8),
            xscale={"start": 0.3, "delta": 0.1},
        )
        data_items = [(d0, None), (d1, None)]
        op = NMMainOpInterpolate(method="linear", x_source="common",
                                 x_extent="expand")
        op.run_all(data_items, folder)
        # d0 should have NaN for x > 0.5 (last 5 of 11 points)
        self.assertTrue(np.any(np.isnan(d0.nparray)))
        self.assertTrue(np.isnan(d0.nparray[-1]))
        # d0 should have NaN for x < 0.3 (first 3 of 11 points)
        self.assertTrue(np.any(np.isnan(d1.nparray)))
        self.assertTrue(np.isnan(d1.nparray[0]))

    def test_overlap_no_nans(self):
        # overlap mode: only shared region, so no NaN
        folder = NMFolder(name="folder0")
        d0 = folder.data.new(
            "RecordA0",
            nparray=np.ones(6),
            xscale={"start": 0.0, "delta": 0.1},
        )
        d1 = folder.data.new(
            "RecordA1",
            nparray=np.ones(8),
            xscale={"start": 0.3, "delta": 0.1},
        )
        data_items = [(d0, None), (d1, None)]
        op = NMMainOpInterpolate(method="linear", x_source="common",
                                 x_extent="overlap")
        op.run_all(data_items, folder)
        self.assertFalse(np.any(np.isnan(d0.nparray)))
        self.assertFalse(np.any(np.isnan(d1.nparray)))

    def test_op_from_name_interpolate(self):
        op = op_from_name("interpolate")
        self.assertIsInstance(op, NMMainOpInterpolate)


# ===========================================================================
# TestNMMainOpAlign
# ===========================================================================


class TestNMMainOpAlign(unittest.TestCase):

    # --- constructor validation ---

    def test_rejects_bool_xvalues(self):
        with self.assertRaises(TypeError):
            NMMainOpAlign(xvalues=True)

    def test_rejects_string_xvalues(self):
        with self.assertRaises(TypeError):
            NMMainOpAlign(xvalues="0.1")

    def test_rejects_bool_target(self):
        with self.assertRaises(TypeError):
            NMMainOpAlign(target=True)

    def test_rejects_invalid_target_string(self):
        with self.assertRaises(ValueError):
            NMMainOpAlign(target="median")

    def test_valid_target_strings(self):
        for t in ("mean", "min", "max"):
            op = NMMainOpAlign(target=t)
            self.assertEqual(op.target, t)

    # --- helpers ---

    def _make_items(self, arrays_by_name, xstart=0.0, xdelta=0.1):
        """Build NMFolder + data_items list from {name: array} dict."""
        folder = NMFolder(name="folder0")
        data_items = []
        for name, arr in arrays_by_name.items():
            d = folder.data.new(
                name,
                nparray=np.array(arr, dtype=float),
                xscale={"start": xstart, "delta": xdelta},
            )
            data_items.append((d, None))
        return folder, data_items

    # --- scalar xvalues ---

    def test_scalar_shifts_all_arrays(self):
        # x_time=0.05 for all, target=0.0 → shift=-0.05
        folder, data_items = self._make_items(
            {"RecordA0": [1.0, 2.0], "RecordA1": [3.0, 4.0]}, xstart=0.0
        )
        op = NMMainOpAlign(xvalues=0.05, target=0.0)
        op.run_all(data_items, folder)
        for d, _ in data_items:
            self.assertAlmostEqual(d.xscale.start, -0.05)

    # --- list xvalues ---

    def test_list_each_array_gets_own_shift(self):
        folder, data_items = self._make_items(
            {"RecordA0": [1.0], "RecordA1": [1.0], "RecordA2": [1.0]}, xstart=0.0
        )
        op = NMMainOpAlign(xvalues=[0.1, 0.2, 0.3], target=0.0)
        op.run_all(data_items, folder)
        expected = [-0.1, -0.2, -0.3]
        for (d, _), exp in zip(data_items, expected):
            self.assertAlmostEqual(d.xscale.start, exp)

    def test_list_length_mismatch_raises(self):
        folder, data_items = self._make_items(
            {"RecordA0": [1.0], "RecordA1": [1.0]}
        )
        op = NMMainOpAlign(xvalues=[0.1, 0.2, 0.3])  # 3 != 2
        with self.assertRaises(IndexError):
            op.run_all(data_items, folder)

    # --- dict xvalues ---

    def test_dict_shifts_named_arrays(self):
        folder, data_items = self._make_items(
            {"RecordA0": [1.0], "RecordA1": [1.0]}, xstart=0.0
        )
        op = NMMainOpAlign(xvalues={"RecordA0": 0.1}, target=0.0)
        op.run_all(data_items, folder)
        self.assertAlmostEqual(folder.data.get("RecordA0").xscale.start, -0.1)
        self.assertAlmostEqual(folder.data.get("RecordA1").xscale.start, 0.0)  # skipped

    # --- target="mean" / "min" / "max" ---

    def test_target_mean(self):
        # xvalues=[0.1, 0.3] → mean=0.2; shifts: 0.1, -0.1
        folder, data_items = self._make_items(
            {"RecordA0": [1.0], "RecordA1": [1.0]}, xstart=0.0
        )
        op = NMMainOpAlign(xvalues=[0.1, 0.3], target="mean")
        op.run_all(data_items, folder)
        self.assertAlmostEqual(folder.data.get("RecordA0").xscale.start, 0.1)
        self.assertAlmostEqual(folder.data.get("RecordA1").xscale.start, -0.1)

    def test_target_min(self):
        # xvalues=[0.1, 0.3] → min=0.1; shifts: 0.0, -0.2
        folder, data_items = self._make_items(
            {"RecordA0": [1.0], "RecordA1": [1.0]}, xstart=0.0
        )
        op = NMMainOpAlign(xvalues=[0.1, 0.3], target="min")
        op.run_all(data_items, folder)
        self.assertAlmostEqual(folder.data.get("RecordA0").xscale.start, 0.0)
        self.assertAlmostEqual(folder.data.get("RecordA1").xscale.start, -0.2)

    def test_target_max(self):
        # xvalues=[0.1, 0.3] → max=0.3; shifts: 0.2, 0.0
        folder, data_items = self._make_items(
            {"RecordA0": [1.0], "RecordA1": [1.0]}, xstart=0.0
        )
        op = NMMainOpAlign(xvalues=[0.1, 0.3], target="max")
        op.run_all(data_items, folder)
        self.assertAlmostEqual(folder.data.get("RecordA0").xscale.start, 0.2)
        self.assertAlmostEqual(folder.data.get("RecordA1").xscale.start, 0.0)

    # --- data values and delta unchanged ---

    def test_data_values_unchanged(self):
        folder, data_items = self._make_items({"RecordA0": [1.0, 2.0, 3.0]})
        NMMainOpAlign(xvalues=0.1, target=0.0).run_all(data_items, folder)
        np.testing.assert_array_equal(
            folder.data.get("RecordA0").nparray, [1.0, 2.0, 3.0]
        )

    def test_xscale_delta_unchanged(self):
        folder, data_items = self._make_items(
            {"RecordA0": [1.0, 2.0]}, xdelta=0.1
        )
        NMMainOpAlign(xvalues=0.05, target=0.0).run_all(data_items, folder)
        self.assertAlmostEqual(data_items[0][0].xscale.delta, 0.1)

    # --- notes ---

    def test_note_contains_op_name(self):
        folder, data_items = self._make_items({"RecordA0": [1.0]})
        NMMainOpAlign(xvalues=0.1, target=0.0).run_all(data_items, folder)
        self.assertIn("NMAlign(", folder.data.get("RecordA0").notes[0]["note"])

    def test_note_contains_xshift(self):
        folder, data_items = self._make_items({"RecordA0": [1.0]})
        NMMainOpAlign(xvalues=0.1, target=0.0).run_all(data_items, folder)
        self.assertIn("xshift=", folder.data.get("RecordA0").notes[0]["note"])

    # --- registry ---

    def test_op_from_name_align(self):
        op = op_from_name("align")
        self.assertIsInstance(op, NMMainOpAlign)


# ===========================================================================
# TestNMMainOpFilter
# ===========================================================================

# Sample rate used across filter tests: 10 kHz (delta = 0.1 ms)
_FILTER_SR = 10000.0
_FILTER_N = 1000  # long enough for sosfiltfilt padding


def _make_filter_data(name="RecordA0", n=_FILTER_N, sr=_FILTER_SR):
    """NMData with a DC signal and xscale matching sample_rate."""
    delta_ms = 1000.0 / sr
    d = NMData(
        NM,
        name=name,
        nparray=np.ones(n, dtype=float),
        xscale={"start": 0.0, "delta": delta_ms, "label": "Time", "units": "ms"},
    )
    return d


class TestNMMainOpFilter(unittest.TestCase):

    # --- constructor / property validation ---

    def test_rejects_invalid_filter_type(self):
        with self.assertRaises(ValueError):
            NMMainOpFilter(filter_type="gaussian")

    def test_rejects_non_string_filter_type(self):
        with self.assertRaises(TypeError):
            NMMainOpFilter(filter_type=1)

    def test_rejects_zero_cutoff(self):
        with self.assertRaises(ValueError):
            NMMainOpFilter(cutoff=0.0)

    def test_rejects_bool_cutoff(self):
        with self.assertRaises(TypeError):
            NMMainOpFilter(cutoff=True)

    def test_rejects_order_zero(self):
        with self.assertRaises(ValueError):
            NMMainOpFilter(order=0)

    def test_rejects_bool_order(self):
        with self.assertRaises(TypeError):
            NMMainOpFilter(order=True)

    def test_rejects_invalid_btype(self):
        with self.assertRaises(ValueError):
            NMMainOpFilter(btype="band")

    def test_rejects_non_positive_q(self):
        with self.assertRaises(ValueError):
            NMMainOpFilter(q=0.0)

    def test_rejects_non_positive_sample_rate(self):
        with self.assertRaises(ValueError):
            NMMainOpFilter(sample_rate=0.0)

    def test_sample_rate_none_ok(self):
        op = NMMainOpFilter()
        self.assertIsNone(op.sample_rate)

    # --- Butterworth ---

    def test_butterworth_lowpass_preserves_dc(self):
        # DC signal (all ones) should pass through a low-pass filter unchanged
        d = _make_filter_data()
        op = NMMainOpFilter(
            filter_type="butterworth", cutoff=1000.0,
            btype="low", sample_rate=_FILTER_SR,
        )
        op.run(d)
        np.testing.assert_allclose(d.nparray, 1.0, atol=1e-6)

    def test_butterworth_lowpass_output_length(self):
        d = _make_filter_data()
        NMMainOpFilter(
            filter_type="butterworth", cutoff=1000.0,
            btype="low", sample_rate=_FILTER_SR,
        ).run(d)
        self.assertEqual(len(d.nparray), _FILTER_N)

    def test_butterworth_highpass_attenuates_dc(self):
        # High-pass should remove DC component
        d = _make_filter_data()
        NMMainOpFilter(
            filter_type="butterworth", cutoff=100.0,
            btype="high", sample_rate=_FILTER_SR,
        ).run(d)
        np.testing.assert_allclose(d.nparray[100:-100], 0.0, atol=1e-6)

    def test_butterworth_bandpass_output_length(self):
        d = _make_filter_data()
        NMMainOpFilter(
            filter_type="butterworth", cutoff=[100.0, 2000.0],
            btype="bandpass", sample_rate=_FILTER_SR,
        ).run(d)
        self.assertEqual(len(d.nparray), _FILTER_N)

    # --- Bessel ---

    def test_bessel_lowpass_preserves_dc(self):
        d = _make_filter_data()
        NMMainOpFilter(
            filter_type="bessel", cutoff=1000.0,
            btype="low", sample_rate=_FILTER_SR,
        ).run(d)
        np.testing.assert_allclose(d.nparray, 1.0, atol=1e-6)

    def test_bessel_output_length(self):
        d = _make_filter_data()
        NMMainOpFilter(
            filter_type="bessel", cutoff=1000.0,
            btype="low", sample_rate=_FILTER_SR,
        ).run(d)
        self.assertEqual(len(d.nparray), _FILTER_N)

    # --- Notch ---

    def test_notch_output_length(self):
        d = _make_filter_data()
        NMMainOpFilter(
            filter_type="notch", cutoff=60.0,
            sample_rate=_FILTER_SR,
        ).run(d)
        self.assertEqual(len(d.nparray), _FILTER_N)

    def test_notch_preserves_dc(self):
        d = _make_filter_data()
        NMMainOpFilter(
            filter_type="notch", cutoff=60.0,
            sample_rate=_FILTER_SR,
        ).run(d)
        np.testing.assert_allclose(d.nparray, 1.0, atol=1e-6)

    def test_notch_attenuates_target_frequency(self):
        # Signal = pure 60 Hz sine; after notch at 60 Hz, amplitude should drop.
        # Uses a long signal (10000 pts) because Q=30 at 60 Hz has a slow
        # transient (~1600 samples); check only the settled centre region.
        n = 10000
        t = np.arange(n) / _FILTER_SR
        y = np.sin(2 * np.pi * 60.0 * t)
        d = NMData(NM, name="RecordA0", nparray=y,
                   xscale={"start": 0.0, "delta": 1000.0 / _FILTER_SR,
                            "units": "ms"})
        NMMainOpFilter(
            filter_type="notch", cutoff=60.0, q=30.0,
            sample_rate=_FILTER_SR,
        ).run(d)
        rms = np.sqrt(np.mean(d.nparray[2000:-2000] ** 2))
        self.assertLess(rms, 0.1)  # amplitude substantially reduced

    # --- sample_rate from xscale ---

    def test_sample_rate_derived_from_xscale(self):
        # delta=0.1 ms, units="ms" → sample_rate = 1/(0.1e-3) = 10000 Hz
        d = _make_filter_data()
        op = NMMainOpFilter(
            filter_type="butterworth", cutoff=1000.0,
            btype="low",  # sample_rate=None → derived
        )
        op.run(d)
        self.assertEqual(len(d.nparray), _FILTER_N)

    # --- run skips None array ---

    def test_run_skips_none_array(self):
        d = NMData(NM, name="empty")
        NMMainOpFilter(filter_type="butterworth", cutoff=1000.0,
                       sample_rate=_FILTER_SR).run(d)  # should not raise

    # --- notes ---

    def test_note_contains_op_name(self):
        d = _make_filter_data()
        NMMainOpFilter(filter_type="butterworth", cutoff=1000.0,
                       sample_rate=_FILTER_SR).run(d)
        self.assertIn("NMFilter(", d.notes[0]["note"])

    def test_note_contains_filter_type(self):
        d = _make_filter_data()
        NMMainOpFilter(filter_type="bessel", cutoff=500.0,
                       sample_rate=_FILTER_SR).run(d)
        self.assertIn("filter_type='bessel'", d.notes[0]["note"])

    def test_note_notch_contains_q(self):
        d = _make_filter_data()
        NMMainOpFilter(filter_type="notch", cutoff=60.0,
                       q=30.0, sample_rate=_FILTER_SR).run(d)
        self.assertIn("q=30.0", d.notes[0]["note"])

    # --- registry ---

    def test_op_from_name_filter(self):
        op = op_from_name("filter")
        self.assertIsInstance(op, NMMainOpFilter)


# ===========================================================================
# TestNMMainOpPlot
# ===========================================================================

class TestNMMainOpPlot(unittest.TestCase):
    """Test NMMainOpPlot directly (no NMToolMain machinery)."""

    def setUp(self):
        self.op = NMMainOpPlot(show=False)
        self.arrays = {
            "RecordA0": [1.0, 2.0, 3.0],
            "RecordA1": [2.0, 3.0, 4.0],
            "RecordB0": [5.0, 6.0, 7.0],
        }

    def _run(self, arrays=None):
        if arrays is None:
            arrays = self.arrays
        return _op_run_all(self.op, arrays)

    # --- figure / axes ---

    def test_one_axes_per_channel(self):
        self._run()
        self.assertEqual(len(self.op.axes), 2)

    def test_lines_per_axes_match_epoch_count(self):
        self._run()
        by_title = {ax.get_title(): ax for ax in self.op.axes}
        a_ax = next(ax for t, ax in by_title.items() if t.startswith("Channel A"))
        b_ax = next(ax for t, ax in by_title.items() if t.startswith("Channel B"))
        self.assertEqual(len(a_ax.lines), 2)
        self.assertEqual(len(b_ax.lines), 1)

    def test_fig_populated_after_run(self):
        self._run()
        self.assertIsNotNone(self.op.fig)

    def test_fig_none_before_run(self):
        self.assertIsNone(NMMainOpPlot().fig)
        self.assertEqual(NMMainOpPlot().axes, [])

    # --- writes nothing to the folder ---

    def test_writes_no_output_array(self):
        folder = self._run()
        self.assertEqual(set(folder.data.keys()), set(self.arrays.keys()))

    # --- graceful with no data ---

    def test_no_data_is_graceful(self):
        folder = self._run(arrays={})
        self.assertIsNone(self.op.fig)

    # --- parameter validation ---

    def test_alpha_default(self):
        self.assertEqual(NMMainOpPlot().alpha, 0.7)

    def test_show_default_true(self):
        self.assertTrue(NMMainOpPlot().show)

    def test_alpha_rejects_non_float(self):
        with self.assertRaises(TypeError):
            NMMainOpPlot(alpha="0.5")

    def test_show_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            NMMainOpPlot(show="yes")

    def test_op_params_str(self):
        op = NMMainOpPlot(alpha=0.5, show=False)
        self.assertEqual(op._op_params_str(), "alpha=0.5, show=False")

    # --- registry ---

    def test_plot_by_name(self):
        op = op_from_name("plot")
        self.assertIsInstance(op, NMMainOpPlot)


if __name__ == "__main__":
    unittest.main()


class TestMainFunctionsInSubfolders(unittest.TestCase):
    """A function's outputs in a Main subfolder, made a data series (#553)."""

    def setUp(self):
        from pyneuromatic.core.nm_manager import NMManager
        self.nm = NMManager(quiet=True)
        self.folder = self.nm.folders.new("Demo")
        self.series = self.folder.new_dataseries("Record", n_channels=2, n_epochs=3,
                                                 n_points=4)
        for c in "AB":
            for e in range(3):
                self.series.get_data(c, "E%d" % e).nparray = np.arange(4.0) + 10 * e

    def test_all_channels_one_subfolder_one_series(self):
        tool = self.nm.main
        tool.op = NMMainOpAverage(compute_var=True)
        tool.run_selection(self.series, channel="all", epochs="all")
        sub = tool.toolfolder
        self.assertEqual(sub.name, "Main_Record_AB_All_0")
        self.assertEqual(list(sub.data.keys()),
                         ["Avg_RecordA", "Var_Avg_RecordA", "Avg_RecordB", "Var_Avg_RecordB"])
        self.assertEqual(sorted(sub.dataseries.keys()), ["Avg_Record", "Var_Avg_Record"])
        avg = sub.dataseries["Avg_Record"]
        self.assertEqual(list(avg.channels.keys()), ["A", "B"])
        self.assertIs(avg.get_data("B", "E0"), sub.data["Avg_RecordB"])
        self.assertIn("channels A, B, epochs all (n=6)", sub.notes[0]["note"])
        self.assertEqual(len(self.folder.data), 6)  # nothing added to the folder

    def test_channel_list_and_overwrite(self):
        tool = self.nm.main
        tool.op = NMMainOpConcatenate()
        tool.run_selection(self.series, channel=["B"], epochs="all")
        self.assertEqual(tool.toolfolder.name, "Main_Record_B_All_0")
        self.assertEqual(len(tool.toolfolder.data["Cat_RecordB"].nparray), 12)
        tool.overwrite = True
        tool.run_selection(self.series, channel=["B"], epochs="all")
        self.assertEqual(list(self.folder.toolfolders.keys()), ["Main_Record_B_All_0"])
        with self.assertRaises(KeyError):
            tool.run_selection(self.series, channel=["C"], epochs="all")

    def test_operations_still_change_the_arrays(self):
        tool = self.nm.main
        tool.op = NMMainOpArithmetic(factor=2.0)
        tool.run_selection(self.series, channel="A", epochs="E1")
        np.testing.assert_array_almost_equal(
            self.series.get_data("A", "E1").nparray, (np.arange(4.0) + 10) * 2)
        self.assertEqual(len(self.folder.toolfolders), 0)


class TestMainFunctionRangeAndSources(unittest.TestCase):
    """Functions use xbgn to xend; a subfolder keeps each output's sources (#553)."""

    def setUp(self):
        from pyneuromatic.core.nm_manager import NMManager
        self.nm = NMManager(quiet=True)
        self.folder = self.nm.folders.new("Demo")
        self.series = self.folder.new_dataseries("Record", n_channels=1, n_epochs=2,
                                                 n_points=10)
        for e in range(2):
            d = self.series.get_data("A", "E%d" % e)
            d.nparray = np.arange(10.0) + e
            d.xscale.delta = 0.5

    def test_x_range(self):
        """The function's own x range (#555), in its command and note."""
        tool = self.nm.main
        tool.op = NMMainOpAverage(xbgn=1.0, xend=2.5)
        self.assertEqual(tool.op._op_params_str(),
                         "ignore_nans=True, compute_stdv=False, compute_var=False, "
                         "compute_sem=False, xbgn=1.0, xend=2.5")
        tool.run_selection(self.series, channel="A", epochs="all")
        out = tool.toolfolder.data["Avg_RecordA"]
        np.testing.assert_array_almost_equal(out.nparray, [2.5, 3.5, 4.5, 5.5])
        self.assertEqual(out.xscale.start, 1.0)
        self.assertIn("xbgn=1.0, xend=2.5", tool.toolfolder.notes[0]["note"])
        # The arrays themselves don't change
        self.assertEqual(len(self.series.get_data("A", "E0").nparray), 10)

    def test_sources_kept_and_copied_by_reference(self):
        import copy
        tool = self.nm.main
        tool.op = NMMainOpAverage(compute_sem=True)
        tool.run_selection(self.series, channel="A", epochs="all")
        sub = tool.toolfolder
        sources = sub.sources["Avg_RecordA"]
        self.assertEqual([d.name for d in sources], ["RecordA0", "RecordA1"])
        self.assertIs(sources[0], self.folder.data["RecordA0"])
        self.assertIs(copy.deepcopy(sub).sources["Avg_RecordA"][0], sources[0])
        tool.overwrite = True  # the same subfolder: only this run's outputs replaced
        tool.op = NMMainOpAverage()
        tool.run_selection(self.series, channel="A", epochs="all")
        self.assertIs(tool.toolfolder, sub)
        self.assertEqual(sorted(sub.sources), ["Avg_RecordA", "SEM_Avg_RecordA"])

    def test_ignore_nans_from_the_config(self):
        self.assertTrue(self.nm.main.ignore_nans)
        self.assertTrue(self.nm.main.config.ignore_nans)


class TestMainOverwriteSharesTheSubfolder(unittest.TestCase):
    """Overwrite: functions on one selection share ..._0, each replacing only
    its own outputs; off, a new subfolder each run (#553)."""

    def test_functions_share_and_replace_their_own(self):
        from pyneuromatic.core.nm_manager import NMManager
        nm = NMManager(quiet=True)
        folder = nm.folders.new("Demo")
        series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=3)
        for e in range(2):
            series.get_data("A", "E%d" % e).nparray = np.arange(3.0) + e
        tool = nm.main
        tool.op = NMMainOpAverage()
        tool.run_selection(series, channel="A", epochs="all")
        tool.run_selection(series, channel="A", epochs="all")
        self.assertEqual(list(folder.toolfolders.keys()),
                         ["Main_Record_A_All_0", "Main_Record_A_All_1"])
        tool.overwrite = True
        tool.op = NMMainOpMax()
        tool.run_selection(series, channel="A", epochs="all")
        sub = folder.toolfolders["Main_Record_A_All_0"]
        self.assertIs(tool.toolfolder, sub)
        self.assertEqual(list(sub.data.keys()), ["Avg_RecordA", "Max_RecordA"])
        self.assertEqual(sorted(sub.dataseries.keys()), ["Avg_Record", "Max_Record"])
        series.get_data("A", "E1").nparray = np.arange(3.0) + 10
        tool.op = NMMainOpAverage()
        tool.run_selection(series, channel="A", epochs="all")
        np.testing.assert_array_almost_equal(sub.data["Avg_RecordA"].nparray,
                                             [5.0, 6.0, 7.0])  # replaced
        np.testing.assert_array_almost_equal(sub.data["Max_RecordA"].nparray,
                                             [1.0, 2.0, 3.0])  # kept
        self.assertEqual(len(folder.toolfolders), 2)



class TestMainOmit(unittest.TestCase):
    """Omit: a function leaves out the epoch just added (#553)."""

    def setUp(self):
        from pyneuromatic.core.nm_manager import NMManager
        self.nm = NMManager(quiet=True)
        folder = self.nm.folders.new("Demo")
        self.series = folder.new_dataseries("Record", n_channels=1, n_epochs=3, n_points=2)
        for e in range(3):
            self.series.get_data("A", "E%d" % e).nparray = np.array([1.0, 2.0]) * 10 ** e
        tool = self.nm.main
        omitted = []

        def run_and_omit_e1():
            ran = NMToolMain.run(tool)
            if tool.epoch is not None and tool.epoch.name == "E1":
                omitted.append(tool.omit_last())
            return ran
        tool.run = run_and_omit_e1
        self.omitted = omitted

    def test_average_without_the_omitted_epoch(self):
        tool = self.nm.main
        tool.op = NMMainOpAverage()
        self.assertTrue(tool.can_omit)
        tool.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(self.omitted, ["E1"])
        sub = tool.toolfolder
        np.testing.assert_array_almost_equal(sub.data["Avg_RecordA"].nparray,
                                             [50.5, 101.0])  # E0 and E2
        self.assertEqual([d.name for d in sub.sources["Avg_RecordA"]],
                         ["RecordA0", "RecordA2"])
        self.assertIn("(n=2)", sub.notes[0]["note"])

    def test_operations_cannot_omit(self):
        tool = self.nm.main
        tool.op = NMMainOpArithmetic(factor=2.0)
        self.assertFalse(tool.can_omit)


class TestFunctionParams(unittest.TestCase):
    """Each function describes its parameters (#555)."""

    def test_descriptions(self):
        from pyneuromatic.core.nm_params import XRANGE
        for op in (NMMainOpAverage, NMMainOpSum, NMMainOpSumSqr, NMMainOpMin,
                   NMMainOpMax, NMMainOpConcatenate):
            self.assertEqual(op.PARAMS[0].kind, XRANGE)
            self.assertEqual(op.PARAMS[0].names, ("xbgn", "xend"))
        self.assertEqual([p.name for p in NMMainOpAverage.PARAMS],
                         ["x", "compute_stdv", "compute_var", "compute_sem"])

    def test_x_range_checked(self):
        with self.assertRaises(ValueError):
            NMMainOpSum(xbgn=2.0, xend=1.0)
        with self.assertRaises(ValueError):
            NMMainOpMax(xbgn=float("nan"))
        op = NMMainOpConcatenate(xbgn=0.0)
        self.assertEqual((op.xbgn, op.xend), (0.0, float("inf")))
        self.assertIn("xbgn=0.0, xend=inf", op._op_params_str())
        self.assertNotIn("xbgn", NMMainOpMin()._op_params_str())  # all: not written



class TestMainOperations(unittest.TestCase):
    """Operations change the arrays themselves; never a locked series' (#557)."""

    def setUp(self):
        from pyneuromatic.core.nm_manager import NMManager
        self.nm = NMManager(quiet=True)
        self.folder = self.nm.folders.new("Demo")
        self.series = self.folder.new_dataseries("Record", n_channels=1, n_epochs=2,
                                                 n_points=4)
        for e in range(2):
            self.series.get_data("A", "E%d" % e).nparray = np.arange(4.0) + 10 * e

    def test_locked_series_refused_nothing_changed(self):
        tool = self.nm.main
        self.series.locked = True
        tool.op = NMMainOpArithmetic(factor=2.0)
        with self.assertRaisesRegex(RuntimeError, "Record is locked: unlock it, or copy it"):
            tool.run_selection(self.series, channel="A", epochs="all")
        np.testing.assert_array_equal(self.series.get_data("A", "E1").nparray,
                                      np.arange(4.0) + 10)
        # Its arrays as Data too
        with self.assertRaisesRegex(RuntimeError, "Record is locked"):
            tool.run_selection(self.folder, data="RecordA0")
        # A function makes new arrays: allowed
        tool.op = NMMainOpAverage()
        tool.run_selection(self.series, channel="A", epochs="all")

    def test_baseline_changes_the_arrays(self):
        tool = self.nm.main
        tool.op = NMMainOpBaseline(xbgn=0.0, xend=1.0)
        tool.run_selection(self.series, channel="A", epochs="all")
        np.testing.assert_array_almost_equal(self.series.get_data("A", "E1").nparray,
                                             [-0.5, 0.5, 1.5, 2.5])
        self.assertIsNone(tool.toolfolder)  # no subfolder: the arrays changed

    def test_descriptions(self):
        from pyneuromatic.core.nm_params import keywords
        self.assertEqual([p.name for p in NMMainOpBaseline.PARAMS], ["window", "mode"])
        kwargs = keywords(NMMainOpFilter.PARAMS, {
            "filter_type": "butterworth", "btype": "bandpass", "cutoff": 10,
            "cutoff_high": 200, "order": 2, "q": 30})
        self.assertEqual(NMMainOpFilter.form_keywords(kwargs)["cutoff"], [10.0, 200.0])
        self.assertIsNone(keywords(NMMainOpRescale.PARAMS,
                                   {"to_units": "nA", "from_units": ""})["from_units"])
        for op in (NMMainOpAverage, NMMainOpSum):
            self.assertFalse(op.CHANGES_DATA)
        self.assertTrue(NMMainOpSmooth.CHANGES_DATA)

    def test_subfolder_names_dont_double_underscores(self):
        """A data series named SPK_ (Spike's): Main_SPK_A_All_0, not
        Main_SPK__A_All_0; as Stats' and Spike's (subfolder_name)."""
        from pyneuromatic.tools.nm_tool import subfolder_name
        self.assertEqual(subfolder_name(["Stats", "SPK_", "A", "All"]), "Stats_SPK_A_All")
        self.assertEqual(subfolder_name(["Main", "_X__", "", "S1"]), "Main_X_S1")
        spk = self.folder.new_dataseries("SPK_", n_channels=1, n_epochs=2, n_points=4)
        tool = self.nm.main
        tool.op = NMMainOpAverage()
        tool.run_selection(spk, channel="A", epochs="all")
        self.assertEqual(tool.toolfolder.name, "Main_SPK_A_All_0")

    def test_ops_that_need_all_arrays_run_from_nm_main(self):
        """Align's one value per array and Interpolate's common x axis need
        every array first: nm.main gives them (#561)."""
        from pyneuromatic.tools.nm_main_op import (
            NMMainOpAlign, NMMainOpInterpolate, find_array, array_names)
        tool = self.nm.main
        tool.op = NMMainOpAlign(xvalues=[1.0, 2.0])
        tool.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual([self.series.get_data("A", "E%d" % e).xscale.start
                          for e in range(2)], [-1.0, -2.0])
        tool.op = NMMainOpInterpolate()
        tool.run_selection(self.series, channel="A", epochs="all")
        a0 = self.series.get_data("A", "E0")
        self.assertEqual((a0.xscale.start, a0.nparray.size), (-1.0, 3))
        self.assertIsNone(find_array(self.folder, "Main_x/none"))
        self.assertIn("RecordA0", array_names(self.folder))

    def test_histogram_and_inequality_in_a_main_subfolder(self):
        """nm.main writes them in a Main subfolder, a data series per kind
        (#563); prefixed MN_ only if asked."""
        from pyneuromatic.tools.nm_main_op import NMMainOpHistogram, NMMainOpInequality
        tool = self.nm.main
        self.assertFalse(tool.prefix_outputs)  # off by default
        tool.op = NMMainOpInequality(op=">", a=11.0)
        tool.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(tool.outputs, ["IQ_RecordA0", "IQ_RecordA1"])
        self.assertIn("IQ_Record", tool.toolfolder.dataseries)
        self.assertNotIn("IQ_RecordA0", self.folder.data)  # not in the data's folder
        tool.prefix_outputs = True
        tool.op = NMMainOpHistogram(combine="all", bins=2)
        tool.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(tool.outputs, ["MN_H_RecordA"])
        self.assertEqual(tool.toolfolder.data["MN_H_RecordA"].nparray.sum(), 8)
        tool.prefix_outputs = False

    def test_set_x_start_and_x_array_refusals(self):
        """Set X Start (#561); it and Rescale X refuse an x array before
        changing any array, through nm.main too."""
        from pyneuromatic.tools.nm_main_op import NMMainOpRescaleX, NMMainOpSetXStart
        tool = self.nm.main
        tool.op = "set_xstart"  # by name
        tool.op = NMMainOpSetXStart(value=2.5, mode="shift")
        tool.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(self.series.get_data("A", "E1").xscale.start, 2.5)
        with self.assertRaises(ValueError):
            NMMainOpSetXStart(mode="move")
        self.series.get_data("A", "E1").xarray = np.arange(4.0)
        for op in (NMMainOpSetXStart(value=0.0), NMMainOpRescaleX(to_units="s")):
            tool.op = op
            with self.assertRaisesRegex(ValueError, "RecordA1 has an x array"):
                tool.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(self.series.get_data("A", "E0").xscale.start, 2.5)  # unchanged

    def test_interpolate_uses_an_x_array(self):
        """Its x values are the x array's; then evenly spaced, no x array."""
        from pyneuromatic.tools.nm_main_op import NMMainOpInterpolate
        a0 = self.series.get_data("A", "E0")
        a0.xarray = np.array([0.0, 1.0, 3.0, 4.0])
        a0.nparray = np.array([0.0, 1.0, 3.0, 4.0])
        NMMainOpInterpolate().run_all([(a0, "A")], self.folder)
        np.testing.assert_array_almost_equal(a0.nparray, [0, 1, 2, 3, 4])
        self.assertIsNone(a0.xarray)
        self.assertEqual((a0.xscale.start, a0.xscale.delta), (0.0, 1.0))

    def test_points_operations_and_unfit_x_arrays(self):
        """Delete Points shortens the arrays (#559); an x array that no longer
        fits is found."""
        from pyneuromatic.tools.nm_main_op import (
            NMMainOpDeleteNaNs, NMMainOpDeletePoints)
        tool = self.nm.main
        xs = self.folder.data.new("Xs", nparray=np.array([0.0, 1.0, 4.0, 9.0]))
        a0 = self.series.get_data("A", "E0")
        a0.set_xarray_from(xs)
        targets = [{"data": a0}, {"data": self.series.get_data("A", "E1")}]
        self.assertEqual(tool.unfit_xarrays(targets), [])
        tool.op = NMMainOpDeletePoints(index=1, n_points=2)
        tool.run_selection(self.series, channel="A", epochs="all")
        np.testing.assert_array_equal(a0.nparray, [0.0, 3.0])
        self.assertEqual(tool.unfit_xarrays(targets), [a0])
        a0.xarray = np.array([0.0, 1.0, 2.0])  # set directly: the wrong length too
        self.assertEqual(tool.unfit_xarrays(targets), [a0])
        self.assertTrue(NMMainOpDeletePoints.CHANGES_DATA)
        from pyneuromatic.tools.nm_main_op import NMMainOpInsertPoints
        a1 = self.series.get_data("A", "E1")
        NMMainOpInsertPoints(index=9, n_points=1, fill=-1.0).run(a1)  # past the end
        np.testing.assert_array_equal(a1.nparray, [10.0, 13.0, -1.0])
        NMMainOpDeletePoints(index=1, n_points=9).run(a0)  # past its end: to it
        np.testing.assert_array_equal(a0.nparray, [0.0])
        with self.assertRaisesRegex(ValueError, "Choose Delete NaNs, Delete ±inf"):
            NMMainOpDeleteNaNs.form_keywords({"delete_nans": False, "delete_infs": False})
