#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for nm_tool_fit: NMToolFit.

Part of pyNeuroMatic, a Python implementation of NeuroMatic for analyzing,
acquiring and simulating electrophysiology data.
"""
import math
import unittest

from unittest.mock import patch

import numpy as np

import pyneuromatic.core.nm_history as nmh
from pyneuromatic.tools.nm_tool_fit import (
    NMToolFit, NMToolFitConfig, curve_arrays, curve_of, curve_prefixes, made_by_fit)
from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.core.nm_manager import NMManager, HIERARCHY_SELECT_KEYS

NM = NMManager(quiet=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_N = 200
_XSTART = 0.0
_XDELTA = 0.5   # 0.5 ms steps → 100 ms total


def _make_linear_data(slope, intercept, n=_N, xstart=_XSTART, xdelta=_XDELTA, name="recordA0"):
    x = xstart + np.arange(n) * xdelta
    y = slope * x + intercept
    return NMData(NM, name=name, nparray=y,
                  xscale={"start": xstart, "delta": xdelta})


def _make_poly_data(coeffs, n=_N, xstart=_XSTART, xdelta=_XDELTA, name="recordA0"):
    """coeffs in ascending order: [C0, C1, ..., Cn]."""
    x = xstart + np.arange(n) * xdelta
    y = sum(c * x**k for k, c in enumerate(coeffs))
    return NMData(NM, name=name, nparray=y,
                  xscale={"start": xstart, "delta": xdelta})


def _make_exp_data(A, B, C, n=_N, xstart=_XSTART, xdelta=_XDELTA, name="recordA0"):
    x = xstart + np.arange(n) * xdelta
    y = A * np.exp(-x / B) + C
    return NMData(NM, name=name, nparray=y,
                  xscale={"start": xstart, "delta": xdelta})


def _make_gauss_data(A, mu, sigma_g, C, n=_N, xstart=_XSTART, xdelta=_XDELTA, name="recordA0"):
    x = xstart + np.arange(n) * xdelta
    y = A * np.exp(-0.5 * ((x - mu) / sigma_g) ** 2) + C
    return NMData(NM, name=name, nparray=y,
                  xscale={"start": xstart, "delta": xdelta})


def _make_exp2_data(A1, Tau1, A2, Tau2, C, n=_N, xstart=_XSTART, xdelta=_XDELTA, name="recordA0"):
    x = xstart + np.arange(n) * xdelta
    y = A1 * np.exp(-x / Tau1) + A2 * np.exp(-x / Tau2) + C
    return NMData(NM, name=name, nparray=y,
                  xscale={"start": xstart, "delta": xdelta})


def _make_boltzmann_data(A, X50, k, C, n=_N, xstart=_XSTART, xdelta=_XDELTA, name="recordA0"):
    x = xstart + np.arange(n) * xdelta
    y = A / (1.0 + np.exp(-(x - X50) / k)) + C
    return NMData(NM, name=name, nparray=y,
                  xscale={"start": xstart, "delta": xdelta})


def _make_targets(data_list, folder=None):
    if folder is None:
        folder = NMFolder(NM, name="TestFolder")
    return [
        {k: None for k in HIERARCHY_SELECT_KEYS} | {"folder": folder, "data": d}
        for d in data_list
    ], folder


def _run(tool, data_list, folder=None):
    targets, folder = _make_targets(data_list, folder=folder)
    tool.run_all(targets)
    return folder


# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------

class TestNMToolFitDefaults(unittest.TestCase):

    def setUp(self):
        self.tool = NMToolFit()

    def test_func_name_default(self):
        self.assertEqual(self.tool.func_name, "line")

    def test_no_degree_property(self):
        self.assertFalse(hasattr(self.tool, "degree"))

    def test_p0_default(self):
        self.assertIsNone(self.tool.p0)

    def test_maxfev_default(self):
        self.assertEqual(self.tool.maxfev, 1000)

    def test_sigma_default(self):
        self.assertIsNone(self.tool.sigma)

    def test_ignore_nans_default(self):
        self.assertTrue(self.tool.ignore_nans)

    def test_overwrite_default(self):
        self.assertFalse(self.tool.overwrite)  # as Main, Stats and Spike (#570)

    def test_results_to_history_default(self):
        self.assertFalse(self.tool.results_to_history)

    def test_results_to_cache_default(self):
        self.assertTrue(self.tool.results_to_cache)

    def test_results_to_numpy_default(self):
        self.assertTrue(self.tool.results_to_numpy)

    def test_results_errors_default(self):
        self.assertTrue(self.tool.results_errors)  # on (#571)

    def test_results_residuals_default(self):
        self.assertFalse(self.tool.results_residuals)

    def test_x_origin_default(self):
        self.assertEqual(self.tool.x_origin, 0.0)

    def test_param_names_default(self):
        self.assertIsNone(self.tool.param_names)

    def test_results_fit_array_default(self):
        self.assertTrue(self.tool.results_fit_array)  # on (#571)

    def test_results_fit_npts_default(self):
        self.assertEqual(self.tool.results_fit_npts, 1000)  # #648 (was 0: the data's)


# ---------------------------------------------------------------------------
# Property validation
# ---------------------------------------------------------------------------

class TestNMToolFitProperties(unittest.TestCase):

    def setUp(self):
        self.tool = NMToolFit()

    def test_func_name_valid(self):
        for fn in ("line", "poly2", "poly3", "poly9", "exp", "gauss"):
            self.tool.func_name = fn
            self.assertEqual(self.tool.func_name, fn)

    def test_func_name_invalid_poly1_raises(self):
        with self.assertRaises(ValueError):
            self.tool.func_name = "poly1"

    def test_func_name_invalid_raises(self):
        with self.assertRaises(ValueError):
            self.tool.func_name = "quadratic"

    def test_func_name_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.func_name = 3

    def test_p0_dict_accepted(self):
        self.tool.p0 = {"A": 1.0, "Tau": 5.0}
        self.assertEqual(self.tool.p0, {"A": 1.0, "Tau": 5.0})

    def test_p0_none_accepted(self):
        self.tool.p0 = {"A": 1.0}
        self.tool.p0 = None
        self.assertIsNone(self.tool.p0)

    def test_p0_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.p0 = [1.0, 2.0]

    def test_sigma_array_accepted(self):
        arr = np.ones(10)
        self.tool.sigma = arr
        np.testing.assert_array_equal(self.tool.sigma, arr)

    def test_sigma_none_accepted(self):
        self.tool.sigma = np.ones(5)
        self.tool.sigma = None
        self.assertIsNone(self.tool.sigma)

    def test_sigma_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.sigma = [1.0, 2.0]

    def test_maxfev_valid(self):
        self.tool.maxfev = 500
        self.assertEqual(self.tool.maxfev, 500)

    def test_maxfev_zero_raises(self):
        with self.assertRaises(ValueError):
            self.tool.maxfev = 0

    def test_maxfev_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.maxfev = 1000.0

    def test_maxfev_bool_rejected(self):
        with self.assertRaises(TypeError):
            self.tool.maxfev = True

    def test_results_errors_valid(self):
        self.tool.results_errors = True
        self.assertTrue(self.tool.results_errors)
        self.tool.results_errors = False
        self.assertFalse(self.tool.results_errors)

    def test_results_errors_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.results_errors = 1

    def test_results_residuals_valid(self):
        self.tool.results_residuals = True
        self.assertTrue(self.tool.results_residuals)
        self.tool.results_residuals = False
        self.assertFalse(self.tool.results_residuals)

    def test_results_residuals_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.results_residuals = "yes"

    def test_results_fit_array_valid(self):
        self.tool.results_fit_array = True
        self.assertTrue(self.tool.results_fit_array)

    def test_results_fit_array_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.results_fit_array = 1

    def test_results_fit_npts_valid(self):
        self.tool.results_fit_npts = 500
        self.assertEqual(self.tool.results_fit_npts, 500)
        self.tool.results_fit_npts = 0
        self.assertEqual(self.tool.results_fit_npts, 0)

    def test_results_fit_npts_negative_raises(self):
        with self.assertRaises(ValueError):
            self.tool.results_fit_npts = -1

    def test_results_fit_npts_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.results_fit_npts = 100.0

    def test_results_fit_npts_bool_rejected(self):
        with self.assertRaises(TypeError):
            self.tool.results_fit_npts = True

    def test_x_origin_valid(self):
        self.tool.x_origin = 10.5
        self.assertAlmostEqual(self.tool.x_origin, 10.5)

    def test_x_origin_nan_raises(self):
        with self.assertRaises(ValueError):
            self.tool.x_origin = float("nan")

    def test_x_origin_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.x_origin = "t0"

    def test_param_names_dict_accepted(self):
        self.tool.param_names = {"A": "amplitude", "Tau": "decay"}
        self.assertEqual(self.tool.param_names, {"A": "amplitude", "Tau": "decay"})

    def test_param_names_none_accepted(self):
        self.tool.param_names = {"A": "amp"}
        self.tool.param_names = None
        self.assertIsNone(self.tool.param_names)

    def test_param_names_type_error(self):
        with self.assertRaises(TypeError):
            self.tool.param_names = ["A", "B"]


# ---------------------------------------------------------------------------
# Line fitting
# ---------------------------------------------------------------------------

class TestNMToolFitLine(unittest.TestCase):

    def setUp(self):
        self.tool = NMToolFit()
        self.tool.func_name = "line"

    def test_line_slope_intercept(self):
        slope, intercept = 2.5, -3.0
        data = _make_linear_data(slope, intercept)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIsNotNone(tf)
        m = tf.data.get("FT_M")
        b = tf.data.get("FT_B")
        self.assertIsNotNone(m)
        self.assertIsNotNone(b)
        self.assertAlmostEqual(float(m.nparray[0]), slope, places=5)
        self.assertAlmostEqual(float(b.nparray[0]), intercept, places=5)

    def test_line_r2_near_one(self):
        data = _make_linear_data(1.0, 0.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        r2 = tf.data.get("FT_R2")
        self.assertAlmostEqual(float(r2.nparray[0]), 1.0, places=6)

    def test_line_output_arrays_exist(self):
        data = _make_linear_data(1.0, 0.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        for name in ("FT_M", "FT_B", "FT_R2", "FT_ChiSqr"):
            self.assertIn(name, tf.data, msg="missing %s" % name)


# ---------------------------------------------------------------------------
# Polynomial fitting
# ---------------------------------------------------------------------------

class TestNMToolFitPoly(unittest.TestCase):

    def setUp(self):
        self.tool = NMToolFit()
        self.tool.func_name = "poly2"

    def test_poly_coefficients(self):
        coeffs = [1.0, -0.5, 0.02]  # C0 + C1*x + C2*x^2
        data = _make_poly_data(coeffs)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Poly2_Data_0")
        self.assertIsNotNone(tf)
        for k, expected in enumerate(coeffs):
            arr = tf.data.get("FT_C%d" % k)
            self.assertIsNotNone(arr, msg="FT_C%d missing" % k)
            self.assertAlmostEqual(float(arr.nparray[0]), expected, places=4)

    def test_poly_r2_near_one(self):
        data = _make_poly_data([1.0, 2.0, 0.5])
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Poly2_Data_0")
        r2 = tf.data.get("FT_R2")
        self.assertAlmostEqual(float(r2.nparray[0]), 1.0, places=6)

    def test_poly_output_arrays_exist(self):
        data = _make_poly_data([1.0, 0.0, 0.0])
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Poly2_Data_0")
        for name in ("FT_C0", "FT_C1", "FT_C2", "FT_R2", "FT_ChiSqr"):
            self.assertIn(name, tf.data, msg="missing %s" % name)

    def test_poly3_has_four_coefficients(self):
        self.tool.func_name = "poly3"
        coeffs = [1.0, -0.5, 0.02, -0.001]
        data = _make_poly_data(coeffs)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Poly3_Data_0")
        for k in range(4):
            self.assertIn("FT_C%d" % k, tf.data)


# ---------------------------------------------------------------------------
# Exponential fitting
# ---------------------------------------------------------------------------

class TestNMToolFitExp(unittest.TestCase):

    def setUp(self):
        self.tool = NMToolFit()
        self.tool.func_name = "exp"

    def test_exp_parameters(self):
        A, B, C = 50.0, 20.0, 5.0
        data = _make_exp_data(A, B, C)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        self.assertIsNotNone(tf)
        self.assertAlmostEqual(float(tf.data["FT_A"].nparray[0]), A, delta=0.5)
        self.assertAlmostEqual(float(tf.data["FT_Tau"].nparray[0]), B, delta=0.5)
        self.assertAlmostEqual(float(tf.data["FT_Y0"].nparray[0]), C, delta=0.5)

    def test_exp_r2_near_one(self):
        data = _make_exp_data(50.0, 20.0, 5.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        r2 = tf.data.get("FT_R2")
        self.assertGreater(float(r2.nparray[0]), 0.999)

    def test_exp_converged(self):
        data = _make_exp_data(50.0, 20.0, 5.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        self.assertEqual(float(tf.data["FT_Converged"].nparray[0]), 1.0)

    def test_exp_output_arrays_exist(self):
        data = _make_exp_data(50.0, 20.0, 5.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        for name in ("FT_A", "FT_Tau", "FT_X0", "FT_Y0", "FT_R2", "FT_ChiSqr", "FT_Converged"):
            self.assertIn(name, tf.data, msg="missing %s" % name)


# ---------------------------------------------------------------------------
# Gaussian fitting
# ---------------------------------------------------------------------------

class TestNMToolFitGauss(unittest.TestCase):

    def setUp(self):
        self.tool = NMToolFit()
        self.tool.func_name = "gauss"

    def test_gauss_parameters(self):
        A, mu, sigma_g, C = 100.0, 50.0, 10.0, 2.0
        data = _make_gauss_data(A, mu, sigma_g, C)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        self.assertIsNotNone(tf)
        self.assertAlmostEqual(float(tf.data["FT_A"].nparray[0]),     A,       delta=1.0)
        self.assertAlmostEqual(float(tf.data["FT_Mu"].nparray[0]),    mu,      delta=0.5)
        self.assertAlmostEqual(float(tf.data["FT_Sigma"].nparray[0]), sigma_g, delta=0.5)
        self.assertAlmostEqual(float(tf.data["FT_Y0"].nparray[0]),     C,       delta=0.5)

    def test_gauss_r2_near_one(self):
        data = _make_gauss_data(100.0, 50.0, 10.0, 0.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        self.assertGreater(float(tf.data["FT_R2"].nparray[0]), 0.999)

    def test_gauss_converged(self):
        data = _make_gauss_data(100.0, 50.0, 10.0, 0.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        self.assertEqual(float(tf.data["FT_Converged"].nparray[0]), 1.0)

    def test_gauss_output_arrays_exist(self):
        data = _make_gauss_data(100.0, 50.0, 10.0, 0.0)
        folder = _run(self.tool, [data])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        for name in ("FT_A", "FT_Mu", "FT_Sigma", "FT_Y0", "FT_R2", "FT_ChiSqr", "FT_Converged"):
            self.assertIn(name, tf.data, msg="missing %s" % name)


# ---------------------------------------------------------------------------
# p0 override
# ---------------------------------------------------------------------------

class TestNMToolFitP0Override(unittest.TestCase):

    def test_exp_p0_override_converges(self):
        A, B, C = 50.0, 20.0, 5.0
        data = _make_exp_data(A, B, C)
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.p0 = {"A": 45.0, "Tau": 18.0, "Y0": 4.0}
        folder = _run(tool, [data])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        self.assertEqual(float(tf.data["FT_Converged"].nparray[0]), 1.0)
        self.assertAlmostEqual(float(tf.data["FT_A"].nparray[0]), A, delta=0.5)

    def test_gauss_p0_override_converges(self):
        A, mu, sigma_g, C = 100.0, 50.0, 10.0, 2.0
        data = _make_gauss_data(A, mu, sigma_g, C)
        tool = NMToolFit()
        tool.func_name = "gauss"
        tool.p0 = {"A": 95.0, "Mu": 48.0, "Sigma": 9.0, "Y0": 1.0}
        folder = _run(tool, [data])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        self.assertEqual(float(tf.data["FT_Converged"].nparray[0]), 1.0)
        self.assertAlmostEqual(float(tf.data["FT_Mu"].nparray[0]), mu, delta=0.5)


# ---------------------------------------------------------------------------
# xbgn/xend range restriction
# ---------------------------------------------------------------------------

class TestNMToolFitXRange(unittest.TestCase):

    def test_x_range_restricts_fit(self):
        # Two-segment data: steep slope in [0,50], flat in (50,100]
        n = 200
        xdelta = 0.5
        x = np.arange(n) * xdelta
        y = np.where(x <= 50, 2.0 * x + 1.0, 101.0)
        data = NMData(NM, name="recordA0", nparray=y,
                      xscale={"start": 0.0, "delta": xdelta})
        tool = NMToolFit()
        tool.func_name = "line"
        tool.xbgn = 0.0
        tool.xend = 50.0
        folder = _run(tool, [data])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertAlmostEqual(float(tf.data["FT_M"].nparray[0]), 2.0, delta=0.01)


# ---------------------------------------------------------------------------
# Output array structure
# ---------------------------------------------------------------------------

class TestNMToolFitOutputArrays(unittest.TestCase):

    def test_toolfolder_name_line(self):
        tool = NMToolFit()
        tool.func_name = "line"
        folder = _run(tool, [_make_linear_data(1.0, 0.0)])
        self.assertIn("Fit_Line_Data_0", folder.toolfolders)

    def test_toolfolder_name_poly(self):
        tool = NMToolFit()
        tool.func_name = "poly2"
        folder = _run(tool, [_make_poly_data([1.0, 0.0, 0.0])])
        self.assertIn("Fit_Poly2_Data_0", folder.toolfolders)

    def test_toolfolder_name_exp(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        folder = _run(tool, [_make_exp_data(50.0, 20.0, 0.0)])
        self.assertIn("Fit_Exp_Data_0", folder.toolfolders)

    def test_toolfolder_name_gauss(self):
        tool = NMToolFit()
        tool.func_name = "gauss"
        folder = _run(tool, [_make_gauss_data(100.0, 50.0, 10.0, 0.0)])
        self.assertIn("Fit_Gauss_Data_0", folder.toolfolders)

    def test_data_names_array_written(self):
        tool = NMToolFit()
        tool.func_name = "line"
        folder = _run(tool, [_make_linear_data(1.0, 0.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertNotIn("FT_epoch_names", tf.data)  # FT_data_names now (#570)
        names = tf.data.get("FT_data_names")
        self.assertIsNotNone(names)
        self.assertEqual(str(names.nparray[0]).rsplit(".", 1)[-1], "recordA0")
        self.assertNotIn("FT_epoch_num", tf.data)  # not a data series

    def test_output_array_notes_contain_func_name(self):
        tool = NMToolFit()
        tool.func_name = "line"
        folder = _run(tool, [_make_linear_data(1.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = tf.data.get("FT_M")
        notes_text = " ".join(str(n) for n in d.notes)
        self.assertIn("line", notes_text)

    def test_output_xscale_units_epoch(self):
        tool = NMToolFit()
        tool.func_name = "line"
        folder = _run(tool, [_make_linear_data(1.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = tf.data.get("FT_M")
        self.assertEqual(d.xscale.units, "epoch")


# ---------------------------------------------------------------------------
# Multi-epoch
# ---------------------------------------------------------------------------

class TestNMToolFitMultiEpoch(unittest.TestCase):

    def test_multi_epoch_array_length(self):
        tool = NMToolFit()
        tool.func_name = "line"
        d0 = _make_linear_data(1.0, 0.0, name="recordA0")
        d1 = _make_linear_data(2.0, 5.0, name="recordA1")
        folder = _run(tool, [d0, d1])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        m = tf.data.get("FT_M")
        self.assertEqual(len(m.nparray), 2)
        self.assertAlmostEqual(float(m.nparray[0]), 1.0, places=5)
        self.assertAlmostEqual(float(m.nparray[1]), 2.0, places=5)

    def test_multi_epoch_b_values(self):
        tool = NMToolFit()
        tool.func_name = "line"
        d0 = _make_linear_data(0.0, 3.0, name="recordA0")
        d1 = _make_linear_data(0.0, 7.0, name="recordA1")
        folder = _run(tool, [d0, d1])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        b = tf.data.get("FT_B")
        self.assertAlmostEqual(float(b.nparray[0]), 3.0, places=5)
        self.assertAlmostEqual(float(b.nparray[1]), 7.0, places=5)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestNMToolFitConfig(unittest.TestCase):

    def test_defaults(self):
        cfg = NMToolFitConfig()
        self.assertEqual(cfg.func_name, "line")
        self.assertEqual(cfg.xbgn, -math.inf)
        self.assertEqual(cfg.xend, math.inf)
        self.assertEqual(cfg.maxfev, 1000)

    def test_degree_not_in_config(self):
        cfg = NMToolFitConfig()
        with self.assertRaises(AttributeError):
            cfg.degree = 3

    def test_invalid_func_name_raises(self):
        cfg = NMToolFitConfig()
        with self.assertRaises(ValueError):
            cfg.func_name = "cubic"

    def test_maxfev_too_small_raises(self):
        cfg = NMToolFitConfig()
        with self.assertRaises(ValueError):
            cfg.maxfev = 0

    def test_to_dict_round_trip(self):
        cfg = NMToolFitConfig()
        cfg.func_name = "exp"
        cfg.maxfev = 500
        d = cfg.to_dict()
        cfg2 = NMToolFitConfig.from_dict(d)
        self.assertEqual(cfg2.func_name, "exp")
        self.assertEqual(cfg2.maxfev, 500)

    def test_toml_type(self):
        self.assertEqual(NMToolFitConfig._TOML_TYPE, "fit_config")


# ---------------------------------------------------------------------------
# Overwrite flag
# ---------------------------------------------------------------------------

class TestNMToolFitOverwrite(unittest.TestCase):

    def test_overwrite_true_reuses_folder(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.overwrite = True
        folder = NMFolder(NM, name="TestFolder")
        data = _make_linear_data(1.0, 0.0)
        targets, _ = _make_targets([data], folder=folder)
        tool.run_all(targets)
        tool.run_all(targets)
        # With overwrite=True the toolfolder name ends in _0 both times
        self.assertIn("Fit_Line_Data_0", folder.toolfolders)

    def test_overwrite_false_creates_new_folder(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.overwrite = False
        folder = NMFolder(NM, name="TestFolder")
        data = _make_linear_data(1.0, 0.0)
        targets, _ = _make_targets([data], folder=folder)
        tool.run_all(targets)
        tool.run_all(targets)
        self.assertIn("Fit_Line_Data_0", folder.toolfolders)
        self.assertIn("Fit_Line_Data_1", folder.toolfolders)


# ---------------------------------------------------------------------------
# results_to_cache
# ---------------------------------------------------------------------------

class TestNMToolFitResultsToCache(unittest.TestCase):

    def test_cache_contains_slope(self):
        tool = NMToolFit()
        tool.func_name = "line"
        folder = NMFolder(NM, name="TestFolder")
        data = _make_linear_data(3.0, 1.0, name="recordA0")
        targets, _ = _make_targets([data], folder=folder)
        tool.run_all(targets)
        self.assertIn("fit", folder.toolresults)
        # toolresults["fit"] is a list of entries; most recent is last
        cached = folder.toolresults["fit"][-1]["results"]
        self.assertIn("recordA0", cached)
        self.assertAlmostEqual(cached["recordA0"]["slope"], 3.0, places=5)


# ---------------------------------------------------------------------------
# results_errors
# ---------------------------------------------------------------------------

class TestNMToolFitResultsErrors(unittest.TestCase):

    def test_line_errors_written_by_default(self):  # on by default (#571)
        tool = NMToolFit()
        tool.func_name = "line"
        folder = _run(tool, [_make_linear_data(2.0, 1.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("FT_err_M", tf.data)
        self.assertIn("FT_err_B", tf.data)

    def test_line_errors_not_written_when_off(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_errors = False
        folder = _run(tool, [_make_linear_data(2.0, 1.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertNotIn("FT_err_M", tf.data)
        self.assertNotIn("FT_err_B", tf.data)

    def test_line_errors_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_errors = True
        folder = _run(tool, [_make_linear_data(2.0, 1.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("FT_err_M", tf.data)
        self.assertIn("FT_err_B", tf.data)

    def test_line_errors_near_zero_for_exact_data(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_errors = True
        folder = _run(tool, [_make_linear_data(2.0, 1.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        err_a = float(tf.data["FT_err_M"].nparray[0])
        err_b = float(tf.data["FT_err_B"].nparray[0])
        self.assertLess(err_a, 1e-6)
        self.assertLess(err_b, 1e-6)

    def test_poly_errors_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "poly2"
        tool.results_errors = True
        folder = _run(tool, [_make_poly_data([1.0, -0.5, 0.02])])
        tf = folder.toolfolders.get("Fit_Poly2_Data_0")
        for k in range(3):
            self.assertIn("FT_err_C%d" % k, tf.data, msg="FT_err_C%d missing" % k)

    def test_poly_errors_not_written_when_off(self):
        tool = NMToolFit()
        tool.func_name = "poly2"
        tool.results_errors = False
        folder = _run(tool, [_make_poly_data([1.0, 0.0, 0.0])])
        tf = folder.toolfolders.get("Fit_Poly2_Data_0")
        self.assertNotIn("FT_err_C0", tf.data)

    def test_exp_errors_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.results_errors = True
        folder = _run(tool, [_make_exp_data(50.0, 20.0, 5.0)])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        for name in ("FT_err_A", "FT_err_Tau", "FT_err_Y0"):
            self.assertIn(name, tf.data, msg="%s missing" % name)

    def test_gauss_errors_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "gauss"
        tool.results_errors = True
        folder = _run(tool, [_make_gauss_data(100.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        for name in ("FT_err_A", "FT_err_Mu", "FT_err_Sigma", "FT_err_Y0"):
            self.assertIn(name, tf.data, msg="%s missing" % name)

    def test_gauss_errors_near_zero_for_exact_data(self):
        tool = NMToolFit()
        tool.func_name = "gauss"
        tool.results_errors = True
        folder = _run(tool, [_make_gauss_data(100.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        for name in ("FT_err_A", "FT_err_Mu", "FT_err_Sigma", "FT_err_Y0"):
            err = float(tf.data[name].nparray[0])
            self.assertLess(err, 1e-3, msg="%s=%g unexpectedly large" % (name, err))


# ---------------------------------------------------------------------------
# results_residuals
# ---------------------------------------------------------------------------

class TestNMToolFitResultsResiduals(unittest.TestCase):

    def test_residuals_not_written_by_default(self):
        tool = NMToolFit()
        tool.func_name = "line"
        folder = _run(tool, [_make_linear_data(2.0, 1.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertNotIn("Res_recordA0", _curve_names(tf))

    def test_residuals_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_residuals = True
        folder = _run(tool, [_make_linear_data(2.0, 1.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("Res_recordA0", _curve_names(tf))

    def test_residuals_near_zero_for_exact_line(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_residuals = True
        folder = _run(tool, [_make_linear_data(2.0, 1.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        resid = _curve(tf, "Res_recordA0").nparray
        np.testing.assert_allclose(resid, 0.0, atol=1e-9)

    def test_residuals_correct_length(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_residuals = True
        folder = _run(tool, [_make_linear_data(1.0, 0.0, n=_N, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        resid = _curve(tf, "Res_recordA0").nparray
        self.assertEqual(len(resid), _N)

    def test_residuals_xarray_set(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_residuals = True
        folder = _run(tool, [_make_linear_data(1.0, 0.0, n=_N, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = _curve(tf, "Res_recordA0")
        self.assertIsNotNone(d.xarray)
        self.assertEqual(len(d.xarray), _N)

    def test_residuals_multi_epoch(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_residuals = True
        d0 = _make_linear_data(1.0, 0.0, name="recordA0")
        d1 = _make_linear_data(2.0, 5.0, name="recordA1")
        folder = _run(tool, [d0, d1])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("Res_recordA0", _curve_names(tf))
        self.assertIn("Res_recordA1", _curve_names(tf))

    def test_residuals_windowed_length(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.xbgn = 0.0
        tool.xend = 50.0
        tool.results_residuals = True
        folder = _run(tool, [_make_linear_data(1.0, 0.0, n=_N, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        resid = _curve(tf, "Res_recordA0").nparray
        # x range [0, 50] with xdelta=0.5 → 101 points (0.0 to 50.0 inclusive)
        self.assertEqual(len(resid), 101)

    def test_residuals_near_zero_for_exact_exp(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.results_residuals = True
        folder = _run(tool, [_make_exp_data(50.0, 20.0, 5.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        resid = _curve(tf, "Res_recordA0").nparray
        np.testing.assert_allclose(resid, 0.0, atol=1e-3)


# ---------------------------------------------------------------------------
# results_fit_array
# ---------------------------------------------------------------------------

class TestNMToolFitResultsFitArray(unittest.TestCase):

    def test_fit_array_written_by_default(self):  # on by default (#571)
        tool = NMToolFit()
        tool.func_name = "line"
        folder = _run(tool, [_make_linear_data(2.0, 1.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("Fit_recordA0", _curve_names(tf))

    def test_fit_array_not_written_when_off(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = False
        folder = _run(tool, [_make_linear_data(2.0, 1.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertNotIn("Fit_recordA0", _curve_names(tf))

    def test_fit_array_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = True
        folder = _run(tool, [_make_linear_data(2.0, 1.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("Fit_recordA0", _curve_names(tf))

    def test_fit_array_xarray_set(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = True
        tool.results_fit_npts = 0  # the data's own x: an x array (#648)
        folder = _run(tool, [_make_linear_data(2.0, 1.0, n=_N, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = _curve(tf, "Fit_recordA0")
        self.assertIsNotNone(d.xarray)
        self.assertEqual(len(d.xarray), _N)

    def test_fit_array_values_match_model_line(self):
        slope, intercept = 2.0, 1.0
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = True
        folder = _run(tool, [_make_linear_data(slope, intercept, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = _curve(tf, "Fit_recordA0")
        expected = slope * _curve_x(d) + intercept
        np.testing.assert_allclose(d.nparray, expected, rtol=1e-5)

    def test_fit_array_values_match_model_exp(self):
        A, B, C = 50.0, 20.0, 5.0
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.results_fit_array = True
        folder = _run(tool, [_make_exp_data(A, B, C, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        d = _curve(tf, "Fit_recordA0")
        expected = A * np.exp(-_curve_x(d) / B) + C
        np.testing.assert_allclose(d.nparray, expected, rtol=1e-4)

    def test_fit_array_values_match_model_gauss(self):
        A, mu, sg, C = 100.0, 50.0, 10.0, 0.0
        tool = NMToolFit()
        tool.func_name = "gauss"
        tool.results_fit_array = True
        folder = _run(tool, [_make_gauss_data(A, mu, sg, C, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        d = _curve(tf, "Fit_recordA0")
        expected = A * np.exp(-0.5 * ((_curve_x(d) - mu) / sg) ** 2) + C
        np.testing.assert_allclose(d.nparray, expected, rtol=1e-4)

    def test_fit_array_npts_more_than_the_data(self):
        """More points asked for than the data has: that many, evenly spaced
        (a short fit drawn smoothly, #648)."""
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = True
        tool.results_fit_npts = 1000
        folder = _run(tool, [_make_linear_data(2.0, 1.0, n=_N, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = _curve(tf, "Fit_recordA0")
        self.assertEqual(len(d.nparray), 1000)
        self.assertIsNone(d.xarray)

    def test_fit_array_npts_changes_length(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = True
        tool.results_fit_npts = 50
        folder = _run(tool, [_make_linear_data(2.0, 1.0, n=_N, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = _curve(tf, "Fit_recordA0")
        self.assertEqual(len(d.nparray), 50)
        self.assertIsNone(d.xarray)  # evenly spaced: an x scale (#648)

    def test_fit_array_npts_xrange(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = True
        tool.results_fit_npts = 50
        folder = _run(tool, [_make_linear_data(1.0, 0.0, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        d = _curve(tf, "Fit_recordA0")
        # x-range should span [xstart, xstart + (N-1)*xdelta], as an x scale (#648)
        self.assertIsNone(d.xarray)
        self.assertAlmostEqual(d.xscale.start, _XSTART, places=6)
        self.assertAlmostEqual(d.xscale.start + 49 * d.xscale.delta,
                               _XSTART + (_N - 1) * _XDELTA, places=6)

    def test_fit_array_multi_epoch(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_fit_array = True
        d0 = _make_linear_data(1.0, 0.0, name="recordA0")
        d1 = _make_linear_data(2.0, 5.0, name="recordA1")
        folder = _run(tool, [d0, d1])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("Fit_recordA0", _curve_names(tf))
        self.assertIn("Fit_recordA1", _curve_names(tf))

    def test_fit_array_poly_values(self):
        coeffs = [1.0, -0.5, 0.02]
        tool = NMToolFit()
        tool.func_name = "poly2"
        tool.results_fit_array = True
        folder = _run(tool, [_make_poly_data(coeffs, name="recordA0")])
        tf = folder.toolfolders.get("Fit_Poly2_Data_0")
        d = _curve(tf, "Fit_recordA0")
        x = _curve_x(d)
        expected = coeffs[0] + coeffs[1] * x + coeffs[2] * x ** 2
        np.testing.assert_allclose(d.nparray, expected, rtol=1e-4)


# ---------------------------------------------------------------------------
# x_origin (exp model shift)
# ---------------------------------------------------------------------------

class TestNMToolFitXOrigin(unittest.TestCase):

    def test_x_origin_written_to_ft_X0(self):
        A, B, C = 50.0, 20.0, 5.0
        xbgn = 10.0
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.x_origin = xbgn
        data = _make_exp_data(A, B, C, xstart=xbgn)
        folder = _run(tool, [data])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        self.assertAlmostEqual(float(tf.data["FT_X0"].nparray[0]), xbgn, places=6)

    def test_x_origin_zero_matches_default_result(self):
        A, B, C = 50.0, 20.0, 5.0
        data = _make_exp_data(A, B, C)
        tool_default = NMToolFit()
        tool_default.func_name = "exp"
        folder1 = _run(tool_default, [data])

        tool_explicit = NMToolFit()
        tool_explicit.func_name = "exp"
        tool_explicit.x_origin = 0.0
        folder2 = _run(tool_explicit, [data])

        tf1 = folder1.toolfolders.get("Fit_Exp_Data_0")
        tf2 = folder2.toolfolders.get("Fit_Exp_Data_0")
        self.assertAlmostEqual(
            float(tf1.data["FT_A"].nparray[0]),
            float(tf2.data["FT_A"].nparray[0]),
            places=5,
        )

    def test_x_origin_shifts_fit_correctly(self):
        # Exponential decay starting at x=5: A*exp(-(x-5)/B) + Y0
        A, B, Y0, X0 = 40.0, 15.0, 3.0, 5.0
        n = 200
        xdelta = 0.5
        x = X0 + np.arange(n) * xdelta
        y = A * np.exp(-(x - X0) / B) + Y0
        data = NMData(NM, name="recordA0", nparray=y,
                      xscale={"start": float(x[0]), "delta": xdelta})
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.x_origin = X0
        folder = _run(tool, [data])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        self.assertAlmostEqual(float(tf.data["FT_A"].nparray[0]),  A,  delta=0.5)
        self.assertAlmostEqual(float(tf.data["FT_Tau"].nparray[0]),  B,  delta=0.5)
        self.assertAlmostEqual(float(tf.data["FT_Y0"].nparray[0]), Y0, delta=0.5)


# ---------------------------------------------------------------------------
# param_names (output array name remapping)
# ---------------------------------------------------------------------------

class TestNMToolFitParamNames(unittest.TestCase):

    def test_param_names_renames_line_output(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.param_names = {"M": "slope", "B": "intercept"}
        folder = _run(tool, [_make_linear_data(2.0, 1.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("FT_slope",     tf.data)
        self.assertIn("FT_intercept", tf.data)
        self.assertNotIn("FT_M", tf.data)
        self.assertNotIn("FT_B", tf.data)

    def test_param_names_partial_override(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.param_names = {"M": "slope"}   # only rename M
        folder = _run(tool, [_make_linear_data(2.0, 1.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("FT_slope", tf.data)   # renamed
        self.assertIn("FT_B",     tf.data)   # default kept

    def test_param_names_renames_exp_output(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.param_names = {"A": "amplitude", "Tau": "decay", "Y0": "baseline"}
        folder = _run(tool, [_make_exp_data(50.0, 20.0, 5.0)])
        tf = folder.toolfolders.get("Fit_Exp_Data_0")
        self.assertIn("FT_amplitude", tf.data)
        self.assertIn("FT_decay",     tf.data)
        self.assertIn("FT_baseline",  tf.data)
        self.assertNotIn("FT_A",   tf.data)
        self.assertNotIn("FT_Tau", tf.data)
        self.assertNotIn("FT_Y0",  tf.data)

    def test_param_names_renames_gauss_output(self):
        tool = NMToolFit()
        tool.func_name = "gauss"
        tool.param_names = {"A": "amp", "Mu": "mean", "Sigma": "std", "Y0": "offset"}
        folder = _run(tool, [_make_gauss_data(100.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Gauss_Data_0")
        for expected in ("FT_amp", "FT_mean", "FT_std", "FT_offset"):
            self.assertIn(expected, tf.data, msg="%s missing" % expected)

    def test_param_names_renames_error_arrays_too(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.results_errors = True
        tool.param_names = {"M": "slope", "B": "intercept"}
        folder = _run(tool, [_make_linear_data(2.0, 1.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("FT_err_slope",     tf.data)
        self.assertIn("FT_err_intercept", tf.data)
        self.assertNotIn("FT_err_M", tf.data)

    def test_param_names_none_uses_defaults(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.param_names = {"M": "slope"}
        tool.param_names = None
        folder = _run(tool, [_make_linear_data(1.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Line_Data_0")
        self.assertIn("FT_M", tf.data)
        self.assertIn("FT_B", tf.data)


# ---------------------------------------------------------------------------
# Double exponential
# ---------------------------------------------------------------------------

class TestNMToolFitExp2(unittest.TestCase):

    def test_func_name_exp2_accepted(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        self.assertEqual(tool.func_name, "exp2")

    def test_toolfolder_name_exp2(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        folder = _run(tool, [_make_exp2_data(30.0, 5.0, 20.0, 20.0, 2.0)])
        self.assertIn("Fit_Exp2_Data_0", folder.toolfolders)

    def test_output_arrays_present(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        folder = _run(tool, [_make_exp2_data(30.0, 5.0, 20.0, 20.0, 2.0)])
        tf = folder.toolfolders.get("Fit_Exp2_Data_0")
        for name in ("FT_A1", "FT_Tau1", "FT_A2", "FT_Tau2", "FT_X0", "FT_Y0",
                     "FT_R2", "FT_ChiSqr", "FT_Converged"):
            self.assertIn(name, tf.data, msg="%s missing" % name)

    def test_params_match_known_values(self):
        A1, Tau1, A2, Tau2, C = 30.0, 5.0, 20.0, 20.0, 2.0
        tool = NMToolFit()
        tool.func_name = "exp2"
        folder = _run(tool, [_make_exp2_data(A1, Tau1, A2, Tau2, C)])
        tf = folder.toolfolders.get("Fit_Exp2_Data_0")
        fit_a1   = float(tf.data["FT_A1"].nparray[0])
        fit_tau1 = float(tf.data["FT_Tau1"].nparray[0])
        fit_a2   = float(tf.data["FT_A2"].nparray[0])
        fit_tau2 = float(tf.data["FT_Tau2"].nparray[0])
        fit_y0   = float(tf.data["FT_Y0"].nparray[0])
        # Tau1 <= Tau2 after sorting
        self.assertLessEqual(fit_tau1, fit_tau2)
        self.assertAlmostEqual(fit_tau1, Tau1, places=3)
        self.assertAlmostEqual(fit_tau2, Tau2, places=3)
        self.assertAlmostEqual(fit_y0,   C,    places=3)
        # A1 corresponds to smaller Tau1, A2 to larger Tau2
        self.assertAlmostEqual(fit_a1, A1, places=2)
        self.assertAlmostEqual(fit_a2, A2, places=2)

    def test_r2_near_one_for_exact_data(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        folder = _run(tool, [_make_exp2_data(30.0, 5.0, 20.0, 20.0, 2.0)])
        tf = folder.toolfolders.get("Fit_Exp2_Data_0")
        r2 = float(tf.data["FT_R2"].nparray[0])
        self.assertGreater(r2, 0.9999)

    def test_tau_sorted_tau1_le_tau2(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        # Deliberately give larger Tau first in p0 to ensure sort works
        tool.p0 = {"Tau1": 20.0, "Tau2": 5.0}
        folder = _run(tool, [_make_exp2_data(30.0, 5.0, 20.0, 20.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Exp2_Data_0")
        tau1 = float(tf.data["FT_Tau1"].nparray[0])
        tau2 = float(tf.data["FT_Tau2"].nparray[0])
        self.assertLessEqual(tau1, tau2)

    def test_errors_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        tool.results_errors = True
        folder = _run(tool, [_make_exp2_data(30.0, 5.0, 20.0, 20.0, 2.0)])
        tf = folder.toolfolders.get("Fit_Exp2_Data_0")
        for name in ("FT_err_A1", "FT_err_Tau1", "FT_err_A2", "FT_err_Tau2", "FT_err_Y0"):
            self.assertIn(name, tf.data, msg="%s missing" % name)

    def test_converged_is_one_for_exact_data(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        folder = _run(tool, [_make_exp2_data(30.0, 5.0, 20.0, 20.0, 2.0)])
        tf = folder.toolfolders.get("Fit_Exp2_Data_0")
        self.assertEqual(float(tf.data["FT_Converged"].nparray[0]), 1.0)

    def test_multi_epoch_array_length(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        d0 = _make_exp2_data(30.0, 5.0, 20.0, 20.0, 2.0, name="recordA0")
        d1 = _make_exp2_data(15.0, 5.0, 10.0, 20.0, 1.0, name="recordA1")
        folder = _run(tool, [d0, d1])
        tf = folder.toolfolders.get("Fit_Exp2_Data_0")
        self.assertEqual(len(tf.data["FT_A1"].nparray), 2)

    def test_config_accepts_exp2(self):
        cfg = NMToolFitConfig()
        cfg.func_name = "exp2"
        self.assertEqual(cfg.func_name, "exp2")


# ---------------------------------------------------------------------------
# Boltzmann (sigmoid)
# ---------------------------------------------------------------------------

class TestNMToolFitBoltzmann(unittest.TestCase):

    def test_func_name_boltzmann_accepted(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        self.assertEqual(tool.func_name, "boltzmann")

    def test_toolfolder_name_boltzmann(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        folder = _run(tool, [_make_boltzmann_data(1.0, 50.0, 10.0, 0.0)])
        self.assertIn("Fit_Boltz_Data_0", folder.toolfolders)

    def test_output_arrays_present(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        folder = _run(tool, [_make_boltzmann_data(1.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        for name in ("FT_A", "FT_X50", "FT_K", "FT_Y0",
                     "FT_R2", "FT_ChiSqr", "FT_Converged"):
            self.assertIn(name, tf.data, msg="%s missing" % name)

    def test_params_match_known_values(self):
        A, X50, K, C = 1.0, 50.0, 10.0, 0.0
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        folder = _run(tool, [_make_boltzmann_data(A, X50, K, C)])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        self.assertAlmostEqual(float(tf.data["FT_A"].nparray[0]),   A,   places=4)
        self.assertAlmostEqual(float(tf.data["FT_X50"].nparray[0]), X50, places=3)
        self.assertAlmostEqual(float(tf.data["FT_K"].nparray[0]),   K,   places=3)
        self.assertAlmostEqual(float(tf.data["FT_Y0"].nparray[0]),  C,   places=4)

    def test_r2_near_one_for_exact_data(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        folder = _run(tool, [_make_boltzmann_data(1.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        r2 = float(tf.data["FT_R2"].nparray[0])
        self.assertGreater(r2, 0.9999)

    def test_falling_sigmoid_negative_k(self):
        # Negative k → falling sigmoid
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        folder = _run(tool, [_make_boltzmann_data(1.0, 50.0, -10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        K_fit = float(tf.data["FT_K"].nparray[0])
        self.assertLess(K_fit, 0.0)

    def test_errors_written_when_enabled(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        tool.results_errors = True
        folder = _run(tool, [_make_boltzmann_data(1.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        for name in ("FT_err_A", "FT_err_X50", "FT_err_K", "FT_err_Y0"):
            self.assertIn(name, tf.data, msg="%s missing" % name)

    def test_converged_is_one_for_exact_data(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        folder = _run(tool, [_make_boltzmann_data(1.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        self.assertEqual(float(tf.data["FT_Converged"].nparray[0]), 1.0)

    def test_multi_epoch_array_length(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        d0 = _make_boltzmann_data(1.0, 50.0, 10.0, 0.0, name="recordA0")
        d1 = _make_boltzmann_data(2.0, 40.0,  8.0, 0.5, name="recordA1")
        folder = _run(tool, [d0, d1])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        self.assertEqual(len(tf.data["FT_A"].nparray), 2)

    def test_p0_override_used(self):
        tool = NMToolFit()
        tool.func_name = "boltzmann"
        tool.p0 = {"X50": 50.0, "K": 10.0}
        folder = _run(tool, [_make_boltzmann_data(1.0, 50.0, 10.0, 0.0)])
        tf = folder.toolfolders.get("Fit_Boltz_Data_0")
        self.assertGreater(float(tf.data["FT_R2"].nparray[0]), 0.999)

    def test_config_accepts_boltzmann(self):
        cfg = NMToolFitConfig()
        cfg.func_name = "boltzmann"
        self.assertEqual(cfg.func_name, "boltzmann")



# ---------------------------------------------------------------------------
# Core ready for the GUI (#570): registered, rows, units, Hold, failed fits
# ---------------------------------------------------------------------------

def _curve(toolfolder, name):
    """Fit curve *name* of *toolfolder*'s run, wherever it was saved: the
    subfolder (curves_to "subfolder", #654) or the folder (#622)."""
    data = toolfolder.data.get(name)
    return data if data is not None else toolfolder._parent.data[name]


def _curve_names(toolfolder) -> list[str]:
    """The arrays of *toolfolder* and its folder (where curves may be)."""
    return list(toolfolder.data.keys()) + list(toolfolder._parent.data.keys())


def _curve_x(data):
    """A fit curve's x values: its x array, else its x scale's (#648)."""
    if data.xarray is not None:
        return np.asarray(data.xarray, dtype=float)
    return data.xscale.start + data.xscale.delta * np.arange(len(data.nparray))


def _nm_series():
    """nm with data series Record, channel A: an exp decay per epoch
    (A = 10 + epoch, Tau = 5 ms, Y0 = -70 mV); Set1 = E1, E3."""
    nm = NMManager(quiet=True)
    folder = nm.folders.new("Demo")
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=5, n_points=200)
    x = np.arange(200) * 0.25
    for i, d in enumerate(series.channels["A"].data):
        d.nparray = (10.0 + i) * np.exp(-x / 5.0) - 70.0
        d.xscale.delta, d.xscale.units, d.yscale.units = 0.25, "ms", "mV"
    series.epochs.sets.add("Set1", ["E1", "E3"])
    return nm, folder, series


class TestNMToolFitCore(unittest.TestCase):

    def test_registered_as_nm_fit(self):
        nm = NMManager(quiet=True)
        self.assertIsInstance(nm.fit, NMToolFit)
        self.assertEqual(NMToolFit.TOOLFOLDER_PREFIX, "Fit_")

    def test_rows_line_up_with_an_epoch_set(self):
        nm, folder, series = _nm_series()
        nm.fit.func_name = "exp"
        nm.fit.run_selection(series, channel="A", epochs="Set1")
        tf = folder.toolfolders["Fit_Exp_Record_A_S1_0"]
        names = [str(p).rsplit(".", 1)[-1] for p in tf.data["FT_data_names"].nparray]
        self.assertEqual(names, ["RecordA1", "RecordA3"])
        self.assertEqual(list(tf.data["FT_epoch_num"].nparray), [1, 3])
        self.assertEqual(tf.data["FT_epoch_num"].nparray.dtype.kind, "i")
        np.testing.assert_allclose(tf.data["FT_A"].nparray, [11.0, 13.0], rtol=1e-4)
        for name in ("FT_Tau", "FT_Y0", "FT_R2", "FT_Converged"):
            self.assertEqual(len(tf.data[name].nparray), 2)
        self.assertTrue(tf.notes[0]["note"].startswith("NMFit: Record, channel A"))

    def test_units(self):
        nm, folder, series = _nm_series()
        nm.fit.func_name = "exp"
        nm.fit.results_errors = True
        nm.fit.run_selection(series, channel="A", epochs="all")
        data = folder.toolfolders["Fit_Exp_Record_A_All_0"].data
        units = {n: data[n].yscale.units for n in
                 ("FT_A", "FT_Tau", "FT_X0", "FT_Y0", "FT_err_Tau", "FT_R2")}
        self.assertEqual(units, {"FT_A": "mV", "FT_Tau": "ms", "FT_X0": "ms",
                                 "FT_Y0": "mV", "FT_err_Tau": "ms", "FT_R2": ""})

    def test_units_of_a_slope_and_coefficients(self):
        from pyneuromatic.tools.nm_tool_fit import _param_units
        self.assertEqual(_param_units("M", "ms", "mV"), "mV/ms")
        self.assertEqual(_param_units("B", "ms", "mV"), "mV")
        self.assertEqual(_param_units("C2", "ms", "mV"), "mV/ms^2")
        self.assertEqual(_param_units("Sigma", "ms", "mV"), "ms")
        self.assertEqual(_param_units("A", "", ""), "")

    def test_hold_exp_y0(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.hold = {"Y0": 5.0}  # the data's Y0 is 0: A and Tau still fitted
        tool.results_errors = True
        folder = _run(tool, [_make_exp_data(100.0, 10.0, 5.0)])
        data = folder.toolfolders["Fit_Exp_Data_0"].data
        self.assertEqual(float(data["FT_Y0"].nparray[0]), 5.0)
        self.assertTrue(math.isnan(data["FT_err_Y0"].nparray[0]))
        self.assertAlmostEqual(float(data["FT_Tau"].nparray[0]), 10.0, places=3)
        self.assertFalse(math.isnan(data["FT_err_Tau"].nparray[0]))
        self.assertIn("hold={'Y0': 5.0}", data["FT_A"].notes[0]["note"])
        self.assertIn("hold Y0=5", folder.toolfolders["Fit_Exp_Data_0"].notes[0]["note"])

    def test_hold_gauss_y0(self):
        tool = NMToolFit()
        tool.func_name = "gauss"
        tool.hold = {"Y0": 0.0}
        folder = _run(tool, [_make_gauss_data(100.0, 50.0, 10.0, 0.0)])
        data = folder.toolfolders["Fit_Gauss_Data_0"].data
        self.assertEqual(float(data["FT_Y0"].nparray[0]), 0.0)
        self.assertAlmostEqual(float(data["FT_Mu"].nparray[0]), 50.0, places=3)
        self.assertAlmostEqual(float(data["FT_Sigma"].nparray[0]), 10.0, places=3)

    def test_hold_line_through_the_origin(self):
        tool = NMToolFit()
        tool.func_name = "line"
        tool.hold = {"B": 0.0}
        folder = _run(tool, [_make_linear_data(2.0, 0.0)])
        data = folder.toolfolders["Fit_Line_Data_0"].data
        self.assertAlmostEqual(float(data["FT_M"].nparray[0]), 2.0, places=6)
        self.assertEqual(float(data["FT_B"].nparray[0]), 0.0)

    def test_hold_poly_c0(self):
        tool = NMToolFit()
        tool.func_name = "poly2"
        tool.hold = {"C0": 0.0}
        folder = _run(tool, [_make_poly_data([0.0, 1.5, -0.02])])
        data = folder.toolfolders["Fit_Poly2_Data_0"].data
        self.assertEqual(float(data["FT_C0"].nparray[0]), 0.0)
        self.assertAlmostEqual(float(data["FT_C1"].nparray[0]), 1.5, places=5)
        self.assertAlmostEqual(float(data["FT_C2"].nparray[0]), -0.02, places=6)

    def test_hold_exp2_y0(self):
        tool = NMToolFit()
        tool.func_name = "exp2"
        tool.hold = {"Y0": 2.0}
        folder = _run(tool, [_make_exp2_data(50.0, 3.0, 30.0, 20.0, 2.0)])
        data = folder.toolfolders["Fit_Exp2_Data_0"].data
        self.assertEqual(float(data["FT_Y0"].nparray[0]), 2.0)
        self.assertAlmostEqual(float(data["FT_Tau1"].nparray[0]), 3.0, places=2)
        self.assertAlmostEqual(float(data["FT_Tau2"].nparray[0]), 20.0, places=2)

    def test_holding_everything_is_refused(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.hold = {"A": 1.0, "Tau": 2.0, "Y0": 0.0}
        folder = NMFolder(NM, name="TestFolder")
        targets, _ = _make_targets([_make_exp_data(1.0, 2.0, 0.0)], folder=folder)
        with self.assertRaisesRegex(ValueError, "every parameter of exp is held"):
            tool.run_all(targets)
        self.assertEqual(len(folder.toolfolders), 0)  # refused before any fit

    def test_hold_a_parameter_the_function_lacks_is_refused(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.hold = {"X0": 0.0}
        targets, _ = _make_targets([_make_exp_data(1.0, 2.0, 0.0)])
        with self.assertRaisesRegex(ValueError, "X0 is set by x_origin"):
            tool.run_all(targets)

    def test_hold_type_errors(self):
        tool = NMToolFit()
        with self.assertRaises(TypeError):
            tool.hold = [("Y0", 0.0)]
        with self.assertRaises(TypeError):
            tool.hold = {"Y0": "0"}
        with self.assertRaises(ValueError):
            tool.hold = {"Y0": math.nan}
        tool.hold = {}
        self.assertIsNone(tool.hold)

    def test_a_failed_fit_gives_nan_and_a_warning(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.results_fit_array = True
        good = _make_exp_data(100.0, 10.0, 0.0, name="recordA0")
        short = NMData(NM, name="recordA1", nparray=np.array([1.0, 2.0]),
                       xscale={"start": 0.0, "delta": 1.0})  # too few points
        with patch.object(nmh, "history") as history:
            folder = _run(tool, [good, short])
        data = folder.toolfolders["Fit_Exp_Data_0"].data
        a = data["FT_A"].nparray
        self.assertAlmostEqual(float(a[0]), 100.0, places=2)
        self.assertTrue(math.isnan(a[1]))
        self.assertEqual(list(data["FT_Converged"].nparray), [1.0, 0.0])
        self.assertIn("Fit_recordA0", data)  # in the run's subfolder (#654)
        self.assertNotIn("Fit_recordA1", data)  # no curve for a failed fit
        warnings = [c[0][0] for c in history.call_args_list
                    if c[1].get("title") == "ALERT"]
        self.assertTrue(any(w.startswith("recordA1: the exp fit failed") for w in warnings))

    def test_no_convergence_gives_nan(self):
        tool = NMToolFit()
        tool.func_name = "exp"
        tool.maxfev = 1  # gives up at once
        folder = _run(tool, [_make_exp_data(100.0, 10.0, 0.0)])
        data = folder.toolfolders["Fit_Exp_Data_0"].data
        self.assertTrue(math.isnan(data["FT_A"].nparray[0]))
        self.assertEqual(float(data["FT_Converged"].nparray[0]), 0.0)

    def test_weights_of_a_main_average(self):
        """Main's Average saves Stdv_Avg_Record_All_A0 beside
        Avg_Record_All_A0 in the folder (#616): Stdv_ + the array's name,
        found there (#571); Fit1 fits the average's data series."""
        nm, folder, series = _nm_series()
        nm.main.op = "average"
        nm.main.op.compute_stdv = True
        nm.main.run_selection(series, channel="A", epochs="all")
        self.assertIn("Stdv_Avg_Record_All_A0", folder.data)
        nm.fit.func_name = "exp"
        nm.fit.weights_prefix = "Stdv_"
        avg = folder.data["Avg_Record_All_A0"]
        weights = nm.fit.weights_for(avg, folder)
        np.testing.assert_array_equal(weights, folder.data["Stdv_Avg_Record_All_A0"].nparray)
        nm.fit.weights_prefix = "SEM_"
        with self.assertRaisesRegex(ValueError, "no weights array SEM_Avg_Record_All_A0 "
                                                "in Demo"):
            nm.fit.weights_for(avg, folder)
        nm.fit.weights_prefix = ""
        nm.fit.run_selection(folder.dataseries["Avg_Record_All_"], channel="A",
                             epochs="all")
        self.assertIn("Fit_Exp_Avg_Record_All_A_All_0", folder.toolfolders)

    def test_overwrite_off_makes_a_new_subfolder(self):
        nm, folder, series = _nm_series()
        nm.fit.func_name = "exp"
        nm.fit.run_selection(series, channel="A", epochs="all")
        nm.fit.run_selection(series, channel="A", epochs="all")
        self.assertIn("Fit_Exp_Record_A_All_0", folder.toolfolders)
        self.assertIn("Fit_Exp_Record_A_All_1", folder.toolfolders)


if __name__ == "__main__":
    unittest.main()


class TestNMToolFitGuessCurve(unittest.TestCase):
    """guess_curve: where a nonlinear fit starts (#571, Fit1's Plot guess)."""

    def setUp(self):
        self.tool = NMToolFit()
        self.tool.func_name = "exp"
        self.data = _make_exp_data(50.0, 20.0, 5.0)  # x 0 to 99.5 ms

    def test_the_guesses_curve_over_the_fit_window(self):
        self.tool.xbgn, self.tool.xend = 10.0, 50.0
        self.tool.p0 = {"A": 40.0, "Tau": 10.0, "Y0": 2.0}
        x, y = self.tool.guess_curve(self.data)
        self.assertEqual((x[0], x[-1], len(x)), (10.0, 50.0, 81))
        np.testing.assert_allclose(y, 40.0 * np.exp(-x / 10.0) + 2.0)

    def test_held_values_and_x0(self):
        self.tool.p0 = {"A": 40.0, "Tau": 10.0}
        self.tool.hold = {"Y0": 3.0}
        self.tool.x_origin = 5.0
        x, y = self.tool.guess_curve(self.data)
        np.testing.assert_allclose(y, 40.0 * np.exp(-(x - 5.0) / 10.0) + 3.0)

    def test_blank_guesses_come_from_the_data_as_the_fits(self):
        from pyneuromatic.core import nm_math
        x, y = self.tool.guess_curve(self.data)
        start = nm_math._start_values("exp", x, self.data.nparray)
        np.testing.assert_allclose(
            y, start["A"] * np.exp(-x / start["Tau"]) + start["Y0"])
        self.assertAlmostEqual(start["Tau"], 99.5 / 3.0)  # a third of the window

    def test_every_nonlinear_function(self):
        for func in ("exp2", "gauss", "boltzmann"):
            self.tool.func_name = func
            x, y = self.tool.guess_curve(self.data)
            self.assertEqual(len(x), _N)
            self.assertTrue(np.all(np.isfinite(y)), func)

    def test_linear_fits_and_an_empty_window_are_refused(self):
        for func in ("line", "poly2"):
            self.tool.func_name = func
            with self.assertRaisesRegex(ValueError, "don't start from guesses"):
                self.tool.guess_curve(self.data)
        self.tool.func_name = "exp"
        self.tool.xbgn, self.tool.xend = 200.0, 300.0
        with self.assertRaisesRegex(ValueError, "no data points"):
            self.tool.guess_curve(self.data)


class TestNMToolFitReview(unittest.TestCase):
    """A run's saved fits, reviewed, cleared and refitted (#578)."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        fit = self.nm.fit
        fit.func_name = "exp"
        fit.xbgn, fit.xend = 1.0, 40.0
        fit.results_residuals = True
        fit.run_selection(self.series, channel="A", epochs="all")
        self.tf = fit.toolfolder
        self.data = self.series.channels["A"].data

    def test_omit_drops_the_last_epoch(self):
        fit = self.nm.fit
        self.assertTrue(fit.can_omit)
        omitted = []

        def progress(done, total):
            if done == 2:
                omitted.append(fit.omit_last())
            return True

        fit.progress = progress
        fit.run_selection(self.series, channel="A", epochs="all")
        f = fit.toolfolder
        self.assertEqual(omitted, ["E1"])
        self.assertEqual([str(n) for n in f.data["FT_data_names"].nparray],
                         [d.path_str for i, d in enumerate(self.data) if i != 1])
        self.assertEqual(list(f.data["FT_epoch_num"].nparray), [0, 2, 3, 4])
        self.assertEqual(len(f.data["FT_A"].nparray), 4)
        # Its curves, in its own subfolder (#654): Fit_, none for E1
        self.assertEqual([d.name for d in curve_arrays(f, "Fit_")],
                         ["Fit_RecordA0", "Fit_RecordA2", "Fit_RecordA3", "Fit_RecordA4"])
        self.assertIsNone(curve_of(f, "Fit_", "RecordA1"))
        self.assertIn("omitted: E1", [n["note"] for n in f.notes])

    def test_run_settings_from_the_note(self):
        self.assertEqual(NMToolFit.run_settings(self.tf), {
            "func_name": "exp", "xbgn": 1.0, "xend": 40.0, "x_origin": 0.0,
            "weights_prefix": "", "manual": False})

    def test_saved_fit(self):
        result = self.nm.fit.saved_fit(self.tf, self.data[2])
        self.assertAlmostEqual(result["A"], 12.0, places=3)
        self.assertAlmostEqual(result["Tau"], 5.0, places=3)
        self.assertEqual(result["n"], 157)  # x 1 to 40 ms
        x, y = result["curve"]  # its Fit_ array
        np.testing.assert_allclose(x, _curve_x(_curve(self.tf, "Fit_RecordA2")))
        self.assertEqual(self.nm.fit.fit_status(self.tf, self.data[2]), "fitted")

    def test_saved_fit_without_fit_arrays(self):
        nm, folder, series = _nm_series()
        nm.fit.func_name = "exp"
        nm.fit.results_fit_array = False
        nm.fit.run_selection(series, channel="A", epochs="all")
        data = series.channels["A"].data[1]
        x, y = nm.fit.saved_fit(nm.fit.toolfolder, data)["curve"]  # from its values
        np.testing.assert_allclose(y, data.nparray, atol=1e-3)

    def test_a_trace_not_in_the_run(self):
        other = self.folder.data.new("Other", nparray=np.zeros(10))
        self.assertEqual(self.nm.fit.fit_status(self.tf, other), "absent")
        self.assertIsNone(self.nm.fit.saved_fit(self.tf, other))

    def test_clear_fit(self):
        self.nm.command_history.enabled = True
        self.nm.fit.clear_fit(self.tf, "RecordA3")
        self.assertTrue(np.isnan(self.tf.data["FT_A"].nparray[3]))
        self.assertTrue(np.isnan(self.tf.data["FT_err_Tau"].nparray[3]))
        self.assertTrue(np.isnan(self.tf.data["FT_R2"].nparray[3]))
        self.assertEqual(float(self.tf.data["FT_Converged"].nparray[3]), 0.0)
        self.assertNotIn("Fit_RecordA3", _curve_names(self.tf))
        self.assertNotIn("Res_RecordA3", _curve_names(self.tf))
        self.assertAlmostEqual(float(self.tf.data["FT_A"].nparray[2]), 12.0, places=3)
        self.assertEqual(self.nm.fit.fit_status(self.tf, self.data[3]), "cleared")
        self.assertEqual(str(list(self.tf.notes)[-1]["note"]), "RecordA3 cleared")
        commands = [e["command"] for e in self.nm.command_history.buffer]
        self.assertEqual(commands[-1], "nm.fit.clear_fit(nm.folders['Demo']"
                         ".toolfolders['Fit_Exp_Record_A_All_0'], 'RecordA3')")
        with self.assertRaisesRegex(ValueError, "Gone isn't in"):
            self.nm.fit.clear_fit(self.tf, "Gone")

    def test_save_fit_with_a_changed_guess(self):
        fit = self.nm.fit
        fit.clear_fit(self.tf, "RecordA3")
        self.nm.command_history.enabled = True
        fit.xbgn = 2.0
        fit.p0 = {"Tau": 4.0}
        fit.save_fit(self.tf, self.data[3])
        self.assertAlmostEqual(float(self.tf.data["FT_A"].nparray[3]), 13.0, places=3)
        self.assertEqual(float(self.tf.data["FT_Converged"].nparray[3]), 1.0)
        self.assertAlmostEqual(_curve_x(_curve(self.tf, "Fit_RecordA3"))[0], 2.0)  # its new X range
        self.assertIn("Res_RecordA3", _curve_names(self.tf))
        self.assertEqual(fit.fit_status(self.tf, self.data[3]), "fitted")
        self.assertEqual(str(list(self.tf.notes)[-1]["note"]),
                         "RecordA3 saved: x 2 to 40; x_origin 0; guesses Tau=4")
        commands = [e["command"] for e in self.nm.command_history.buffer]
        self.assertEqual(commands[-1], "nm.fit.save_fit(nm.folders['Demo']"
                         ".toolfolders['Fit_Exp_Record_A_All_0'], "
                         "nm.folders['Demo'].data['RecordA3'])")

    def test_a_failed_refit_leaves_the_row(self):
        fit = self.nm.fit
        before = self.tf.data["FT_A"].nparray.copy()
        fit.xbgn, fit.xend = 100.0, 200.0  # no points
        with self.assertRaises(ValueError):
            fit.save_fit(self.tf, self.data[1])
        np.testing.assert_array_equal(self.tf.data["FT_A"].nparray, before)
        fit.xbgn, fit.xend = 1.0, 40.0
        fit.func_name = "line"
        with self.assertRaisesRegex(ValueError, "the subfolder's function \\(exp\\)"):
            fit.save_fit(self.tf, self.data[1])


class TestNMToolFitAllEpochs(unittest.TestCase):
    """FT_ arrays: one point per epoch (#580), as Stats' and Spike's."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.data = self.series.channels["A"].data

    def test_off_by_default_and_recorded(self):
        self.assertFalse(self.fit.results_all_epochs)
        self.assertFalse(NMToolFitConfig().results_all_epochs)
        with self.assertRaises(TypeError):
            self.fit.results_all_epochs = 1

    def test_a_row_per_epoch_of_the_series(self):
        self.fit.results_all_epochs = True
        self.fit.run_selection(self.series, channel="A", epochs="Set1")  # E1, E3
        f = self.fit.toolfolder
        a = f.data["FT_A"].nparray
        self.assertEqual(len(a), 5)
        self.assertTrue(np.isnan(a[[0, 2, 4]]).all())
        self.assertAlmostEqual(float(a[1]), 11.0, places=3)
        self.assertAlmostEqual(float(a[3]), 13.0, places=3)
        conv = f.data["FT_Converged"].nparray
        self.assertTrue(np.isnan(conv[0]))  # not fitted: NaN, not 0 (failed)
        self.assertEqual(float(conv[1]), 1.0)
        self.assertEqual([str(n) for n in f.data["FT_data_names"].nparray],
                         ["", self.data[1].path_str, "", self.data[3].path_str, ""])
        self.assertEqual(list(f.data["FT_epoch_num"].nparray), [0, 1, 2, 3, 4])
        self.assertEqual([d.name for d in curve_arrays(f, "Fit_")],
                         ["Fit_RecordA1", "Fit_RecordA3"])
        self.assertIn("one point per epoch", [str(n["note"]) for n in f.notes][0])
        self.assertIn("per_epoch=True", str(list(f.data["FT_A"].notes)[0]["note"]))
        # Review: an epoch not fitted has its row, to refit into
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "not fitted")
        self.assertEqual(self.fit.fit_status(f, self.data[3]), "fitted")

    def test_an_omitted_epoch_keeps_its_row(self):
        self.fit.results_all_epochs = True
        self.fit.progress = lambda done, total: (done == 2 and self.fit.omit_last()) or True
        self.fit.run_selection(self.series, channel="A", epochs="all")  # E1 omitted
        f = self.fit.toolfolder
        a = f.data["FT_A"].nparray
        self.assertEqual(len(a), 5)
        self.assertTrue(np.isnan(a[1]))
        self.assertEqual(str(f.data["FT_data_names"].nparray[1]), "")
        self.assertAlmostEqual(float(a[2]), 12.0, places=3)

    def test_line_a_row_per_epoch(self):
        self.fit.func_name = "line"
        self.fit.results_all_epochs = True
        self.fit.run_selection(self.series, channel="A", epochs="Set1")
        m = self.fit.toolfolder.data["FT_M"].nparray
        self.assertEqual(len(m), 5)
        self.assertEqual(list(np.isnan(m)), [True, False, True, False, True])

    def test_off_a_row_per_array_fitted(self):
        self.fit.run_selection(self.series, channel="A", epochs="Set1")
        f = self.fit.toolfolder
        self.assertEqual(len(f.data["FT_A"].nparray), 2)
        self.assertEqual(list(f.data["FT_epoch_num"].nparray), [1, 3])

    def test_refit_an_epoch_not_fitted(self):
        """Its epoch's row is refitted into, and named (#580)."""
        self.fit.results_all_epochs = True
        self.fit.progress = lambda done, total: (done == 3 and self.fit.omit_last()) or True
        self.fit.run_selection(self.series, channel="A", epochs="all")  # E2 omitted
        self.fit.progress = None
        f = self.fit.toolfolder
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "omitted")
        self.assertEqual(self.fit.open_row(f, self.data[2]), 2)  # its row, NaN
        result = self.fit.save_fit(f, self.data[2])
        self.assertAlmostEqual(result["A"], 12.0, places=3)
        self.assertAlmostEqual(float(f.data["FT_A"].nparray[2]), 12.0, places=3)
        self.assertEqual(float(f.data["FT_Converged"].nparray[2]), 1.0)
        self.assertEqual(str(f.data["FT_data_names"].nparray[2]), self.data[2].path_str)
        self.assertIn("Fit_RecordA2", _curve_names(f))
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "fitted")

    def test_another_channels_array_has_no_open_row(self):
        self.fit.results_all_epochs = True
        self.fit.run_selection(self.series, channel="A", epochs="Set1")  # E1, E3
        f = self.fit.toolfolder
        other = self.folder.new_dataseries("Other", n_channels=1, n_epochs=5, n_points=10)
        data = other.channels["A"].data[0]
        self.assertIsNone(self.fit.open_row(f, data))
        self.assertEqual(self.fit.fit_status(f, data), "absent")
        with self.assertRaises(ValueError):
            self.fit.save_fit(f, data)

    def test_refit_an_omitted_epoch_with_no_row(self):
        """One point per epoch off: Refit makes its row, in epoch order (#580)."""
        self.fit.progress = lambda done, total: (done == 3 and self.fit.omit_last()) or True
        self.fit.run_selection(self.series, channel="A", epochs="all")  # E2 omitted
        self.fit.progress = None
        f = self.fit.toolfolder
        self.assertEqual(len(f.data["FT_A"].nparray), 4)
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "omitted")
        self.assertEqual(self.fit.omitted_row(f, self.data[2]), 2)
        self.assertEqual(self.fit.fit_status(f, self.data[1]), "fitted")
        result = self.fit.save_fit(f, self.data[2])
        self.assertAlmostEqual(result["A"], 12.0, places=3)
        np.testing.assert_allclose(f.data["FT_A"].nparray, [10, 11, 12, 13, 14], rtol=1e-4)
        self.assertEqual(list(f.data["FT_epoch_num"].nparray), [0, 1, 2, 3, 4])
        self.assertEqual([str(n) for n in f.data["FT_data_names"].nparray],
                         [d.path_str for d in self.data])
        self.assertEqual(list(f.data["FT_Converged"].nparray), [1.0] * 5)
        self.assertEqual(len(f.data["FT_err_A"].nparray), 5)
        self.assertIn("Fit_RecordA2", _curve_names(f))
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "fitted")

    def test_a_failed_refit_of_an_omitted_epoch_makes_no_row(self):
        self.fit.progress = lambda done, total: (done == 3 and self.fit.omit_last()) or True
        self.fit.run_selection(self.series, channel="A", epochs="all")
        self.fit.progress = None
        f = self.fit.toolfolder
        self.fit.xbgn, self.fit.xend = 100.0, 200.0  # no points
        with self.assertRaises(ValueError):
            self.fit.save_fit(f, self.data[2])
        self.assertEqual(len(f.data["FT_A"].nparray), 4)

    def test_an_omitted_epoch_with_one_point_per_epoch(self):
        self.fit.results_all_epochs = True
        self.fit.progress = lambda done, total: (done == 3 and self.fit.omit_last()) or True
        self.fit.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(self.fit.fit_status(self.fit.toolfolder, self.data[2]), "omitted")


class TestNMToolFitManual(unittest.TestCase):
    """Fitting by hand (#581): new_results, then save_fit and clear_fit."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.data = self.series.channels["A"].data

    def test_new_results_an_empty_subfolder(self):
        self.nm.command_history.enabled = True
        count = len(self.nm.command_history.buffer)
        asked = []
        self.fit.progress = lambda done, total: asked.append(done) or True
        f = self.fit.new_results(self.series, channel="A", epochs="all")
        self.assertEqual(asked, [])  # nothing fitted: no prompt
        self.assertIs(f, self.fit.toolfolder)
        self.assertEqual(f.name, "Fit_Exp_Record_A_All_0")
        self.assertTrue(np.isnan(f.data["FT_A"].nparray).all())
        self.assertTrue(np.isnan(f.data["FT_Converged"].nparray).all())
        self.assertEqual(len(f.data["FT_A"].nparray), 5)
        self.assertEqual([str(n) for n in f.data["FT_data_names"].nparray],
                         [d.path_str for d in self.data])
        self.assertEqual(list(f.data["FT_epoch_num"].nparray), [0, 1, 2, 3, 4])
        self.assertFalse(any(n.startswith(("Fit_", "Res_")) for n in f.data))
        self.assertTrue(str(list(f.notes)[0]["note"]).endswith("; manual"))
        self.assertTrue(NMToolFit.run_settings(f)["manual"])
        self.assertEqual([self.fit.fit_status(f, d) for d in self.data], ["not fitted"] * 5)
        commands = [e["command"] for e in self.nm.command_history.buffer][count:]
        self.assertEqual(commands, ["nm.fit.new_results(nm.folders['Demo']"
                                    ".dataseries['Record'], channel='A', epochs='all')"])

    def test_an_epoch_set(self):
        f = self.fit.new_results(self.series, channel="A", epochs="Set1")  # E1, E3
        self.assertEqual(f.name, "Fit_Exp_Record_A_S1_0")  # as a run's
        self.assertEqual(list(f.data["FT_epoch_num"].nparray), [1, 3])
        self.assertEqual(self.fit.fit_status(f, self.data[0]), "absent")

    def test_line_has_converged_to_tell_not_fitted(self):
        self.fit.func_name = "line"
        f = self.fit.new_results(self.series, channel="A", epochs="all")
        self.assertIn("FT_Converged", f.data)
        self.assertEqual(self.fit.fit_status(f, self.data[0]), "not fitted")
        self.fit.save_fit(f, self.data[0])
        self.assertEqual(self.fit.fit_status(f, self.data[0]), "fitted")

    def test_save_then_clear(self):
        f = self.fit.new_results(self.series, channel="A", epochs="all")
        result = self.fit.save_fit(f, self.data[2])
        self.assertAlmostEqual(result["A"], 12.0, places=3)
        self.assertAlmostEqual(float(f.data["FT_A"].nparray[2]), 12.0, places=3)
        self.assertEqual(float(f.data["FT_Converged"].nparray[2]), 1.0)
        self.assertIn("Fit_RecordA2", _curve_names(f))  # as Fit Preferences say
        self.assertNotIn("Res_RecordA2", _curve_names(f))  # residuals off
        self.assertTrue(str(list(f.notes)[-1]["note"]).startswith("RecordA2 saved: x"))
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "fitted")
        self.assertEqual(self.fit.fit_status(f, self.data[1]), "not fitted")
        self.fit.clear_fit(f, "RecordA2")
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "cleared")
        self.fit.save_fit(f, self.data[2])  # again
        self.assertEqual(self.fit.fit_status(f, self.data[2]), "fitted")

    def test_refit_is_save_fit(self):
        f = self.fit.new_results(self.series, channel="A", epochs="all")
        self.nm.command_history.enabled = True
        self.fit.refit(f, self.data[1])
        command = self.nm.command_history.buffer[-1]["command"]
        self.assertTrue(command.startswith("nm.fit.save_fit("))


class TestNMToolFitCurveSeries(unittest.TestCase):
    """Fit_ and Res_ arrays as data series (#583), in the folder (#622)."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.data = self.series.channels["A"].data
        self.fit.curves_to = "folder"  # these test the folder (#622, #654)

    @staticmethod
    def _epochs(series):
        return [[d.name for d in ep.data] for ep in series.epochs.values()]

    def test_a_run_makes_fit_and_res_series(self):
        self.fit.results_fit_array = True
        self.fit.results_residuals = True
        self.fit.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(sorted(self.folder.dataseries.keys()),
                         ["Fit_Record", "Record", "Res_Record"])
        series = self.folder.dataseries["Fit_Record"]
        self.assertEqual(list(series.channels.keys()), ["A"])
        self.assertEqual(self._epochs(series), [["Fit_RecordA%d" % i] for i in range(5)])
        self.assertFalse(series.locked)  # its arrays can be cleared

    def test_no_curves_no_series(self):
        self.fit.results_fit_array = False
        self.fit.run_selection(self.series, channel="A", epochs="all")
        self.assertEqual(list(self.folder.dataseries.keys()), ["Record"])
        self.assertEqual(curve_prefixes(self.fit.toolfolder), {})

    def test_clear_and_save_keep_it_in_step(self):
        self.fit.results_fit_array = True
        self.fit.run_selection(self.series, channel="A", epochs="all")
        f = self.fit.toolfolder
        self.nm.command_history.enabled = True
        count = len(self.nm.command_history.buffer)
        self.fit.clear_fit(f, "RecordA1")
        self.assertNotIn("Fit_RecordA1", self.folder.data)
        names = ["Fit_RecordA0", "Fit_RecordA2", "Fit_RecordA3", "Fit_RecordA4"]
        self.assertEqual(self._epochs(self.folder.dataseries["Fit_Record"]),
                         [[n] for n in names])
        self.fit.save_fit(f, self.data[1])
        self.assertEqual(self._epochs(self.folder.dataseries["Fit_Record"]),
                         [["Fit_RecordA%d" % i] for i in range(5)])
        commands = [e["command"] for e in self.nm.command_history.buffer][count:]
        self.assertEqual(len(commands), 2)  # clear_fit, save_fit: no more

    def test_by_hand_in_epoch_order(self):
        self.fit.results_fit_array = True
        f = self.fit.new_results(self.series, channel="A", epochs="all")
        self.assertEqual(list(self.folder.dataseries.keys()), ["Record"])
        self.assertEqual(curve_prefixes(f), {})  # named at its first save
        self.fit.save_fit(f, self.data[3])
        self.fit.save_fit(f, self.data[1])
        self.assertEqual(curve_prefixes(f), {"Fit_": "Fit_"})  # residuals off
        self.assertEqual(self._epochs(self.folder.dataseries["Fit_Record"]),
                         [["Fit_RecordA1"], ["Fit_RecordA3"]])
        series = self.folder.dataseries["Fit_Record"]
        self.fit.save_fit(f, self.data[1])  # saved again: as it was
        self.assertIs(self.folder.dataseries["Fit_Record"], series)


class TestNMToolFitCurvesInFolder(unittest.TestCase):
    """The fit curves and residuals in the folder, not the Fit subfolder
    (#622), named as Main's per-array outputs: Fit_RecordA0, or with the
    next run number, Fit1_RecordA0."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.fit.results_fit_array = True
        self.fit.results_residuals = True
        self.data = self.series.channels["A"].data
        self.fit.curves_to = "folder"  # these test the folder (#622, #654)

    def _run(self, epochs="all"):
        self.fit.run_selection(self.series, channel="A", epochs=epochs)
        return self.fit.toolfolder

    def test_in_the_folder_noted(self):
        f = self._run()
        for i in range(5):
            self.assertIn("Fit_RecordA%d" % i, self.folder.data)
            self.assertIn("Res_RecordA%d" % i, self.folder.data)
        self.assertFalse([n for n in f.data.keys() if n.startswith(("Fit_", "Res_"))])
        self.assertEqual(list(f.dataseries.keys()), [])  # none in the subfolder
        self.assertEqual(curve_prefixes(f), {"Fit_": "Fit_", "Res_": "Res_"})
        self.assertIn("Curves: Fit_ (fit curves), Res_ (residuals)",
                      [str(n["note"]) for n in f.notes])
        curve = self.folder.data["Fit_RecordA2"]
        self.assertTrue(made_by_fit(curve))
        self.assertIn("NMFitCurve(source=RecordA2, func_name='exp', "
                      "subfolder=Fit_Exp_Record_A_All_0)",
                      [str(n["note"]) for n in curve.notes])
        self.assertEqual((curve.xscale.units, curve.yscale.units), ("ms", "mV"))
        self.assertEqual([d.name for d in curve_arrays(f, "Res_")],
                         ["Res_RecordA%d" % i for i in range(5)])

    def test_overwrite_off_the_next_run_number(self):
        first = self._run()
        before = self.folder.data["Fit_RecordA0"].nparray.copy()
        self.fit.func_name = "exp2"
        second = self._run()
        self.assertEqual(curve_prefixes(second), {"Fit_": "Fit1_", "Res_": "Res1_"})
        self.assertIn("Fit1_RecordA0", self.folder.data)
        self.assertIn("Res1_RecordA4", self.folder.data)
        self.assertIn("Fit1_Record", self.folder.dataseries)
        np.testing.assert_array_equal(self.folder.data["Fit_RecordA0"].nparray, before)
        self.assertIs(curve_of(first, "Fit_", "RecordA0"), self.folder.data["Fit_RecordA0"])
        self.assertIs(curve_of(second, "Fit_", "RecordA0"),
                      self.folder.data["Fit1_RecordA0"])
        # Fewer epochs: still the next number (not joined to Fit_Record)
        self.fit.func_name = "exp"
        third = self._run(epochs="Set1")
        self.assertEqual(curve_prefixes(third)["Fit_"], "Fit2_")

    def test_overwrite_on_replaces(self):
        self.fit.overwrite = True
        self._run()
        curve = self.folder.data["Fit_RecordA1"]
        self.data[1].nparray = self.data[1].nparray * 2.0
        f = self._run()
        self.assertEqual(curve_prefixes(f), {"Fit_": "Fit_", "Res_": "Res_"})
        self.assertIs(self.folder.data["Fit_RecordA1"], curve)  # in its place
        self.assertFalse([n for n in self.folder.data.keys() if n.startswith("Fit1_")])
        np.testing.assert_allclose(curve.nparray[0], self.data[1].nparray[0], rtol=1e-3)

    def test_later_saves_use_the_subfolders_names(self):
        manual = self.fit.new_results(self.series, channel="A", epochs="all")
        self.fit.save_fit(manual, self.data[0])  # its first: Fit_, Res_
        run = self._run()  # Overwrite off: Fit1_
        self.assertEqual(curve_prefixes(run)["Fit_"], "Fit1_")
        self.fit.save_fit(manual, self.data[2])
        self.assertIn("Fit_RecordA2", self.folder.data)
        self.assertEqual(curve_prefixes(manual), {"Fit_": "Fit_", "Res_": "Res_"})
        # Clear fit: only its own curve and residuals
        self.fit.clear_fit(manual, "RecordA0")
        self.assertNotIn("Fit_RecordA0", self.folder.data)
        self.assertNotIn("Res_RecordA0", self.folder.data)
        self.assertIn("Fit1_RecordA0", self.folder.data)
        self.assertIsNotNone(self.fit.saved_fit(run, self.data[0]))
        self.assertIsNone(self.fit.saved_fit(manual, self.data[0]))

    def test_never_over_arrays_fit_didnt_make(self):
        mine = self.folder.data.new("Fit_RecordA1", nparray=np.zeros(3))
        f = self._run()  # Fit_ has an array it didn't make: Fit1_
        self.assertEqual(curve_prefixes(f), {"Fit_": "Fit1_", "Res_": "Res1_"})
        np.testing.assert_array_equal(mine.nparray, np.zeros(3))
        self.fit.overwrite = True  # nor with Overwrite on (Fit1_'s are Fit's: replaced)
        self.assertEqual(self.fit.choose_curve_prefixes(
            self.folder, ["Fit_"], ["RecordA1"]), {"Fit_": "Fit1_"})
        # A subfolder's own name, taken since: refused, its row as it was
        self.fit.overwrite = False
        manual = self.fit.new_results(self.series, channel="A", epochs="all")
        self.fit.save_fit(manual, self.data[0])
        own = curve_prefixes(manual)["Fit_"]
        self.folder.data.new(own + "RecordA3", nparray=np.zeros(3))
        with self.assertRaises(ValueError):
            self.fit.save_fit(manual, self.data[3])
        self.assertEqual(self.fit.fit_status(manual, self.data[3]), "not fitted")

    def test_deleting_the_subfolder_keeps_them(self):
        f = self._run()
        self.folder.toolfolders.pop(f.name)
        self.assertIn("Fit_RecordA0", self.folder.data)
        self.assertIn("Fit_Record", self.folder.dataseries)

    def test_delete_curves(self):
        """A subfolder's curves deleted, and their data series; another's kept."""
        from pyneuromatic.tools.nm_tool_fit import curve_series_names, delete_curves
        first, second = self._run(), self._run()
        self.assertEqual(curve_series_names(second), ["Fit1_Record", "Res1_Record"])
        deleted = delete_curves(first)
        self.assertEqual(len(deleted), 10)  # 5 curves, 5 residuals
        self.assertNotIn("Fit_Record", self.folder.dataseries)
        self.assertNotIn("Res_Record", self.folder.dataseries)
        self.assertEqual(curve_prefixes(first), {})  # noted: none
        self.assertEqual(delete_curves(first), [])
        self.assertEqual(len(curve_arrays(second, "Fit_")), 5)
        # The last curve cleared: its data series gone too
        for i in range(5):
            self.fit.clear_fit(second, "RecordA%d" % i)
        self.assertNotIn("Fit1_Record", self.folder.dataseries)

    def test_delete_curves_is_one_command(self):
        """nm.fit.delete_curves: one command, not one per curve (#639); the
        commands, re-run on a fresh manager, give the same result."""
        f = self._run()
        self.nm.command_history.enabled = True
        self.nm.command_history.clear()
        deleted = self.fit.delete_curves(f)
        self.folder.toolfolders.pop(f.name)
        commands = [e["command"] for e in self.nm.command_history.buffer]
        self.assertEqual(commands, [
            "nm.fit.delete_curves(nm.folders['Demo'].toolfolders['%s'])" % f.name,
            "nm.folders['Demo'].toolfolders.pop('%s')" % f.name])
        self.assertEqual(len(deleted), 10)  # 5 curves, 5 residuals
        other, other_folder, other_series = _nm_series()
        other.fit.func_name = "exp"
        other.fit.curves_to = self.fit.curves_to  # as set in setUp
        other.fit.results_fit_array = other.fit.results_residuals = True
        other.fit.run_selection(other_series, channel="A", epochs="all")
        for command in commands:
            exec(command, {"nm": other})
        self.assertFalse([n for n in other_folder.data.keys()
                          if n.startswith(("Fit_", "Res_"))])
        self.assertNotIn("Fit_Record", other_folder.dataseries)
        self.assertNotIn(f.name, other_folder.toolfolders)

    def test_stats_of_the_curves(self):
        self._run()
        self._run()  # Fit1_Record
        self.nm.tool_add("stats")
        self.nm.stats.windows["w0"].func = "max"
        self.nm.stats.run_selection(self.folder.dataseries["Fit_Record"],
                                    channel="A", epochs="all")
        self.nm.stats.run_selection(self.folder.dataseries["Fit1_Record"],
                                    channel="A", epochs="all")
        names = list(self.folder.toolfolders.keys())
        self.assertIn("Stats_Fit_Record_A_All_0", names)
        self.assertIn("Stats_Fit1_Record_A_All_0", names)

    def test_a_relations_arrays(self):
        """A fit of IV_A0 (e.g. a relation's, #614) makes Fit_IV_A0, data
        series Fit_IV_."""
        x = np.arange(200) * 0.25
        for i in range(2):
            self.folder.data.new("IV_A%d" % i, nparray=(5.0 + i) * np.exp(-x / 5.0),
                                 xscale={"delta": 0.25})
        self.folder.data.sets.add("IV", ["IV_A0", "IV_A1"])
        self.fit.run_selection(self.folder, data="IV")
        self.assertIn("Fit_IV_A0", self.folder.data)
        self.assertIn("Fit_IV_", self.folder.dataseries)

    def test_recorded_commands_run_again(self):
        self.nm.command_history.enabled = True
        self.nm.command_history.clear()
        f = self._run()
        self.fit.clear_fit(f, "RecordA1")
        self._run()
        commands = [e["command"] for e in self.nm.command_history.buffer]
        other, other_folder, _series = _nm_series()
        other.fit.func_name = "exp"  # as set before the history was on
        other.fit.curves_to = self.fit.curves_to  # as set in setUp
        other.fit.results_fit_array = other.fit.results_residuals = True
        for command in commands:
            exec(command, {"nm": other})
        mine = sorted(n for n in self.folder.data.keys() if n.startswith(("Fit", "Res")))
        theirs = sorted(n for n in other_folder.data.keys() if n.startswith(("Fit", "Res")))
        self.assertEqual(mine, theirs)
        self.assertNotIn("Fit_RecordA1", theirs)
        np.testing.assert_allclose(other_folder.data["Fit1_RecordA3"].nparray,
                                   self.folder.data["Fit1_RecordA3"].nparray)


class TestNMToolFitOutputPrefix(unittest.TestCase):
    """A run's own prefix for its curves (#638), as Main's output_prefix:
    the residuals' derived from it; suggested otherwise, saying why a prefix
    was skipped."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.fit.results_fit_array = self.fit.results_residuals = True
        self.names = ["RecordA%d" % i for i in range(5)]
        self.fit.curves_to = "folder"  # these test the folder (#622, #654)

    def _run(self):
        self.fit.run_selection(self.series, channel="A", epochs="all")
        return self.fit.toolfolder

    def test_residuals_prefix(self):
        from pyneuromatic.tools.nm_tool_fit import residuals_prefix
        self.assertEqual(residuals_prefix("Fit1_"), "Res1_")
        self.assertEqual(residuals_prefix("FitExp_"), "ResExp_")
        self.assertEqual(residuals_prefix("Exp_"), "Res_Exp_")

    def test_suggested_and_why_skipped(self):
        plan = self.fit.curves_plan(self.folder, self.names)
        self.assertEqual(plan["suggested"], "Fit_")
        self.assertEqual(plan["prefixes"], {"Fit_": "Fit_", "Res_": "Res_"})
        self.assertEqual(plan["names"][:2], ["Fit_RecordA0", "Fit_RecordA1"])
        self.assertEqual(plan["skipped"], [])
        self._run()  # after an earlier fit: Fit1_, nothing to explain
        plan = self.fit.curves_plan(self.folder, self.names)
        self.assertEqual((plan["suggested"], plan["skipped"]), ("Fit1_", []))
        # Arrays Fit didn't make: skipped, and said why
        nm, folder, _series = _nm_series()
        nm.fit.curves_to = "folder"
        folder.data.new("Fit_RecordA0", nparray=np.zeros(3))
        plan = nm.fit.curves_plan(folder, self.names)
        self.assertEqual(plan["suggested"], "Fit1_")
        self.assertEqual(plan["skipped"], [("Fit_", "Fit_RecordA0")])

    def test_a_runs_own_prefix(self):
        self.fit.output_prefix = "FitExp_"
        f = self._run()
        self.assertIsNone(self.fit.output_prefix)  # one run's
        self.assertEqual(curve_prefixes(f), {"Fit_": "FitExp_", "Res_": "ResExp_"})
        self.assertIn("Curves: FitExp_ (fit curves), ResExp_ (residuals)",
                      [str(n["note"]) for n in f.notes])
        self.assertIn("FitExp_RecordA0", self.folder.data)
        self.assertIn("ResExp_RecordA4", self.folder.data)
        self.assertIn("FitExp_Record", self.folder.dataseries)
        self._run()  # the next: suggested again (Fit_ is free)
        self.assertEqual(curve_prefixes(self.fit.toolfolder)["Fit_"], "Fit_")

    def test_refused_before_anything_is_fitted(self):
        mine = self.folder.data.new("Mine_RecordA0", nparray=np.zeros(3))
        self.fit.overwrite = True  # never over arrays Fit didn't make
        self.fit.output_prefix = "Mine_"
        with self.assertRaises(ValueError):
            self._run()
        self.assertEqual(list(self.folder.toolfolders.keys()), [])
        np.testing.assert_array_equal(mine.nparray, np.zeros(3))
        self.fit.overwrite = False
        self._run()  # Fit_
        self.fit.output_prefix = "Fit_"  # another fit's, Overwrite off
        with self.assertRaisesRegex(ValueError, "turn on Overwrite"):
            self._run()
        self.assertEqual(len(self.folder.toolfolders), 1)
        self.fit.overwrite = True  # replaced
        self.fit.output_prefix = "Fit_"
        self._run()
        self.assertEqual(curve_prefixes(self.fit.toolfolder)["Fit_"], "Fit_")

    def test_not_a_prefix(self):
        for bad in ("", "1Fit_", "Fit-1_", "Fit 1"):
            with self.assertRaises(ValueError):
                self.fit.output_prefix = bad
        with self.assertRaises(TypeError):
            self.fit.output_prefix = 3

    def test_a_prefix_not_starting_with_fit(self):
        self.fit.output_prefix = "Exp_"
        f = self._run()
        self.assertEqual(curve_prefixes(f), {"Fit_": "Exp_", "Res_": "Res_Exp_"})

    def test_the_older_note(self):
        """A subfolder noted as #622 wrote it ("Curves: Fit1_, Res1_")."""
        f = self._run()
        f.notes.add("Curves: Fit1_, Res1_")
        self.assertEqual(curve_prefixes(f), {"Fit_": "Fit1_", "Res_": "Res1_"})

    def test_residuals_only(self):
        self.fit.results_fit_array = False
        self.fit.output_prefix = "Exp_"
        f = self._run()
        self.assertEqual(curve_prefixes(f), {"Res_": "Res_Exp_"})
        self.assertIn("Res_Exp_RecordA0", self.folder.data)
        self.assertNotIn("Exp_RecordA0", self.folder.data)

    def test_by_hand_as_before(self):
        """A subfolder made by hand is named at its first save, as before: an
        output prefix is left for the next run."""
        self.fit.output_prefix = "FitExp_"
        manual = self.fit.new_results(self.series, channel="A", epochs="all")
        self.assertEqual(self.fit.output_prefix, "FitExp_")
        self.fit.save_fit(manual, self.series.channels["A"].data[0])
        self.assertEqual(curve_prefixes(manual)["Fit_"], "Fit_")
        self.assertEqual(curve_prefixes(self._run())["Fit_"], "FitExp_")

    def test_recorded_commands_run_again(self):
        self.nm.command_history.enabled = True
        self.nm.command_history.clear()
        self.fit.output_prefix = "FitExp_"
        self._run()
        commands = [e["command"] for e in self.nm.command_history.buffer]
        self.assertEqual(commands[0], "nm.fit.output_prefix = 'FitExp_'")
        other, other_folder, _series = _nm_series()
        other.fit.func_name = "exp"
        other.fit.curves_to = self.fit.curves_to  # as set in setUp
        other.fit.results_fit_array = other.fit.results_residuals = True
        for command in commands:
            exec(command, {"nm": other})
        self.assertIn("FitExp_RecordA0", other_folder.data)
        self.assertIn("ResExp_RecordA0", other_folder.data)


class TestNMToolFitCurvePoints(unittest.TestCase):
    """Fit curves 1000 points by default, evenly spaced, saved with an x
    scale, not the data's length (#648)."""

    N = 60000  # a long recording: 0.05 ms per point, 0 to ~3000 ms

    def setUp(self):
        self.nm = NMManager(quiet=True)
        self.folder = self.nm.folders.new("Demo")
        x = np.arange(self.N) * 0.05
        self.long = self.folder.data.new(
            "LongA0", nparray=2.0 * x + 1.0, xscale={"delta": 0.05, "units": "ms"},
            yscale={"units": "mV"})
        self.fit = self.nm.fit
        self.fit.func_name = "line"
        self.fit.results_residuals = True
        self.fit.curves_to = "folder"  # these test the folder (#622, #654)

    def _run(self, name="LongA0"):
        self.fit.run_selection(self.folder, data=name)
        return self.fit.toolfolder

    def test_the_default_1000_points_with_an_x_scale(self):
        self.assertEqual(self.fit.results_fit_npts, 1000)
        self._run()
        curve = self.folder.data["Fit_LongA0"]
        self.assertEqual(len(curve.nparray), 1000)
        self.assertIsNone(curve.xarray)
        self.assertAlmostEqual(curve.xscale.start, 0.0)
        self.assertAlmostEqual(curve.xscale.start + 999 * curve.xscale.delta,
                               (self.N - 1) * 0.05)
        self.assertEqual((curve.xscale.units, curve.yscale.units), ("ms", "mV"))
        x = curve.xscale.start + curve.xscale.delta * np.arange(1000)
        np.testing.assert_allclose(curve.nparray, 2.0 * x + 1.0, rtol=1e-9)
        # Residuals: still at each data point
        self.assertEqual(len(self.folder.data["Res_LongA0"].nparray), self.N)

    def test_over_the_fit_window(self):
        self.fit.xbgn, self.fit.xend = 100.0, 200.0
        self._run()
        curve = self.folder.data["Fit_LongA0"]
        self.assertAlmostEqual(curve.xscale.start, 100.0)
        self.assertAlmostEqual(curve.xscale.start + 999 * curve.xscale.delta, 200.0)

    def test_extrapolated_over_the_whole_range(self):
        self.fit.xbgn, self.fit.xend = 100.0, 200.0
        self.fit.results_fit_extend = True
        self._run()
        curve = self.folder.data["Fit_LongA0"]
        self.assertEqual(len(curve.nparray), 1000)
        self.assertAlmostEqual(curve.xscale.start, 0.0)
        self.assertAlmostEqual(curve.xscale.start + 999 * curve.xscale.delta,
                               (self.N - 1) * 0.05)

    def test_short_data_drawn_smoothly(self):
        """10 points, a Boltzmann (sigmoid) fit, Points 100: a 100-point
        curve over the data's range, not 10."""
        x = np.arange(10.0)
        self.folder.data.new("ShortA0", nparray=10.0 / (1 + np.exp(-(x - 4.5) / 1.0)),
                             xscale={"delta": 1.0})
        self.fit.func_name = "boltzmann"
        self.fit.results_fit_npts = 100
        self._run("ShortA0")
        curve = self.folder.data["Fit_ShortA0"]
        self.assertEqual(len(curve.nparray), 100)
        self.assertIsNone(curve.xarray)
        self.assertAlmostEqual(curve.xscale.start, 0.0)
        self.assertAlmostEqual(curve.xscale.start + 99 * curve.xscale.delta, 9.0)
        self.assertEqual(len(self.folder.data["Res_ShortA0"].nparray), 10)  # at the data

    def test_zero_the_datas_x(self):
        self.fit.results_fit_npts = 0
        self._run()
        curve = self.folder.data["Fit_LongA0"]
        self.assertEqual(len(curve.nparray), self.N)
        self.assertEqual(len(curve.xarray), self.N)

    def test_an_exp_curve_matches_its_function(self):
        x = np.arange(self.N) * 0.05
        self.folder.data.new("DecayA0", nparray=10.0 * np.exp(-x / 50.0) - 70.0,
                             xscale={"delta": 0.05})
        self.fit.func_name = "exp"
        self._run("DecayA0")
        curve = self.folder.data["Fit_DecayA0"]
        xs = curve.xscale.start + curve.xscale.delta * np.arange(len(curve.nparray))
        np.testing.assert_allclose(curve.nparray, 10.0 * np.exp(-xs / 50.0) - 70.0,
                                   rtol=1e-4)

    def test_replacing_a_curve_with_an_x_array(self):
        """Overwrite: a curve saved with the data's x (0), refitted with
        1000 points, loses its x array."""
        self.fit.overwrite = True
        self.fit.results_fit_npts = 0
        self._run()
        curve = self.folder.data["Fit_LongA0"]
        self.assertIsNotNone(curve.xarray)
        self.fit.results_fit_npts = 1000
        self._run()
        self.assertIs(self.folder.data["Fit_LongA0"], curve)
        self.assertIsNone(curve.xarray)
        self.assertEqual(len(curve.nparray), 1000)

    def test_saving_by_hand_gives_the_same_curve(self):
        self._run()
        run_curve = self.folder.data["Fit_LongA0"].nparray.copy()
        manual = self.fit.new_results(self.folder, data="LongA0")
        self.fit.save_fit(manual, self.long)
        prefix = curve_prefixes(manual)["Fit_"]
        curve = self.folder.data[prefix + "LongA0"]
        self.assertIsNone(curve.xarray)
        np.testing.assert_allclose(curve.nparray, run_curve, rtol=1e-9)


class TestNMToolFitCurvesTo(unittest.TestCase):
    """Where a run saves its curves and residuals (#654): its subfolder
    (curves_to "subfolder", the default) or the folder (#622)."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.fit.results_residuals = True
        self.data = self.series.channels["A"].data

    def _run(self):
        self.fit.run_selection(self.series, channel="A", epochs="all")
        return self.fit.toolfolder

    def test_the_default_the_subfolder(self):
        from pyneuromatic.tools.nm_tool_fit import curve_home, curves_in_subfolder
        self.assertEqual(self.fit.curves_to, "subfolder")
        self.assertEqual(NMToolFitConfig().curves_to, "subfolder")
        f = self._run()
        self.assertIn("Fit_RecordA0", f.data)
        self.assertIn("Res_RecordA4", f.data)
        self.assertEqual(sorted(f.dataseries.keys()), ["Fit_Record", "Res_Record"])
        self.assertFalse([n for n in self.folder.data.keys() if n.startswith(("Fit", "Res"))])
        self.assertEqual(list(self.folder.dataseries.keys()), ["Record"])
        self.assertTrue(curves_in_subfolder(f) and curve_home(f) is f)
        self.assertIn("Curves: Fit_ (fit curves), Res_ (residuals); in the subfolder",
                      [str(n["note"]) for n in f.notes])
        self.assertEqual(len(curve_arrays(f, "Fit_")), 5)
        self.assertIsNotNone(self.fit.saved_fit(f, self.data[2]))
        # A second run: its own subfolder, Fit_ again (no run numbers)
        second = self._run()
        self.assertEqual(curve_prefixes(second), {"Fit_": "Fit_", "Res_": "Res_"})
        self.assertIn("Fit_RecordA0", second.data)

    def test_the_folder(self):
        self.fit.curves_to = "folder"
        self._run()
        self._run()
        self.assertIn("Fit_RecordA0", self.folder.data)
        self.assertIn("Fit1_RecordA0", self.folder.data)

    def test_the_setting(self):
        self.nm.command_history.enabled = True
        self.fit.curves_to = "folder"
        self.assertEqual(self.nm.command_history.buffer[-1]["command"],
                         "nm.fit.curves_to = 'folder'")
        with self.assertRaises(ValueError):
            self.fit.curves_to = "elsewhere"
        with self.assertRaises(TypeError):
            self.fit.curves_to = 1

    def test_save_and_clear_in_the_subfolder(self):
        manual = self.fit.new_results(self.series, channel="A", epochs="all")
        self.fit.save_fit(manual, self.data[1])
        self.assertIn("Fit_RecordA1", manual.data)
        self.assertIn("Fit_Record", manual.dataseries)
        self.assertNotIn("Fit_RecordA1", self.folder.data)
        self.fit.curves_to = "folder"  # changed since: its curves stay where they are
        self.fit.save_fit(manual, self.data[3])
        self.assertIn("Fit_RecordA3", manual.data)
        self.fit.clear_fit(manual, "RecordA1")
        self.assertNotIn("Fit_RecordA1", manual.data)
        self.assertNotIn("Res_RecordA1", manual.data)
        self.assertIn("Fit_RecordA3", manual.data)

    def test_overwrite_replaces_them_with_the_subfolder(self):
        self.fit.overwrite = True
        f = self._run()
        self.data[0].nparray = self.data[0].nparray * 2.0
        again = self._run()
        self.assertIs(again, f)
        self.assertEqual(len(curve_arrays(f, "Fit_")), 5)
        np.testing.assert_allclose(f.data["Fit_RecordA0"].nparray[0],
                                   self.data[0].nparray[0], rtol=1e-3)

    def test_delete_has_nothing_in_the_folder(self):
        from pyneuromatic.tools.nm_tool_fit import curve_series_names, delete_curves
        f = self._run()
        self.assertEqual(curve_series_names(f), [])  # Delete's box: not for these
        self.assertEqual(delete_curves(f), [])
        self.assertIn("Fit_RecordA0", f.data)

    def test_stats_on_a_subfolders_curves(self):
        f = self._run()
        self.nm.tool_add("stats")
        self.nm.stats.windows["w0"].func = "max"
        self.nm.stats.run_selection(f.dataseries["Fit_Record"], channel="A", epochs="all")
        self.assertIn("Stats_Fit_Record_A_All_0", self.folder.toolfolders)

    def test_recorded_commands_run_again(self):
        self.nm.command_history.enabled = True
        self.nm.command_history.clear()
        self.fit.curves_to = "subfolder"
        f = self._run()
        commands = [e["command"] for e in self.nm.command_history.buffer]
        other, other_folder, _series = _nm_series()
        other.fit.func_name = "exp"
        other.fit.results_residuals = True
        other.fit.curves_to = "folder"  # the command sets it back
        for command in commands:
            exec(command, {"nm": other})
        sub = other_folder.toolfolders[f.name]
        self.assertEqual(sorted(n for n in sub.data.keys() if n.startswith(("Fit", "Res"))),
                         sorted(n for n in f.data.keys() if n.startswith(("Fit", "Res"))))


class TestNMToolFitWindow(unittest.TestCase):
    """Each row's window and points (#585): FT_xbgn, FT_xend, FT_n,
    FT_nans; and the X range a saved fit was made with."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.data = self.series.channels["A"].data
        y = np.array(self.data[1].nparray)
        y[20:25] = np.nan  # x 5 to 6: 5 NaNs, in the window
        self.data[1].nparray = y

    def _rows(self, f):
        return [list(f.data[n].nparray) for n in NMToolFit.WINDOW_ARRAYS]

    def test_a_run_saves_each_window(self):
        self.fit.xbgn, self.fit.xend = 2.1, 100.0  # clipped: 2.25 to 49.75
        self.fit.run_selection(self.series, channel="A", epochs="all")
        f = self.fit.toolfolder
        xbgn, xend, n, nans = self._rows(f)
        self.assertEqual(xbgn, [2.25] * 5)
        self.assertEqual(xend, [49.75] * 5)
        self.assertEqual(n, [191, 186, 191, 191, 191])  # NaNs skipped
        self.assertEqual(nans, [0, 5, 0, 0, 0])
        self.assertEqual(f.data["FT_xbgn"].yscale.units, "ms")
        self.assertFalse(f.data["FT_n"].yscale.units)

    def test_save_clear_and_new(self):
        self.fit.run_selection(self.series, channel="A", epochs="all")
        f = self.fit.toolfolder
        self.fit.xbgn, self.fit.xend = 10.0, 20.0
        self.fit.save_fit(f, self.data[2])
        self.assertEqual([r[2] for r in self._rows(f)], [10.0, 20.0, 41.0, 0.0])
        self.fit.clear_fit(f, "RecordA0")
        self.assertTrue(all(np.isnan(r[0]) for r in self._rows(f)))
        g = self.fit.new_results(self.series, channel="A", epochs="all")
        self.assertTrue(np.isnan(self._rows(g)).all())

    def test_save_fit_makes_them_in_an_older_subfolder(self):
        self.fit.run_selection(self.series, channel="A", epochs="all")
        f = self.fit.toolfolder
        for name in NMToolFit.WINDOW_ARRAYS:  # as made before #585
            f.data.pop(name)
        self.fit.save_fit(f, self.data[3])
        xbgn, _xend, n, _nans = self._rows(f)
        self.assertEqual(len(n), 5)
        self.assertTrue(np.isnan([n[i] for i in (0, 1, 2, 4)]).all())
        self.assertEqual((xbgn[3], n[3]), (0.0, 200.0))
        self.assertEqual(f.data["FT_xbgn"].yscale.units, "ms")

    def test_one_point_per_epoch(self):
        self.fit.results_all_epochs = True
        self.fit.run_selection(self.series, channel="A", epochs="Set1")  # E1, E3
        n = list(self.fit.toolfolder.data["FT_n"].nparray)
        self.assertEqual(len(n), 5)
        self.assertTrue(np.isnan([n[i] for i in (0, 2, 4)]).all())
        self.assertEqual((n[1], n[3]), (195.0, 200.0))

    def test_saved_range(self):
        self.fit.xbgn, self.fit.xend = 1.0, 40.0
        self.fit.run_selection(self.series, channel="A", epochs="all")
        f = self.fit.toolfolder
        self.assertEqual(self.fit.saved_range(f, self.data[0]), (1.0, 40.0))  # the run's
        self.fit.xbgn, self.fit.xend = 10.0, float("inf")
        self.fit.save_fit(f, self.data[2])
        self.assertEqual(self.fit.saved_range(f, self.data[2]), (10.0, float("inf")))
        self.assertEqual(self.fit.saved_range(f, self.data[0]), (1.0, 40.0))
        self.fit.clear_fit(f, "RecordA2")
        self.assertIsNone(self.fit.saved_range(f, self.data[2]))


class TestNMToolFitSavedResiduals(unittest.TestCase):
    """A saved fit's residuals (#589): its Res_ array, else data − fit over
    the range it was fitted with."""

    def setUp(self):
        self.nm, self.folder, self.series = _nm_series()
        self.fit = self.nm.fit
        self.fit.func_name = "exp"
        self.data = self.series.channels["A"].data
        rng = np.random.default_rng(0)
        for d in self.data:
            d.nparray = np.asarray(d.nparray) + rng.normal(0, 0.1, 200)

    def test_from_its_res_array(self):
        self.fit.results_residuals = True
        self.fit.run_selection(self.series, channel="A", epochs="all")
        f = self.fit.toolfolder
        saved = self.fit.saved_fit(f, self.data[1])
        res = _curve(f, "Res_RecordA1")
        self.assertTrue(np.array_equal(saved["residuals"], res.nparray))
        self.assertEqual(len(saved["x"]), len(res.nparray))

    def test_from_its_values(self):
        self.fit.results_residuals = False
        self.fit.xbgn, self.fit.xend = 1.0, 40.0
        self.fit.run_selection(self.series, channel="A", epochs="all")
        f = self.fit.toolfolder
        fresh = self.fit.fit_data(self.data[1])
        saved = self.fit.saved_fit(f, self.data[1])
        self.assertEqual(saved["x"][0], 1.0)
        self.assertEqual(saved["x"][-1], 40.0)
        self.assertTrue(np.allclose(saved["residuals"], fresh["residuals"], atol=1e-6))
        # Saved with another range: that range's
        self.fit.xbgn, self.fit.xend = 10.0, 20.0
        self.fit.save_fit(f, self.data[2])
        saved = self.fit.saved_fit(f, self.data[2])
        self.assertEqual((saved["x"][0], saved["x"][-1]), (10.0, 20.0))
