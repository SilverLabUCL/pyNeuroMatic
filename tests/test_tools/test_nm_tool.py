# -*- coding: utf-8 -*-
"""
Tests for NMTool base class.

Part of pyNeuroMatic, a Python implementation of NeuroMatic for analyzing,
acquiring and simulating electrophysiology data.
"""
import math
import unittest

from pyneuromatic.core.nm_manager import NMManager, HIERARCHY_SELECT_KEYS
from pyneuromatic.core.nm_object import NMObject
from pyneuromatic.core.nm_folder import NMFolder
from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_dataseries import NMDataSeries
from pyneuromatic.core.nm_channel import NMChannel
from pyneuromatic.core.nm_epoch import NMEpoch
from pyneuromatic.tools.nm_tool import NMTool
from pyneuromatic.tools.nm_tool_config import NMToolConfig
from pyneuromatic.tools.nm_tool_folder import NMToolFolder

QUIET = True


class TestNMToolInit(unittest.TestCase):
    """Tests for NMTool initialization."""

    def test_init_creates_select_dict(self):
        tool = NMTool()
        self.assertIsInstance(tool._select, dict)
        self.assertEqual(set(tool._select.keys()), set(HIERARCHY_SELECT_KEYS))

    def test_init_all_values_none(self):
        tool = NMTool()
        for tier in HIERARCHY_SELECT_KEYS:
            self.assertIsNone(tool._select[tier])


class TestToolfolderPrefix(unittest.TestCase):
    """Each tool says the prefix of the subfolders it lists (#494)."""

    def test_stats_prefix(self):
        from pyneuromatic.tools.nm_tool import toolfolder_prefix
        from pyneuromatic.tools.nm_tool_stats import NMToolStats
        self.assertEqual(NMToolStats.TOOLFOLDER_PREFIX, "Stats_")
        self.assertEqual(toolfolder_prefix("Stats_Record_A_All_0"), "Stats_")
        self.assertEqual(toolfolder_prefix("Spike_Record_A_0"), "Spike_")  # #526
        self.assertIsNone(toolfolder_prefix("Results"))
        self.assertIsNone(NMTool.TOOLFOLDER_PREFIX)


class TestNMToolProperties(unittest.TestCase):
    """Tests for NMTool read-only properties."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        self.tool = NMTool()

        # Create test objects
        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("test_folder")
        assert isinstance(self.folder, NMFolder)

        self.data = self.folder.data.new("test_data")
        assert isinstance(self.data, NMData)

        self.dataseries = self.folder.dataseries.new("test_ds")
        assert isinstance(self.dataseries, NMDataSeries)

        self.channel = self.dataseries.channels.new("A")
        assert isinstance(self.channel, NMChannel)

        self.epoch = self.dataseries.epochs.new("E0")
        assert isinstance(self.epoch, NMEpoch)

    def test_folder_property_returns_none_when_empty(self):
        self.assertIsNone(self.tool.folder)

    def test_folder_property_returns_folder(self):
        self.tool._select["folder"] = self.folder
        self.assertIs(self.tool.folder, self.folder)

    def test_folder_property_returns_none_for_wrong_type(self):
        self.tool._select["folder"] = self.data  # Wrong type
        self.assertIsNone(self.tool.folder)

    def test_data_property_returns_none_when_empty(self):
        self.assertIsNone(self.tool.data)

    def test_data_property_returns_data(self):
        self.tool._select["data"] = self.data
        self.assertIs(self.tool.data, self.data)

    def test_data_property_returns_none_for_wrong_type(self):
        self.tool._select["data"] = self.folder  # Wrong type
        self.assertIsNone(self.tool.data)

    def test_dataseries_property_returns_none_when_empty(self):
        self.assertIsNone(self.tool.dataseries)

    def test_dataseries_property_returns_dataseries(self):
        self.tool._select["dataseries"] = self.dataseries
        self.assertIs(self.tool.dataseries, self.dataseries)

    def test_dataseries_property_returns_none_for_wrong_type(self):
        self.tool._select["dataseries"] = self.folder  # Wrong type
        self.assertIsNone(self.tool.dataseries)

    def test_channel_property_returns_none_when_empty(self):
        self.assertIsNone(self.tool.channel)

    def test_channel_property_returns_channel(self):
        self.tool._select["channel"] = self.channel
        self.assertIs(self.tool.channel, self.channel)

    def test_channel_property_returns_none_for_wrong_type(self):
        self.tool._select["channel"] = self.folder  # Wrong type
        self.assertIsNone(self.tool.channel)

    def test_epoch_property_returns_none_when_empty(self):
        self.assertIsNone(self.tool.epoch)

    def test_epoch_property_returns_epoch(self):
        self.tool._select["epoch"] = self.epoch
        self.assertIs(self.tool.epoch, self.epoch)

    def test_epoch_property_returns_none_for_wrong_type(self):
        self.tool._select["epoch"] = self.folder  # Wrong type
        self.assertIsNone(self.tool.epoch)

    def test_toolfolder_property_returns_none_when_empty(self):
        self.assertIsNone(self.tool.toolfolder)

    def test_toolfolder_property_returns_toolfolder(self):
        tf = self.folder.toolfolders.new("Spike_0")
        self.tool._select["toolfolder"] = tf
        self.assertIs(self.tool.toolfolder, tf)

    def test_toolfolder_property_returns_none_for_wrong_type(self):
        self.tool._select["toolfolder"] = self.folder  # Wrong type
        self.assertIsNone(self.tool.toolfolder)


class TestNMToolSelectValues(unittest.TestCase):
    """Tests for NMTool select_values property."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        self.tool = NMTool()

        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("test_folder")
        assert isinstance(self.folder, NMFolder)

        self.dataseries = self.folder.dataseries.new("test_ds")
        assert isinstance(self.dataseries, NMDataSeries)

        self.channel = self.dataseries.channels.new("A")
        self.epoch = self.dataseries.epochs.new("E0")

    def test_select_values_getter_returns_copy(self):
        values = self.tool.select_values
        self.assertIsNot(values, self.tool._select)

    def test_select_values_getter_has_all_tiers(self):
        values = self.tool.select_values
        self.assertEqual(set(values.keys()), set(HIERARCHY_SELECT_KEYS))

    def test_select_values_getter_returns_current_values(self):
        self.tool._select["folder"] = self.folder
        self.tool._select["dataseries"] = self.dataseries

        values = self.tool.select_values
        self.assertIs(values["folder"], self.folder)
        self.assertIs(values["dataseries"], self.dataseries)
        self.assertIsNone(values["data"])

    def test_select_values_setter_updates_values(self):
        values = {
            "folder": self.folder,
            "dataseries": self.dataseries,
            "channel": self.channel,
            "epoch": self.epoch,
        }
        self.tool.select_values = values

        self.assertIs(self.tool._select["folder"], self.folder)
        self.assertIs(self.tool._select["dataseries"], self.dataseries)
        self.assertIs(self.tool._select["channel"], self.channel)
        self.assertIs(self.tool._select["epoch"], self.epoch)

    def test_select_values_setter_partial_update(self):
        # Set initial value
        self.tool._select["folder"] = self.folder

        # Partial update (only dataseries)
        self.tool.select_values = {"dataseries": self.dataseries}

        # folder should remain, dataseries should be updated
        self.assertIs(self.tool._select["folder"], self.folder)
        self.assertIs(self.tool._select["dataseries"], self.dataseries)

    def test_select_values_setter_ignores_unknown_keys(self):
        values = {
            "folder": self.folder,
            "unknown_key": "ignored",
        }
        self.tool.select_values = values

        self.assertIs(self.tool._select["folder"], self.folder)
        self.assertNotIn("unknown_key", self.tool._select)

    def test_select_values_setter_allows_none(self):
        self.tool._select["folder"] = self.folder

        self.tool.select_values = {"folder": None}

        self.assertIsNone(self.tool._select["folder"])


class TestNMToolSelectKeys(unittest.TestCase):
    """Tests for NMTool select_keys property."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        self.tool = NMTool()

        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("test_folder")
        assert isinstance(self.folder, NMFolder)

        self.dataseries = self.folder.dataseries.new("test_ds")

    def test_select_keys_returns_none_for_empty(self):
        keys = self.tool.select_keys
        for tier in HIERARCHY_SELECT_KEYS:
            self.assertIsNone(keys[tier])

    def test_select_keys_returns_names(self):
        self.tool._select["folder"] = self.folder
        self.tool._select["dataseries"] = self.dataseries

        keys = self.tool.select_keys
        self.assertEqual(keys["folder"], "test_folder")
        self.assertEqual(keys["dataseries"], "test_ds")
        self.assertIsNone(keys["data"])
        self.assertIsNone(keys["channel"])
        self.assertIsNone(keys["epoch"])

    def test_select_keys_has_all_tiers(self):
        keys = self.tool.select_keys
        self.assertEqual(set(keys.keys()), set(HIERARCHY_SELECT_KEYS))


class TestNMToolRunMethods(unittest.TestCase):
    """Tests for NMTool run methods."""

    def test_run_init_returns_true(self):
        tool = NMTool()
        self.assertTrue(tool.run_init())

    def test_run_returns_true(self):
        tool = NMTool()
        self.assertTrue(tool.run())

    def test_run_finish_returns_true(self):
        tool = NMTool()
        self.assertTrue(tool.run_finish())


class TestNMToolRunAll(unittest.TestCase):
    """Tests for NMTool.run_all()."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("test_folder")
        assert isinstance(self.folder, NMFolder)
        self.dataseries = self.folder.dataseries.new("test_ds")
        assert isinstance(self.dataseries, NMDataSeries)
        self.channel = self.dataseries.channels.new("A")
        self.epoch = self.dataseries.epochs.new("E0")

    def _make_target(self):
        return {
            "folder": self.folder,
            "dataseries": self.dataseries,
            "channel": self.channel,
            "epoch": self.epoch,
        }

    def test_run_all_empty_targets_returns_true(self):
        tool = NMTool()
        result = tool.run_all([])
        self.assertTrue(result)

    def test_run_all_empty_targets_calls_init_and_finish(self):
        calls = []

        class TrackTool(NMTool):
            def run_init(self):
                calls.append("init")
                return True

            def run(self):
                calls.append("run")
                return True

            def run_finish(self):
                calls.append("finish")
                return True

        tool = TrackTool()
        tool.run_all([])
        self.assertEqual(calls, ["init", "finish"])

    def test_run_all_calls_run_for_each_target(self):
        run_count = []

        class CountTool(NMTool):
            def run(self):
                run_count.append(1)
                return True

        tool = CountTool()
        targets = [self._make_target(), self._make_target(), self._make_target()]
        tool.run_all(targets)
        self.assertEqual(len(run_count), 3)

    def test_run_all_sets_selection_before_each_run(self):
        seen_folders = []

        class CaptureTool(NMTool):
            def run(self):
                seen_folders.append(self.folder)
                return True

        tool = CaptureTool()
        tool.run_all([self._make_target()])
        self.assertEqual(len(seen_folders), 1)
        self.assertIs(seen_folders[0], self.folder)

    def test_run_all_stops_early_if_run_returns_false(self):
        run_count = []

        class StopAfterOneTool(NMTool):
            def run(self):
                run_count.append(1)
                return False  # stop after first

        tool = StopAfterOneTool()
        targets = [self._make_target(), self._make_target(), self._make_target()]
        tool.run_all(targets)
        self.assertEqual(len(run_count), 1)

    def test_run_all_still_calls_run_finish_after_early_stop(self):
        calls = []

        class StopTool(NMTool):
            def run(self):
                return False

            def run_finish(self):
                calls.append("finish")
                return True

        tool = StopTool()
        tool.run_all([self._make_target()])
        self.assertIn("finish", calls)

    def test_run_all_returns_false_if_run_init_returns_false(self):
        class BadInitTool(NMTool):
            def run_init(self):
                return False

        tool = BadInitTool()
        result = tool.run_all([self._make_target()])
        self.assertFalse(result)

    def test_run_all_skips_run_if_run_init_returns_false(self):
        run_count = []

        class BadInitTool(NMTool):
            def run_init(self):
                return False

            def run(self):
                run_count.append(1)
                return True

        tool = BadInitTool()
        tool.run_all([self._make_target()])
        self.assertEqual(len(run_count), 0)

    def test_run_all_returns_run_finish_result(self):
        class FinishFalseTool(NMTool):
            def run_finish(self):
                return False

        tool = FinishFalseTool()
        result = tool.run_all([])
        self.assertFalse(result)

    def test_run_all_order_init_run_finish(self):
        calls = []

        class OrderTool(NMTool):
            def run_init(self):
                calls.append("init")
                return True

            def run(self):
                calls.append("run")
                return True

            def run_finish(self):
                calls.append("finish")
                return True

        tool = OrderTool()
        tool.run_all([self._make_target()])
        self.assertEqual(calls, ["init", "run", "finish"])

    def test_run_all_multiple_targets_order(self):
        calls = []

        class OrderTool(NMTool):
            def run_init(self):
                calls.append("init")
                return True

            def run(self):
                calls.append("run")
                return True

            def run_finish(self):
                calls.append("finish")
                return True

        tool = OrderTool()
        tool.run_all([self._make_target(), self._make_target()])
        self.assertEqual(calls, ["init", "run", "run", "finish"])


class TestNMToolSubclass(unittest.TestCase):
    """Tests for NMTool subclassing."""

    def test_subclass_can_override_run(self):
        class CustomTool(NMTool):
            def __init__(self):
                super().__init__()
                self.run_finished = False

            def run(self) -> bool:
                self.run_finished = True
                return True

        tool = CustomTool()
        self.assertFalse(tool.run_finished)
        result = tool.run()
        self.assertTrue(result)
        self.assertTrue(tool.run_finished)

    def test_subclass_can_access_selection(self):
        nm = NMManager(quiet=QUIET)
        assert nm.folders is not None
        folder = nm.folders.new("test_folder")
        assert isinstance(folder, NMFolder)

        class CustomTool(NMTool):
            def run(self) -> bool:
                return self.folder is not None

        tool = CustomTool()
        tool._select["folder"] = folder

        self.assertTrue(tool.run())
        self.assertEqual(tool.folder.name, "test_folder")

    def test_subclass_run_init_called_before_run(self):
        call_order = []

        class CustomTool(NMTool):
            def run_init(self) -> bool:
                call_order.append("init")
                return True

            def run(self) -> bool:
                call_order.append("run")
                return True

            def run_finish(self) -> bool:
                call_order.append("finish")
                return True

        tool = CustomTool()
        tool.run_init()
        tool.run()
        tool.run_finish()

        self.assertEqual(call_order, ["init", "run", "finish"])


class TestNMToolIntegration(unittest.TestCase):
    """Integration tests with NMManager."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("test_folder")
        assert isinstance(self.folder, NMFolder)

        self.dataseries = self.folder.dataseries.new("test_ds")
        assert isinstance(self.dataseries, NMDataSeries)

        self.channel = self.dataseries.channels.new("A")
        self.epoch = self.dataseries.epochs.new("E0")

    def test_tool_receives_manager_selection(self):
        tool = NMTool()

        # Get selection from manager and set on tool
        tool.select_values = self.nm.select_values

        # Tool should have the same selection as manager
        self.assertEqual(
            tool.select_keys["folder"],
            self.nm.select_keys["folder"]
        )

    def test_select_values_roundtrip(self):
        tool = NMTool()

        # Set values
        original = {
            "folder": self.folder,
            "dataseries": self.dataseries,
            "channel": self.channel,
            "epoch": self.epoch,
        }
        tool.select_values = original

        # Get values back
        retrieved = tool.select_values

        # Verify all set values are correct
        self.assertIs(retrieved["folder"], self.folder)
        self.assertIs(retrieved["dataseries"], self.dataseries)
        self.assertIs(retrieved["channel"], self.channel)
        self.assertIs(retrieved["epoch"], self.epoch)


class TestNMToolRunMeta(unittest.TestCase):
    """Tests for NMTool.run_meta populated by run_all()."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("test_folder")
        assert isinstance(self.folder, NMFolder)
        self.dataseries = self.folder.dataseries.new("test_ds")
        assert isinstance(self.dataseries, NMDataSeries)
        self.channel = self.dataseries.channels.new("A")
        self.epoch0 = self.dataseries.epochs.new("E0")
        self.epoch1 = self.dataseries.epochs.new("E1")

    def _make_target(self, epoch=None):
        return {
            "folder": self.folder,
            "dataseries": self.dataseries,
            "channel": self.channel,
            "epoch": epoch if epoch is not None else self.epoch0,
        }

    def test_run_meta_empty_before_run_all(self):
        tool = NMTool()
        self.assertEqual(tool.run_meta, {})

    def test_run_meta_returns_copy(self):
        tool = NMTool()
        tool.run_all([])
        meta1 = tool.run_meta
        meta1["injected"] = True
        self.assertNotIn("injected", tool.run_meta)

    def test_run_meta_has_date_after_run_all(self):
        tool = NMTool()
        tool.run_all([])
        self.assertIn("date", tool.run_meta)
        self.assertIsInstance(tool.run_meta["date"], str)
        self.assertGreater(len(tool.run_meta["date"]), 0)

    def test_run_meta_run_keys_empty_without_run_keys(self):
        tool = NMTool()
        tool.run_all([self._make_target()])
        self.assertEqual(tool.run_meta["run_keys"], {})

    def test_run_meta_run_keys_stored_from_run_keys(self):
        tool = NMTool()
        run_keys = {"folder": "test_folder", "dataseries": "test_ds",
                    "channel": "A", "epoch": "Set1"}
        tool.run_all([self._make_target()], run_keys=run_keys)
        self.assertEqual(tool.run_meta["run_keys"]["epoch"], "Set1")
        self.assertEqual(tool.run_meta["run_keys"]["channel"], "A")

    def test_run_meta_run_keys_epoch_all(self):
        tool = NMTool()
        run_keys = {"folder": "test_folder", "dataseries": "test_ds",
                    "channel": "A", "epoch": "all"}
        tool.run_all([self._make_target()], run_keys=run_keys)
        self.assertEqual(tool.run_meta["run_keys"]["epoch"], "all")

    def test_run_meta_run_keys_channel_set(self):
        tool = NMTool()
        run_keys = {"folder": "test_folder", "dataseries": "test_ds",
                    "channel": "ChanSet1", "epoch": "all"}
        tool.run_all([self._make_target()], run_keys=run_keys)
        self.assertEqual(tool.run_meta["run_keys"]["channel"], "ChanSet1")

    def test_run_meta_run_keys_is_copy(self):
        tool = NMTool()
        run_keys = {"folder": "f", "dataseries": "ds", "channel": "A", "epoch": "all"}
        tool.run_all([self._make_target()], run_keys=run_keys)
        tool.run_meta["run_keys"]["injected"] = True  # mutate the returned copy
        self.assertNotIn("injected", tool.run_meta["run_keys"])

    def test_run_meta_epochs_empty_for_no_targets(self):
        tool = NMTool()
        tool.run_all([])
        self.assertEqual(tool.run_meta["epochs"], [])

    def test_run_meta_epochs_accumulates_from_targets(self):
        tool = NMTool()
        targets = [self._make_target(self.epoch0), self._make_target(self.epoch1)]
        tool.run_all(targets)
        self.assertEqual(tool.run_meta["epochs"], ["E0", "E1"])

    def test_run_meta_epochs_no_duplicates(self):
        tool = NMTool()
        # Same epoch repeated twice (e.g. multiple channels)
        targets = [self._make_target(self.epoch0), self._make_target(self.epoch0)]
        tool.run_all(targets)
        self.assertEqual(tool.run_meta["epochs"], ["E0"])

    def test_run_meta_epochs_preserves_order(self):
        tool = NMTool()
        targets = [self._make_target(self.epoch1), self._make_target(self.epoch0)]
        tool.run_all(targets)
        self.assertEqual(tool.run_meta["epochs"], ["E1", "E0"])

    def test_run_meta_channels_accumulates_from_targets(self):
        tool = NMTool()
        channel_b = self.dataseries.channels.new("B")
        t0 = {**self._make_target(self.epoch0), "channel": self.channel}
        t1 = {**self._make_target(self.epoch0), "channel": channel_b}
        tool.run_all([t0, t1])
        self.assertEqual(tool.run_meta["channels"], ["A", "B"])

    def test_run_meta_folders_accumulates_from_targets(self):
        tool = NMTool()
        targets = [self._make_target(self.epoch0)]
        tool.run_all(targets)
        self.assertIn("test_folder", tool.run_meta["folders"])

    def test_run_meta_dataseries_accumulates_from_targets(self):
        tool = NMTool()
        targets = [self._make_target(self.epoch0)]
        tool.run_all(targets)
        self.assertIn("test_ds", tool.run_meta["dataseries"])

    def test_run_meta_has_toolfolders_key(self):
        tool = NMTool()
        tool.run_all([])
        self.assertIn("toolfolders", tool.run_meta)
        self.assertIsInstance(tool.run_meta["toolfolders"], list)

    def test_run_meta_toolfolders_accumulates_from_targets(self):
        tool = NMTool()
        tf = self.folder.toolfolders.new("Spike_0")
        target = {**self._make_target(self.epoch0), "toolfolder": tf}
        tool.run_all([target])
        self.assertIn("Spike_0", tool.run_meta["toolfolders"])

    def test_run_meta_toolfolders_no_duplicates(self):
        tool = NMTool()
        tf = self.folder.toolfolders.new("Spike_0")
        t0 = {**self._make_target(self.epoch0), "toolfolder": tf}
        t1 = {**self._make_target(self.epoch1), "toolfolder": tf}
        tool.run_all([t0, t1])
        self.assertEqual(tool.run_meta["toolfolders"], ["Spike_0"])

    def test_run_meta_accessible_from_run_finish(self):
        captured = {}

        class CaptureTool(NMTool):
            def run_finish(self):
                captured.update(self.run_meta)
                return True

        tool = CaptureTool()
        run_keys = {"folder": "f", "dataseries": "ds", "channel": "A", "epoch": "Set1"}
        targets = [self._make_target(self.epoch0), self._make_target(self.epoch1)]
        tool.run_all(targets, run_keys=run_keys)

        self.assertEqual(captured["run_keys"]["epoch"], "Set1")
        self.assertEqual(captured["epochs"], ["E0", "E1"])
        self.assertIn("date", captured)

    def test_run_meta_accessible_from_run_init(self):
        captured = {}

        class CaptureTool(NMTool):
            def run_init(self):
                captured.update(self.run_meta)
                return True

        tool = CaptureTool()
        run_keys = {"folder": "f", "dataseries": "ds", "channel": "A", "epoch": "Set1"}
        tool.run_all([self._make_target()], run_keys=run_keys)

        self.assertEqual(captured["run_keys"]["epoch"], "Set1")
        self.assertIn("date", captured)

    def test_run_meta_reset_on_each_run_all(self):
        tool = NMTool()
        run_keys1 = {"folder": "f", "dataseries": "ds", "channel": "A", "epoch": "Set1"}
        run_keys2 = {"folder": "f", "dataseries": "ds", "channel": "A", "epoch": "Set2"}
        tool.run_all([self._make_target(self.epoch0)], run_keys=run_keys1)
        tool.run_all([self._make_target(self.epoch1)], run_keys=run_keys2)
        self.assertEqual(tool.run_meta["run_keys"]["epoch"], "Set2")
        self.assertEqual(tool.run_meta["epochs"], ["E1"])

    def test_run_meta_epochs_not_accumulated_across_runs(self):
        tool = NMTool()
        tool.run_all([self._make_target(self.epoch0)])
        tool.run_all([self._make_target(self.epoch1)])
        # Second run should only have epoch1, not epoch0
        self.assertEqual(tool.run_meta["epochs"], ["E1"])


class TestNMManagerRunConfig(unittest.TestCase):
    """Tests for NMManager.__run_config passed to run_all via run_tool."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("folder0")
        assert isinstance(self.folder, NMFolder)
        self.dataseries = self.folder.dataseries.new("Record")
        assert isinstance(self.dataseries, NMDataSeries)
        self.channel = self.dataseries.channels.new("A")
        self.epoch0 = self.dataseries.epochs.new("E0")
        self.epoch1 = self.dataseries.epochs.new("E1")

    def test_run_tool_passes_epoch_set_in_run_meta(self):
        captured = {}

        class CaptureTool(NMTool):
            def run_finish(self):
                captured.update(self.run_meta)
                return True

        self.nm.tool_add("mytool", CaptureTool(), select=True)
        self.nm.run_keys_set({
            "folder": "selected",
            "dataseries": "selected",
            "channel": "selected",
            "epoch": "all",
        })
        self.nm.run_tool()
        self.assertEqual(captured["run_keys"]["epoch"], "all")

    def test_run_tool_run_meta_epochs_match_targets(self):
        captured = {}

        class CaptureTool(NMTool):
            def run_finish(self):
                captured["epochs"] = list(self.run_meta["epochs"])
                return True

        self.nm.tool_add("mytool", CaptureTool(), select=True)
        self.nm.run_keys_set({
            "folder": "selected",
            "dataseries": "selected",
            "channel": "selected",
            "epoch": "all",
        })
        self.nm.run_tool()
        self.assertIn("E0", captured["epochs"])
        self.assertIn("E1", captured["epochs"])

    def test_run_reset_all_clears_run_meta_epoch_set(self):
        captured = {}

        class CaptureTool(NMTool):
            def run_finish(self):
                captured.update(self.run_meta)
                return True

        self.nm.tool_add("mytool", CaptureTool(), select=True)
        self.nm.run_keys_set({
            "folder": "selected",
            "dataseries": "selected",
            "channel": "selected",
            "epoch": "all",
        })
        self.nm.run_reset_all()
        # After reset, run_config is None so epoch_set should be None
        self.nm.run_tool()
        self.assertEqual(captured.get("run_keys"), {})


class TestNMToolMakeToolfolder(unittest.TestCase):
    """Tests for NMTool._make_toolfolder()."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("folder0")
        assert isinstance(self.folder, NMFolder)
        self.tool = NMTool()
        self.tool._select["folder"] = self.folder

    def test_returns_nmtoolfolder(self):
        tf = self.tool._make_toolfolder("Stats")
        self.assertIsInstance(tf, NMToolFolder)

    def test_prefix_only_name(self):
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_0")

    def test_prefix_with_dataseries(self):
        ds = self.folder.dataseries.new("Record")
        self.tool._select["dataseries"] = ds
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_Record_0")

    def test_prefix_with_channel(self):
        self.tool._select["channel"] = NMChannel(name="A")
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_A_0")

    def test_prefix_with_dataseries_and_channel(self):
        ds = self.folder.dataseries.new("Record")
        self.tool._select["dataseries"] = ds
        self.tool._select["channel"] = NMChannel(name="A")
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_Record_A_0")

    def test_epoch_set_included_when_present(self):
        ds = self.folder.dataseries.new("Record")
        self.tool._select["dataseries"] = ds
        self.tool._select["channel"] = NMChannel(name="A")
        self.tool._run_meta = {"run_keys": {"epoch": "Set1"}}
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_Record_A_S1_0")

    def test_epoch_set_all_included(self):
        self.tool._run_meta = {"run_keys": {"epoch": "All"}}
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_All_0")

    def test_epoch_set_omitted_when_empty_string(self):
        self.tool._run_meta = {"run_keys": {"epoch": ""}}
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_0")

    def test_epoch_set_omitted_when_not_in_run_keys(self):
        self.tool._run_meta = {"run_keys": {}}
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_0")

    def _named(self, run_keys, epochs=None):
        """The subfolder name for a Record / A run with *run_keys*."""
        from pyneuromatic.core.nm_dataseries import NMDataSeries
        ds = self.folder.dataseries.new("Record") if "Record" not in self.folder.dataseries \
            else self.folder.dataseries["Record"]
        self.tool._select["dataseries"] = ds
        self.tool._select["channel"] = NMChannel(name="A")
        self.tool._run_meta = {"run_keys": run_keys, "epochs": epochs or []}
        return self.tool._make_toolfolder("Stats").name

    def test_epoch_selection_codes(self):
        self.assertEqual(self._named({"epoch": "all"}), "Stats_Record_A_All_0")
        self.assertEqual(self._named({"epoch": "Set1"}), "Stats_Record_A_S1_0")
        self.assertEqual(self._named({"epoch": "SetX"}), "Stats_Record_A_SX_0")
        self.assertEqual(self._named({"epoch": "Set12"}), "Stats_Record_A_S12_0")
        self.assertEqual(self._named({"epoch": "group0"}), "Stats_Record_A_G0_0")
        self.assertEqual(self._named({"epoch": None, "group": 2}), "Stats_Record_A_G2_0")
        self.assertEqual(self._named({"epoch": "all", "group": 1}), "Stats_Record_A_G1_0")
        self.assertEqual(self._named({"epoch": "Set1", "group": 0, "group_operator": "AND"}),
                         "Stats_Record_A_S1andG0_0")
        self.assertEqual(self._named({"epoch": "Set1", "group": 0, "group_operator": "OR"}),
                         "Stats_Record_A_S1orG0_0")

    def test_current_epoch_code(self):
        ds = self.folder.dataseries.new("Record")
        ds.epochs.new("E3")
        self.assertEqual(self._named({"epoch": "E3"}), "Stats_Record_A_E3_0")
        self.assertEqual(self._named({"epoch": "selected"}, epochs=["E3"]),
                         "Stats_Record_A_E3_1")

    def test_named_set_is_cut_to_8_characters(self):
        self.assertEqual(self._named({"epoch": "StableAccessCells"}),
                         "Stats_Record_A_StableAc_0")

    def test_data_set_code(self):
        self.folder.data.sets.add("Set2")
        self.tool._run_meta = {"run_keys": {"data": "Set2"}}
        self.assertEqual(self.tool._make_toolfolder("Stats").name, "Stats_S2_0")
        # A data array's name (not a set) adds nothing
        self.tool._run_meta = {"run_keys": {"data": "RecordA0"}}
        self.assertEqual(self.tool._make_toolfolder("Stats").name, "Stats_0")

    def test_set_code(self):
        from pyneuromatic.tools.nm_tool import set_code
        names = ("Set0", "set3", "SetX", "Set12", "Settle", "Mine", "Set")
        self.assertEqual([set_code(n) for n in names],
                         ["S0", "S3", "SX", "S12", "Settle", "Mine", "Set"])

    def test_second_call_increments_n(self):
        self.tool._make_toolfolder("Stats")
        tf = self.tool._make_toolfolder("Stats")
        self.assertEqual(tf.name, "Stats_1")

    def test_overwrite_reuses_n0(self):
        self.tool._make_toolfolder("Stats", overwrite=True)
        tf = self.tool._make_toolfolder("Stats", overwrite=True)
        self.assertEqual(tf.name, "Stats_0")

    def test_different_prefixes_are_independent(self):
        tf_stats = self.tool._make_toolfolder("Stats")
        tf_spike = self.tool._make_toolfolder("Spike")
        self.assertEqual(tf_stats.name, "Stats_0")
        self.assertEqual(tf_spike.name, "Spike_0")


class TestNMToolOutputFlags(unittest.TestCase):
    """Tests for the 5 shared output flags on NMTool base class."""

    def setUp(self):
        self.tool = NMTool()

    # --- defaults ---

    def test_ignore_nans_default(self):
        self.assertTrue(self.tool.ignore_nans)

    def test_overwrite_default(self):
        self.assertFalse(self.tool.overwrite)

    def test_results_to_history_default(self):
        self.assertFalse(self.tool.results_to_history)

    def test_results_to_cache_default(self):
        self.assertTrue(self.tool.results_to_cache)

    def test_results_to_numpy_default(self):
        self.assertFalse(self.tool.results_to_numpy)

    # --- ignore_nans ---

    def test_ignore_nans_set_false(self):
        self.tool.ignore_nans = False
        self.assertFalse(self.tool.ignore_nans)

    def test_ignore_nans_set_true(self):
        self.tool.ignore_nans = False
        self.tool.ignore_nans = True
        self.assertTrue(self.tool.ignore_nans)

    def test_ignore_nans_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.tool.ignore_nans = 1

    def test_ignore_nans_rejects_none(self):
        with self.assertRaises(TypeError):
            self.tool.ignore_nans = None

    # --- overwrite ---

    def test_overwrite_set_true(self):
        self.tool.overwrite = True
        self.assertTrue(self.tool.overwrite)

    def test_overwrite_set_false(self):
        self.tool.overwrite = True
        self.tool.overwrite = False
        self.assertFalse(self.tool.overwrite)

    def test_overwrite_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.tool.overwrite = 1

    # --- results_to_history ---

    def test_results_to_history_set_true(self):
        self.tool.results_to_history = True
        self.assertTrue(self.tool.results_to_history)

    def test_results_to_history_set_false(self):
        self.tool.results_to_history = True
        self.tool.results_to_history = False
        self.assertFalse(self.tool.results_to_history)

    def test_results_to_history_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.tool.results_to_history = 1

    def test_results_to_history_rejects_none(self):
        with self.assertRaises(TypeError):
            self.tool.results_to_history = None

    # --- results_to_cache ---

    def test_results_to_cache_set_false(self):
        self.tool.results_to_cache = False
        self.assertFalse(self.tool.results_to_cache)

    def test_results_to_cache_set_true(self):
        self.tool.results_to_cache = False
        self.tool.results_to_cache = True
        self.assertTrue(self.tool.results_to_cache)

    def test_results_to_cache_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.tool.results_to_cache = "yes"

    # --- results_to_numpy ---

    def test_results_to_numpy_set_true(self):
        self.tool.results_to_numpy = True
        self.assertTrue(self.tool.results_to_numpy)

    def test_results_to_numpy_set_false(self):
        self.tool.results_to_numpy = True
        self.tool.results_to_numpy = False
        self.assertFalse(self.tool.results_to_numpy)

    def test_results_to_numpy_rejects_non_bool(self):
        with self.assertRaises(TypeError):
            self.tool.results_to_numpy = 0


class TestNMToolXWindow(unittest.TestCase):
    """Tests for xbgn/xend x-axis window properties on NMTool base class."""

    def setUp(self):
        self.tool = NMTool()

    # --- defaults ---

    def test_xbgn_default(self):
        self.assertEqual(self.tool.xbgn, -math.inf)

    def test_xend_default(self):
        self.assertEqual(self.tool.xend, math.inf)

    # --- xbgn ---

    def test_xbgn_accepts_float(self):
        self.tool.xbgn = 0.01
        self.assertAlmostEqual(self.tool.xbgn, 0.01)

    def test_xbgn_accepts_int(self):
        self.tool.xbgn = 5
        self.assertEqual(self.tool.xbgn, 5.0)

    def test_xbgn_accepts_neg_inf(self):
        self.tool.xbgn = -math.inf
        self.assertEqual(self.tool.xbgn, -math.inf)

    def test_xbgn_rejects_nan(self):
        with self.assertRaises(ValueError):
            self.tool.xbgn = math.nan

    def test_xbgn_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.tool.xbgn = True

    def test_xbgn_rejects_string(self):
        with self.assertRaises(TypeError):
            self.tool.xbgn = "start"

    # --- xend ---

    def test_xend_accepts_float(self):
        self.tool.xend = 0.05
        self.assertAlmostEqual(self.tool.xend, 0.05)

    def test_xend_accepts_int(self):
        self.tool.xend = 100
        self.assertEqual(self.tool.xend, 100.0)

    def test_xend_accepts_pos_inf(self):
        self.tool.xend = math.inf
        self.assertEqual(self.tool.xend, math.inf)

    def test_xend_rejects_nan(self):
        with self.assertRaises(ValueError):
            self.tool.xend = math.nan

    def test_xend_rejects_bool(self):
        with self.assertRaises(TypeError):
            self.tool.xend = False

    def test_xend_rejects_string(self):
        with self.assertRaises(TypeError):
            self.tool.xend = "end"


class TestNMToolConfigProperty(unittest.TestCase):
    """NMTool.config property returns None for base class."""

    def test_base_tool_config_is_none(self):
        class _BareTool(NMTool):
            def __init__(self):
                super().__init__()
        t = _BareTool()
        self.assertIsNone(t.config)


class TestRunToolPerChannelGrouping(unittest.TestCase):
    """Tests that run_tool() calls run_all() once per channel group."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        assert self.nm.folders is not None
        self.folder = self.nm.folders.new("folder0")
        self.ds = self.folder.dataseries.new("Record")
        self.ch_a = self.ds.channels.new("A")
        self.ch_b = self.ds.channels.new("B")
        self.e0 = self.ds.epochs.new("E0")
        self.e1 = self.ds.epochs.new("E1")
        ra0 = self.folder.data.new("RecordA0")
        ra1 = self.folder.data.new("RecordA1")
        rb0 = self.folder.data.new("RecordB0")
        rb1 = self.folder.data.new("RecordB1")
        self.ds.channels.get("A").data.append(ra0)
        self.ds.channels.get("A").data.append(ra1)
        self.ds.channels.get("B").data.append(rb0)
        self.ds.channels.get("B").data.append(rb1)
        self.ds.epochs.get("E0").data.append(ra0)
        self.ds.epochs.get("E0").data.append(rb0)
        self.ds.epochs.get("E1").data.append(ra1)
        self.ds.epochs.get("E1").data.append(rb1)

    def test_run_all_called_once_per_channel(self):
        run_finish_calls = []

        class TrackTool(NMTool):
            def run_finish(self):
                run_finish_calls.append(self.channel.name if self.channel else None)
                return True

        self.nm.tool_add("track", TrackTool(), select=True)
        self.nm.run_keys_set({
            "folder": "selected", "dataseries": "selected",
            "channel": "all", "epoch": "all",
        })
        self.nm.run_tool()
        self.assertEqual(run_finish_calls, ["A", "B"])

    def test_channel_consistent_within_run_all(self):
        seen_channels: list[list[str]] = []
        current: list[str] = []

        class TrackTool(NMTool):
            def run_init(self):
                current.clear()
                return True

            def run(self):
                current.append(self.channel.name if self.channel else "?")
                return True

            def run_finish(self):
                seen_channels.append(list(current))
                return True

        self.nm.tool_add("track", TrackTool(), select=True)
        self.nm.run_keys_set({
            "folder": "selected", "dataseries": "selected",
            "channel": "all", "epoch": "all",
        })
        self.nm.run_tool()
        self.assertEqual(seen_channels, [["A", "A"], ["B", "B"]])

    def test_run_tool_returns_false_on_first_group_failure(self):
        call_count = [0]

        class FailFirstTool(NMTool):
            def run_finish(self):
                call_count[0] += 1
                return call_count[0] > 1  # False on first call

        self.nm.tool_add("fail", FailFirstTool(), select=True)
        self.nm.run_keys_set({
            "folder": "selected", "dataseries": "selected",
            "channel": "all", "epoch": "all",
        })
        result = self.nm.run_tool()
        self.assertFalse(result)
        self.assertEqual(call_count[0], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestNMToolRunEach(unittest.TestCase):
    """NMTool.run_each(): a run_all() per batch, each with its subfolder."""

    def setUp(self):
        self.nm = NMManager(quiet=QUIET)
        self.folder = self.nm.folders.new("folder0")
        class Tool(NMTool):
            """Writes a subfolder at the end of each run; a run with 'Bad'
            fails (run_all returns run_finish's result)."""

            def run_init(self):
                self.bad = False
                return True

            def run(self):
                self.bad = self.bad or self.data.name == "Bad"
                return True

            def run_finish(self):
                self._make_toolfolder("Test")
                return not self.bad

        self.tool = Tool()
        self.data = {name: self.folder.data.new(name) for name in ("A", "B", "Bad")}

    def _batch(self, *names, epoch=None):
        return ([{"folder": self.folder, "data": self.data[n]} for n in names],
                {"data": epoch} if epoch else {})

    def test_each_batch_gets_its_folder(self):
        self.folder.data.sets.add("Set0", [self.data["A"]])
        self.folder.data.sets.add("Set1", [self.data["B"]])
        done = self.tool.run_each([self._batch("A", epoch="Set0"),
                                   self._batch("B", epoch="Set1")])
        self.assertEqual([f.name for _, f in done], ["Test_Data_S0_0", "Test_Data_S1_0"])
        self.assertEqual([keys for keys, _ in done], [{"data": "Set0"}, {"data": "Set1"}])

    def test_empty_batches_are_skipped(self):
        done = self.tool.run_each([([], {"data": "Set5"}), self._batch("A")])
        self.assertEqual(len(done), 1)

    def test_a_failed_run_stops_the_rest(self):
        done = self.tool.run_each([self._batch("A"), self._batch("Bad"), self._batch("B")])
        self.assertEqual(len(done), 2)  # A, then Bad (failed); B not run
