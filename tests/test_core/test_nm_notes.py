# -*- coding: utf-8 -*-
import copy
import unittest

from pyneuromatic.core.nm_notes import NMNotes


class TestNMNotesEditRemove(unittest.TestCase):
    """A note's text edited (its date stays), a note removed (#501)."""

    def setUp(self):
        self.notes = NMNotes()
        self.notes.add("first")
        self.notes.add("second")

    def test_edit_keeps_the_date(self):
        date = self.notes[0]["date"]
        self.notes.edit(0, "first, corrected")
        self.assertEqual(self.notes[0], {"date": date, "note": "first, corrected"})
        self.assertEqual(self.notes[1]["note"], "second")

    def test_remove(self):
        removed = self.notes.remove(0)
        self.assertEqual(removed["note"], "first")
        self.assertEqual([n["note"] for n in self.notes], ["second"])

    def test_bad_index_raises(self):
        with self.assertRaises(IndexError):
            self.notes.edit(2, "x")
        with self.assertRaises(IndexError):
            self.notes.remove(5)
        self.assertEqual(len(self.notes), 2)


class TestNMNotes(unittest.TestCase):
    """Tests for NMNotes class."""

    def setUp(self):
        self.notes = NMNotes()

    def test_initially_empty(self):
        self.assertIsInstance(self.notes, NMNotes)
        self.assertEqual(len(self.notes), 0)

    def test_note_getter_empty(self):
        self.assertEqual(self.notes.note, "")

    def test_add(self):
        self.notes.add("first note")
        self.notes.add("second note")
        self.assertEqual(len(self.notes), 2)
        self.assertEqual(self.notes[0].get("note"), "first note")
        self.assertEqual(self.notes[1].get("note"), "second note")

    def test_note_getter_returns_last(self):
        self.notes.add("first")
        self.notes.add("last")
        self.assertEqual(self.notes.note, "last")

    def test_note_setter(self):
        self.notes.note = "added TTX"
        self.assertEqual(len(self.notes), 1)
        self.assertEqual(self.notes[0].get("note"), "added TTX")

    def test_timestamps(self):
        self.notes.add("test note")
        self.assertIn("date", self.notes[0])
        self.assertIsInstance(self.notes[0]["date"], str)

    def test_clear(self):
        self.notes.add("note1")
        self.notes.add("note2")
        self.notes.clear()
        self.assertEqual(len(self.notes), 0)
        self.assertEqual(self.notes.note, "")

    def test_add_none_ignored(self):
        self.notes.add(None)
        self.assertEqual(len(self.notes), 0)

    def test_add_non_string_converted(self):
        self.notes.add(42)
        self.assertEqual(len(self.notes), 1)
        self.assertEqual(self.notes[0].get("note"), "42")

    def test_len(self):
        self.assertEqual(len(self.notes), 0)
        self.notes.add("a")
        self.assertEqual(len(self.notes), 1)
        self.notes.add("b")
        self.assertEqual(len(self.notes), 2)

    def test_iter(self):
        self.notes.add("a")
        self.notes.add("b")
        texts = [n.get("note") for n in self.notes]
        self.assertEqual(texts, ["a", "b"])

    def test_getitem(self):
        self.notes.add("first")
        self.notes.add("second")
        self.assertEqual(self.notes[0].get("note"), "first")
        self.assertEqual(self.notes[1].get("note"), "second")
        self.assertEqual(self.notes[-1].get("note"), "second")

    def test_ok_valid(self):
        self.assertTrue(NMNotes.ok([{"note": "hey", "date": "111"}]))
        self.assertTrue(NMNotes.ok([{"date": "111", "note": "hey"}]))

    def test_ok_empty_list(self):
        self.assertTrue(NMNotes.ok([]))

    def test_ok_invalid_keys(self):
        self.assertFalse(NMNotes.ok([{"n": "hey", "date": "111"}]))
        self.assertFalse(NMNotes.ok([{"note": "hey", "d": "111"}]))

    def test_ok_invalid_values(self):
        self.assertFalse(NMNotes.ok([{"note": "hey", "date": None}]))
        self.assertTrue(NMNotes.ok([{"note": "hey", "date": "None"}]))

    def test_ok_missing_keys(self):
        self.assertFalse(NMNotes.ok([{"note": "hey"}]))
        self.assertFalse(NMNotes.ok([{"date": "111"}]))

    def test_ok_extra_keys(self):
        self.assertFalse(
            NMNotes.ok([{"note": "hey", "date": "111", "more": "1"}])
        )

    def test_ok_not_list(self):
        self.assertFalse(NMNotes.ok("not a list"))
        self.assertFalse(NMNotes.ok({"note": "hey", "date": "111"}))

    def test_equality(self):
        other = NMNotes()
        self.assertEqual(self.notes, other)
        self.notes.add("test")
        self.assertNotEqual(self.notes, other)

    def test_equality_after_deepcopy(self):
        self.notes.add("test")
        copied = copy.deepcopy(self.notes)
        self.assertEqual(self.notes, copied)

    def test_equality_not_nmnotes(self):
        self.assertNotEqual(self.notes, "not NMNotes")
        self.assertNotEqual(self.notes, [])

    def test_deepcopy(self):
        self.notes.add("original note")
        copied = copy.deepcopy(self.notes)
        self.assertEqual(len(copied), 1)
        self.assertEqual(copied[0].get("note"), "original note")
        # Verify independence
        copied.add("new note")
        self.assertEqual(len(self.notes), 1)
        self.assertEqual(len(copied), 2)


if __name__ == "__main__":
    unittest.main()


def test_update_a_readonly_note():
    """#662: pyNM's note kept up to date (one per trace edited), not added each time."""
    from pyneuromatic.core.nm_notes import NMNotes
    notes = NMNotes()
    notes.add("NMEvent: a run", readonly=True)
    notes.add("RecordA0 edited: mine")  # the user's: not replaced
    notes.update("RecordA0 edited: 1 saved", starts_with="RecordA0 edited:")
    assert [n["note"] for n in notes] == ["NMEvent: a run", "RecordA0 edited: mine",
                                          "RecordA0 edited: 1 saved"]
    notes.update("RecordA0 edited: 2 saved", starts_with="RecordA0 edited:")
    assert [n["note"] for n in notes][-1] == "RecordA0 edited: 2 saved"
    assert len(notes) == 3 and notes.is_readonly(2)
