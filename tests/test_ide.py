"""Smoke test for the IDE window (SPEC §9); skipped where no window can be opened."""
import os
import tkinter as tk
import unittest

import ide

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestIde(unittest.TestCase):
    def setUp(self):
        try:
            self.window = tk.Tk()
        except tk.TclError:
            self.skipTest("no display")
        self.window.withdraw()
        self.app = ide.Ide(self.window)

    def tearDown(self):
        self.window.destroy()

    def test_phases_and_symbol_table(self):
        self.app.open(os.path.join(ROOT, "examples", "phases.aql"))
        self.assertEqual(self.app.errors.get(0), "No errors.")
        self.assertTrue(self.app.tokens.get_children())
        self.assertTrue(self.app.outline.get_children())
        for organization in ide.ORGANIZATIONS:
            self.app.organization.set(organization)
            self.app.show_sheet()
            rows = [self.app.sheet.item(i, "values") for i in self.app.sheet.get_children()]
            self.assertEqual(sorted(str(r[0]) for r in rows), ["initial", "position", "rate"])

    def test_unsaved_text_is_analyzed_without_saving(self):
        self.app.editor.insert("1.0", "x = y\n")
        self.assertFalse(self.app.analyze())
        self.assertIn("untitled.aql:1:5", self.app.errors.get(0))
        self.assertFalse(os.path.exists(os.path.join(ROOT, self.app.temp_name)))


if __name__ == "__main__":
    unittest.main()
