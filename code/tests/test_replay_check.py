"""Every section must find its archived files, accept a copy and reject a changed value."""

import contextlib
import io
from pathlib import Path
import shutil
import tempfile
import unittest
import pandas as pd
from replay_check import FILES, FOLLOWUP_SECTIONS, compare, reference


class ReplayTests(unittest.TestCase):
    def test_locations(self):
        self.assertEqual(set(FOLLOWUP_SECTIONS), {"identity", "panel_controls", "alternate"})
        for section, names in FILES.items():
            folder = reference(section)
            self.assertEqual(folder.name, "followup" if section in FOLLOWUP_SECTIONS else "results")
            for name in names:
                self.assertTrue((folder / f"{name}.csv").is_file(), (section, name))
        with self.assertRaises(ValueError):
            reference("unknown")

    def test_copy_and_change(self):
        for section, names in FILES.items():
            archive = reference(section)
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                tmp = Path(tmp)
                for name, keys in names.items():
                    shutil.copy(archive / f"{name}.csv", tmp)
                    self.assertGreater(compare(name, tmp, keys.split(), archive), 0)
                name, keys = next(iter(names.items()))
                table = pd.read_csv(tmp / f"{name}.csv", float_precision="round_trip", keep_default_na=False)
                column = [c for c in table.select_dtypes("number") if c not in keys.split()][0]
                table[column] = table[column].astype(float)
                table.loc[0, column] += 1
                table.to_csv(tmp / f"{name}.csv", index=False)
                with self.assertRaises(AssertionError):
                    compare(name, tmp, keys.split(), archive)


if __name__ == "__main__":
    unittest.main()
