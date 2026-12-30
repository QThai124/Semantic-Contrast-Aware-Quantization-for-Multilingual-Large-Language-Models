"""Mã của 16 thí nghiệm trong kho còn đúng như lúc chạy. Chạy: python -m unittest discover tests"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import assemble


class Experiments(unittest.TestCase):
    def test_code_matches_recorded_hashes(self):
        """Mỗi tệp mã ghi trong SHA256SUMS của gói đều tìm thấy trong kho, đúng mã băm."""
        for name in assemble.CODES:
            with self.subTest(experiment=name), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertTrue(assemble.report(name), out.getvalue())

    def test_every_experiment_has_tables(self):
        """Tên thư mục trong experiments và results/tables trùng nhau."""
        folders = {p.name for p in (ROOT / "experiments").iterdir() if p.is_dir() and (p / "SHA256SUMS").is_file()}
        self.assertEqual(folders, set(assemble.CODES))
        self.assertEqual(folders, {p.name for p in (ROOT / "results" / "tables").iterdir()})


if __name__ == "__main__":
    unittest.main()
