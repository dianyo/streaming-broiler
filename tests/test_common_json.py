"""Strict JSON artifacts accept scalar values produced by NumPy calculations."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from poultry.common import read_json, write_json


class CommonJsonTests(unittest.TestCase):
    def test_numpy_scalars_are_normalized_without_relaxing_strict_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "values.json"
            write_json(
                path,
                {
                    "boolean": np.bool_(False),
                    "integer": np.int64(7),
                    "floating": np.float32(1.25),
                },
            )
            self.assertEqual(
                read_json(path),
                {"boolean": False, "integer": 7, "floating": 1.25},
            )
            with self.assertRaises(ValueError):
                write_json(path, {"not_finite": np.float32(np.nan)})
            self.assertEqual([item.name for item in path.parent.iterdir()], ["values.json"])
            self.assertEqual(read_json(path)["boolean"], False)


if __name__ == "__main__":
    unittest.main()
