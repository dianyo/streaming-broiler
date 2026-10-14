import tempfile
import unittest
from pathlib import Path

import numpy as np

from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.data.synthetic import synthetic_cache
from poultry.data.temporal import materialize_temporal_view


class TemporalViewTests(unittest.TestCase):
    def test_stride_phases_cover_source_without_copying_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = synthetic_cache(root / "source")
            output = materialize_temporal_view(source, root / "stride2", 2)
            source_manifest = load_manifest(source)
            view_manifest = load_manifest(output)
            verify_feature_contract(output, view_manifest)
            self.assertTrue((output / "features").is_symlink())
            self.assertTrue((output / "sequences").is_symlink())
            self.assertEqual(view_manifest["sample_fps"], source_manifest["sample_fps"] / 2)

            source_row = source_manifest["sequences"][0]
            source_arrays = load_sequence(source, source_row, features=True)
            rows = [
                row
                for row in view_manifest["sequences"]
                if row["temporal_source_sequence_id"] == source_row["sequence_id"]
            ]
            self.assertEqual([row["temporal_offset"] for row in rows], [0, 1])
            reconstructed = np.empty_like(source_arrays["labels"])
            for row in rows:
                arrays = load_sequence(output, row, features=True)
                offset = row["temporal_offset"]
                np.testing.assert_array_equal(arrays["labels"], source_arrays["labels"][offset::2])
                np.testing.assert_array_equal(
                    arrays["features"], source_arrays["features"][offset::2]
                )
                reconstructed[offset::2] = arrays["labels"]
            np.testing.assert_array_equal(reconstructed, source_arrays["labels"])
            self.assertEqual(materialize_temporal_view(source, output, 2), output)

    def test_invalid_stride_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = synthetic_cache(Path(temporary) / "source")
            with self.assertRaisesRegex(ValueError, "at least two"):
                materialize_temporal_view(source, Path(temporary) / "invalid", 1)


if __name__ == "__main__":
    unittest.main()
