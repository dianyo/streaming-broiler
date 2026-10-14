import unittest

import torch

from poultry.feature_extraction.encoders import encoder_precision


class EncoderPrecisionTests(unittest.TestCase):
    def test_scoped_precision_restores_independent_flags_on_failure(self):
        prior = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = False
            with self.assertRaisesRegex(RuntimeError, "model failure"):
                with encoder_precision(False):
                    self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                    self.assertFalse(torch.backends.cudnn.allow_tf32)
                    raise RuntimeError("model failure")
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            with self.assertRaises(ValueError):
                with encoder_precision("false"):
                    pass
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prior


if __name__ == "__main__":
    unittest.main()
