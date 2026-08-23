"""Unit tests verifying random seed initialization and reproducibility."""

import random
import unittest
import numpy as np
import torch
from ml.utils.seed import set_seed


class TestSeed(unittest.TestCase):
    """Test cases for random seed setting."""

    def test_seed_reproducibility(self):
        """Verify that setting the random seed produces identical sequences across random, numpy, and torch."""
        seed_value = 1234

        # Run 1
        set_seed(seed_value)
        py_val_1 = random.random()
        np_val_1 = np.random.rand(5)
        torch_val_1 = torch.rand(5)

        # Run 2
        set_seed(seed_value)
        py_val_2 = random.random()
        np_val_2 = np.random.rand(5)
        torch_val_2 = torch.rand(5)

        self.assertEqual(py_val_1, py_val_2)
        self.assertTrue(np.array_equal(np_val_1, np_val_2))
        self.assertTrue(torch.equal(torch_val_1, torch_val_2))


if __name__ == "__main__":
    unittest.main()
