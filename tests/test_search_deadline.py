"""Regression for the search deadline when progress logging is infrequent."""
import contextlib
import io
import itertools
import unittest
from unittest.mock import patch

import numpy as np

import branches


class SearchDeadlineTests(unittest.TestCase):
    def test_deadline_does_not_depend_on_progress_logging(self):
        rng = np.random.default_rng(117)
        for encoding, bit_vectors in itertools.product(
            ("ordinal", "binary", "multi"), ("none", "packed")
        ):
            with self.subTest(encoding=encoding, bit_vectors=bit_vectors):
                X = rng.integers(0, 2, (300, 8))
                y = X[:, 0] ^ X[:, 1]
                if encoding == "multi":
                    y += X[:, 2]
                data = np.c_[X, y]
                search = branches.Branches(
                    data, encoding=encoding, max_depth=4, bit_vectors=bit_vectors
                )
                output = io.StringIO()
                with patch.object(branches, "time", side_effect=itertools.count(0, 2)):
                    with contextlib.redirect_stdout(output):
                        iterations = search.solve(
                            lambd=0.005, n=12, print_iter=50, time_limit=1
                        )
                self.assertEqual(iterations, 1)
                self.assertIn("Time Out.", output.getvalue())


if __name__ == "__main__":
    unittest.main()
