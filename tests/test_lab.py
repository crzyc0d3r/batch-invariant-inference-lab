"""Observable numerical, scheduling, decoding, and CLI contracts."""

import json
import math
import os
import subprocess
import sys
import unittest

import numpy as np

from batch_lab.model import ROW, compare, greedy_completion, run_request
from batch_lab.numerics import left_sum, rounding_example, split_sum


class NumericalTests(unittest.TestCase):
    def test_original_fp16_grouping(self):
        result = rounding_example()
        self.assertEqual(result["left_grouped"], 1024)
        self.assertEqual(result["small_first"], 1025)
        self.assertEqual(result["fp16_spacing_at_1024"], 1)
        self.assertEqual(result["exact_decimal_sum"], 1024.8)

    def test_partition_is_the_only_numeric_change(self):
        self.assertEqual(float(split_sum(ROW, 2)), 1025)
        self.assertEqual(float(split_sum(ROW, 4)), 1024)
        self.assertEqual(float(left_sum(ROW)), 1024)
        self.assertEqual(math.fsum(ROW), 1024.8)

    def test_empty_and_tail_chunks(self):
        self.assertEqual(split_sum([], 2), 0)
        self.assertEqual(split_sum([1, 2, 3, 4, 5], 2), 15)

    def test_invalid_values_and_sizes(self):
        for size in [0, -1, True, 1.5]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                split_sum([1], size)
        for number in [float("nan"), float("inf")]:
            with self.subTest(number=number), self.assertRaises(ValueError):
                left_sum([number])
        with self.assertRaises(FloatingPointError):
            left_sum([65504, 65504])


class DecoderTests(unittest.TestCase):
    def test_same_plan_repeats_bit_for_bit(self):
        reference = run_request(1)
        for _ in range(100):
            self.assertEqual(run_request(1), reference)

    def test_adaptive_plan_flips_argmax_and_prefix(self):
        small, large = run_request(1), run_request(8)
        self.assertEqual(small.tokens, ("Queens", ",", "New", "York"))
        self.assertEqual(large.tokens, ("New", "York", "City"))
        self.assertEqual(small.logits[1], large.logits[1])
        self.assertLess(abs(small.logits[0] - small.logits[1]), 0.001)
        self.assertGreater(small.logits[0], small.logits[1])
        self.assertLess(large.logits[0], large.logits[1])

    def test_fixed_partition_invariant_across_loads(self):
        results = [run_request(size, 2) for size in range(1, 65)]
        self.assertEqual(len({item.logits for item in results}), 1)
        self.assertEqual(len({item.tokens for item in results}), 1)
        self.assertEqual(len({item.chunk_size for item in results}), 1)

    def test_fixed_plan_does_not_imply_accuracy(self):
        first = run_request(1, 4)
        second = run_request(32, 4)
        self.assertEqual(first.logits, second.logits)
        self.assertEqual(first.reduction, 1024)
        self.assertNotEqual(first.reduction, math.fsum(ROW))

    def test_invalid_model_arguments(self):
        for size in [0, -1, True]:
            with self.assertRaises(ValueError):
                run_request(size)
        with self.assertRaises(ValueError):
            compare([])
        with self.assertRaises(ValueError):
            greedy_completion("Unknown")

    def test_comparison_counts(self):
        result = compare([1, 8, 32])
        self.assertEqual(result["adaptive_unique_completions"], 2)
        self.assertEqual(result["fixed_unique_completions"], 1)


class CLITests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "batch_lab", *args],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            check=False,
        )

    def test_cli_json(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["rounding"]["left_grouped"], 1024)
        self.assertEqual(data["comparison"]["fixed_unique_completions"], 1)

    def test_cli_rejects_zero_batch(self):
        result = self.run_cli("--batch-sizes", "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("batch_size must be a positive integer", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
