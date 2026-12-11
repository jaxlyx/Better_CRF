"""Execution acceleration must retain candidates, hard domains and score gains."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch

from better_crf.advanced.joint_assignment import AssignmentProblem


def problem_fixture():
    rng = np.random.default_rng(8302)
    n, k = 48, 52
    all_edges = np.array(list(itertools.combinations(range(n), 2)))
    edges = all_edges[rng.random(len(all_edges)) < .24]
    factors = (rng.normal(size=(len(edges), k, k)) * 17).astype(np.float32)
    allowed = rng.random((n, k)) > .08
    y = np.arange(n)
    allowed[np.arange(n), y] = True
    allowed[0] = False
    allowed[0, 0] = True
    p = AssignmentProblem(rng.normal(size=(n, k)), edges, factors, allowed,
                          tuple([f"N{i}" for i in range(k-1)] + ["__unassigned__"]))
    return p, y


class MoveAccelerationTests(unittest.TestCase):
    def test_cached_candidates_retain_complete_order_and_are_immutable(self):
        problem, _ = problem_fixture()
        for arity in (2, 3):
            rows = problem.candidate_rows(arity)
            self.assertIs(rows, problem.candidate_rows(arity))
            self.assertFalse(rows.flags.writeable)
            np.testing.assert_array_equal(
                rows, list(itertools.combinations(problem.free, arity)))

    def test_cpu_never_initializes_cuda(self):
        problem, y = problem_fixture()
        rows = problem.candidate_rows(2)
        with patch("better_crf.advanced.move_acceleration.CudaMoveGains",
                   side_effect=AssertionError("CPU must not touch CUDA")):
            gains = problem.move_gains(y, rows, y[rows[:, ::-1]])
        self.assertEqual(gains.shape, (len(rows),))

    def test_out_of_memory_falls_back_without_losing_candidates(self):
        problem, y = problem_fixture()
        rows = problem.candidate_rows(2)
        states = y[rows[:, ::-1]]
        expected = problem.move_gains(y, rows, states)
        problem.move_backend = "cuda"
        with patch("better_crf.advanced.move_acceleration.CudaMoveGains",
                   side_effect=MemoryError("simulated insufficient VRAM")) as constructor:
            np.testing.assert_array_equal(problem.move_gains(y, rows, states), expected)
            np.testing.assert_array_equal(problem.move_gains(y, rows, states), expected)
        self.assertEqual(constructor.call_count, 1)
        self.assertTrue(problem._move_cuda_unavailable)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_gains_equal_cpu_and_independent_full_energy_differences(self):
        problem, y = problem_fixture()
        fields = problem.fields(y)
        for arity, permutations in [(2, [(1, 0)]), (3, [(1, 2, 0), (2, 0, 1)])]:
            rows = problem.candidate_rows(arity)
            for order in permutations:
                states = y[rows[:, order]]
                problem.move_backend = "cpu"
                expected = problem.move_gains(y, rows, states, fields=fields)
                problem.move_backend = "cuda"
                actual = problem.move_gains(y, rows, states, fields=fields)
                np.testing.assert_array_equal(actual, expected)
                for index in np.flatnonzero(np.isfinite(actual))[:5]:
                    proposed = y.copy()
                    proposed[rows[index]] = states[index]
                    self.assertAlmostEqual(
                        actual[index], problem.score(proposed)-problem.score(y), places=10)
        self.assertEqual(problem._move_cuda.calls, 3)


if __name__ == "__main__":
    unittest.main()
