import unittest

import numpy as np

from horizon.wrangle.bootstrap import bootstrap_runs_by_task_agent


class TestBootstrapRuns(unittest.TestCase):
    def test_seeded_sampling_matches_group_by_group_draws(self) -> None:
        tasks = np.array(["b", "a", "b", "b", "a", "a", "a"])
        agents = np.array(["x", "x", "y", "x", "y", "x", "x"])
        # Include repeated parent draws, unequal groups and a singleton.
        indices = np.array([5, 3, 4, 0, 5, 1, 2, 0, 6, 2])
        for seed in (0, 1, 42, 2025):
            with self.subTest(seed=seed):
                reference = np.random.default_rng(seed)
                expected = []
                for group in ([5, 5, 1, 6], [4], [3, 0, 0], [2, 2]):
                    for _ in group:
                        expected.append(group[int(reference.random() * len(group))])

                rng = np.random.default_rng(seed)
                actual = bootstrap_runs_by_task_agent(tasks, agents, indices, rng)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(rng.random(), reference.random())

    def test_empty_selection(self) -> None:
        indices = np.array([], dtype=np.int_)
        sampled = bootstrap_runs_by_task_agent(
            np.array(["a"]), np.array(["x"]), indices, np.random.default_rng(0)
        )
        np.testing.assert_array_equal(sampled, indices)
        self.assertEqual(sampled.dtype, indices.dtype)
