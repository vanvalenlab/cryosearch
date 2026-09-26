from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cryosearch"))

from mcts_dock import resolve_graph_bias  # noqa: E402


class GraphBiasTests(unittest.TestCase):
    def test_default_is_mostly_graph_guided(self) -> None:
        self.assertEqual(resolve_graph_bias(None, None), (0.95, 0.05))

    def test_strength_maps_to_uniform_probability(self) -> None:
        strength, eps = resolve_graph_bias(0.75, None)
        self.assertAlmostEqual(strength, 0.75)
        self.assertAlmostEqual(eps, 0.25)

    def test_legacy_epsilon_maps_to_strength(self) -> None:
        strength, eps = resolve_graph_bias(None, 0.2)
        self.assertAlmostEqual(strength, 0.8)
        self.assertAlmostEqual(eps, 0.2)

    def test_out_of_range_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "graph-strength"):
            resolve_graph_bias(1.01, None)
        with self.assertRaisesRegex(ValueError, "graph-eps"):
            resolve_graph_bias(None, -0.01)

    def test_spellings_are_mutually_exclusive(self) -> None:
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            resolve_graph_bias(0.5, 0.5)


if __name__ == "__main__":
    unittest.main()
