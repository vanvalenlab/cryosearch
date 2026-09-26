from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cryosearch"))

from foldseek_graph import (  # noqa: E402
    FoldseekClusterGraph,
    canonicalize_foldseek_id,
    load_foldseek_cluster_graph,
    load_foldseek_search_graph,
)


class FoldseekSearchGraphTests(unittest.TestCase):
    def _write(self, text: str) -> str:
        handle = tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False)
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        with handle:
            handle.write(text)
        return handle.name

    def test_identifier_canonicalization(self) -> None:
        self.assertEqual(canonicalize_foldseek_id("/db/AF-Q123.pdb.gz"), "AF-Q123")
        self.assertEqual(canonicalize_foldseek_id("model.cif"), "model")
        self.assertEqual(canonicalize_foldseek_id("plain_id"), "plain_id")

    def test_symmetric_min_tm_threshold_dedup_and_top_k(self) -> None:
        path = self._write(
            "query\ttarget\tqtmscore\tttmscore\n"
            "A.pdb\tA.pdb\t1.0\t1.0\n"
            "A.pdb\tB.pdb\t0.80\t0.60\n"
            "B.pdb\tA.pdb\t0.90\t0.70\n"
            "A.pdb\tC.pdb\t0.50\t0.50\n"
            "A.pdb\tD.pdb\t0.20\t0.20\n"
        )
        graph, stats = load_foldseek_search_graph(
            path,
            min_score=0.3,
            max_neighbors=2,
        )

        self.assertEqual(graph["A"], [(0.7, "B"), (0.5, "C")])
        self.assertEqual(graph["B"], [(0.7, "A")])
        self.assertEqual(graph["C"], [(0.5, "A")])
        self.assertEqual(stats.rows_read, 5)
        self.assertEqual(stats.rows_kept, 3)
        self.assertEqual(stats.rows_below_threshold, 1)
        self.assertEqual(stats.self_hits_skipped, 1)

    def test_directed_custom_token_score_and_scale(self) -> None:
        path = self._write("A\tB\t75\nB\tA\t40\n")
        graph, _stats = load_foldseek_search_graph(
            path,
            columns="query,target,token_score",
            score="token_score",
            score_scale=0.01,
            min_score=0.5,
            directed=True,
        )
        self.assertEqual(graph, {"A": [(0.75, "B")]})

    def test_undirected_degree_cap_preserves_reciprocal_edges(self) -> None:
        path = self._write("A\tB\t0.9\nA\tC\t0.8\nB\tC\t0.7\n")
        graph, _stats = load_foldseek_search_graph(
            path,
            columns="query,target,score",
            score="score",
            max_neighbors=1,
        )
        self.assertEqual(graph, {"A": [(0.9, "B")], "B": [(0.9, "A")]})

    def test_bad_field_count_is_actionable(self) -> None:
        path = self._write("A\tB\t0.7\n")
        with self.assertRaisesRegex(ValueError, "expected 4"):
            load_foldseek_search_graph(path)


class FoldseekClusterGraphTests(unittest.TestCase):
    def _write(self, text: str) -> str:
        handle = tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False)
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        with handle:
            handle.write(text)
        return handle.name

    def test_cluster_neighbors_are_implicit_and_filterable(self) -> None:
        path = self._write(
            "rep1.pdb\trep1.pdb\n"
            "rep1.pdb\ta.pdb\n"
            "rep1.pdb\tb.pdb\n"
            "rep2.pdb\trep2.pdb\n"
            "rep2.pdb\tc.pdb\n"
        )
        graph = load_foldseek_cluster_graph(path, weight=0.8)
        self.assertIsInstance(graph, FoldseekClusterGraph)
        self.assertEqual(graph.cluster_count, 2)
        self.assertEqual(graph.node_count, 5)
        self.assertEqual(graph.edge_count, 8)
        self.assertEqual(graph.neighbors("a"), [(0.8, "rep1"), (0.8, "b")])

        filtered = graph.filtered({"a", "b", "c"})
        self.assertEqual(filtered.node_count, 3)
        self.assertEqual(filtered.edge_count, 2)
        self.assertEqual(filtered.neighbors("a"), [(0.8, "b")])
        self.assertEqual(filtered.neighbors("c"), [])

    def test_member_in_multiple_clusters_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "multiple clusters"):
            FoldseekClusterGraph({"rep1": ["x"], "rep2": ["x"]})


if __name__ == "__main__":
    unittest.main()
