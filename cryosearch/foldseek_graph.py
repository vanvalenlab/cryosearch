"""Foldseek search and clustering outputs as CryoSearch proposal graphs.

The MCTS proposal policy consumes neighbors as ``(weight, protein_name)`` pairs.
This module keeps Foldseek parsing and graph construction independent from the
docking code so it can be tested without PyTorch or cryo-EM data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple


WeightedGraph = Dict[str, List[Tuple[float, str]]]


@dataclass(frozen=True)
class FoldseekSearchStats:
    rows_read: int
    rows_kept: int
    rows_below_threshold: int
    self_hits_skipped: int
    node_count: int
    edge_count: int


def canonicalize_foldseek_id(identifier: str) -> str:
    """Map a Foldseek identifier or structure path to a CryoSearch DB name."""
    name = Path(str(identifier).strip()).name
    lower = name.lower()
    for suffix in (".gz", ".bz2"):
        if lower.endswith(suffix):
            name = name[: -len(suffix)]
            lower = lower[: -len(suffix)]
            break
    for suffix in (".pdb", ".cif", ".mmcif", ".ent"):
        if lower.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def parse_foldseek_columns(spec: str) -> List[str]:
    columns = [part.strip() for part in str(spec).split(",") if part.strip()]
    if len(columns) != len(set(columns)):
        raise ValueError(f"Foldseek columns must be unique: {spec!r}")
    missing = {"query", "target"} - set(columns)
    if missing:
        raise ValueError(
            "Foldseek columns must include query and target; missing "
            + ", ".join(sorted(missing))
        )
    return columns


def _parse_float(row: Mapping[str, str], column: str, line_no: int) -> float:
    if column not in row:
        raise ValueError(
            f"Foldseek score column {column!r} is absent on line {line_no}; "
            "check --foldseek-format and --foldseek-score."
        )
    try:
        value = float(row[column])
    except ValueError as exc:
        raise ValueError(
            f"Invalid Foldseek score {row[column]!r} in column {column!r} "
            f"on line {line_no}."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Non-finite Foldseek score {row[column]!r} in column {column!r} "
            f"on line {line_no}."
        )
    return value


def _row_score(row: Mapping[str, str], score: str, line_no: int) -> float:
    score_key = str(score).strip().lower()
    if score_key in {"min-tm", "mean-tm", "max-tm"}:
        qtm = _parse_float(row, "qtmscore", line_no)
        ttm = _parse_float(row, "ttmscore", line_no)
        if score_key == "min-tm":
            return min(qtm, ttm)
        if score_key == "max-tm":
            return max(qtm, ttm)
        return 0.5 * (qtm + ttm)
    return _parse_float(row, score, line_no)


def load_foldseek_search_graph(
    path: str,
    *,
    columns: str = "query,target,qtmscore,ttmscore",
    score: str = "min-tm",
    score_scale: float = 1.0,
    min_score: float = 0.0,
    max_neighbors: int = 0,
    directed: bool = False,
) -> Tuple[WeightedGraph, FoldseekSearchStats]:
    """Load a weighted graph from Foldseek/custom pairwise TSV output.

    ``columns`` must match the comma-separated field order passed to Foldseek's
    ``--format-output``. Composite score names ``min-tm``, ``mean-tm``, and
    ``max-tm`` combine ``qtmscore`` and ``ttmscore``. Any other score name is
    interpreted as a numeric column, which also supports precomputed 3Di-token
    similarities via ``query,target,score``.

    Duplicate edges retain their maximum score. Unless ``directed`` is true,
    every accepted pair is added in both directions. ``max_neighbors=0`` keeps
    all edges; positive values retain the highest-scoring neighbors per node.
    """
    column_names = parse_foldseek_columns(columns)
    scale = float(score_scale)
    threshold = float(min_score)
    top_k = int(max_neighbors)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"foldseek score scale must be finite and > 0 (got {score_scale})")
    if not math.isfinite(threshold):
        raise ValueError(f"foldseek minimum score must be finite (got {min_score})")
    if top_k < 0:
        raise ValueError(f"foldseek max neighbors must be >= 0 (got {max_neighbors})")

    adjacency: Dict[str, Dict[str, float]] = {}
    rows_read = 0
    rows_kept = 0
    below = 0
    self_hits = 0

    with open(path, "r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) == 1:
                fields = line.split()
            if fields == column_names:
                continue
            rows_read += 1
            if len(fields) != len(column_names):
                raise ValueError(
                    f"Foldseek line {line_no} has {len(fields)} fields; expected "
                    f"{len(column_names)} from --foldseek-format {columns!r}."
                )
            row = dict(zip(column_names, fields))
            query = canonicalize_foldseek_id(row["query"])
            target = canonicalize_foldseek_id(row["target"])
            if not query or not target:
                raise ValueError(f"Empty Foldseek identifier on line {line_no}.")
            if query == target:
                self_hits += 1
                continue

            weight = _row_score(row, score, line_no) * scale
            if weight < threshold or weight <= 0.0:
                below += 1
                continue
            rows_kept += 1

            targets = adjacency.setdefault(query, {})
            targets[target] = max(weight, targets.get(target, -math.inf))
            if not directed:
                sources = adjacency.setdefault(target, {})
                sources[query] = max(weight, sources.get(query, -math.inf))

    graph: WeightedGraph = {}
    if top_k > 0 and not directed:
        # Greedily retain the strongest undirected edges while honoring the
        # degree cap at both endpoints. This preserves reciprocal adjacency;
        # independent per-node pruning would silently make the graph directed.
        pairs: List[Tuple[float, str, str]] = []
        for source, targets in adjacency.items():
            for target, weight in targets.items():
                if source < target:
                    pairs.append((weight, source, target))
        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        retained: Dict[str, List[Tuple[float, str]]] = {}
        degree: Dict[str, int] = {}
        for weight, source, target in pairs:
            if degree.get(source, 0) >= top_k or degree.get(target, 0) >= top_k:
                continue
            retained.setdefault(source, []).append((weight, target))
            retained.setdefault(target, []).append((weight, source))
            degree[source] = degree.get(source, 0) + 1
            degree[target] = degree.get(target, 0) + 1
        for source, neighbors in retained.items():
            graph[source] = sorted(neighbors, key=lambda item: (-item[0], item[1]))
    else:
        for source, targets in adjacency.items():
            ranked = sorted(targets.items(), key=lambda item: (-item[1], item[0]))
            if top_k > 0:
                ranked = ranked[:top_k]
            if ranked:
                graph[source] = [(weight, target) for target, weight in ranked]

    stats = FoldseekSearchStats(
        rows_read=rows_read,
        rows_kept=rows_kept,
        rows_below_threshold=below,
        self_hits_skipped=self_hits,
        node_count=len(graph),
        edge_count=sum(len(neighbors) for neighbors in graph.values()),
    )
    return graph, stats


class FoldseekClusterGraph:
    """Implicit clique graph for Foldseek representative/member clusters.

    Cluster members are stored once. Neighbors are materialized only when the
    proposal policy asks for a particular protein, avoiding quadratic storage.
    """

    def __init__(
        self,
        clusters: Mapping[str, Sequence[str]],
        *,
        weight: float = 1.0,
    ) -> None:
        parsed_weight = float(weight)
        if not math.isfinite(parsed_weight) or parsed_weight <= 0.0:
            raise ValueError(f"foldseek cluster weight must be finite and > 0 (got {weight})")
        self.weight = parsed_weight
        self._members_by_rep: Dict[str, Tuple[str, ...]] = {}
        self._representative_by_member: Dict[str, str] = {}

        for representative, raw_members in clusters.items():
            rep = canonicalize_foldseek_id(representative)
            members: List[str] = []
            seen: Set[str] = set()
            for raw_member in raw_members:
                member = canonicalize_foldseek_id(raw_member)
                if member and member not in seen:
                    seen.add(member)
                    members.append(member)
            if rep and rep not in seen:
                members.insert(0, rep)
            if not members:
                continue
            for member in members:
                previous = self._representative_by_member.get(member)
                if previous is not None and previous != rep:
                    raise ValueError(
                        f"Foldseek member {member!r} occurs in multiple clusters: "
                        f"{previous!r} and {rep!r}."
                    )
                self._representative_by_member[member] = rep
            self._members_by_rep[rep] = tuple(members)

    @property
    def cluster_count(self) -> int:
        return len(self._members_by_rep)

    @property
    def node_count(self) -> int:
        return len(self._representative_by_member)

    @property
    def edge_count(self) -> int:
        return sum(
            len(members) * (len(members) - 1)
            for members in self._members_by_rep.values()
        )

    def neighbors(self, name: str) -> List[Tuple[float, str]]:
        representative = self._representative_by_member.get(name)
        if representative is None:
            return []
        return [
            (self.weight, member)
            for member in self._members_by_rep[representative]
            if member != name
        ]

    def filtered(self, allowed_names: Iterable[str]) -> "FoldseekClusterGraph":
        allowed = set(allowed_names)
        clusters: Dict[str, List[str]] = {}
        for representative, members in self._members_by_rep.items():
            retained = [member for member in members if member in allowed]
            if retained:
                retained_representative = representative if representative in allowed else retained[0]
                clusters[retained_representative] = retained
        return FoldseekClusterGraph(clusters, weight=self.weight)


def load_foldseek_cluster_graph(
    path: str,
    *,
    weight: float = 1.0,
) -> FoldseekClusterGraph:
    """Load Foldseek's two-column representative/member cluster TSV."""
    clusters: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) == 1:
                fields = line.split()
            if len(fields) != 2:
                raise ValueError(
                    f"Foldseek cluster line {line_no} has {len(fields)} fields; "
                    "expected representative and member."
                )
            representative = canonicalize_foldseek_id(fields[0])
            member = canonicalize_foldseek_id(fields[1])
            if not representative or not member:
                raise ValueError(f"Empty Foldseek cluster identifier on line {line_no}.")
            clusters.setdefault(representative, []).append(member)
    return FoldseekClusterGraph(clusters, weight=weight)
