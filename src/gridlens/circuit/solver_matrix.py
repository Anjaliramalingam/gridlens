"""
Solver B — Independent matrix / BFS solver (cross-check).

This solver is written from scratch using adjacency lists and BFS
(no NetworkX algorithm calls) so it can independently verify Solver A.
"""

from __future__ import annotations

from collections import deque

from gridlens.circuit.graph import CircuitGraph


class MatrixSolver:
    """
    Solve circuit tasks using an adjacency list built from scratch,
    independent of NetworkX algorithms.
    """

    def __init__(self, circuit: CircuitGraph) -> None:
        self._circuit = circuit

        # adj[node] = list of (neighbour, edge_identity)
        # edge_identity = frozenset({u, v}) + key → globally unique in a MultiGraph
        self._adj: dict[str, list[tuple[str, frozenset, int]]] = {}
        self._all_nodes: list[str] = list(circuit.nodes)

        for node in self._all_nodes:
            self._adj[node] = []

        for u, v, k, d in circuit.edges:
            if d.get("conducts", False):
                edge_id = (frozenset({u, v}), k)
                self._adj.setdefault(u, []).append((v, edge_id))
                self._adj.setdefault(v, []).append((u, edge_id))

    # ------------------------------------------------------------------
    # Internal BFS
    # ------------------------------------------------------------------

    def _bfs_reachable(
        self,
        source: str,
        excluded_edge_id: tuple[frozenset, int] | None = None,
    ) -> set[str]:
        """
        Return the set of nodes reachable from *source* via BFS.

        Parameters
        ----------
        excluded_edge_id
            If given, skip the specific edge identified by
            (frozenset({u, v}), key).  This is globally unique in a
            NetworkX MultiGraph and avoids key-collision across different
            node pairs.
        """
        visited: set[str] = {source}
        queue: deque[str] = deque([source])

        while queue:
            node = queue.popleft()
            for neighbour, edge_id in self._adj.get(node, []):
                if excluded_edge_id is not None and edge_id == excluded_edge_id:
                    continue
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        return visited

    # ------------------------------------------------------------------
    # Public API — mirrors NetworkXSolver
    # ------------------------------------------------------------------

    def can_reach(self, source: str, target: str) -> bool:
        if source not in self._adj or target not in self._adj:
            return False
        return target in self._bfs_reachable(source)

    def is_connected(self) -> bool:
        """
        Return True if the conducting sub-graph is connected.

        Only nodes that participate in at least one conducting edge are
        considered — isolated nodes (e.g. behind open switches) are not
        part of the conducting subgraph and are ignored.
        """
        conducting_nodes = [n for n in self._all_nodes if self._adj.get(n)]
        if not conducting_nodes:
            return True  # vacuously connected (no conducting edges at all)
        reachable = self._bfs_reachable(conducting_nodes[0])
        return all(n in reachable for n in conducting_nodes)

    def count_components(self, component_type: str) -> int:
        from gridlens.circuit.components import ComponentType

        ct = ComponentType(component_type)
        return self._circuit.component_counts().get(ct, 0)

    def has_short_circuit(self) -> bool:
        """
        A short circuit exists when the two terminals of a voltage source
        are connected by an alternative conducting path (i.e. not through
        the voltage source itself).
        """
        from gridlens.circuit.components import ComponentType

        for u, v, k, d in self._circuit.edges:
            if d.get("type") == ComponentType.VOLTAGE_SOURCE:
                # Build a globally unique edge identity and exclude it from BFS
                edge_id = (frozenset({u, v}), k)
                reachable = self._bfs_reachable(u, excluded_edge_id=edge_id)
                if v in reachable:
                    return True
        return False
