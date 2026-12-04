"""
Solver A — NetworkX-based.

Answers the four benchmark task types using NetworkX graph algorithms.
"""

from __future__ import annotations

from gridlens.circuit.graph import CircuitGraph


class NetworkXSolver:
    """Solve circuit tasks using NetworkX reachability."""

    def __init__(self, circuit: CircuitGraph) -> None:
        self._circuit = circuit
        self._cond = circuit.conducting_subgraph()

    # ------------------------------------------------------------------
    # Task 1: Reachability
    # ------------------------------------------------------------------

    def can_reach(self, source: str, target: str) -> bool:
        """Return True if current can flow from *source* to *target*."""
        import networkx as nx

        if source not in self._cond or target not in self._cond:
            return False
        return nx.has_path(self._cond, source, target)

    # ------------------------------------------------------------------
    # Task 2: Connectivity
    # ------------------------------------------------------------------

    def is_connected(self) -> bool:
        """
        Return True if the conducting subgraph is connected.
        Isolated nodes (no conducting edges, e.g. behind open switches)
        are not counted — only nodes appearing in the conducting subgraph matter.
        """
        import networkx as nx

        if len(self._cond.nodes) == 0:
            return True
        # Remove isolates (degree-0 nodes in the conducting subgraph)
        active = [n for n in self._cond.nodes if self._cond.degree(n) > 0]
        if not active:
            return True
        # Check connectivity among active nodes only
        sub = self._cond.subgraph(active)
        return nx.is_connected(sub)

    # ------------------------------------------------------------------
    # Task 3: Component counting
    # ------------------------------------------------------------------

    def count_components(self, component_type: str) -> int:
        """Count edges whose 'type' field matches *component_type*."""
        from gridlens.circuit.components import ComponentType

        ct = ComponentType(component_type)
        return self._circuit.component_counts().get(ct, 0)

    # ------------------------------------------------------------------
    # Task 4: Short circuit detection
    # ------------------------------------------------------------------

    def has_short_circuit(self) -> bool:
        """
        A short circuit exists when a voltage source's two terminals
        are directly connected by a zero-resistance path (a wire).

        Implementation: find voltage source edges; for each, check if
        the two terminals are connected through the conducting subgraph
        WITHOUT using that voltage source edge itself.
        """
        import networkx as nx
        from gridlens.circuit.components import ComponentType

        for u, v, k, d in self._circuit.edges:
            if d.get("type") == ComponentType.VOLTAGE_SOURCE:
                # Build a subgraph excluding this specific voltage source edge
                sub = self._cond.copy()
                if sub.has_edge(u, v, key=k):
                    sub.remove_edge(u, v, key=k)
                if u in sub and v in sub and nx.has_path(sub, u, v):
                    return True
        return False

    # ------------------------------------------------------------------
    # Visual trace helpers (for dashboard ground-truth overlay)
    # ------------------------------------------------------------------

    def conducting_path_edges(self, source: str, target: str) -> list[tuple[str, str, int]]:
        """Return shortest conducting path as [(u, v, key), ...], or [] if unreachable."""
        import networkx as nx

        if source not in self._cond or target not in self._cond:
            return []
        try:
            nodes = nx.shortest_path(self._cond, source, target)
        except nx.NetworkXNoPath:
            return []

        edges: list[tuple[str, str, int]] = []
        for a, b in zip(nodes, nodes[1:]):
            edge_dict = self._cond.get_edge_data(a, b) or {}
            if edge_dict:
                first_key = next(iter(edge_dict.keys()))
                edges.append((a, b, first_key))
        return edges

    def short_circuit_edges(self) -> list[tuple[str, str, int]]:
        """Return the edges forming a short-circuit loop if one exists, else []."""
        import networkx as nx
        from gridlens.circuit.components import ComponentType

        for u, v, k, d in self._circuit.edges:
            if d.get("type") == ComponentType.VOLTAGE_SOURCE:
                sub = self._cond.copy()
                if sub.has_edge(u, v, key=k):
                    sub.remove_edge(u, v, key=k)
                if u in sub and v in sub and nx.has_path(sub, u, v):
                    path_nodes = nx.shortest_path(sub, u, v)
                    loop_edges: list[tuple[str, str, int]] = [(u, v, k)]
                    for a, b in zip(path_nodes, path_nodes[1:]):
                        edge_dict = sub.get_edge_data(a, b) or {}
                        if edge_dict:
                            first_key = next(iter(edge_dict.keys()))
                            loop_edges.append((a, b, first_key))
                    return loop_edges
        return []
