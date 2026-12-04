"""
Cross-verification utility — run both solvers and assert they agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gridlens.circuit.graph import CircuitGraph
from gridlens.circuit.solver_nx import NetworkXSolver
from gridlens.circuit.solver_matrix import MatrixSolver


@dataclass
class SolverMismatch(Exception):
    task: str
    nx_result: Any
    matrix_result: Any
    context: dict[str, Any]

    def __str__(self) -> str:
        return (
            f"Solver mismatch on '{self.task}': "
            f"NX={self.nx_result!r}  MATRIX={self.matrix_result!r}  ctx={self.context}"
        )


class CrossVerifiedSolver:
    """
    Wraps both solvers; raises SolverMismatch if they disagree.
    Use this during dataset generation to guarantee ground-truth correctness.
    """

    def __init__(self, circuit: CircuitGraph) -> None:
        self._nx = NetworkXSolver(circuit)
        self._mat = MatrixSolver(circuit)
        self._circuit = circuit

    def can_reach(self, source: str, target: str) -> bool:
        a = self._nx.can_reach(source, target)
        b = self._mat.can_reach(source, target)
        if a != b:
            raise SolverMismatch("can_reach", a, b, {"source": source, "target": target})
        return a

    def is_connected(self) -> bool:
        a = self._nx.is_connected()
        b = self._mat.is_connected()
        if a != b:
            raise SolverMismatch("is_connected", a, b, {})
        return a

    def count_components(self, component_type: str) -> int:
        a = self._nx.count_components(component_type)
        b = self._mat.count_components(component_type)
        if a != b:
            raise SolverMismatch("count_components", a, b, {"type": component_type})
        return a

    def has_short_circuit(self) -> bool:
        a = self._nx.has_short_circuit()
        b = self._mat.has_short_circuit()
        if a != b:
            raise SolverMismatch("has_short_circuit", a, b, {})
        return a

    def conducting_path_edges(self, source: str, target: str) -> list[tuple[str, str, int]]:
        """Verified conducting path edges between *source* and *target*."""
        reachable = self.can_reach(source, target)
        return self._nx.conducting_path_edges(source, target) if reachable else []

    def short_circuit_edges(self) -> list[tuple[str, str, int]]:
        """Verified short-circuit loop edges if a short circuit exists."""
        has_sc = self.has_short_circuit()
        return self._nx.short_circuit_edges() if has_sc else []
