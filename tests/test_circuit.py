"""
Tests for circuit model and dual solvers.
"""

import pytest

from gridlens.circuit.components import ComponentType, resistor, switch, voltage_source, wire
from gridlens.circuit.cross_verify import CrossVerifiedSolver, SolverMismatch
from gridlens.circuit.graph import CircuitGraph, generate_random_circuit
from gridlens.circuit.solver_matrix import MatrixSolver
from gridlens.circuit.solver_nx import NetworkXSolver


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def simple_circuit() -> CircuitGraph:
    """
    n0 --[R]--> n1 --[wire]--> n2
                |
              [switch_open]
                |
               n3
    """
    cg = CircuitGraph("simple")
    cg.add_node("n0")
    cg.add_node("n1")
    cg.add_node("n2")
    cg.add_node("n3")
    cg.add_component("n0", "n1", resistor(100))
    cg.add_component("n1", "n2", wire())
    cg.add_component("n1", "n3", switch(closed=False))
    return cg


@pytest.fixture()
def short_circuit() -> CircuitGraph:
    """
    n0 --[V_source]--> n1 --[wire]--> n0   (short!)
    """
    cg = CircuitGraph("short")
    cg.add_node("n0")
    cg.add_node("n1")
    cg.add_component("n0", "n1", voltage_source(9.0, label="V1"))
    cg.add_component("n1", "n0", wire())
    return cg


# ---------------------------------------------------------------------------
# NetworkX solver tests
# ---------------------------------------------------------------------------

class TestNetworkXSolver:
    def test_reachability_true(self, simple_circuit):
        solver = NetworkXSolver(simple_circuit)
        assert solver.can_reach("n0", "n2") is True

    def test_reachability_false_open_switch(self, simple_circuit):
        solver = NetworkXSolver(simple_circuit)
        assert solver.can_reach("n0", "n3") is False

    def test_connectivity_false(self, simple_circuit):
        """
        The conducting subgraph {n0--n1--n2} is connected.
        n3 is isolated (open switch) so it is NOT part of the conducting
        subgraph — both solvers should report conducting subgraph as connected.
        A disconnected case requires two disjoint conducting components.
        """
        solver = NetworkXSolver(simple_circuit)
        # n0, n1, n2 form one connected conducting component → True
        assert solver.is_connected() is True

    def test_connectivity_truly_disconnected(self):
        """Two resistors with no path between them → not connected."""
        from gridlens.circuit.components import resistor
        cg = CircuitGraph("disco")
        for n in ["a", "b", "c", "d"]:
            cg.add_node(n)
        cg.add_component("a", "b", resistor(10))
        cg.add_component("c", "d", resistor(20))
        solver = NetworkXSolver(cg)
        assert solver.is_connected() is False

    def test_component_count_resistor(self, simple_circuit):
        solver = NetworkXSolver(simple_circuit)
        assert solver.count_components("resistor") == 1
        assert solver.count_components("wire") == 1
        assert solver.count_components("capacitor") == 0

    def test_short_circuit_detected(self, short_circuit):
        solver = NetworkXSolver(short_circuit)
        assert solver.has_short_circuit() is True

    def test_no_short_circuit(self, simple_circuit):
        solver = NetworkXSolver(simple_circuit)
        assert solver.has_short_circuit() is False


# ---------------------------------------------------------------------------
# Matrix solver tests (same assertions)
# ---------------------------------------------------------------------------

class TestMatrixSolver:
    def test_reachability_true(self, simple_circuit):
        solver = MatrixSolver(simple_circuit)
        assert solver.can_reach("n0", "n2") is True

    def test_reachability_false_open_switch(self, simple_circuit):
        solver = MatrixSolver(simple_circuit)
        assert solver.can_reach("n0", "n3") is False

    def test_connectivity_false(self, simple_circuit):
        """
        Conducting subgraph {n0--n1--n2} is connected.
        n3 isolated (open switch) → not in conducting subgraph.
        """
        solver = MatrixSolver(simple_circuit)
        assert solver.is_connected() is True

    def test_connectivity_truly_disconnected(self):
        """Two disjoint conducting components → not connected."""
        from gridlens.circuit.components import resistor
        cg = CircuitGraph("disco")
        for n in ["a", "b", "c", "d"]:
            cg.add_node(n)
        cg.add_component("a", "b", resistor(10))
        cg.add_component("c", "d", resistor(20))
        solver = MatrixSolver(cg)
        assert solver.is_connected() is False

    def test_component_count(self, simple_circuit):
        solver = MatrixSolver(simple_circuit)
        assert solver.count_components("resistor") == 1

    def test_short_circuit_detected(self, short_circuit):
        solver = MatrixSolver(short_circuit)
        assert solver.has_short_circuit() is True

    def test_no_short_circuit(self, simple_circuit):
        solver = MatrixSolver(simple_circuit)
        assert solver.has_short_circuit() is False


# ---------------------------------------------------------------------------
# Cross-verification tests
# ---------------------------------------------------------------------------

class TestCrossVerify:
    @pytest.mark.parametrize("seed", range(20))
    def test_solvers_agree_on_random_circuits(self, seed):
        circuit = generate_random_circuit(n_nodes=5, n_edges=7, seed=seed)
        solver = CrossVerifiedSolver(circuit)
        # Should not raise SolverMismatch
        solver.is_connected()
        solver.has_short_circuit()
        nodes = circuit.nodes
        if len(nodes) >= 2:
            solver.can_reach(nodes[0], nodes[-1])

    def test_component_serialisation_round_trip(self):
        circuit = generate_random_circuit(seed=99)
        d = circuit.to_dict()
        restored = CircuitGraph.from_dict(d)
        assert len(restored.nodes) == len(circuit.nodes)
        assert len(restored.edges) == len(circuit.edges)

    @pytest.mark.parametrize("topology", ["random", "wheatstone_bridge", "ladder", "series_parallel"])
    def test_topologies_cross_verify(self, topology):
        from gridlens.circuit.graph import generate_circuit

        circuit = generate_circuit(topology=topology, seed=42)
        solver = CrossVerifiedSolver(circuit)
        solver.is_connected()
        solver.has_short_circuit()
        nodes = circuit.nodes
        edges = solver.conducting_path_edges(nodes[0], nodes[-1])
        if solver.can_reach(nodes[0], nodes[-1]):
            assert len(edges) >= 1
        else:
            assert edges == []

    def test_short_circuit_edges(self, short_circuit):
        solver = CrossVerifiedSolver(short_circuit)
        loop = solver.short_circuit_edges()
        assert len(loop) == 2
