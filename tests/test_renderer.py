"""
Tests for SVG builder and renderer pipeline (image-free — no CairoSVG dependency required).
"""

import pytest

from gridlens.circuit.graph import generate_random_circuit
from gridlens.renderer.svg_builder import build_svg


class TestSvgBuilder:
    def test_produces_svg_string(self):
        circuit = generate_random_circuit(n_nodes=4, n_edges=5, seed=0)
        svg = build_svg(circuit)
        assert isinstance(svg, str)
        assert "<svg" in svg.lower() or "svg" in svg

    def test_all_nodes_mentioned(self):
        circuit = generate_random_circuit(n_nodes=4, n_edges=5, seed=1)
        svg = build_svg(circuit)
        for node in circuit.nodes:
            assert node in svg

    def test_different_seeds_produce_different_svgs(self):
        c1 = generate_random_circuit(seed=10)
        c2 = generate_random_circuit(seed=11)
        assert build_svg(c1) != build_svg(c2)

    def test_empty_circuit(self):
        from gridlens.circuit.graph import CircuitGraph
        cg = CircuitGraph("empty")
        svg = build_svg(cg)
        assert "<svg" in svg.lower() or "svg" in svg

    def test_highlight_and_parallel_edges(self):
        from gridlens.circuit.components import resistor, wire
        from gridlens.circuit.graph import CircuitGraph

        cg = CircuitGraph("parallel")
        cg.add_node("n0")
        cg.add_node("n1")
        k1 = cg.add_component("n0", "n1", resistor(100, label="R1"))
        cg.add_component("n0", "n1", wire())
        svg = build_svg(cg, highlight_edges={("n0", "n1", k1)}, highlight_nodes={"n0", "n1"})
        assert "R1" in svg
        assert "n0" in svg
        assert "n1" in svg
