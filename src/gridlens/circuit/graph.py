"""
Circuit graph — a thin wrapper around a NetworkX MultiGraph.

Nodes  = circuit terminals / junctions (string IDs like "n0", "n1").
Edges  = components (resistors, wires, switches …).

Each edge carries the attribute dict returned by circuit.components.make_component().
"""

from __future__ import annotations

import random
from typing import Any, Iterator

import networkx as nx

from gridlens.circuit.components import (
    ComponentType,
    CONDUCTING_COMPONENTS,
    capacitor,
    inductor,
    resistor,
    switch,
    voltage_source,
    wire,
)


class CircuitGraph:
    """Mutable directed-current circuit represented as a NetworkX MultiGraph."""

    def __init__(self, graph_id: str | None = None) -> None:
        self.graph_id = graph_id or "circuit"
        self._g: nx.MultiGraph = nx.MultiGraph()

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def add_node(self, node_id: str, **attrs: Any) -> None:
        self._g.add_node(node_id, **attrs)

    def add_component(
        self,
        u: str,
        v: str,
        component: dict[str, Any],
        edge_id: str | None = None,
    ) -> int:
        """Add a component between nodes u and v; return the edge key."""
        key = self._g.add_edge(u, v, key=edge_id, **component)
        return key

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def nodes(self) -> list[str]:
        return list(self._g.nodes())

    @property
    def edges(self) -> list[tuple[str, str, int, dict[str, Any]]]:
        return list(self._g.edges(data=True, keys=True))

    def conducting_subgraph(self) -> nx.MultiGraph:
        """Return a subgraph containing only edges whose component conducts."""
        edges_to_keep = [
            (u, v, k)
            for u, v, k, d in self._g.edges(data=True, keys=True)
            if d.get("conducts", False)
        ]
        return self._g.edge_subgraph(edges_to_keep).copy()

    def component_counts(self) -> dict[ComponentType, int]:
        """Return a count of each component type present in the graph."""
        counts: dict[ComponentType, int] = {}
        for _, _, _, d in self._g.edges(data=True, keys=True):
            ct = d.get("type")
            if ct is not None:
                counts[ct] = counts.get(ct, 0) + 1
        return counts

    def has_voltage_source(self) -> bool:
        return ComponentType.VOLTAGE_SOURCE in self.component_counts()

    def to_dict(self) -> dict[str, Any]:
        """Serialisable representation."""
        return {
            "graph_id": self.graph_id,
            "nodes": self.nodes,
            "edges": [
                {
                    "u": u,
                    "v": v,
                    "key": k,
                    **{kk: (vv.value if isinstance(vv, ComponentType) else vv) for kk, vv in d.items()},
                }
                for u, v, k, d in self.edges
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CircuitGraph":
        cg = cls(graph_id=data.get("graph_id"))
        for n in data["nodes"]:
            cg.add_node(n)
        for e in data["edges"]:
            u, v = e.pop("u"), e.pop("v")
            e.pop("key", None)
            if "type" in e:
                e["type"] = ComponentType(e["type"])
            cg.add_component(u, v, e)
        return cg

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"CircuitGraph(id={self.graph_id!r}, "
            f"nodes={len(self._g.nodes)}, edges={len(self._g.edges)})"
        )


# ---------------------------------------------------------------------------
# Procedural generator
# ---------------------------------------------------------------------------

_COMPONENT_FACTORIES = [
    lambda rng: wire(),
    lambda rng: resistor(round(rng.uniform(1, 1e4), 1)),
    lambda rng: capacitor(round(rng.uniform(1e-9, 1e-3), 12)),
    lambda rng: inductor(round(rng.uniform(1e-6, 1.0), 9)),
    lambda rng: switch(closed=rng.random() > 0.3),
]


def generate_random_circuit(
    n_nodes: int = 6,
    n_edges: int = 8,
    seed: int | None = None,
    ensure_voltage_source: bool = True,
    graph_id: str | None = None,
) -> CircuitGraph:
    """
    Generate a random planar-ish circuit.

    Strategy:
    1. Build a random connected spanning tree (guarantees connectivity of the base).
    2. Add extra random edges up to n_edges.
    3. Optionally attach a voltage source between two random non-adjacent nodes.
    """
    rng = random.Random(seed)
    cg = CircuitGraph(graph_id=graph_id or f"rnd_{seed}")

    node_ids = [f"n{i}" for i in range(n_nodes)]
    for nid in node_ids:
        cg.add_node(nid)

    # 1. Spanning tree (shuffle → random structure)
    shuffled = node_ids[:]
    rng.shuffle(shuffled)
    for i in range(1, len(shuffled)):
        factory = rng.choice(_COMPONENT_FACTORIES)
        cg.add_component(shuffled[i - 1], shuffled[i], factory(rng))

    # 2. Extra edges
    extra = n_edges - (n_nodes - 1)
    for _ in range(max(0, extra)):
        u = rng.choice(node_ids)
        v = rng.choice(node_ids)
        if u != v:
            factory = rng.choice(_COMPONENT_FACTORIES)
            cg.add_component(u, v, factory(rng))

    # 3. Voltage source
    if ensure_voltage_source:
        u, v = rng.sample(node_ids, 2)
        cg.add_component(u, v, voltage_source(round(rng.uniform(1.5, 24), 1), label="V1"))

    return cg


def generate_wheatstone_bridge(
    seed: int | None = None,
    graph_id: str | None = None,
) -> CircuitGraph:
    """Generate a classic 4-node Wheatstone bridge topology with a voltage source."""
    rng = random.Random(seed)
    cg = CircuitGraph(graph_id=graph_id or f"bridge_{seed}")
    nodes = ["n0", "n1", "n2", "n3", "n4", "n5"]
    for nid in nodes:
        cg.add_node(nid)

    # Supply rail n0 -> n5 via source
    cg.add_component("n0", "n5", voltage_source(round(rng.uniform(5.0, 24.0), 1), label="V1"))
    cg.add_component("n0", "n1", wire() if rng.random() > 0.3 else switch(closed=rng.random() > 0.35))
    cg.add_component("n4", "n5", wire())

    # Bridge diamond: n1 -> {n2, n3} -> n4
    bridge_edges = [("n1", "n2"), ("n1", "n3"), ("n2", "n4"), ("n3", "n4")]
    for idx, (u, v) in enumerate(bridge_edges, start=1):
        comp = rng.choice([
            lambda r: resistor(round(r.uniform(10, 1000), 1), label=f"R{idx}"),
            lambda r: switch(closed=r.random() > 0.3, label=f"S{idx}"),
            lambda r: wire(),
        ])(rng)
        cg.add_component(u, v, comp)

    # Cross bridge branch n2 <-> n3
    cross_comp = rng.choice([
        resistor(round(rng.uniform(10, 500), 1), label="Rb"),
        switch(closed=rng.random() > 0.4, label="Sb"),
        capacitor(round(rng.uniform(1e-6, 1e-4), 8)),
    ])
    cg.add_component("n2", "n3", cross_comp)
    return cg


def generate_ladder_circuit(
    rungs: int = 3,
    seed: int | None = None,
    graph_id: str | None = None,
) -> CircuitGraph:
    """Generate a two-rail resistive/switched ladder circuit."""
    rng = random.Random(seed)
    cg = CircuitGraph(graph_id=graph_id or f"ladder_{seed}")
    top = [f"n{i}" for i in range(rungs + 1)]
    bot = [f"n{rungs + 1 + i}" for i in range(rungs + 1)]
    for nid in top + bot:
        cg.add_node(nid)

    cg.add_component(top[0], bot[0], voltage_source(round(rng.uniform(5.0, 24.0), 1), label="V1"))

    for i in range(rungs):
        top_comp = rng.choice(_COMPONENT_FACTORIES)(rng)
        bot_comp = wire() if rng.random() > 0.4 else rng.choice(_COMPONENT_FACTORIES)(rng)
        cg.add_component(top[i], top[i + 1], top_comp)
        cg.add_component(bot[i], bot[i + 1], bot_comp)
        rung_comp = rng.choice(_COMPONENT_FACTORIES)(rng)
        cg.add_component(top[i + 1], bot[i + 1], rung_comp)

    return cg


def generate_series_parallel_circuit(
    seed: int | None = None,
    graph_id: str | None = None,
) -> CircuitGraph:
    """Generate a clean series + parallel branch circuit."""
    rng = random.Random(seed)
    cg = CircuitGraph(graph_id=graph_id or f"sp_{seed}")
    for nid in ("n0", "n1", "n2", "n3", "n4", "n5"):
        cg.add_node(nid)

    cg.add_component("n0", "n5", voltage_source(round(rng.uniform(5.0, 24.0), 1), label="V1"))
    cg.add_component("n0", "n1", rng.choice(_COMPONENT_FACTORIES)(rng))
    # Parallel branches between n1 and n3
    cg.add_component("n1", "n2", rng.choice(_COMPONENT_FACTORIES)(rng))
    cg.add_component("n2", "n3", rng.choice(_COMPONENT_FACTORIES)(rng))
    cg.add_component("n1", "n4", rng.choice(_COMPONENT_FACTORIES)(rng))
    cg.add_component("n4", "n3", rng.choice(_COMPONENT_FACTORIES)(rng))
    cg.add_component("n3", "n5", rng.choice(_COMPONENT_FACTORIES)(rng))
    return cg


TOPOLOGIES = ("random", "wheatstone_bridge", "ladder", "series_parallel")


def generate_circuit(
    topology: str = "random",
    n_nodes: int = 6,
    n_edges: int = 8,
    seed: int | None = None,
    graph_id: str | None = None,
) -> CircuitGraph:
    """Dispatch to a named circuit topology generator."""
    if topology == "wheatstone_bridge":
        return generate_wheatstone_bridge(seed=seed, graph_id=graph_id)
    if topology == "ladder":
        rungs = max(2, min(4, n_nodes // 2))
        return generate_ladder_circuit(rungs=rungs, seed=seed, graph_id=graph_id)
    if topology == "series_parallel":
        return generate_series_parallel_circuit(seed=seed, graph_id=graph_id)
    return generate_random_circuit(n_nodes=n_nodes, n_edges=n_edges, seed=seed, graph_id=graph_id)
