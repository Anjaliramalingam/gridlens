"""
Dataset generator — combines circuit generation + task labelling.
"""

from __future__ import annotations

import datetime
import random
from pathlib import Path
from typing import Callable

from gridlens.circuit.components import ComponentType
from gridlens.circuit.cross_verify import CrossVerifiedSolver
from gridlens.circuit.graph import CircuitGraph, TOPOLOGIES, generate_circuit
from gridlens.tasks.schema import DatasetManifest, Task, TaskType
from gridlens.tasks.store import TaskStore


def _make_reachability_task(circuit: CircuitGraph, solver: CrossVerifiedSolver, seed: int) -> Task:
    rng = random.Random(seed + 1)
    nodes = circuit.nodes
    if len(nodes) < 2:
        nodes = nodes + nodes
    src, tgt = rng.sample(nodes, 2)
    answer = solver.can_reach(src, tgt)
    return Task(
        circuit_id=circuit.graph_id,
        circuit=circuit.to_dict(),
        task_type=TaskType.REACHABILITY,
        question=f"Can current flow from node {src} to node {tgt}?",
        answer=answer,
        answer_type="bool",
        params={"source": src, "target": tgt},
        seed=seed,
    )


def _make_connectivity_task(circuit: CircuitGraph, solver: CrossVerifiedSolver, seed: int) -> Task:
    answer = solver.is_connected()
    return Task(
        circuit_id=circuit.graph_id,
        circuit=circuit.to_dict(),
        task_type=TaskType.CONNECTIVITY,
        question="Is the circuit fully connected (can current flow between all nodes)?",
        answer=answer,
        answer_type="bool",
        params={},
        seed=seed,
    )


def _make_component_count_task(circuit: CircuitGraph, solver: CrossVerifiedSolver, seed: int) -> Task:
    rng = random.Random(seed + 2)
    # Pick a component type that actually appears or choose randomly
    countable = [
        ComponentType.RESISTOR,
        ComponentType.CAPACITOR,
        ComponentType.INDUCTOR,
        ComponentType.VOLTAGE_SOURCE,
    ]
    ct = rng.choice(countable)
    answer = solver.count_components(ct.value)
    return Task(
        circuit_id=circuit.graph_id,
        circuit=circuit.to_dict(),
        task_type=TaskType.COMPONENT_COUNT,
        question=f"How many {ct.value.replace('_', ' ')}s are in the circuit?",
        answer=answer,
        answer_type="int",
        params={"component_type": ct.value},
        seed=seed,
    )


def _make_short_circuit_task(circuit: CircuitGraph, solver: CrossVerifiedSolver, seed: int) -> Task:
    answer = solver.has_short_circuit()
    return Task(
        circuit_id=circuit.graph_id,
        circuit=circuit.to_dict(),
        task_type=TaskType.SHORT_CIRCUIT,
        question="Does this circuit contain a short circuit?",
        answer=answer,
        answer_type="bool",
        params={},
        seed=seed,
    )


_TASK_MAKERS: list[Callable[[CircuitGraph, CrossVerifiedSolver, int], Task]] = [
    _make_reachability_task,
    _make_connectivity_task,
    _make_component_count_task,
    _make_short_circuit_task,
]


def generate_dataset(
    n: int,
    output_path: str | Path,
    seed: int = 42,
    n_nodes: int = 6,
    n_edges: int = 8,
    tasks_per_circuit: int = 2,
    topologies: tuple[str, ...] = TOPOLOGIES,
) -> DatasetManifest:
    """
    Generate *n* tasks and write them to a JSONL store.

    Each circuit gets `tasks_per_circuit` different task types across the chosen topologies.
    """
    store = TaskStore(output_path)
    manifest = DatasetManifest(
        generator_config={
            "n": n,
            "seed": seed,
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "tasks_per_circuit": tasks_per_circuit,
            "topologies": list(topologies),
        },
        created_at=datetime.datetime.utcnow().isoformat() + "Z",
    )

    rng = random.Random(seed)
    type_counts: dict[str, int] = {}
    generated = 0

    circuit_seed = seed
    topo_idx = 0
    while generated < n:
        topology = topologies[topo_idx % len(topologies)] if topologies else "random"
        topo_idx += 1
        circuit = generate_circuit(
            topology=topology,
            n_nodes=n_nodes,
            n_edges=n_edges,
            seed=circuit_seed,
            graph_id=f"{topology[:3]}_{circuit_seed}",
        )
        solver = CrossVerifiedSolver(circuit)

        makers = rng.sample(_TASK_MAKERS, min(tasks_per_circuit, len(_TASK_MAKERS)))
        for maker in makers:
            if generated >= n:
                break
            try:
                task = maker(circuit, solver, circuit_seed)
                task.topology = topology
                store.append(task)
                tt = task.task_type.value
                type_counts[tt] = type_counts.get(tt, 0) + 1
                generated += 1
            except Exception:
                pass  # skip bad circuits silently

        circuit_seed += 1

    manifest.n_tasks = generated
    manifest.task_type_counts = type_counts
    return manifest
