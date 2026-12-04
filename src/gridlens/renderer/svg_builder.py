"""
SVG circuit diagram builder.

Lays out nodes with topology-aware / planar-friendly positioning, offsets
parallel multi-edges so components never overlap, draws crisp schematic
symbols, and optionally highlights ground-truth paths or short-circuit loops.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

import networkx as nx
import svgwrite

from gridlens.circuit.components import ComponentType
from gridlens.circuit.graph import CircuitGraph


# ---------------------------------------------------------------------------
# Color palette & styling
# ---------------------------------------------------------------------------

COLORS = {
    "wire": "#1f2937",
    "resistor": "#2563eb",
    "capacitor": "#d97706",
    "inductor": "#7c3aed",
    "voltage_source": "#059669",
    "switch_open": "#dc2626",
    "switch_closed": "#16a34a",
}

STROKE_WIDTH = 2.5


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def _normalize_positions(
    raw: dict[str, tuple[float, float]],
    width: int,
    height: int,
    pad_x: float = 80.0,
    pad_top: float = 55.0,
    pad_bottom: float = 70.0,
) -> dict[str, tuple[float, float]]:
    if not raw:
        return {}
    if len(raw) == 1:
        only = next(iter(raw))
        return {only: (width / 2.0, (pad_top + (height - pad_bottom)) / 2.0)}

    xs = [p[0] for p in raw.values()]
    ys = [p[1] for p in raw.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)

    usable_w = max(width - 2 * pad_x, 100.0)
    usable_h = max(height - pad_top - pad_bottom, 100.0)

    return {
        n: (
            pad_x + ((x - min_x) / span_x) * usable_w,
            pad_top + ((y - min_y) / span_y) * usable_h,
        )
        for n, (x, y) in raw.items()
    }


def _relax_overlaps(
    positions: dict[str, tuple[float, float]],
    min_dist: float = 95.0,
    iterations: int = 40,
) -> dict[str, tuple[float, float]]:
    """Push any too-close nodes apart so labels & symbols stay readable."""
    nodes = list(positions.keys())
    if len(nodes) < 2:
        return positions
    pos = {n: [x, y] for n, (x, y) in positions.items()}
    for _ in range(iterations):
        moved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                dx = pos[v][0] - pos[u][0]
                dy = pos[v][1] - pos[u][1]
                dist = math.hypot(dx, dy) or 1e-3
                if dist < min_dist:
                    push = (min_dist - dist) * 0.35
                    ux, uy = dx / dist, dy / dist
                    pos[u][0] -= ux * push
                    pos[u][1] -= uy * push
                    pos[v][0] += ux * push
                    pos[v][1] += uy * push
                    moved = True
        if not moved:
            break
    return {n: (xy[0], xy[1]) for n, xy in pos.items()}


def _compute_positions(
    circuit: CircuitGraph,
    width: int,
    height: int,
    seed: int | None = None,
) -> dict[str, tuple[float, float]]:
    nodes = circuit.nodes
    if not nodes:
        return {}

    gid = circuit.graph_id or ""
    raw: dict[str, tuple[float, float]] = {}

    # Textbook preset positions for named topologies
    if gid.startswith("bri") and set(nodes) >= {"n0", "n1", "n2", "n3", "n4", "n5"}:
        raw = {
            "n0": (0.4, 1.35),
            "n1": (0.4, 0.45),
            "n2": (1.2, 0.0),
            "n3": (1.2, 0.85),
            "n4": (2.0, 0.45),
            "n5": (2.0, 1.35),
        }
    elif gid.startswith("sp_") and set(nodes) >= {"n0", "n1", "n2", "n3", "n4", "n5"}:
        raw = {
            "n0": (0.4, 1.35),
            "n1": (0.4, 0.45),
            "n2": (1.2, 0.0),
            "n4": (1.2, 0.85),
            "n3": (2.0, 0.45),
            "n5": (2.0, 1.35),
        }
    elif gid.startswith("lad") and len(nodes) % 2 == 0:
        half = len(nodes) // 2
        for i in range(half):
            raw[f"n{i}"] = (float(i), 0.0)
            raw[f"n{half + i}"] = (float(i), 1.0)
        if set(raw.keys()) != set(nodes):
            raw = {}

    if not raw:
        simple = nx.Graph()
        simple.add_nodes_from(nodes)
        for u, v, _, _ in circuit.edges:
            if u != v:
                simple.add_edge(u, v)

        if len(nodes) == 2:
            raw = {nodes[0]: (0.0, 0.5), nodes[1]: (1.0, 0.5)}
        elif len(nodes) >= 3:
            try:
                is_planar, _ = nx.check_planarity(simple)
            except Exception:
                is_planar = False

            try:
                if is_planar and nx.is_connected(simple) and len(simple.edges) >= 3:
                    layout = nx.kamada_kawai_layout(simple)
                elif nx.is_connected(simple):
                    layout = nx.kamada_kawai_layout(simple)
                else:
                    layout = nx.spring_layout(simple, seed=seed if seed is not None else 42, k=1.4)
                raw = {n: (float(layout[n][0]), float(layout[n][1])) for n in nodes}
            except Exception:
                cols = max(2, math.ceil(math.sqrt(len(nodes))))
                raw = {n: (float(i % cols), float(i // cols)) for i, n in enumerate(nodes)}

    normed = _normalize_positions(raw, width, height)
    relaxed = _relax_overlaps(normed, min_dist=85.0)
    return _normalize_positions(relaxed, width, height)


def _jitter(pos: tuple[float, float], rng: random.Random, amount: float) -> tuple[float, float]:
    return (pos[0] + rng.uniform(-amount, amount), pos[1] + rng.uniform(-amount, amount))


# ---------------------------------------------------------------------------
# Geometry & component drawing helpers
# ---------------------------------------------------------------------------

def _midpoint(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)


def _unit_vector(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy) or 1.0
    return dx / length, dy / length


def _offset_endpoints(
    p1: tuple[float, float],
    p2: tuple[float, float],
    offset: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if abs(offset) < 1e-3:
        return p1, p2
    ux, uy = _unit_vector(p1, p2)
    perp = (-uy, ux)
    # Taper slightly near nodes via short orthogonal stubs
    q1 = (p1[0] + ux * 16 + perp[0] * offset, p1[1] + uy * 16 + perp[1] * offset)
    q2 = (p2[0] - ux * 16 + perp[0] * offset, p2[1] - uy * 16 + perp[1] * offset)
    return q1, q2


def _draw_stubs(
    dwg: svgwrite.Drawing,
    p1: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
    p2: tuple[float, float],
    color: str,
) -> None:
    if p1 != q1:
        dwg.add(dwg.line(p1, q1, stroke=color, stroke_width=STROKE_WIDTH))
    if p2 != q2:
        dwg.add(dwg.line(q2, p2, stroke=color, stroke_width=STROKE_WIDTH))


def _draw_wire(dwg: svgwrite.Drawing, p1: tuple, p2: tuple) -> None:
    dwg.add(dwg.line(p1, p2, stroke=COLORS["wire"], stroke_width=STROKE_WIDTH))


def _draw_resistor(dwg: svgwrite.Drawing, p1: tuple, p2: tuple, label: str = "") -> None:
    """Draw a resistor as a clean zigzag with straight lead wires."""
    mx, my = _midpoint(p1, p2)
    ux, uy = _unit_vector(p1, p2)
    perp = (-uy, ux)
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    body_half = min(22.0, dist * 0.35)
    b1 = (mx - ux * body_half, my - uy * body_half)
    b2 = (mx + ux * body_half, my + uy * body_half)

    dwg.add(dwg.line(p1, b1, stroke=COLORS["resistor"], stroke_width=STROKE_WIDTH))
    dwg.add(dwg.line(b2, p2, stroke=COLORS["resistor"], stroke_width=STROKE_WIDTH))

    n_zags = 6
    pts = [b1]
    for i in range(n_zags):
        t = (i + 0.5) / n_zags
        bx = b1[0] + (b2[0] - b1[0]) * t
        by = b1[1] + (b2[1] - b1[1]) * t
        amp = 8.0 * (1 if i % 2 == 0 else -1)
        pts.append((bx + perp[0] * amp, by + perp[1] * amp))
    pts.append(b2)
    dwg.add(
        dwg.polyline(
            pts,
            fill="none",
            stroke=COLORS["resistor"],
            stroke_width=STROKE_WIDTH,
            stroke_linejoin="round",
        )
    )
    if label:
        dwg.add(dwg.text(
            label,
            insert=(mx + perp[0] * 14 - 8, my + perp[1] * 14 + 3),
            font_size=10,
            font_weight="bold",
            fill=COLORS["resistor"],
        ))


def _draw_capacitor(dwg: svgwrite.Drawing, p1: tuple, p2: tuple, label: str = "") -> None:
    """Draw capacitor as two parallel plates."""
    mx, my = _midpoint(p1, p2)
    ux, uy = _unit_vector(p1, p2)
    perp = (-uy, ux)
    gap = 8
    plate_len = 18
    for sign in (-1, 1):
        cx = mx + sign * ux * gap / 2
        cy = my + sign * uy * gap / 2
        dwg.add(dwg.line(
            (cx - perp[0] * plate_len / 2, cy - perp[1] * plate_len / 2),
            (cx + perp[0] * plate_len / 2, cy + perp[1] * plate_len / 2),
            stroke=COLORS["capacitor"], stroke_width=STROKE_WIDTH + 0.8,
        ))
    dwg.add(dwg.line(p1, (mx - ux * gap / 2, my - uy * gap / 2), stroke=COLORS["capacitor"], stroke_width=STROKE_WIDTH))
    dwg.add(dwg.line((mx + ux * gap / 2, my + uy * gap / 2), p2, stroke=COLORS["capacitor"], stroke_width=STROKE_WIDTH))
    if label:
        dwg.add(dwg.text(
            label,
            insert=(mx + perp[0] * 14 - 8, my + perp[1] * 14 + 3),
            font_size=10,
            font_weight="bold",
            fill=COLORS["capacitor"],
        ))


def _draw_inductor(dwg: svgwrite.Drawing, p1: tuple, p2: tuple, label: str = "") -> None:
    """Draw inductor as 4 coil loops with straight leads."""
    mx, my = _midpoint(p1, p2)
    ux, uy = _unit_vector(p1, p2)
    perp = (-uy, ux)
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    body_half = min(24.0, dist * 0.38)
    b1 = (mx - ux * body_half, my - uy * body_half)
    b2 = (mx + ux * body_half, my + uy * body_half)

    dwg.add(dwg.line(p1, b1, stroke=COLORS["inductor"], stroke_width=STROKE_WIDTH))
    dwg.add(dwg.line(b2, p2, stroke=COLORS["inductor"], stroke_width=STROKE_WIDTH))

    n_bumps = 4
    for i in range(n_bumps):
        t0 = i / n_bumps
        t1 = (i + 1) / n_bumps
        bx0 = b1[0] + (b2[0] - b1[0]) * t0
        by0 = b1[1] + (b2[1] - b1[1]) * t0
        bx1 = b1[0] + (b2[0] - b1[0]) * t1
        by1 = b1[1] + (b2[1] - b1[1]) * t1
        r = max(math.hypot(bx1 - bx0, by1 - by0) / 2, 2.0)
        dwg.add(dwg.path(
            d=f"M {bx0:.1f},{by0:.1f} A {r:.1f},{r:.1f} 0 0,1 {bx1:.1f},{by1:.1f}",
            fill="none", stroke=COLORS["inductor"], stroke_width=STROKE_WIDTH,
        ))
    if label:
        dwg.add(dwg.text(
            label,
            insert=(mx + perp[0] * 15 - 8, my + perp[1] * 15 + 3),
            font_size=10,
            font_weight="bold",
            fill=COLORS["inductor"],
        ))


def _draw_voltage_source(dwg: svgwrite.Drawing, p1: tuple, p2: tuple, label: str = "") -> None:
    """Draw voltage source as a circle with + / - markings."""
    mx, my = _midpoint(p1, p2)
    r = 18
    ux, uy = _unit_vector(p1, p2)
    perp = (-uy, ux)
    dwg.add(dwg.line(p1, (mx - ux * r, my - uy * r), stroke=COLORS["voltage_source"], stroke_width=STROKE_WIDTH))
    dwg.add(dwg.line((mx + ux * r, my + uy * r), p2, stroke=COLORS["voltage_source"], stroke_width=STROKE_WIDTH))
    dwg.add(dwg.circle(center=(mx, my), r=r, fill="#ecfdf5", stroke=COLORS["voltage_source"], stroke_width=STROKE_WIDTH))
    dwg.add(dwg.text("+", insert=(mx + ux * 6 - 4, my + uy * 6 + 4), font_size=12, font_weight="bold", fill=COLORS["voltage_source"]))
    dwg.add(dwg.text("−", insert=(mx - ux * 10 - 4, my - uy * 10 + 4), font_size=12, font_weight="bold", fill=COLORS["voltage_source"]))
    if label:
        dwg.add(dwg.text(
            label,
            insert=(mx + perp[0] * 24 - 8, my + perp[1] * 24 + 3),
            font_size=10,
            font_weight="bold",
            fill=COLORS["voltage_source"],
        ))


def _draw_switch(dwg: svgwrite.Drawing, p1: tuple, p2: tuple, closed: bool, label: str = "") -> None:
    """Draw open/closed switch."""
    mx, my = _midpoint(p1, p2)
    ux, uy = _unit_vector(p1, p2)
    perp = (-uy, ux)
    color = COLORS["switch_closed"] if closed else COLORS["switch_open"]
    pivot = (mx - ux * 14, my - uy * 14)
    end = (mx + ux * 14, my + uy * 14)
    dwg.add(dwg.line(p1, pivot, stroke=color, stroke_width=STROKE_WIDTH))
    dwg.add(dwg.line(end, p2, stroke=color, stroke_width=STROKE_WIDTH))
    if closed:
        dwg.add(dwg.line(pivot, end, stroke=color, stroke_width=STROKE_WIDTH + 0.5))
    else:
        rad = math.radians(35)
        arm_len = 28
        arm_end = (
            pivot[0] + arm_len * (ux * math.cos(rad) - uy * math.sin(rad)),
            pivot[1] + arm_len * (ux * math.sin(rad) + uy * math.cos(rad)),
        )
        dwg.add(dwg.line(pivot, arm_end, stroke=color, stroke_width=STROKE_WIDTH + 0.5))
    for pt in (pivot, end):
        dwg.add(dwg.circle(center=pt, r=3.5, fill="white", stroke=color, stroke_width=2))
    if label:
        dwg.add(dwg.text(
            label,
            insert=(mx + perp[0] * 16 - 8, my + perp[1] * 16 + 3),
            font_size=10,
            font_weight="bold",
            fill=color,
        ))


def _draw_legend(dwg: svgwrite.Drawing, width: int, height: int) -> None:
    """Draw a compact component color/symbol legend along the bottom."""
    items = [
        ("Wire", COLORS["wire"]),
        ("Resistor", COLORS["resistor"]),
        ("Capacitor", COLORS["capacitor"]),
        ("Inductor", COLORS["inductor"]),
        ("Source (V)", COLORS["voltage_source"]),
        ("Switch Closed", COLORS["switch_closed"]),
        ("Switch Open", COLORS["switch_open"]),
    ]
    y = height - 22
    dwg.add(dwg.line((16, y - 16), (width - 16, y - 16), stroke="#e5e7eb", stroke_width=1))
    step = (width - 32) / len(items)
    for idx, (name, color) in enumerate(items):
        x = 20 + idx * step
        dwg.add(dwg.circle(center=(x + 5, y), r=4.5, fill=color))
        dwg.add(dwg.text(name, insert=(x + 13, y + 3.5), font_size=10, fill="#374151"))


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_svg(
    circuit: CircuitGraph,
    width: int = 640,
    height: int = 500,
    jitter_amount: float = 0.0,
    seed: int | None = None,
    highlight_edges: set[tuple[str, str, int]] | None = None,
    highlight_color: str = "#16a34a",
    highlight_nodes: set[str] | None = None,
    show_legend: bool = True,
) -> str:
    """
    Build an SVG diagram for *circuit*.
    Supports parallel edge offsetting, clean node badges, legend, and
    optional ground-truth path/loop highlighting.
    """
    rng = random.Random(seed)
    positions = _compute_positions(circuit, width=width, height=height, seed=seed)

    if jitter_amount > 0:
        positions = {n: _jitter(pos, rng, jitter_amount) for n, pos in positions.items()}

    dwg = svgwrite.Drawing(size=(width, height))
    dwg.add(dwg.rect(insert=(0, 0), size=(width, height), fill="#ffffff"))

    # Group edges between identical node pairs so parallel components don't overlap
    pair_groups: dict[frozenset[str], list[tuple[str, str, int, dict]]] = defaultdict(list)
    for edge in circuit.edges:
        u, v, k, attrs = edge
        if u in positions and v in positions:
            pair_groups[frozenset({u, v})].append(edge)

    hl_set = set()
    if highlight_edges:
        for hu, hv, hk in highlight_edges:
            hl_set.add((hu, hv, hk))
            hl_set.add((hv, hu, hk))

    # Draw edges (highlight halos first, then components)
    for _, group in pair_groups.items():
        count = len(group)
        for idx, (u, v, k, attrs) in enumerate(group):
            p1 = positions[u]
            p2 = positions[v]
            offset = (idx - (count - 1) / 2.0) * 28.0
            # Keep canonical direction for symmetric offset across u/v
            if u > v:
                offset = -offset
            q1, q2 = _offset_endpoints(p1, p2, offset)
            ct = attrs.get("type", ComponentType.WIRE)
            color = COLORS.get(ct.value if isinstance(ct, ComponentType) else str(ct), COLORS["wire"])
            label = attrs.get("label") or ""

            # Highlight halo if part of verified path / short circuit
            if (u, v, k) in hl_set:
                dwg.add(dwg.line(p1, q1, stroke=highlight_color, stroke_width=10, stroke_opacity=0.35, stroke_linecap="round"))
                dwg.add(dwg.line(q1, q2, stroke=highlight_color, stroke_width=10, stroke_opacity=0.35, stroke_linecap="round"))
                dwg.add(dwg.line(q2, p2, stroke=highlight_color, stroke_width=10, stroke_opacity=0.35, stroke_linecap="round"))

            _draw_stubs(dwg, p1, q1, q2, p2, color)

            if ct == ComponentType.WIRE:
                _draw_wire(dwg, q1, q2)
            elif ct == ComponentType.RESISTOR:
                _draw_resistor(dwg, q1, q2, label)
            elif ct == ComponentType.CAPACITOR:
                _draw_capacitor(dwg, q1, q2, label)
            elif ct == ComponentType.INDUCTOR:
                _draw_inductor(dwg, q1, q2, label)
            elif ct == ComponentType.VOLTAGE_SOURCE:
                _draw_voltage_source(dwg, q1, q2, label)
            elif ct in (ComponentType.SWITCH_OPEN, ComponentType.SWITCH_CLOSED):
                _draw_switch(dwg, q1, q2, closed=(ct == ComponentType.SWITCH_CLOSED), label=label)

    # Draw nodes with pill labels
    hl_nodes = highlight_nodes or set()
    for node, (x, y) in positions.items():
        if node in hl_nodes:
            dwg.add(dwg.circle(center=(x, y), r=12, fill=highlight_color, fill_opacity=0.25, stroke=highlight_color, stroke_width=2))
        dwg.add(dwg.circle(center=(x, y), r=6.5, fill="#111827", stroke="white", stroke_width=2))
        # Label badge
        lx, ly = x + 9, y - 11
        badge_w = max(22, len(node) * 8 + 8)
        dwg.add(dwg.rect(insert=(lx - 3, ly - 10), size=(badge_w, 14), rx=3, ry=3, fill="white", fill_opacity=0.9, stroke="#e5e7eb", stroke_width=0.8))
        dwg.add(dwg.text(node, insert=(lx + 1, ly + 1), font_size=11, font_weight="bold", fill="#111827"))

    # Title
    dwg.add(dwg.text(f"Circuit: {circuit.graph_id}", insert=(16, 22), font_size=12, font_weight="bold", fill="#6b7280"))

    if show_legend:
        _draw_legend(dwg, width, height)

    return dwg.tostring()
