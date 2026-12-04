"""
Electrical component definitions.

Each component is represented as an edge attribute dictionary stored
on the NetworkX circuit graph.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class ComponentType(str, Enum):
    WIRE = "wire"
    RESISTOR = "resistor"
    CAPACITOR = "capacitor"
    INDUCTOR = "inductor"
    VOLTAGE_SOURCE = "voltage_source"
    SWITCH_OPEN = "switch_open"    # open switch — does NOT conduct
    SWITCH_CLOSED = "switch_closed"  # closed switch — conducts


# Components that allow current to flow (for reachability / connectivity)
CONDUCTING_COMPONENTS: frozenset[ComponentType] = frozenset(
    {
        ComponentType.WIRE,
        ComponentType.RESISTOR,
        ComponentType.CAPACITOR,
        ComponentType.INDUCTOR,
        ComponentType.VOLTAGE_SOURCE,
        ComponentType.SWITCH_CLOSED,
    }
)

# Components that are considered "passive" (for counting tasks)
PASSIVE_COMPONENTS: frozenset[ComponentType] = frozenset(
    {
        ComponentType.RESISTOR,
        ComponentType.CAPACITOR,
        ComponentType.INDUCTOR,
    }
)


def make_component(
    component_type: ComponentType,
    label: str | None = None,
    value: float | None = None,
    unit: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Return an edge-attribute dict for a component."""
    return {
        "type": component_type,
        "label": label,
        "value": value,
        "unit": unit,
        "conducts": component_type in CONDUCTING_COMPONENTS,
        **extra,
    }


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------

def wire() -> dict[str, Any]:
    return make_component(ComponentType.WIRE)


def resistor(resistance_ohms: float, label: str | None = None) -> dict[str, Any]:
    return make_component(ComponentType.RESISTOR, label=label, value=resistance_ohms, unit="Ω")


def capacitor(capacitance_f: float, label: str | None = None) -> dict[str, Any]:
    return make_component(ComponentType.CAPACITOR, label=label, value=capacitance_f, unit="F")


def inductor(inductance_h: float, label: str | None = None) -> dict[str, Any]:
    return make_component(ComponentType.INDUCTOR, label=label, value=inductance_h, unit="H")


def voltage_source(voltage_v: float, label: str | None = None) -> dict[str, Any]:
    return make_component(ComponentType.VOLTAGE_SOURCE, label=label, value=voltage_v, unit="V")


def switch(closed: bool = True, label: str | None = None) -> dict[str, Any]:
    t = ComponentType.SWITCH_CLOSED if closed else ComponentType.SWITCH_OPEN
    return make_component(t, label=label)
