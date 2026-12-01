"""Small fail-closed reader for the Phase G route contract."""

import json
from pathlib import Path
from typing import Any


def load_phase_route(path: str | Path) -> dict[str, Any]:
    """Load a Phase G route without silently promoting historical gates."""
    with Path(path).open("r", encoding="utf-8") as route_file:
        route = json.load(route_file)

    if not isinstance(route, dict) or route.get("schema_version") != 1:
        raise ValueError("unsupported Phase G route schema")
    if route.get("phase") != "G":
        raise ValueError("route is not for Phase G")

    history = route.get("historical_states")
    if not isinstance(history, dict) or history.get("C2_v2") != "UNJUDGED" or history.get("C3-B") != "CLOSED":
        raise ValueError("historical phase state must remain C2_v2=UNJUDGED and C3-B=CLOSED")
    if not isinstance(route.get("next_action"), str) or not route["next_action"]:
        raise ValueError("Phase G next_action must be a non-empty string")

    return route
