"""Public tool functions, shared by the in-process LangChain tools and the MCP server.

Each function has type hints and a docstring (the tool description the model sees) and
returns a JSON string. Bad input comes back as {"error": ...} so the model can retry,
instead of raising inside the agent loop.
"""

from __future__ import annotations

import json
from typing import Optional, Union

from . import tools_impl as impl


def _call(fn, *args, **kwargs) -> str:
    try:
        return json.dumps(fn(*args, **kwargs), ensure_ascii=False)
    except impl.ToolInputError as exc:
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------- raw toolset

def get_alarms(page: int = 1) -> str:
    """Get one page of the site's raw alarm log: 100 records per page, newest first.

    Every alarm occurrence is a separate record, so the same alarm can appear many times.
    Use totalPages in the response to page through the whole log.
    """
    return _call(impl.get_alarms, page)


def get_site_topology() -> str:
    """Get the full site topology: every building, floor and room with all equipment and its attributes.

    servedBy gives the upstream equipment (VAV -> air handling unit -> chiller); monitors links a
    temperature sensor to the VAV of its room.
    """
    return _call(impl.get_site_topology)


def get_equipment_details(equipment_id: str) -> str:
    """Get the full record of one piece of equipment, including servedBy and current point values."""
    return _call(impl.get_equipment_details, equipment_id)


# ---------------------------------------------------------------- compact toolset

def search_alarms(
    building: Optional[str] = None,
    floor: Optional[Union[int, str]] = None,
    equipment_type: Optional[str] = None,
    severity: Optional[str] = None,
    state: str = "active",
    equipment_id: Optional[str] = None,
    limit: int = 20,
) -> str:
    """Search alarms. Each (equipment, alarm code) appears once, with its number of occurrences.

    Results are sorted most severe first, then newest first. All filters are optional:
    building is a letter such as "B"; floor is a number such as 3; equipment_type is one of
    chiller, ahu, vav, temp_sensor, panel, meter; severity is one of critical, major, minor,
    info; state is "active" (default), "cleared" or "any"; equipment_id is an exact ID such
    as "AHU-B2"; limit caps the number of rows (default 20).
    """
    return _call(impl.search_alarms, building, floor, equipment_type, severity, state, equipment_id, limit)


def find_equipment(
    building: Optional[str] = None,
    floor: Optional[Union[int, str]] = None,
    room: Optional[str] = None,
    equipment_type: Optional[str] = None,
    limit: int = 50,
) -> str:
    """Find equipment by location and type. Returns IDs, location and the upstream equipment (served_by).

    room looks like "B-3-04" (building-floor-room). equipment_type is one of chiller, ahu, vav,
    temp_sensor, panel, meter.
    """
    return _call(impl.find_equipment, building, floor, room, equipment_type, limit)


def get_equipment_context(equipment_id: str) -> str:
    """Get one piece of equipment in context: its location, the chain of equipment that supplies it
    (sensor -> VAV -> air handling unit -> chiller), what it serves, its active alarms and the active
    alarms on its upstream equipment. Use this to trace root causes.
    """
    return _call(impl.get_equipment_context, equipment_id)


def alarm_summary(building: Optional[str] = None) -> str:
    """Summarize active alarms for the whole site or one building: counts by severity and by equipment
    type, and the five most severe active alarms.
    """
    return _call(impl.alarm_summary, building)


def analyze_alarms(building: Optional[str] = None) -> str:
    """Cluster the active alarms by probable root cause, using the equipment topology.

    Groups active alarms whose equipment shares an alarmed upstream source (sensor -> VAV ->
    air handling unit -> chiller). Each cluster names the probable root cause (the most upstream
    equipment with an active alarm), the correlated downstream alarms, and the onset order as
    evidence. A cluster with no correlated alarms is an independent issue. building optionally
    limits the analysis to one building, such as "B".
    """
    return _call(impl.analyze_alarms, building)


TOOLSETS = {
    "raw": [get_alarms, get_site_topology, get_equipment_details],
    "compact": [search_alarms, find_equipment, get_equipment_context, alarm_summary],
    # compact plus the alarm-analytics service a production BMS provides. Comparing
    # "analytics" with "compact" measures what such a service is worth to the model:
    # can an SLM do the root-cause correlation itself, or does it need the tool?
    "analytics": [search_alarms, find_equipment, get_equipment_context, alarm_summary, analyze_alarms],
}
