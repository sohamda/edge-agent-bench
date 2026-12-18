"""Deterministic synthetic site: topology, equipment relations and a noisy alarm log.

The shape mirrors a typical building-management line-of-business system: verbose and
redundant alarms, a deep building topology, and history that looks like a current
problem. All data is synthetic. The seed and reference time are fixed, so
the "MCP snapshot" part of the frozen experiment contract never changes between runs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache

SEED = 42
REFERENCE_TIME = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
SITE_NAME = "Site Alpha"
BUILDINGS = ("A", "B", "C")
FLOORS = (1, 2, 3, 4)
ROOMS_PER_FLOOR = 6
EQUIPMENT_TYPES = ("chiller", "ahu", "vav", "temp_sensor", "panel", "meter")
SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2, "info": 3}

# Rooms in building B with an active high-temperature alarm, by floor (cascade from CH-B1).
HOT_ROOMS_B = {1: (2, 5), 2: (3,), 3: (1, 2, 4, 5, 6), 4: (1, 3, 6)}

# Human names for a few rooms, as a real facility system has. "Large Conference" exists in
# two buildings on purpose: name lookup must disambiguate, like production room registries.
NAMED_ROOMS = {
    "A-1-01": "Large Conference",
    "B-1-01": "Large Conference",
    "B-2-03": "Calibration Lab",
    "A-2-05": "Print Room",
    "C-1-02": "Utility Store",
}

# Outdoor spaces on the site register (no equipment attached; inventory only).
OUTDOOR_SPACES = (
    {"id": "OS-1", "name": "Courtyard", "kind": "courtyard"},
    {"id": "OS-2", "name": "Roof Terrace A", "kind": "terrace"},
    {"id": "OS-3", "name": "Loading Yard", "kind": "service"},
    {"id": "OS-4", "name": "Bicycle Shelter", "kind": "shelter"},
)

_H = timedelta(hours=1)
_M = timedelta(minutes=1)
_D = timedelta(days=1)


@dataclass(frozen=True)
class Equipment:
    id: str
    type: str
    building: str
    floor: int | None = None
    room: str | None = None
    served_by: str | None = None  # upstream equipment (VAV -> AHU -> chiller)
    monitors: str | None = None  # a temperature sensor monitors the VAV of its room


@dataclass(frozen=True)
class Alarm:
    alarm_id: str
    equipment_id: str
    code: str
    message: str
    severity: str
    state: str  # active or cleared
    occurred_at: datetime


@dataclass(frozen=True)
class Site:
    name: str
    equipment: dict[str, Equipment]
    alarms: tuple[Alarm, ...]  # one record per occurrence, like a raw alarm log


def room_id(building: str, floor: int, room: int) -> str:
    return f"{building}-{floor}-{room:02d}"


def _build_equipment() -> dict[str, Equipment]:
    equipment: dict[str, Equipment] = {}

    def add(e: Equipment) -> None:
        equipment[e.id] = e

    for b in BUILDINGS:
        chiller = f"CH-{b}1"
        add(Equipment(chiller, "chiller", b))
        add(Equipment(f"AHU-{b}1", "ahu", b, served_by=chiller))  # serves floors 1-2
        add(Equipment(f"AHU-{b}2", "ahu", b, served_by=chiller))  # serves floors 3-4
        add(Equipment(f"MTR-{b}1", "meter", b))
        for f in FLOORS:
            add(Equipment(f"PNL-{b}-{f}", "panel", b, floor=f))
            ahu = f"AHU-{b}1" if f <= 2 else f"AHU-{b}2"
            for r in range(1, ROOMS_PER_FLOOR + 1):
                room = room_id(b, f, r)
                vav = f"VAV-{room}"
                add(Equipment(vav, "vav", b, floor=f, room=room, served_by=ahu))
                add(Equipment(f"TS-{room}", "temp_sensor", b, floor=f, room=room, monitors=vav))
    return equipment


def _repeat(eq_id, code, message, severity, state, start_ago, every, end_ago=timedelta(0)):
    """One record per occurrence, from start_ago until end_ago before the reference time."""
    events, t, end = [], REFERENCE_TIME - start_ago, REFERENCE_TIME - end_ago
    while t <= end:
        events.append((eq_id, code, message, severity, state, t))
        t += every
    return events


def _build_events(equipment: dict[str, Equipment]) -> list[tuple]:
    ev: list[tuple] = []
    # Incident 1: chiller trip in building B, cascading to both AHUs and many rooms.
    ev += _repeat("CH-B1", "COND_PRESSURE_HIGH_TRIP", "Condenser pressure high, compressor tripped",
                  "critical", "active", 3 * _H, 15 * _M)
    for ahu in ("AHU-B1", "AHU-B2"):
        ev += _repeat(ahu, "SUPPLY_AIR_TEMP_HIGH", "Supply air temperature above setpoint",
                      "minor", "active", 150 * _M, 15 * _M)
    for f, rooms in HOT_ROOMS_B.items():
        for r in rooms:
            ev += _repeat(f"TS-{room_id('B', f, r)}", "ZONE_TEMP_HIGH", "Zone temperature above comfort band",
                          "minor", "active", 2 * _H, 30 * _M)
    # Independent active issues.
    ev += _repeat("AHU-A2", "FILTER_DP_HIGH", "Filter differential pressure high, filter replacement due",
                  "major", "active", 26 * _H, _H)
    ev += _repeat("VAV-C-3-04", "DAMPER_STUCK", "Damper position does not follow command",
                  "major", "active", 5 * _H, 30 * _M)
    ev += _repeat("TS-C-1-02", "COMM_LOSS", "No communication with sensor",
                  "minor", "active", 6 * _H, 15 * _M)
    # History that looks like a current problem.
    ev += _repeat("PNL-A-2", "POWER_QUALITY_SAG", "Voltage sag detected on incoming supply",
                  "major", "cleared", 30 * _H, 20 * _M, end_ago=29 * _H)
    ev += _repeat("CH-A1", "COND_PRESSURE_HIGH_TRIP", "Condenser pressure high, compressor tripped",
                  "critical", "cleared", 4 * _D, 15 * _M, end_ago=4 * _D - 2 * _H)
    # Noise: informational events, all cleared.
    rng = random.Random(SEED)
    noise_targets = sorted(e.id for e in equipment.values() if e.type in ("vav", "temp_sensor", "panel", "meter"))
    noise = [
        ("SETPOINT_OVERRIDE", "Operator setpoint override in effect"),
        ("COMM_RETRY", "Communication retry succeeded"),
        ("OCCUPANCY_MODE", "Occupancy mode changed"),
        ("TREND_LOG_FULL", "Trend log buffer reached 90%"),
    ]
    for _ in range(320):
        code, message = rng.choice(noise)
        t = REFERENCE_TIME - timedelta(minutes=rng.randint(10, 7 * 24 * 60))
        ev.append((rng.choice(noise_targets), code, message, "info", "cleared", t))
    # A few active informational overrides in building A.
    for vav in ("VAV-A-1-03", "VAV-A-2-05", "VAV-A-4-01"):
        ev.append((vav, "SETPOINT_OVERRIDE", "Operator setpoint override in effect", "info", "active",
                   REFERENCE_TIME - 9 * _H))
    return ev


@lru_cache(maxsize=1)
def build_site() -> Site:
    equipment = _build_equipment()
    events = sorted(_build_events(equipment), key=lambda x: (x[5], x[0], x[1]))
    alarms = tuple(
        Alarm(f"ALM-{i:06d}", e[0], e[1], e[2], e[3], e[4], e[5]) for i, e in enumerate(events, start=100001)
    )
    unknown = {a.equipment_id for a in alarms} - set(equipment)
    if unknown:
        raise ValueError(f"Alarms reference unknown equipment: {sorted(unknown)}")
    return Site(SITE_NAME, equipment, alarms)
