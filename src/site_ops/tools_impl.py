"""Tool logic over the synthetic site. No LangChain or MCP imports here.

Two toolsets answer the same questions:

* raw: shaped like a line-of-business API. Paged alarm log with one verbose record per
  occurrence, and a full nested topology, as a real line-of-business integration exposes it.
* compact: shaped for an agent. Alarms grouped per equipment and code, filters, and a
  graph-style context lookup (upstream chain, dependents, related alarms).
* analytics: compact plus analyze_alarms, a stand-in for the alarm-analytics service
  (clustering, root-cause correlation) a production BMS runs on top of the raw log.

Comparing raw and compact on the same model shows how much tool design alone is worth;
comparing compact and analytics shows whether the model can do the root-cause
correlation itself or needs the analytics service as a tool.
"""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from collections import defaultdict
from datetime import datetime, timezone

from .site_data import (
    BUILDINGS, EQUIPMENT_TYPES, NAMED_ROOMS, OUTDOOR_SPACES, REFERENCE_TIME, SEVERITY_RANK,
    SITE_NAME, Alarm, Equipment, build_site,
)

PAGE_SIZE = 100
MAX_LIMIT = 100

_TYPE_ALIASES = {
    "chiller": "chiller",
    "ahu": "ahu", "air handling unit": "ahu", "air handler": "ahu", "air handling": "ahu",
    "vav": "vav", "vav box": "vav", "variable air volume": "vav",
    "temp_sensor": "temp_sensor", "temp sensor": "temp_sensor", "temperature sensor": "temp_sensor",
    "sensor": "temp_sensor", "thermostat": "temp_sensor",
    "panel": "panel", "electrical panel": "panel", "distribution panel": "panel",
    "meter": "meter", "energy meter": "meter", "power meter": "meter",
}
_MODELS = {"chiller": "CHL-900X", "ahu": "AHU-M42", "vav": "VAV-S12", "temp_sensor": "TS-200",
           "panel": "PNL-480", "meter": "EM-6400"}
_POINTS = {
    "chiller": ["CHWST", "CHWRT", "CondPressure", "CompStatus", "Enable", "Alarm"],
    "ahu": ["SAT", "RAT", "MAT", "SF_Status", "FilterDP", "OA_Damper", "CHW_Valve"],
    "vav": ["DamperPos", "DamperCmd", "Airflow", "AirflowSP", "ZoneTempRef"],
    "temp_sensor": ["Temp", "Battery", "CommStatus"],
    "panel": ["Voltage", "Current", "PowerFactor"],
    "meter": ["kW", "kWh", "PF"],
}


class ToolInputError(ValueError):
    """Bad tool input. The message is written for the model so it can retry."""


# ---------------------------------------------------------------- input normalization

def norm_building(value) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    s = re.sub(r"^BUILDING\s*", "", str(value).strip().upper()).strip()
    if s[:1] not in BUILDINGS:
        raise ToolInputError(f"Unknown building '{value}'. Valid buildings: {', '.join(BUILDINGS)}.")
    return s[:1]


def norm_floor(value) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    digits = re.sub(r"\D", "", str(value))
    if not digits:
        raise ToolInputError(f"Unknown floor '{value}'. Use a floor number such as 3.")
    return int(digits)


def norm_type(value) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    s = str(value).strip().lower().replace("-", " ")
    s = _TYPE_ALIASES.get(s) or _TYPE_ALIASES.get(s.rstrip("s")) or _TYPE_ALIASES.get(s.replace(" ", "_"))
    if s is None:
        raise ToolInputError(f"Unknown equipment_type '{value}'. Valid types: {', '.join(EQUIPMENT_TYPES)}.")
    return s


def norm_room(value) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    m = re.search(r"([A-Za-z])\W*(\d)\W*(\d{1,2})", re.sub(r"(?i)^room\s*", "", str(value).strip()))
    if not m:
        raise ToolInputError(f"Unknown room '{value}'. Rooms look like B-3-04 (building-floor-room).")
    return f"{m.group(1).upper()}-{int(m.group(2))}-{int(m.group(3)):02d}"


def _equipment_or_error(equipment_id: str) -> Equipment:
    site = build_site()
    eid = str(equipment_id or "").strip().upper()
    if eid in site.equipment:
        return site.equipment[eid]
    close = difflib.get_close_matches(eid, list(site.equipment), n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(close)}?" if close else " Use find_equipment to look up IDs."
    raise ToolInputError(f"Unknown equipment_id '{equipment_id}'.{hint}")


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _location(e: Equipment) -> str:
    if e.room:
        return f"Room {e.room}"
    if e.floor:
        return f"Building {e.building}, Floor {e.floor}"
    return f"Building {e.building}"


def _path(e: Equipment) -> str:
    parts = [SITE_NAME, f"Building {e.building}"]
    if e.floor:
        parts.append(f"Floor {e.floor}")
    if e.room:
        parts.append(f"Room {e.room}")
    return "/" + "/".join(parts + [e.id])


# ---------------------------------------------------------------- raw toolset

def _raw_alarm(a: Alarm, e: Equipment) -> dict:
    n = int(a.alarm_id.split("-")[1])
    return {
        "alarmId": a.alarm_id,
        "sourcePath": _path(e),
        "sourceName": e.id,
        "sourceType": e.type.upper(),
        "alarmCode": a.code,
        "alarmText": a.message,
        "alarmTextLong": (f"{a.message}. Check the equipment operation manual and the associated trend logs "
                          f"before acknowledging. Escalate per site procedure SOP-{e.type.upper()}-07 if the "
                          f"condition persists."),
        "severity": a.severity.upper(),
        "priority": {"critical": 1, "major": 50, "minor": 150, "info": 250}[a.severity],
        "state": a.state.upper(),
        "eventTime": _iso(a.occurred_at),
        "ackRequired": a.severity in ("critical", "major"),
        "ackedBy": None,
        "ackTime": None,
        "category": "ELECTRICAL" if e.type in ("panel", "meter") else "HVAC",
        "bacnet": {
            "deviceInstance": 100000 + n % 997,
            "objectType": "analog-value",
            "objectInstance": n % 4096,
            "notificationClass": 5,
            "eventType": "out-of-range",
            "priorityArray": [None] * 16,
            "statusFlags": {"inAlarm": a.state == "active", "fault": False, "overridden": False,
                            "outOfService": False},
        },
        "vendor": {"system": "BMS-X", "rawCode": f"{a.code[:4]}-{n % 10000:04d}", "gateway": f"GW-{e.building}-01"},
    }


def _raw_equipment(e: Equipment) -> dict:
    h = sum(map(ord, e.id))
    return {
        "id": e.id,
        "type": e.type.upper(),
        "path": _path(e),
        "servedBy": e.served_by,
        "monitors": e.monitors,
        "model": _MODELS[e.type],
        "serialNumber": f"SN{h * 7919:08d}",
        "firmware": f"{1 + h % 3}.{h % 10}.{h % 7}",
        "commissioned": f"2021-{1 + h % 9:02d}-{10 + h % 18:02d}",
        "bacnetDeviceInstance": 100000 + h % 997,
        "points": [f"{e.id}.{p}" for p in _POINTS[e.type]],
    }


def get_alarms(page: int = 1) -> dict:
    site = build_site()
    records = sorted(site.alarms, key=lambda a: (a.occurred_at, a.alarm_id), reverse=True)
    total_pages = max(1, math.ceil(len(records) / PAGE_SIZE))
    try:
        page = int(page)
    except (TypeError, ValueError):
        page = 1
    page = min(max(1, page), total_pages)
    chunk = records[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
    return {
        "page": page,
        "totalPages": total_pages,
        "totalRecords": len(records),
        "records": [_raw_alarm(a, site.equipment[a.equipment_id]) for a in chunk],
    }


def get_site_topology() -> dict:
    site = build_site()
    buildings = []
    for b in BUILDINGS:
        in_b = [e for e in site.equipment.values() if e.building == b]
        floors = []
        for f in sorted({e.floor for e in in_b if e.floor}):
            on_f = [e for e in in_b if e.floor == f]
            rooms = sorted({e.room for e in on_f if e.room})
            floors.append({
                "floor": f,
                "equipment": [_raw_equipment(e) for e in on_f if not e.room],
                "rooms": [{"room": r, "equipment": [_raw_equipment(e) for e in on_f if e.room == r]} for r in rooms],
            })
        buildings.append({
            "name": f"Building {b}",
            "equipment": [_raw_equipment(e) for e in in_b if not e.floor],
            "floors": floors,
        })
    return {"site": SITE_NAME, "buildings": buildings}


def get_equipment_details(equipment_id: str) -> dict:
    e = _equipment_or_error(equipment_id)
    record = _raw_equipment(e)
    h = sum(map(ord, e.id))
    record["pointValues"] = {p: round((h * (i + 3)) % 997 / 10, 1) for i, p in enumerate(record["points"])}
    return record


# ---------------------------------------------------------------- compact toolset

def _grouped_alarms() -> list[dict]:
    site = build_site()
    groups: dict[tuple[str, str], list[Alarm]] = defaultdict(list)
    for a in site.alarms:
        groups[(a.equipment_id, a.code)].append(a)
    rows = []
    for (eid, code), items in groups.items():
        latest = max(items, key=lambda a: a.occurred_at)
        e = site.equipment[eid]
        rows.append({
            "equipment_id": eid,
            "type": e.type,
            "building": e.building,
            "floor": e.floor,
            "location": _location(e),
            "code": code,
            "message": latest.message,
            "severity": latest.severity,
            "state": latest.state,
            "occurrences": len(items),
            "first_seen": _iso(min(a.occurred_at for a in items)),
            "last_seen": _iso(latest.occurred_at),
        })
    rows.sort(key=lambda r: (SEVERITY_RANK[r["severity"]], _neg_iso(r["last_seen"]), r["equipment_id"], r["code"]))
    return rows


def _neg_iso(iso: str) -> str:
    # Sort helper: newer timestamps first while keeping a single ascending sort.
    return "".join(chr(255 - ord(c)) for c in iso)


def _public(row: dict) -> dict:
    return {k: row[k] for k in ("equipment_id", "type", "location", "code", "message", "severity", "state",
                                "occurrences", "last_seen")}


def _limit(limit) -> int:
    try:
        return max(1, min(int(limit), MAX_LIMIT))
    except (TypeError, ValueError):
        return 20


def search_alarms(building=None, floor=None, equipment_type=None, severity=None, state="active",
                  equipment_id=None, limit=20) -> dict:
    b, f, t = norm_building(building), norm_floor(floor), norm_type(equipment_type)
    sev = str(severity).strip().lower() if severity else None
    if sev and sev not in SEVERITY_RANK:
        raise ToolInputError(f"Unknown severity '{severity}'. Valid: {', '.join(SEVERITY_RANK)}.")
    st = str(state or "active").strip().lower()
    if st not in ("active", "cleared", "any"):
        raise ToolInputError(f"Unknown state '{state}'. Valid: active, cleared, any.")
    eid = _equipment_or_error(equipment_id).id if equipment_id else None
    rows = [
        r for r in _grouped_alarms()
        if (b is None or r["building"] == b)
        and (f is None or r["floor"] == f)
        and (t is None or r["type"] == t)
        and (sev is None or r["severity"] == sev)
        and (st == "any" or r["state"] == st)
        and (eid is None or r["equipment_id"] == eid)
    ]
    n = _limit(limit)
    result = {"total_matches": len(rows), "returned": min(n, len(rows)), "alarms": [_public(r) for r in rows[:n]]}
    if len(rows) > n:
        result["note"] = f"{len(rows) - n} more matches not shown. Narrow the filters or raise limit."
    return result


def find_equipment(building=None, floor=None, room=None, equipment_type=None, limit=50) -> dict:
    site = build_site()
    b, f, r, t = norm_building(building), norm_floor(floor), norm_room(room), norm_type(equipment_type)
    matches = [
        e for e in site.equipment.values()
        if (b is None or e.building == b) and (f is None or e.floor == f)
        and (r is None or e.room == r) and (t is None or e.type == t)
    ]
    matches.sort(key=lambda e: e.id)
    n = _limit(limit)
    result = {
        "total_matches": len(matches),
        "equipment": [{"id": e.id, "type": e.type, "location": _location(e), "served_by": e.served_by,
                       "monitors": e.monitors} for e in matches[:n]],
    }
    if len(matches) > n:
        result["note"] = f"{len(matches) - n} more matches not shown. Narrow the filters or raise limit."
    return result


def get_equipment_context(equipment_id: str) -> dict:
    site = build_site()
    e = _equipment_or_error(equipment_id)
    upstream, nxt, relation = [], e.monitors or e.served_by, "monitors" if e.monitors else "served_by"
    while nxt:
        u = site.equipment[nxt]
        upstream.append({"id": u.id, "type": u.type, "relation": relation})
        nxt, relation = u.served_by, "served_by"
    grouped = [r for r in _grouped_alarms() if r["state"] == "active"]
    upstream_ids = {u["id"] for u in upstream}
    chain = [e.id] + [f"{'monitors' if u['relation'] == 'monitors' else 'served by'} {u['id']}" for u in upstream]
    return {
        "id": e.id,
        "type": e.type,
        "location": _location(e),
        "upstream_chain": upstream,
        "chain_text": ", ".join(chain),
        "serves": sorted(x.id for x in site.equipment.values() if x.served_by == e.id),
        "monitored_by": sorted(x.id for x in site.equipment.values() if x.monitors == e.id),
        "active_alarms": [_public(r) for r in grouped if r["equipment_id"] == e.id],
        "upstream_active_alarms": [_public(r) for r in grouped if r["equipment_id"] in upstream_ids],
    }


def _alarmed_root(e: Equipment, alarmed: set[str], equipment: dict[str, Equipment]) -> str:
    """The most upstream equipment with an active alarm, following monitors then served_by;
    the equipment itself when nothing alarmed is upstream."""
    root = e.id
    nxt = e.monitors or e.served_by
    while nxt:
        if nxt in alarmed:
            root = nxt
        nxt = equipment[nxt].served_by
    return root


def analyze_alarms(building=None) -> dict:
    """Stand-in for the alarm-analytics service a production BMS runs on top of the raw log.

    Clusters active alarms by topology: every alarm joins the cluster of the most upstream
    alarmed equipment in its supply chain, so a tripped chiller claims the AHU and zone alarms
    it caused. The onset order (root alarmed first) is reported as evidence. Removing this tool
    from a toolset asks the model to do the same correlation itself from the raw lookups.
    """
    b = norm_building(building)
    site = build_site()
    active = [r for r in _grouped_alarms() if r["state"] == "active" and (b is None or r["building"] == b)]
    # Informational events (operator overrides, mode changes) are operational, not faults:
    # they neither join a fault's cluster nor count as a root, like a real analytics service.
    alarmed = {r["equipment_id"] for r in active if r["severity"] != "info"}
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in active:
        if r["severity"] == "info":
            groups[r["equipment_id"]].append(r)
        else:
            groups[_alarmed_root(site.equipment[r["equipment_id"]], alarmed, site.equipment)].append(r)
    clusters = []
    for root_id, rows in groups.items():
        root_rows = sorted((r for r in rows if r["equipment_id"] == root_id),
                           key=lambda r: SEVERITY_RANK[r["severity"]])
        downstream = [r for r in rows if r["equipment_id"] != root_id]
        cluster = {
            "probable_root_cause": _public(root_rows[0]) if root_rows else None,
            "affected_equipment": len({r["equipment_id"] for r in rows}),
            "correlated_alarms": [_public(r) for r in downstream[:20]],
        }
        if len(downstream) > 20:
            cluster["note"] = f"{len(downstream) - 20} more correlated alarms not shown."
        if downstream and root_rows:
            cluster["evidence"] = (
                f"{root_id} alarmed at {root_rows[0]['first_seen']}, before the earliest correlated alarm "
                f"({min(r['first_seen'] for r in downstream)}), and all correlated equipment is downstream "
                f"of {root_id}."
            )
        else:
            cluster["evidence"] = "No active alarms up or down the supply chain: independent issue."
        clusters.append(cluster)
    clusters.sort(key=lambda c: (-c["affected_equipment"],
                                 SEVERITY_RANK[c["probable_root_cause"]["severity"]]
                                 if c["probable_root_cause"] else len(SEVERITY_RANK)))
    return {"scope": f"Building {b}" if b else "Whole site", "clusters": clusters}


def alarm_summary(building=None) -> dict:
    b = norm_building(building)
    active = [r for r in _grouped_alarms() if r["state"] == "active" and (b is None or r["building"] == b)]
    by_severity = {s: sum(1 for r in active if r["severity"] == s) for s in SEVERITY_RANK}
    by_type: dict[str, int] = defaultdict(int)
    for r in active:
        by_type[r["type"]] += 1
    return {
        "scope": f"Building {b}" if b else "Whole site",
        "active_alarm_groups": len(active),
        "active_by_severity": by_severity,
        "active_by_equipment_type": dict(sorted(by_type.items())),
        "most_severe": [_public(r) for r in active[:5]],
    }


# ---------------------------------------------------------------- mirror toolset
# Shaped like the vendor building-data platform the customer's agent calls: entity lookups
# by name, grouped alarms with an opaque alarm id, per-alarm event history, and a derived
# insights service. Same synthetic site underneath.

_UNITS = {
    "CHWST": "degC", "CHWRT": "degC", "SAT": "degC", "RAT": "degC", "MAT": "degC",
    "Temp": "degC", "ZoneTempRef": "degC", "CondPressure": "kPa", "FilterDP": "Pa",
    "DamperPos": "pct", "DamperCmd": "pct", "OA_Damper": "pct", "CHW_Valve": "pct",
    "Airflow": "m3/h", "AirflowSP": "m3/h", "Voltage": "V", "Current": "A",
    "PowerFactor": "ratio", "PF": "ratio", "kW": "kW", "kWh": "kWh", "Battery": "pct",
    "CompStatus": "state", "Enable": "state", "Alarm": "state", "SF_Status": "state",
    "CommStatus": "state",
}

_POINT_BASE = {
    "degC": (18, 10), "kPa": (900, 400), "Pa": (90, 220), "pct": (25, 70), "m3/h": (350, 900),
    "V": (228, 6), "A": (12, 40), "ratio": (0.9, 0.08), "kW": (40, 120), "kWh": (150, 400),
    "state": (1, 1),
}


# What each active alarm does to the readings, so points corroborate GetAlarms: an agent
# that cross-checks a reported fault against live values must find agreement, never a
# healthy reading on alarmed equipment. "shift" raises the value but keeps the hourly
# drift; "set" pins it; "freeze" stops the drift ("*" freezes every point: stale data).
_ALARM_EFFECTS: dict[str, dict[str, tuple[str, float]]] = {
    "ZONE_TEMP_HIGH": {"Temp": ("shift", 9.0)},
    "SUPPLY_AIR_TEMP_HIGH": {"SAT": ("shift", 8.0)},
    "COND_PRESSURE_HIGH_TRIP": {"CondPressure": ("shift", 650.0), "CompStatus": ("set", 0.0),
                                "Alarm": ("set", 1.0)},
    "FILTER_DP_HIGH": {"FilterDP": ("shift", 420.0)},
    "DAMPER_STUCK": {"DamperPos": ("freeze", 0.0)},
    "COMM_LOSS": {"CommStatus": ("set", 0.0), "*": ("freeze", 0.0)},
}


def _active_codes(equipment_id: str) -> list[str]:
    return sorted({a.code for a in build_site().alarms
                   if a.equipment_id == equipment_id and a.state == "active"})


def point_value(equipment_id: str, point: str, hours_ago: float = 0.0) -> float:
    """Deterministic synthetic reading. Values drift slowly upward toward the reference time,
    so "is it higher than an hour ago" has one fixed, checkable answer: yes, by about 3%.
    Equipment with an active alarm reads accordingly (see _ALARM_EFFECTS)."""
    units = _UNITS.get(point, "state")
    base, spread = _POINT_BASE[units]
    h = int(hashlib.sha1(f"{equipment_id}:{point}".encode()).hexdigest()[:8], 16)
    value = base + (h % 1000) / 1000 * spread
    effect = None
    for code in _active_codes(equipment_id):
        eff = _ALARM_EFFECTS.get(code, {})
        effect = eff.get(point) or eff.get("*") or effect
    if effect:
        kind, amount = effect
        if kind == "set":
            return amount
        if kind == "freeze":
            return 1.0 if units == "state" else round(value, 2)
        value += amount
    if units == "state":
        return 1.0
    return round(value * (1 - 0.03 * hours_ago), 2)


def unique_alarm_id(equipment_id: str, code: str) -> str:
    """Opaque stable id for one (equipment, alarm code) series, like a vendor alarm UUID."""
    return "UA-" + hashlib.sha1(f"{equipment_id}:{code}".encode()).hexdigest()[:8]


def _room_name(room: str | None) -> str | None:
    return NAMED_ROOMS.get(room) if room else None


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _mirror_equipment(e: Equipment) -> dict:
    site = build_site()
    upstream, nxt, relation = [], e.monitors or e.served_by, "monitors" if e.monitors else "is_fed_by"
    while nxt:
        u = site.equipment[nxt]
        upstream.append({"id": u.id, "type": u.type, "relation": relation})
        nxt, relation = u.served_by, "is_fed_by"
    feeds = sorted(x.id for x in site.equipment.values() if x.served_by == e.id or x.monitors == e.id)
    return {
        "id": e.id,
        "type": e.type,
        "building": e.building,
        "floor": e.floor,
        "room": e.room,
        "room_name": _room_name(e.room),
        "is_fed_by": upstream,
        "feeds": feeds[:15] + ([f"... {len(feeds) - 15} more"] if len(feeds) > 15 else []),
        "points": _POINTS[e.type],
    }


def bms_get_equipment(query: str) -> dict:
    """Resolve equipment by exact id or a loose name, with the feed links and point names."""
    q = str(query or "").strip()
    if not q:
        raise ToolInputError("Pass an equipment id such as AHU-B2, or a descriptive name.")
    site = build_site()
    if q.upper() in site.equipment:
        return {"matches": [_mirror_equipment(site.equipment[q.upper()])]}
    qn = _norm_text(q)
    scored: list[tuple[float, str]] = []
    for eid, e in site.equipment.items():
        keys = [eid, f"{e.type} {e.building}", f"{e.type} building {e.building}",
                _TYPE_ALIASES_REVERSE.get(e.type, e.type)]
        if e.room:
            keys += [e.room, _room_name(e.room) or ""]
        best = max(difflib.SequenceMatcher(None, qn, _norm_text(k)).ratio() for k in keys if k)
        if _norm_text(eid) in qn or qn in _norm_text(eid):
            best = max(best, 0.9)
        if best >= 0.6:
            scored.append((best, eid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        raise ToolInputError(f"No equipment matches '{query}'. Try an id such as AHU-B2, "
                             f"or BMS_GetRooms to find a room's equipment.")
    return {"matches": [_mirror_equipment(site.equipment[eid]) for _, eid in scored[:8]]}


_TYPE_ALIASES_REVERSE = {
    "chiller": "chiller", "ahu": "air handling unit", "vav": "vav box",
    "temp_sensor": "temperature sensor", "panel": "electrical panel", "meter": "energy meter",
}


def bms_get_rooms(room=None, name=None, building=None, floor=None) -> dict:
    """Room registry lookup. Facility topology only: no booking or calendar data exists here."""
    site = build_site()
    b, f = norm_building(building), norm_floor(floor)
    r = norm_room(room) if room else None
    all_rooms = sorted({e.room for e in site.equipment.values() if e.room})
    rows = []
    for rid in all_rooms:
        rb, rf = rid[0], int(rid.split("-")[1])
        rname = _room_name(rid)
        if r and rid != r:
            continue
        if name and _norm_text(str(name)) not in _norm_text(rname or ""):
            continue
        if (b and rb != b) or (f and rf != f):
            continue
        rows.append({
            "room": rid, "name": rname, "building": rb, "floor": rf,
            "equipment": sorted(e.id for e in site.equipment.values() if e.room == rid),
        })
    return {
        "total_matches": len(rows),
        "rooms": rows[:25],
        "data_scope": "Facility topology only. Room bookings and calendars are not in this system.",
    }


def bms_get_points(equipment_id: str) -> dict:
    """Current and recent point values for one piece of equipment, with units."""
    e = _equipment_or_error(equipment_id)
    return {
        "equipment_id": e.id,
        "as_of": _iso(REFERENCE_TIME),
        "points": [
            {
                "name": p,
                "units": _UNITS.get(p, "state"),
                "value": point_value(e.id, p, 0),
                "value_1h_ago": point_value(e.id, p, 1),
                "value_2h_ago": point_value(e.id, p, 2),
            }
            for p in _POINTS[e.type]
        ],
    }


def bms_get_outdoor_spaces() -> dict:
    return {"total": len(OUTDOOR_SPACES), "outdoor_spaces": [dict(o) for o in OUTDOOR_SPACES],
            "note": "Complete register. No equipment is attached to outdoor spaces."}


def bms_get_alarms(building=None, equipment_id=None, state="active", severity=None, limit=50) -> dict:
    """Grouped alarms with the opaque unique_alarm_id that GetEvents takes."""
    result = search_alarms(building=building, equipment_id=equipment_id, state=state,
                           severity=severity, limit=limit)
    by_key = {(r["equipment_id"], r["code"]): r for r in _grouped_alarms()}
    for row in result["alarms"]:
        full = by_key[(row["equipment_id"], row["code"])]
        row["unique_alarm_id"] = unique_alarm_id(row["equipment_id"], row["code"])
        row["first_seen"] = full["first_seen"]
        row["total_recorded_events"] = row.pop("occurrences")
    return result


def _parse_when(value, name: str) -> datetime | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        raise ToolInputError(f"Bad {name} '{value}'. Use ISO 8601, such as 2026-12-01T06:00:00Z.")
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def get_alarm_events(unique_alarm_id_value: str, start=None, end=None, limit=200) -> dict:
    """Event history for one alarm series, optionally windowed (inclusive bounds)."""
    site = build_site()
    uid = str(unique_alarm_id_value or "").strip()
    series = {unique_alarm_id(a.equipment_id, a.code): (a.equipment_id, a.code) for a in site.alarms}
    if uid not in series:
        raise ToolInputError(f"Unknown unique_alarm_id '{unique_alarm_id_value}'. "
                             f"Get it from GetAlarms first.")
    eq, code = series[uid]
    t0, t1 = _parse_when(start, "start"), _parse_when(end, "end")
    occurrences = sorted(a.occurred_at for a in site.alarms if a.equipment_id == eq and a.code == code)
    windowed = [t for t in occurrences if (t0 is None or t >= t0) and (t1 is None or t <= t1)]
    n = _limit(limit)
    state = next(a.state for a in site.alarms if a.equipment_id == eq and a.code == code)
    return {
        "unique_alarm_id": uid,
        "equipment_id": eq,
        "code": code,
        "total_recorded_events": len(occurrences),
        "events_in_window": len(windowed),
        "window": {"start": _iso(t0) if t0 else None, "end": _iso(t1) if t1 else None},
        "events": [{"occurred_at": _iso(t), "state": state} for t in windowed[:n]],
    }


_MAINTENANCE_ACTION = {
    "COND_PRESSURE_HIGH_TRIP": "Investigate condenser pressure and reset the compressor",
    "FILTER_DP_HIGH": "Replace the supply filter",
    "DAMPER_STUCK": "Inspect the damper actuator",
    "COMM_LOSS": "Restore sensor communication",
}


def get_insights() -> dict:
    """Derived insights, like the analytics layer of a production facility platform.

    open_insights counts maintenance and comfort insights. Advisory items (operator
    overrides and other informational events) are listed but not counted as open: they are
    operational notices, not conditions to fix. That difference between the overview count
    and the list length is intentional and mirrors how such services report.
    """
    active = [r for r in _grouped_alarms() if r["state"] == "active"]
    insights: list[dict] = []
    for r in active:
        if r["severity"] != "info" and r["code"] in _MAINTENANCE_ACTION:
            insights.append({
                "category": "maintenance", "equipment_id": r["equipment_id"],
                "title": f"{r['message']} ({r['equipment_id']})",
                "recommended_action": _MAINTENANCE_ACTION[r["code"]],
                "severity": r["severity"], "since": r["first_seen"],
            })
    floors = sorted({(r["building"], r["floor"]) for r in active if r["code"] == "ZONE_TEMP_HIGH"})
    for b, f in floors:
        rooms = [r for r in active if r["code"] == "ZONE_TEMP_HIGH" and r["building"] == b and r["floor"] == f]
        insights.append({
            "category": "comfort", "scope": f"Building {b}, Floor {f}",
            "title": f"{len(rooms)} zones above the comfort band on Building {b} Floor {f}",
            "severity": "minor", "since": min(r["first_seen"] for r in rooms),
        })
    for r in active:
        if r["severity"] == "info":
            insights.append({
                "category": "advisory", "equipment_id": r["equipment_id"],
                "title": f"{r['message']} ({r['equipment_id']})",
                "severity": "info", "since": r["first_seen"],
            })
    insights.sort(key=lambda i: ({"maintenance": 0, "comfort": 1, "advisory": 2}[i["category"]],
                                 i.get("equipment_id") or i.get("scope", "")))
    by_cat = {c: sum(1 for i in insights if i["category"] == c) for c in ("maintenance", "comfort", "advisory")}
    open_count = by_cat["maintenance"] + by_cat["comfort"]
    return {
        "overview": {
            "open_insights": open_count,
            "by_category": by_cat,
            "counting_rule": "open_insights = maintenance + comfort. Advisory items are "
                             "informational and listed below without being counted as open.",
        },
        "insights": insights,
    }
