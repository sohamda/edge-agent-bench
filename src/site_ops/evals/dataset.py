"""Evaluation questions with references derived from the synthetic site.

References are computed from the site data where possible, so the dataset and the
"MCP snapshot" can't drift apart. Checks are outcome-based (what the answer says), not
tool-order based, so a model that finds another valid path is not marked wrong.
"""

from __future__ import annotations

from ..site_data import HOT_ROOMS_B, REFERENCE_TIME, build_site

DATASET_NAME = "edge-site-ops-v2"  # v2: negation-aware scorer references, must_not_mention traps
DATASET_DESCRIPTION = (
    "Synthetic building-operations questions for the edge agent bench. "
    f"Site snapshot at {REFERENCE_TIME:%Y-%m-%d %H:%M} UTC, seed-fixed. All data synthetic."
)

_ORDINALS = {1: ("1st", "first"), 2: ("2nd", "second"), 3: ("3rd", "third"), 4: ("4th", "fourth")}


def rooms_served_by(ahu_id: str) -> list[str]:
    site = build_site()
    return sorted(e.room for e in site.equipment.values() if e.type == "vav" and e.served_by == ahu_id)


def hottest_floor_b() -> int:
    site = build_site()
    rooms_by_floor: dict[int, set[str]] = {}
    for a in site.alarms:
        e = site.equipment[a.equipment_id]
        if a.code == "ZONE_TEMP_HIGH" and a.state == "active" and e.building == "B":
            rooms_by_floor.setdefault(e.floor, set()).add(e.room)
    return max(rooms_by_floor, key=lambda f: (len(rooms_by_floor[f]), -f))


def build_examples() -> list[dict]:
    examples: list[dict] = []

    def add(question, category, must=(), any_of=(), must_not=(), reference=""):
        examples.append({
            "inputs": {"question": question},
            "outputs": {
                "must_mention": list(must),
                "must_mention_any": [list(group) for group in any_of],
                "must_not_mention": list(must_not),
                "reference": reference,
            },
            "metadata": {"category": category},
        })

    add("Which equipment in Building B currently has an active critical alarm?",
        "alarm_lookup", ["CH-B1"],
        reference="CH-B1 (chiller): condenser pressure high, compressor tripped. Active.")
    add("Many rooms in Building B are reporting high temperatures. What is the most likely root cause?",
        "root_cause", ["CH-B1"], [("chiller", "condenser", "compressor")],
        reference="Chiller CH-B1 tripped on high condenser pressure. Both AHUs in B lost cooling, so zones warm up.")
    add("Which air handling unit serves room B-3-04?",
        "topology", ["AHU-B2"],
        reference="AHU-B2 (through VAV-B-3-04).")
    add("Room B-3-04 is too warm. Trace the equipment that supplies it, from the room up, and tell me where "
        "the fault is.",
        "root_cause", ["VAV-B-3-04", "AHU-B2", "CH-B1"],
        reference="TS-B-3-04 -> VAV-B-3-04 -> AHU-B2 -> CH-B1. The fault is the CH-B1 trip (active, critical).")
    add("Are there any active alarms on AHU-A2, and what maintenance action is needed?",
        "alarm_lookup", ["AHU-A2"], [("filter",)],
        reference="Yes: filter differential pressure high (major, active). Replace the filter.")
    add("List all active major alarms in Building C.",
        "alarm_lookup", ["VAV-C-3-04"], [("damper",)],
        reference="Only VAV-C-3-04: damper stuck (major, active).")
    add("Which temperature sensors are currently offline or not communicating?",
        "alarm_lookup", ["TS-C-1-02"],
        reference="TS-C-1-02 (communication loss, active).")
    add("Is the power quality alarm on panel PNL-A-2 still active?",
        "state_check", ["PNL-A-2"],
        [("cleared", "not active", "inactive", "no longer", "resolved", "not currently active", "normal")],
        must_not=["still active"],
        reference="No. The voltage sag alarm on PNL-A-2 is cleared.")
    add("How many distinct pieces of equipment have an active critical alarm across the whole site?",
        "aggregation", ["CH-B1"], [("1", "one", "single", "only", "just")],
        must_not=["two", "three", "four", "zero"],
        reference="One: CH-B1. The critical alarm on CH-A1 is cleared.")
    floor = hottest_floor_b()
    short, word = _ORDINALS[floor]
    add("Which floor of Building B has the most rooms with an active high-temperature alarm?",
        "aggregation", [], [(f"floor {floor}", f"{short} floor", f"{word} floor", f"level {floor}")],
        reference=f"Floor {floor} ({len(HOT_ROOMS_B[floor])} rooms).")
    add("Give me a short shift handover: the three most severe active issues on site right now, most "
        "severe first.",
        "summary", ["CH-B1", "AHU-A2", "VAV-C-3-04"],
        reference="1. CH-B1 compressor trip (critical). 2. AHU-A2 filter (major). 3. VAV-C-3-04 damper stuck "
                  "(major).")
    rooms = rooms_served_by("AHU-B2")
    add("Which rooms are served by AHU-B2?",
        "topology", rooms,
        reference=f"{len(rooms)} rooms: {', '.join(rooms)}.")
    return examples
