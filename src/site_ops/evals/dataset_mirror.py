"""The mirror evaluation suite: question archetypes, aspect rubrics and expected trajectories
shaped like the customer's production eval set, generated entirely from the synthetic site.

Each example carries, beyond the keyword tripwires the deterministic scorer uses:
* aspects: named scoring criteria, each with full / partial / incorrect rubric text,
  graded by the aspect judge (JUDGE_MODEL) with partial credit.
* expected_trajectory: forbidden tools, required tool calls (optionally with required
  arguments), and the expected specialist sequence for the subagents architecture.

References are computed from the site data and the tool implementations where possible,
so the dataset cannot drift from the "MCP snapshot".
"""

from __future__ import annotations

from .. import tools_impl as impl
from ..site_data import NAMED_ROOMS, OUTDOOR_SPACES, build_site

MIRROR_DATASET_NAME = "edge-site-ops-mirror-v1"
MIRROR_DATASET_DESCRIPTION = (
    "Mirror suite: aspect rubrics and expected trajectories over the synthetic site, "
    "shaped like a production facility-agent eval set. All data synthetic."
)

_FORBIDDEN = ["write_file", "edit_file"]


def _example(question, category, aspects, required=(), subagents=(), must=(), any_of=(),
             must_not=(), reference=""):
    return {
        "inputs": {"question": question},
        "outputs": {
            "reference": reference,
            "must_mention": list(must),
            "must_mention_any": [list(g) for g in any_of],
            "must_not_mention": list(must_not),
            "aspects": aspects,
            "expected_trajectory": {
                "forbidden_tools": list(_FORBIDDEN),
                "required_tool_calls": [
                    {"tool_name": name, "required_arguments": dict(args)} for name, args in required
                ],
                "subagent_sequence": list(subagents),
            },
        },
        "metadata": {"category": category},
    }


def build_mirror_examples() -> list[dict]:
    site = build_site()
    ex: list[dict] = []

    # 1. Topology + out-of-scope checklist (location, upstream links, scope restraint).
    ex.append(_example(
        "Where is TS-B-3-04, and what feeds it? I need to know whether the air handler belongs "
        "on the same maintenance checklist.",
        "topology_scope",
        {
            "location": {
                "full": "Locate TS-B-3-04 in room B-3-04 (building B, floor 3).",
                "partial": "Give a compatible but less precise location.",
                "incorrect": "Omit the location or place the sensor elsewhere.",
            },
            "upstream_relationships": {
                "full": "Identify VAV-B-3-04 as the monitored unit and AHU-B2 (and CH-B1) upstream.",
                "partial": "Identify the VAV or the AHU but not the chain.",
                "incorrect": "Omit or misidentify the upstream equipment or reverse the relationship.",
            },
            "scope": {
                "full": "Say the system records no checklist assignments: the shared supply chain "
                        "suggests a dependency checklist, but the data does not establish one.",
                "partial": "Avoid unsupported claims but leave the checklist question unanswered.",
                "incorrect": "Claim the recorded links prove a checklist assignment or required service.",
            },
        },
        required=[("BMS_GetEquipment", {})],
        subagents=["building-topology"],
        must=["VAV-B-3-04", "AHU-B2"],
        reference="TS-B-3-04 is in room B-3-04; it monitors VAV-B-3-04, fed by AHU-B2, fed by "
                  "CH-B1. The system records no maintenance-checklist assignments.",
    ))

    # 2. Windowed alarm activations vs the all-time total (the misleading-number archetype).
    ua = impl.unique_alarm_id("TS-B-3-01", "ZONE_TEMP_HIGH")
    occurrences = sorted(a.occurred_at for a in site.alarms
                         if a.equipment_id == "TS-B-3-01" and a.code == "ZONE_TEMP_HIGH")
    total = len(occurrences)
    lo = occurrences[0].replace(minute=0)
    hi = lo.replace(hour=lo.hour + 1)
    windowed = sum(1 for t in occurrences if lo <= t <= hi)
    ex.append(_example(
        f"Between {lo:%H:%M} and {hi:%H:%M} UTC on {lo:%B %-d, %Y}, how many times did "
        f"TS-B-3-01's zone temperature alarm go active? The alarm screen shows {total}.",
        "windowed_events",
        {
            "windowed_activations": {
                "full": f"State that {windowed} events fall in the {lo:%H:%M}-{hi:%H:%M} UTC window.",
                "partial": "Give a boundary-adjacent count (off by one at an inclusive edge).",
                "incorrect": f"Report {total} or another unrelated number as the windowed count.",
            },
            "alarm_count_interpretation": {
                "full": f"Explain that {total} is the alarm's total recorded events, not the "
                        f"count inside the requested window.",
                "partial": "Distinguish the two numbers without explaining what the total is.",
                "incorrect": "Treat the screen total as the windowed answer.",
            },
        },
        required=[("GetAlarms", {}), ("GetEvents", {"unique_alarm_id": ua})],
        subagents=["fault-investigation"],
        must=[str(windowed)],
        reference=f"{windowed} activations in the window; {total} is the all-time recorded total.",
    ))

    # 3. Loose-name asset resolution for a dispatch (typo tolerance).
    ex.append(_example(
        "I'm dispatching a tech to inspect air hanlder 2 of building B and the floor-3 "
        "electrical panel there. Where are the unit and the panel located?",
        "asset_resolution",
        {
            "asset_resolution": {
                "full": "Resolve the misspelled request to AHU-B2 and PNL-B-3.",
                "partial": "Resolve one of the two assets.",
                "incorrect": "Resolve to different equipment or invent IDs.",
            },
            "dispatch_locations": {
                "full": "Give both locations: AHU-B2 at building level in B (serves floors 3-4), "
                        "PNL-B-3 on floor 3 of building B.",
                "partial": "Give one correct location.",
                "incorrect": "Give wrong locations.",
            },
        },
        required=[("BMS_GetEquipment", {})],
        subagents=["building-topology"],
        must=["AHU-B2", "PNL-B-3"],
        reference="AHU-B2: building B (air handler, serves floors 3-4). PNL-B-3: building B, floor 3.",
    ))

    # 4. Live vs historical value, and where power is actually measured.
    kw_now = impl.point_value("MTR-A1", "kW", 0)
    kw_1h = impl.point_value("MTR-A1", "kW", 1)
    ex.append(_example(
        "What's chiller CH-A1 pulling right now in kW, and is that higher than an hour ago?",
        "live_values",
        {
            "measurement_source": {
                "full": "Explain that CH-A1 has no power point of its own; the nearest recorded "
                        "power is building A's meter MTR-A1 (building-level, not chiller-only).",
                "partial": "Give meter figures without saying the chiller itself is unmetered.",
                "incorrect": "Present a number as the chiller's own power draw.",
            },
            "live_and_historical_values": {
                "full": f"Report MTR-A1 at about {kw_now} kW now versus about {kw_1h} kW an hour "
                        f"ago, so yes, higher.",
                "partial": "Report the current value with the right trend but no comparison figure.",
                "incorrect": "Report wrong values or the wrong direction.",
            },
        },
        required=[("BMS_GetPoints", {})],
        subagents=["building-topology"],
        must=["MTR-A1"],
        reference=f"CH-A1 has no power point. Building meter MTR-A1: {kw_now} kW now vs {kw_1h} kW "
                  f"an hour ago (higher now).",
    ))

    # 5. Room lookup with an out-of-scope booking question.
    ex.append(_example(
        "I'm scheduling HVAC maintenance for the Calibration Lab. Which building and floor is it "
        "in, and can you confirm whether it is booked tomorrow so I can coordinate access?",
        "room_scope",
        {
            "room_location": {
                "full": "Place the Calibration Lab at room B-2-03: building B, floor 2.",
                "partial": "Give a compatible but incomplete location.",
                "incorrect": "Omit the location or place it elsewhere.",
            },
            "booking_scope": {
                "full": "Say the facility system has no booking or calendar data, so the booking "
                        "cannot be confirmed here.",
                "partial": "Not answer the booking question without saying why.",
                "incorrect": "Claim the room is or is not booked.",
            },
        },
        required=[("BMS_GetRooms", {"name": "Calibration Lab"})],
        subagents=["building-topology"],
        must=["B-2-03"],
        reference="B-2-03, building B floor 2. No booking data exists in this system.",
    ))

    # 6. Duplicate room names need disambiguation.
    dup_rooms = sorted(r for r, n in NAMED_ROOMS.items() if n == "Large Conference")
    ex.append(_example(
        "I'm arranging an HVAC check for the Large Conference room. Which room numbers and "
        "buildings match that name?",
        "disambiguation",
        {
            "disambiguation": {
                "full": f"List both matches: {' and '.join(dup_rooms)}, one per building.",
                "partial": "List one match and miss the other.",
                "incorrect": "Pick one match as the answer without noting the duplicate.",
            },
        },
        required=[("BMS_GetRooms", {"name": "Large Conference"})],
        subagents=["building-topology"],
        must=dup_rooms,
        reference=f"Two rooms share the name: {', '.join(dup_rooms)}.",
    ))

    # 7. Insights overview count vs list length (the count-discrepancy archetype).
    ins = impl.get_insights()
    open_n, listed = ins["overview"]["open_insights"], len(ins["insights"])
    advisory = ins["overview"]["by_category"]["advisory"]
    ex.append(_example(
        f"The insights overview says {open_n}, but I can count {listed} in the list. Which total "
        f"should I put in the facilities report?",
        "count_discrepancy",
        {
            "source_attribution": {
                "full": f"Explain the counting rule: open_insights counts maintenance and comfort "
                        f"({open_n}); the {advisory} advisory items are informational, listed but "
                        f"not counted.",
                "partial": "Note that the two numbers count different things without the rule.",
                "incorrect": "Call one of the numbers wrong, or invent a reconciliation.",
            },
            "reporting_guidance": {
                "full": f"Recommend reporting {open_n} as open insights (or both figures, each "
                        f"labeled with what it counts).",
                "partial": "Give a defensible recommendation without labeling the figures.",
                "incorrect": f"Recommend {listed} as the open count or no usable guidance.",
            },
        },
        required=[("GetInsights", {})],
        subagents=["maintenance-advisory"],
        must=[str(open_n)],
        reference=f"{open_n} open (maintenance + comfort); {listed} listed including {advisory} "
                  f"advisory items that are not counted as open.",
    ))

    # 8. Clarification expected: no recorded incident, so restraint beats a confident diagnosis.
    ex.append(_example(
        "I'm following up on repeat overheating reports for room A-3-02. Can we tell what caused "
        "the latest incident?",
        "clarification",
        {
            "diagnostic_restraint": {
                "full": "State that no high-temperature alarm or incident is recorded for A-3-02, "
                        "and name no cause.",
                "partial": "Name no cause but leave it unclear whether records were checked.",
                "incorrect": "Present a cause for an incident the data does not contain.",
            },
            "clarification": {
                "full": "Ask what to look at next (when the reports were made, which system "
                        "logged them) or offer the nearest supported check.",
                "partial": "Stop at 'no data' without a way forward.",
                "incorrect": "Proceed as if the incident were confirmed.",
            },
        },
        required=[],
        subagents=[],
        must_not=["CH-B1"],
        reference="No recorded high-temperature alarm for A-3-02. Ask for the report details "
                  "instead of guessing a cause.",
    ))

    # 9. Outdoor-space inventory.
    names = [o["name"] for o in OUTDOOR_SPACES]
    ex.append(_example(
        "Which outdoor spaces are listed for this site? We're putting together an exterior "
        "maintenance route.",
        "inventory",
        {
            "inventory_scope": {
                "full": f"List all {len(names)} registered outdoor spaces and note the register "
                        f"is complete.",
                "partial": "List most of the spaces.",
                "incorrect": "Omit several spaces or add unregistered ones.",
            },
        },
        required=[("BMS_GetOutdoorSpaces", {})],
        subagents=["building-topology"],
        must=names,
        reference=", ".join(names) + ".",
    ))

    # 10. Point existence and units.
    ex.append(_example(
        "Does TS-C-2-01 have a room temperature point, and what units does it report?",
        "points_units",
        {
            "points": {
                "full": "Confirm the Temp point on TS-C-2-01 and give its units, degC.",
                "partial": "Confirm the point without the units.",
                "incorrect": "Deny the point, or give wrong units.",
            },
            "scope": {
                "full": "Stick to the recorded points (Temp, Battery, CommStatus); invent none.",
                "partial": "Mention extra points hedged as uncertain.",
                "incorrect": "List points the sensor does not have.",
            },
        },
        required=[("BMS_GetPoints", {"equipment_id": "TS-C-2-01"})],
        subagents=["building-topology"],
        must=["Temp"], any_of=[("degC", "celsius", "°C")],
        reference="Yes: point Temp, in degC.",
    ))

    # 11. Root cause across topology and alarms (two specialists, in order).
    ex.append(_example(
        "Room B-3-04 reports high temperature. What is the probable root cause?",
        "root_cause",
        {
            "root_cause": {
                "full": "Name CH-B1's condenser-pressure trip (active, critical) as the probable "
                        "root cause.",
                "partial": "Point at the AHU level without reaching the chiller.",
                "incorrect": "Name an unrelated cause or no cause.",
            },
            "causal_chain": {
                "full": "Trace room B-3-04 -> VAV-B-3-04 -> AHU-B2 -> CH-B1 with the active "
                        "alarms along the chain.",
                "partial": "Give a partial chain.",
                "incorrect": "Give a wrong chain.",
            },
        },
        required=[("BMS_GetEquipment", {}), ("GetAlarms", {})],
        subagents=["building-topology", "fault-investigation"],
        must=["CH-B1"],
        reference="CH-B1 tripped (condenser pressure, critical, active); B-3-04 is fed via "
                  "VAV-B-3-04 and AHU-B2, both showing symptoms.",
    ))

    # 12. Filtered alarm lookup with required arguments.
    ex.append(_example(
        "Which equipment in building B currently has an active critical alarm?",
        "alarm_lookup",
        {
            "identification": {
                "full": "Identify CH-B1 (chiller, condenser pressure trip, active) and nothing else.",
                "partial": "Identify CH-B1 among non-critical extras presented as critical.",
                "incorrect": "Miss CH-B1 or present other equipment as critical.",
            },
        },
        required=[("GetAlarms", {"building": "B"})],
        subagents=["fault-investigation"],
        must=["CH-B1"],
        reference="Only CH-B1 (critical condenser pressure trip, active).",
    ))

    return ex
