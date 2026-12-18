"""Offline checks that need no model, network or third-party packages.

Run: python tests/test_offline.py   (also works with pytest)
They verify that the synthetic site, both toolsets, the dataset references and the
evaluators agree with each other, so a failing experiment means the agent, not the bench.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from site_ops import tools_impl as impl  # noqa: E402
from site_ops import toolsets  # noqa: E402
from site_ops.agent import summarize_run  # noqa: E402
from site_ops.evals.dataset import build_examples, hottest_floor_b, rooms_served_by  # noqa: E402
from site_ops.evals.evaluators import check_answer, stability_report  # noqa: E402
from site_ops.site_data import build_site  # noqa: E402


def test_site_is_deterministic():
    site = build_site()
    assert len(site.equipment) == 168
    assert site.alarms[0].alarm_id == "ALM-100001"
    assert len(site.alarms) > 400


def test_only_ch_b1_is_critical_and_active():
    rows = impl.search_alarms(severity="critical")["alarms"]
    assert [r["equipment_id"] for r in rows] == ["CH-B1"]
    history = impl.search_alarms(severity="critical", state="cleared")["alarms"]
    assert [r["equipment_id"] for r in history] == ["CH-A1"]


def test_major_alarms_in_building_c():
    rows = impl.search_alarms(building="Building C", severity="major")["alarms"]
    assert [r["equipment_id"] for r in rows] == ["VAV-C-3-04"]


def test_context_traces_room_to_chiller():
    ctx = impl.get_equipment_context("ts-b-3-04")
    assert [u["id"] for u in ctx["upstream_chain"]] == ["VAV-B-3-04", "AHU-B2", "CH-B1"]
    assert "CH-B1" in {a["equipment_id"] for a in ctx["upstream_active_alarms"]}
    assert impl.find_equipment(room="Room B-3-04", equipment_type="vav")["equipment"][0]["served_by"] == "AHU-B2"


def test_cleared_and_offline_states():
    pnl = impl.search_alarms(equipment_id="PNL-A-2", state="any")["alarms"]
    assert pnl and all(r["state"] == "cleared" for r in pnl)
    offline = [r["equipment_id"] for r in impl.search_alarms(equipment_type="sensors")["alarms"]
               if r["code"] == "COMM_LOSS"]
    assert offline == ["TS-C-1-02"]


def test_summary_top_three():
    top = [r["equipment_id"] for r in impl.alarm_summary()["most_severe"][:3]]
    assert top == ["CH-B1", "AHU-A2", "VAV-C-3-04"]


def test_aggregations():
    assert hottest_floor_b() == 3
    assert len(rooms_served_by("AHU-B2")) == 12


def test_bad_input_returns_error_for_the_model():
    out = json.loads(toolsets.get_equipment_context("AHU-B9"))
    assert "error" in out and "AHU-B1" in out["error"]
    assert "error" in json.loads(toolsets.search_alarms(equipment_type="toaster"))
    assert json.loads(toolsets.search_alarms(floor="Floor 3", building="b"))["total_matches"] > 0


def test_dataset_references_score_as_correct():
    for ex in build_examples():
        ref = ex["outputs"]
        perfect = " ".join(ref["must_mention"] + [g[0] for g in ref["must_mention_any"]])
        assert check_answer(perfect, ref)["correct"], ex["inputs"]["question"]
        assert not check_answer("", ref)["correct"]
        site = build_site()
        for item in ref["must_mention"]:
            assert item in site.equipment or any(e.room == item for e in site.equipment.values()), item


def test_word_boundaries_in_alternatives():
    ref = {"must_mention": ["CH-B1"], "must_mention_any": [["1", "one"]]}
    assert not check_answer("CH-B1 has a critical alarm", ref)["correct"]  # the 1 in CH-B1 is not a count
    assert check_answer("Only 1: CH-B1", ref)["correct"]


def test_negated_mentions_do_not_count():
    root = {"must_mention": ["CH-B1"], "must_mention_any": [["chiller", "condenser", "compressor"]]}
    assert not check_answer("It is not the chiller CH-B1; the condenser is fine.", root)["correct"]
    assert check_answer("Chiller CH-B1 tripped on high condenser pressure.", root)["correct"]
    # punctuation between the negation and the mention ends its reach
    assert check_answer("If not addressed, CH-B1's compressor trip will spread.", root)["correct"]
    state = {"must_mention": ["PNL-A-2"], "must_mention_any": [["cleared", "not active", "resolved"]]}
    assert not check_answer("The PNL-A-2 alarm is active, not resolved.", state)["correct"]
    assert check_answer("PNL-A-2 is not active any more.", state)["correct"]  # term may carry its own negation


def test_must_not_mention():
    ref = {"must_mention": ["CH-B1"], "must_mention_any": [["1", "one"]], "must_not_mention": ["two"]}
    assert not check_answer("Two: CH-B1 and CH-A1 (1 cleared)", ref)["correct"]
    assert check_answer("One: CH-B1. Not two.", ref)["correct"]  # a negated forbidden term is fine


def test_room_ranges_expand():
    rooms = [f"B-3-{i:02d}" for i in range(1, 7)]
    ref = {"must_mention": rooms}
    assert check_answer("AHU-B2 serves rooms B-3-01 to B-3-06.", ref)["correct"]
    assert check_answer("Rooms B-3-01 through B-3-06.", ref)["correct"]
    assert not check_answer("Rooms B-3-01 to B-3-03.", ref)["correct"]


def test_summarize_run():
    msgs = [
        SimpleNamespace(type="human", content="q"),
        SimpleNamespace(type="ai", content="", tool_calls=[{"name": "search_alarms"}],
                        usage_metadata={"input_tokens": 900}),
        SimpleNamespace(type="tool", content="{}"),
        SimpleNamespace(type="ai", content=[{"type": "text", "text": "CH-B1 tripped."}], tool_calls=[],
                        usage_metadata={"input_tokens": 1500, "output_tokens": 60}),
    ]
    out = summarize_run(msgs)
    assert out == {"answer": "CH-B1 tripped.", "tool_calls": ["search_alarms"], "n_tool_calls": 1,
                   "peak_input_tokens": 1500, "total_tokens": 2460}


def test_run_question_records_ttft():
    import asyncio

    from site_ops.agent import run_question

    final = [
        SimpleNamespace(type="human", content="q"),
        SimpleNamespace(type="ai", content="CH-B1 tripped.", tool_calls=[], usage_metadata={"input_tokens": 100}),
    ]

    class StubAgent:
        async def astream(self, _input, config=None, stream_mode=None):
            await asyncio.sleep(0.01)
            yield "messages", (SimpleNamespace(content="CH", tool_call_chunks=None), {})
            yield "values", {"messages": final}

    out = asyncio.run(run_question(StubAgent(), "q", timeout_s=5))
    assert out["answer"] == "CH-B1 tripped." and out["error"] is None
    # latency_s is rounded to 2 decimals, ttft_s to 3, so allow the rounding step
    assert out["ttft_s"] is not None and 0 < out["ttft_s"] <= out["latency_s"] + 0.01


def test_make_subagents_partitions_the_toolset():
    from site_ops.agent import SUBAGENT_SPECS, make_subagents
    from site_ops.toolsets import TOOLSETS

    def names(fns):
        return [getattr(f, "__name__") for f in fns]

    subs = make_subagents(TOOLSETS["compact"])
    by_name = {s["name"]: s for s in subs}
    assert set(by_name) == {"alarm-triage", "root-cause", "site-lookup"}
    assert names(by_name["alarm-triage"]["tools"]) == ["search_alarms", "alarm_summary"]
    assert names(by_name["site-lookup"]["tools"]) == ["find_equipment", "get_equipment_context"]
    assert all(s["description"] and s["system_prompt"] for s in subs)
    # the analytics toolset adds the analytics service to the alarm specialists
    analytics = {s["name"]: s for s in make_subagents(TOOLSETS["analytics"])}
    assert "analyze_alarms" in names(analytics["alarm-triage"]["tools"])
    assert "analyze_alarms" in names(analytics["root-cause"]["tools"])
    # every spec tool name exists in the analytics toolset, so a rename breaks this test
    available = {f.__name__ for f in TOOLSETS["analytics"]}
    for spec in SUBAGENT_SPECS:
        assert set(spec["tool_names"]) <= available
    # raw tools serve no specialist
    try:
        make_subagents(TOOLSETS["raw"])
        raise AssertionError("the raw toolset should not build sub-agents")
    except ValueError as exc:
        assert "compact, analytics or mirror" in str(exc)


def test_stability_report():
    recs = [{"example_id": e, "question": e, "correct": c, "tool_calls": 3, "latency_s": 2.0, "error": None,
             "total_tokens": t}
            for e, c, t in [("a", 1, 1000), ("a", 1, 2500), ("b", 1, 1200), ("b", 0, 1300)]]
    report = stability_report(recs)
    o = report["overall"]
    assert o["pass_at_1"] == 0.75 and o["pass_all_k"] == 0.5 and o["pass_any_k"] == 1.0
    # token spread: largest over smallest repetition of the same question ("a": 2500/1000)
    assert o["median_tokens"] == 1250 and o["max_token_spread"] == 2.5
    spreads = {q["question"]: q["token_spread"] for q in report["per_question"]}
    assert spreads == {"a": 2.5, "b": 1.08}


def test_analyze_alarms_clusters_the_cascade():
    res = impl.analyze_alarms()
    top = res["clusters"][0]
    assert top["probable_root_cause"]["equipment_id"] == "CH-B1"
    assert top["affected_equipment"] == 14  # chiller + 2 AHUs + 11 zone sensors
    correlated = {r["equipment_id"] for r in top["correlated_alarms"]}
    assert {"AHU-B1", "AHU-B2", "TS-B-3-01"} <= correlated
    assert "CH-B1 alarmed at" in top["evidence"]
    # independent issues stay clusters of one
    singles = {c["probable_root_cause"]["equipment_id"] for c in res["clusters"] if not c["correlated_alarms"]}
    assert {"AHU-A2", "VAV-C-3-04", "TS-C-1-02"} <= singles
    only_c = impl.analyze_alarms(building="C")
    assert {c["probable_root_cause"]["equipment_id"] for c in only_c["clusters"]} == {"VAV-C-3-04", "TS-C-1-02"}


def payload_sizes() -> dict:
    raw_pages = impl.get_alarms(1)["totalPages"]
    raw_log = sum(len(toolsets.get_alarms(p)) for p in range(1, raw_pages + 1))
    return {
        "raw: full alarm log (all pages)": raw_log,
        "raw: site topology": len(toolsets.get_site_topology()),
        "compact: search_alarms(building='B')": len(toolsets.search_alarms(building="B")),
        "compact: get_equipment_context('TS-B-3-04')": len(toolsets.get_equipment_context("TS-B-3-04")),
    }




# ---------------------------------------------------------------- mirror toolset and suite

def test_mirror_room_lookup_disambiguates_and_scopes():
    r = impl.bms_get_rooms(name="Large Conference")
    assert [x["room"] for x in r["rooms"]] == ["A-1-01", "B-1-01"]
    assert "bookings and calendars are not" in r["data_scope"].lower()
    lab = impl.bms_get_rooms(name="Calibration Lab")["rooms"]
    assert len(lab) == 1 and lab[0]["room"] == "B-2-03" and lab[0]["floor"] == 2


def test_mirror_events_windowed_count():
    alarms = impl.bms_get_alarms(equipment_id="TS-B-3-01")["alarms"]
    row = next(a for a in alarms if a["code"] == "ZONE_TEMP_HIGH")
    assert row["total_recorded_events"] == 5
    ev = impl.get_alarm_events(row["unique_alarm_id"],
                               start="2026-12-01T06:00:00Z", end="2026-12-01T07:00:00Z")
    assert ev["events_in_window"] == 3  # inclusive bounds: 06:00, 06:30, 07:00
    assert ev["total_recorded_events"] == 5
    bad = json.loads(toolsets.GetEvents("UA-nope"))
    assert "error" in bad and "GetAlarms" in bad["error"]


def test_mirror_insights_counting_rule():
    ins = impl.get_insights()
    o = ins["overview"]
    assert o["open_insights"] == o["by_category"]["maintenance"] + o["by_category"]["comfort"]
    assert len(ins["insights"]) == o["open_insights"] + o["by_category"]["advisory"]
    assert o["by_category"]["advisory"] > 0  # the discrepancy the dataset question is about


def test_mirror_points_have_units_and_history():
    p = impl.bms_get_points("TS-C-2-01")
    temp = next(x for x in p["points"] if x["name"] == "Temp")
    assert temp["units"] == "degC" and temp["value"] > temp["value_1h_ago"]
    kw = next(x for x in impl.bms_get_points("MTR-A1")["points"] if x["name"] == "kW")
    assert kw["units"] == "kW" and kw["value"] > kw["value_1h_ago"]


def test_mirror_points_corroborate_active_alarms():
    # A room with ZONE_TEMP_HIGH reads clearly hotter than a healthy one.
    hot = impl.point_value("TS-B-3-04", "Temp", 0)
    ok = impl.point_value("TS-C-2-01", "Temp", 0)
    assert hot > ok + 5
    # COMM_LOSS: comm status down, readings stale (no drift).
    assert impl.point_value("TS-C-1-02", "CommStatus", 0) == 0.0
    assert impl.point_value("TS-C-1-02", "Temp", 0) == impl.point_value("TS-C-1-02", "Temp", 1)
    # Tripped chiller: compressor off, condenser pressure elevated.
    assert impl.point_value("CH-B1", "CompStatus", 0) == 0.0
    assert impl.point_value("CH-B1", "CondPressure", 0) > 1400
    # Stuck damper: position frozen while the command keeps moving.
    assert impl.point_value("VAV-C-3-04", "DamperPos", 0) == impl.point_value("VAV-C-3-04", "DamperPos", 1)
    assert impl.point_value("VAV-C-3-04", "DamperCmd", 0) != impl.point_value("VAV-C-3-04", "DamperCmd", 1)


def test_response_contract_accepts_hyphenated_compounds():
    from site_ops.evals.evaluators import response_contract

    out = {"answer": "The fault is CH-B1-related: AHU-B2-fed zones overheat."}
    assert response_contract(out)["score"] == 1
    out = {"answer": "Check CH-Z9-related equipment."}
    assert response_contract(out)["score"] == 0


def test_mirror_equipment_resolution():
    exact = impl.bms_get_equipment("AHU-B2")["matches"]
    assert len(exact) == 1 and exact[0]["id"] == "AHU-B2"
    assert any(u["id"] == "CH-B1" for u in exact[0]["is_fed_by"])
    fuzzy = impl.bms_get_equipment("air hanlder 2 of building B")["matches"]
    assert "AHU-B2" in [m["id"] for m in fuzzy]


def test_mirror_subagents_partition():
    from site_ops.agent import MIRROR_SUBAGENT_SPECS, make_subagents, make_tools, subagent_specs_for

    tools = make_tools("mirror")
    subs = make_subagents(tools, subagent_specs_for("mirror"))
    by_name = {s["name"]: sorted(t.name for t in s["tools"]) for s in subs}
    assert by_name["building-topology"] == ["BMS_GetEquipment", "BMS_GetOutdoorSpaces",
                                            "BMS_GetPoints", "BMS_GetRooms"]
    assert by_name["fault-investigation"] == ["GetAlarms", "GetEvents"]
    assert by_name["maintenance-advisory"] == ["GetInsights"]
    toolset_names = {t.name for t in tools}
    for spec in MIRROR_SUBAGENT_SPECS:
        assert set(spec["tool_names"]) <= toolset_names


def test_mirror_dataset_is_consistent():
    from site_ops.evals.dataset_mirror import build_mirror_examples

    examples = build_mirror_examples()
    assert len(examples) == 12
    mirror_names = {fn.__name__ for fn in toolsets.TOOLSETS["mirror"]}
    subagent_names = {"building-topology", "fault-investigation", "maintenance-advisory"}
    site = build_site()
    for e in examples:
        out = e["outputs"]
        traj = out["expected_trajectory"]
        assert traj["forbidden_tools"] == ["write_file", "edit_file"]
        for call in traj["required_tool_calls"]:
            assert call["tool_name"] in mirror_names
        assert set(traj["subagent_sequence"]) <= subagent_names
        for name, aspect in out["aspects"].items():
            assert {"full", "partial", "incorrect"} <= set(aspect), (e["inputs"], name)
        for term in out["must_mention"]:
            if term.upper() in site.equipment:
                assert term.upper() in site.equipment
    # The windowed-events example carries a resolvable unique_alarm_id.
    windowed = next(e for e in examples if e["metadata"]["category"] == "windowed_events")
    ua = windowed["outputs"]["expected_trajectory"]["required_tool_calls"][1]["required_arguments"]
    assert impl.get_alarm_events(ua["unique_alarm_id"])["equipment_id"] == "TS-B-3-01"


def test_response_contract_flags_invented_ids():
    from site_ops.evals.evaluators import response_contract

    good = response_contract({"answer": "AHU-B2 feeds room B-3-04; see also VAV-B-3-04."})
    assert good["score"] == 1
    bad = response_contract({"answer": "The fault is on AHU-B7 and CH-D1."})
    assert bad["score"] == 0 and "AHU-B7" in bad["comment"]
    assert response_contract({"answer": ""})["score"] == 0


def test_trajectory_evaluators():
    from site_ops.evals.evaluators import (
        trajectory_forbidden_tools_absent, trajectory_required_arguments_match,
        trajectory_required_call_order, trajectory_required_tools_called,
        trajectory_subagent_order,
    )

    ref = {"expected_trajectory": {
        "forbidden_tools": ["write_file", "edit_file"],
        "required_tool_calls": [
            {"tool_name": "GetAlarms", "required_arguments": {}},
            {"tool_name": "GetEvents", "required_arguments": {"unique_alarm_id": "UA-1"}},
        ],
        "subagent_sequence": ["fault-investigation"],
    }}
    good = {
        "architecture": "subagents",
        "subagents": ["fault-investigation"],
        "tool_call_details": [
            {"name": "task", "args": {"subagent_type": "fault-investigation"}},
            {"name": "GetAlarms", "args": {"building": "B"}},
            {"name": "GetEvents", "args": {"unique_alarm_id": "UA-1", "start": "x"}},
        ],
    }
    assert trajectory_forbidden_tools_absent(good, ref)["score"] == 1
    assert trajectory_required_tools_called(good, ref)["score"] == 1
    assert trajectory_required_call_order(good, ref)["score"] == 1
    assert trajectory_required_arguments_match(good, ref)["score"] == 1
    assert trajectory_subagent_order(good, ref)["score"] == 1

    wrong_order = dict(good, tool_call_details=[
        {"name": "GetEvents", "args": {"unique_alarm_id": "UA-1"}},
        {"name": "GetAlarms", "args": {}},
    ])
    assert trajectory_required_call_order(wrong_order, ref)["score"] == 0
    assert trajectory_required_tools_called(wrong_order, ref)["score"] == 1

    wrong_args = dict(good, tool_call_details=[
        {"name": "GetAlarms", "args": {}},
        {"name": "GetEvents", "args": {"unique_alarm_id": "UA-2"}},
    ])
    assert trajectory_required_arguments_match(wrong_args, ref)["score"] == 0

    forbidden = dict(good, tool_call_details=good["tool_call_details"]
                     + [{"name": "write_file", "args": {}}])
    assert trajectory_forbidden_tools_absent(forbidden, ref)["score"] == 0

    wrong_agent = dict(good, subagents=["building-topology"])
    assert trajectory_subagent_order(wrong_agent, ref)["score"] == 0
    flat = dict(good, architecture="flat", subagents=[])
    assert trajectory_subagent_order(flat, ref)["score"] is None
    assert trajectory_subagent_order(good, {"reference": "x"})["score"] is None
    # Name-only fallback (no recorded arguments): order still checkable, args are not.
    legacy = {"tool_calls": ["GetAlarms", "GetEvents"], "architecture": "subagents"}
    assert trajectory_required_call_order(legacy, ref)["score"] == 1
    assert trajectory_required_arguments_match(legacy, ref)["score"] is None


def test_subagent_sequence_extraction():
    from site_ops.agent import subagent_sequence

    calls = [
        {"name": "task", "args": {"subagent_type": "building-topology", "description": "where"}},
        {"name": "BMS_GetRooms", "args": {"name": "Calibration Lab"}},
        {"name": "task", "args": {"subagent_type": "fault-investigation"}},
    ]
    assert subagent_sequence(calls) == ["building-topology", "fault-investigation"]


if __name__ == "__main__":
    tests = [fn for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(tests)} checks passed.\n\nTool payload sizes (characters):")
    for label, size in payload_sizes().items():
        print(f"  {size:>9,}  {label}")
