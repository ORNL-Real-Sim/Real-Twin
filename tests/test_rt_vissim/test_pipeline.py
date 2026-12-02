"""Regressions for the Vissim build stages and count comparison."""

import csv
import importlib
from types import SimpleNamespace

import pandas as pd
import pytest

from realtwin.rt_vissim import heads
from realtwin.rt_vissim.conflicts import (
    A_HAS_RIGHT_OF_WAY,
    B_HAS_RIGHT_OF_WAY,
    PASSIVE,
    UNDETERMINED,
    Owner,
    link_turns,
    major_roads,
    plan_conflicts,
)
from realtwin.rt_vissim.dataset import data_dir, write_record
from realtwin.rt_vissim.ir import LaneControl, SignalGroupTiming, SignalPlan
from realtwin.rt_vissim.network import VissimLink
from realtwin.rt_vissim.rbc import build_controller
from realtwin.rt_vissim.routes import plan_decision_positions
from realtwin.rt_vissim.signal import build_signal_plans
from realtwin.rt_vissim.verify import compare_counts


def test_dataset_record_accepts_counts_only_and_replaces_previous_source(tmp_path):
    site = tmp_path / "site"
    traffic = site / "Traffic"
    traffic.mkdir(parents=True)
    network = site / "updated_net" / "site.net.xml"
    explicit = str(tmp_path / "other-Traffic")

    assert write_record(tmp_path, network)["dataset"] == str(site)
    assert data_dir("traffic", None, tmp_path) == str(traffic)
    assert data_dir("traffic", explicit, tmp_path) == explicit

    unrelated = tmp_path / "elsewhere" / "unrelated.net.xml"
    assert write_record(tmp_path, unrelated)["dataset"] is None
    with pytest.raises(SystemExit, match="Pass --traffic-dir"):
        data_dir("traffic", None, tmp_path)


@pytest.mark.parametrize(
    "demand_approaches, anchor", [(None, 2), ({2, 3}, 2), ({2}, 1)]
)
def test_route_decision_can_cross_fork_at_a_single_approach_entry(
    demand_approaches, anchor
):
    links = {
        1: VissimLink(1, length=100),
        2: VissimLink(2, length=40),
        3: VissimLink(3, length=40),
        11: VissimLink(11, is_connector=True, from_link=1, to_link=2),
        12: VissimLink(12, is_connector=True, from_link=1, to_link=3),
    }
    placements, _ = plan_decision_positions(
        [("J1", 2)], links, set(), 3, demand_approaches
    )
    assert placements["J1", 2][0] == anchor


def test_conflicts_update_imported_priority_and_preserve_passive_overlaps():
    owners = {
        101: Owner("J1", "left", 1, 3, 0),
        102: Owner("J1", "right", 2, 3, 180),
        103: Owner("J1", "thru", 1, 4, 0),
        104: Owner("J1", "thru", 5, 6, 270),
        105: Owner("J1", "Uturn", 1, 7, 0),
    }
    pairs = [
        (1, 101, 102, A_HAS_RIGHT_OF_WAY),
        (2, 101, 103, A_HAS_RIGHT_OF_WAY),
        (3, 101, 103, PASSIVE),
        (4, 103, 104, A_HAS_RIGHT_OF_WAY),
        (5, 105, 7, A_HAS_RIGHT_OF_WAY),
    ]

    decisions, _ = plan_conflicts(pairs, owners, signalised=())

    assert decisions == {
        1: B_HAS_RIGHT_OF_WAY,
        2: UNDETERMINED,
        4: B_HAS_RIGHT_OF_WAY,
        5: B_HAS_RIGHT_OF_WAY,
    }
    assert 4 not in plan_conflicts(pairs, owners, signalised={"J1"})[0]


def test_conflict_priorities_use_wider_roads_and_keep_parallel_connectors():
    movements = pd.DataFrame(
        [
            ("J1", "left", 1, 3, 0, "101"),
            ("J1", "thru", 2, 4, 90, "102"),
        ],
        columns=[
            "JunctionID_OpenDrive",
            "Turn",
            "FromLinkNo_Vissim",
            "ToLinkNo_Vissim",
            "Bearing",
            "InternalLinks_Vissim",
        ],
    )
    links = {
        1: VissimLink(1, num_lanes=3),
        2: VissimLink(2, num_lanes=1),
        11: VissimLink(11, is_connector=True, from_link=1, to_link=101),
        12: VissimLink(12, is_connector=True, from_link=1, to_link=101),
    }
    owners = link_turns(movements, links)
    major = major_roads(movements, links)

    assert owners[11] == owners[12] == owners[101]
    assert major == {"J1": frozenset({1})}
    decisions, _ = plan_conflicts(
        [(1, 12, 102, B_HAS_RIGHT_OF_WAY)], owners, major=major
    )
    assert decisions == {1: A_HAS_RIGHT_OF_WAY}
    assert major_roads(movements, links, signalised={"J1"}) == {}


def test_external_merge_yields_to_wider_stream():
    links = {
        1: VissimLink(1, junction_key="merge", num_lanes=1),
        2: VissimLink(2, junction_key="merge", num_lanes=2),
        10: VissimLink(10, is_connector=True, from_link=1, to_link=3),
        11: VissimLink(11, is_connector=True, from_link=1, to_link=3),
        12: VissimLink(12, is_connector=True, from_link=2, to_link=3),
    }
    decisions, _ = plan_conflicts([(1, 11, 12, A_HAS_RIGHT_OF_WAY)], {}, links=links)
    assert decisions == {1: B_HAS_RIGHT_OF_WAY}


def test_text_signal_ids_and_fractional_timings_are_preserved():
    intids = ["J9", "016", "21", "J3", "16", "017"]
    phase_values = {"MaxGreen": 6.3, "Yellow": 3.0, "AllRed": 2.7, "BRP": 111}
    phases = pd.DataFrame(
        [
            {"INTID": intid, "RECORDNAME": record, "D1": value}
            for intid in intids
            for record, value in phase_values.items()
        ]
    )
    timeplans = pd.DataFrame(
        [{"INTID": intid, "RECORDNAME": "Cycle Length", "DATA": 12} for intid in intids]
    )
    plans, _ = build_signal_plans(
        {"Phases": phases, "Timeplans": timeplans}, dict(zip("abcdef", intids))
    )

    assert {plan.synchro_intid: plan.sc_no for plan in plans} == {
        "J9": 24,
        "016": 22,
        "21": 21,
        "J3": 23,
        "16": 16,
        "017": 17,
    }
    group = build_controller(plans[0])["Controller"]["VehicleSignalGroups"][0]
    assert (group["MaxGreen1"], group["Yellow"], group["RedClearance"]) == (63, 30, 27)


@pytest.mark.parametrize("explicit_zero", [False, True])
def test_detector_fallback_applies_only_without_placement_records(
    monkeypatch, explicit_zero
):
    lanes = [
        LaneControl(1, 1, "J1", 1, 1, movements=("NBT",)),
        LaneControl(1, 2, "J1", 1, 2, movements=("NBL",)),
    ]
    monkeypatch.setattr(heads, "build_lane_control", lambda *args: (lanes, []))
    rows = [
        {"INTID": "J1", "RECORDNAME": "DetectSize1", "NBT": 50, "NBL": 25},
        {"INTID": "J1", "RECORDNAME": "Phase1", "NBT": 1, "NBL": 2},
    ]
    if explicit_zero:
        rows.append({"INTID": "J1", "RECORDNAME": "numDetects", "NBT": 0, "NBL": 0})
    plan = SignalPlan(
        1,
        "J1",
        "J1",
        signal_groups=[SignalGroupTiming(1, "1"), SignalGroupTiming(2, "2")],
    )
    links = {1: VissimLink(1, num_lanes=2, length=100)}
    detectors, warnings = heads.build_detectors(
        None, links, {"Lanes": pd.DataFrame(rows)}, [plan]
    )

    expected = [] if explicit_zero else [(1, 1, 15.24), (2, 2, 7.62)]
    assert [
        (detector.lane, detector.sg_no, detector.length) for detector in detectors
    ] == expected
    assert (
        any("Derived detector placement" in warning for warning in warnings)
        is not explicit_zero
    )


def test_comparison_scores_only_approaches_with_complete_counters():
    counted = {(1, 2): 100, (1, 3): 20, (4, 5): 60, (4, 6): 40, (7, 8): 0}
    simulated = {(1, 2): 100, (4, 5): 9, (4, 6): 6, (7, 8): 0}
    results = compare_counts(
        counted, simulated, {1: "entry", 4: "upstream", 7: "entry"}
    )

    entry, upstream = results
    assert entry.movements == 1 and entry.ingested == 0
    assert upstream.approach_geh_share == 0 and upstream.shares_judged == 0
    assert upstream.approach_failures[0][:3] == (4, 100, 15)


def test_turn_share_at_tolerance_is_counted_as_agreement():
    counts = {(1, 2): 50, (1, 3): 50}
    simulated = {(1, 2): 55, (1, 3): 45}
    (result,) = compare_counts(counts, simulated, {1: "entry"})

    assert result.share_gap_median == 5
    assert result.shares_within == 1


def test_stage_five_exports_count_report_even_without_new_error_log(
    tmp_path, monkeypatch
):
    stage = importlib.import_module("realtwin.rt_vissim.05_check_run")
    model = tmp_path / "prepared.inpx"
    model.touch()
    old_error = tmp_path / "prepared_001.err"
    old_error.write_text("prior run", encoding="utf-8")
    prior = stage.CountComparison(
        counted={(1, 2): 70, (1, 3): 30},
        sites={(1, 2): [10]},
        feeds={1: "entry"},
        entry_counts={1: 100},
    )
    monkeypatch.setattr(stage, "prepare_comparison", lambda *args: prior)
    calls = []

    class Session:
        def __init__(self, progid, *, visible):
            self.vissim = SimpleNamespace(
                Simulation=SimpleNamespace(
                    AttValue={"StartTm": 28800, "SimPeriod": 3600}.__getitem__,
                    SetAttValue=lambda name, value: calls.append((name, value)),
                ),
                Evaluation=SimpleNamespace(
                    SetAttValue=lambda name, value: calls.append((name, value))
                ),
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def load_net(self, path):
            assert path == model

        def run_simulation(self):
            calls.append(("run", True))

    monkeypatch.setattr(stage, "VissimSession", Session)
    monkeypatch.setattr(
        stage,
        "place_counters",
        lambda session, sites, **kwargs: {key: 65.0 for key in sites},
    )
    monkeypatch.setattr(stage, "read_counters", lambda counters: counters)
    args = [
        "--compare-counts",
        "--inpx",
        str(model),
        "--links",
        "links.csv",
        "--matchup",
        "MatchupTable.xlsx",
        "--traffic-dir",
        str(tmp_path),
    ]

    assert stage.main(args) == 0
    assert ("DataCollInterval", 3600) in calls and calls[-1] == ("run", True)
    assert old_error.read_text(encoding="utf-8") == "prior run"
    with (tmp_path / "prepared_ingested_vs_simulated.csv").open(newline="") as output:
        measured, unmeasured = list(csv.DictReader(output))
    assert measured["simulated"] == "65.0"
    assert unmeasured["simulated"] == unmeasured["GEH"] == ""

    with pytest.raises(SystemExit) as error:
        stage.main([*args, "--run", "900"])
    assert error.value.code == 2
