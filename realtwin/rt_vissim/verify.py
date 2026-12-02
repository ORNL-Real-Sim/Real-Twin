##############################################################################
# Copyright (c) 2024-, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of RealTwin and is distributed under a GPL               #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# Contributors: ORNL Real-Twin Team                                          #
# Contact: realtwin@ornl.gov                                                 #
##############################################################################
"""Compare ingested GridSmart counts with a Vissim simulation run."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import median

from .calibrate import TARGET_GEH, geh
from .demand import find_origin_links, road_predecessors, trace_to_origin

MIN_SHARE_SAMPLE = 50
SHARE_TOLERANCE_PP = 5.0


def approach_feeds(links: dict, approaches: set[int]) -> dict[int, str]:
    """Identify approaches that are the sole source of demand at an entry."""
    origins = find_origin_links(links)
    predecessors = road_predecessors(links)
    entry_by_approach = {
        approach: trace_to_origin(links, approach, predecessors=predecessors)
        for approach in approaches
    }
    sharing = Counter(entry_by_approach.values())
    return {
        approach: "entry" if entry in origins and sharing[entry] == 1 else "upstream"
        for approach, entry in entry_by_approach.items()
    }


@dataclass
class GroupResult:
    """Volume and turn-share measurements for a group of approaches."""

    feed: str
    approaches: int
    movements: int
    ingested: float
    simulated: float
    movement_geh_share: float
    movement_geh_mean: float
    approach_geh_share: float
    approach_geh_mean: float
    approach_failures: list[tuple[int, float, float, float]]
    shares_judged: int
    shares_within: int
    share_gap_median: float | None
    share_outliers: list[tuple[int, float, float]]


def compare_counts(
    counted: dict[tuple[int, int], float],
    simulated: dict[tuple[int, int], float],
    feeds: dict[int, str],
) -> list[GroupResult]:
    """Compare volumes and shares where all observed turns have counters.

    Args:
        counted: Observed vehicles per (approach, exit) in the run window.
        simulated: Vehicles measured for the same window. A missing key means
            the movement could not be measured.
        feeds: Output of :func:`approach_feeds`.

    Returns:
        One result per available group, with entry-fed approaches first.
    """
    incomplete = {
        approach
        for approach, exit_link in counted
        if (approach, exit_link) not in simulated
    }
    results = []
    for feed in ("entry", "upstream"):
        moves = [
            key
            for key in counted
            if feeds.get(key[0]) == feed and key[0] not in incomplete
        ]
        if not moves:
            continue
        by_approach: dict[int, list[tuple[int, int]]] = {}
        for key in moves:
            by_approach.setdefault(key[0], []).append(key)
        movement_scores = [geh(simulated[key], counted[key]) for key in moves]
        approach_rows = []
        gaps = []
        outliers = []
        for approach, keys in by_approach.items():
            observed = sum(counted[key] for key in keys)
            delivered = sum(simulated[key] for key in keys)
            approach_rows.append(
                (approach, observed, delivered, geh(delivered, observed))
            )
            if delivered >= MIN_SHARE_SAMPLE and observed > 0:
                gap = (
                    100
                    * max(
                        abs(simulated[key] * observed - counted[key] * delivered)
                        for key in keys
                    )
                    / (delivered * observed)
                )
                gaps.append(gap)
                if gap > SHARE_TOLERANCE_PP:
                    outliers.append((approach, gap, delivered))
        results.append(
            GroupResult(
                feed=feed,
                approaches=len(by_approach),
                movements=len(moves),
                ingested=sum(counted[key] for key in moves),
                simulated=sum(simulated[key] for key in moves),
                movement_geh_share=sum(score < TARGET_GEH for score in movement_scores)
                / len(moves),
                movement_geh_mean=sum(movement_scores) / len(moves),
                approach_geh_share=(
                    sum(row[3] < TARGET_GEH for row in approach_rows)
                    / len(approach_rows)
                ),
                approach_geh_mean=sum(row[3] for row in approach_rows)
                / len(approach_rows),
                approach_failures=sorted(
                    (row for row in approach_rows if row[3] >= TARGET_GEH),
                    key=lambda row: -row[3],
                ),
                shares_judged=len(gaps),
                shares_within=sum(gap <= SHARE_TOLERANCE_PP for gap in gaps),
                share_gap_median=median(gaps) if gaps else None,
                share_outliers=sorted(outliers, key=lambda row: -row[1]),
            )
        )
    return results


def format_report(
    results: list[GroupResult], entries: list[tuple[int, int, float]]
) -> list[str]:
    """Format the count comparison. Each entry contains (link, expected, counted)."""
    lines = []
    if entries:
        expected = sum(entry[1] for entry in entries)
        entered = sum(entry[2] for entry in entries)
        lines.append(
            f"{len(entries)} counted entries with {expected:,.0f} expected vehicles "
            f"and {entered:,.0f} measured entering."
        )
        for link, want, got in entries:
            if got < 0.95 * want:
                lines.append(
                    f"   Entry link {link} had {want:,.0f} expected vehicles "
                    f"and {got:,.0f} measured entering."
                )
    for group in results:
        source = (
            "fed directly by a single counted entry"
            if group.feed == "entry"
            else "fed through upstream junctions or a shared entry"
        )
        lines.append(f"{group.approaches} approaches {source}.")
        lines.append(
            f"   {group.ingested:,.0f} ingested and {group.simulated:,.0f} simulated vehicles. "
            f"GEH below {TARGET_GEH:g} on {group.movement_geh_share:.1%} of "
            f"{group.movements} movements (mean {group.movement_geh_mean:.2f}) and "
            f"{group.approach_geh_share:.1%} of approaches (mean {group.approach_geh_mean:.2f})."
        )
        if group.share_gap_median is not None:
            lines.append(
                f"   {group.shares_within} of {group.shares_judged} turn-share comparisons "
                f"were within {SHARE_TOLERANCE_PP:g} percentage points. Median largest gap "
                f"was {group.share_gap_median:.1f} points."
            )
        else:
            lines.append(
                f"   Turn-share scoring requires observed demand and "
                f"at least {MIN_SHARE_SAMPLE} simulated vehicles per approach."
            )
        if group.feed == "entry":
            for approach, want, got, score in group.approach_failures:
                lines.append(
                    f"   Approach {approach} had {want:,.0f} observed and {got:,.0f} "
                    f"simulated vehicles (GEH {score:.1f})."
                )
        for approach, gap, vehicles in group.share_outliers[:5]:
            lines.append(
                f"   Approach {approach} had a share {gap:.1f} points off "
                f"across {vehicles:,.0f} vehicles."
            )
    return lines
