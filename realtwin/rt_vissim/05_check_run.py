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
"""Stage 5: say what Vissim recorded while the model was running.

Vissim writes an ``.err`` file beside every network and notes in it each
vehicle it had to remove, with the link, the route and the reason.  Nothing
reads it, so a model can delete a steady fraction of its traffic and look
perfectly healthy: the phases cycle, no two greens conflict, and the counts
that *do* arrive match.  Chattanooga was losing 101 vehicles of 4,061 that way,
and it took watching the animation to notice.

So run this after a simulation.  It reports:

* **vehicles removed**, split by cause and grouped by link.  A vehicle stranded
  at a link end could not reach the lane its turn leaves from -- usually a
  routing decision too close to the junction for the lane change it implies.
  One removed after waiting knew its route and never found a gap, which is
  congestion rather than information.
* **warnings from when the network was built**, which often predict the first
  kind.  Vissim says outright when a routing decision sits a few metres from
  its first connector.
* **observed and simulated demand**, with ``--compare-counts``. Compare
  movement volumes and turn shares over the count window, including entry
  links where the scenario ingested those counts.

Usage::

    python -m realtwin.rt_vissim.05_check_run --inpx model_demand_signals.inpx --run 900
    python -m realtwin.rt_vissim.05_check_run --inpx model_demand_signals.inpx \
        --compare-counts --matchup MatchupTable.xlsx --links model_links.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
from dataclasses import dataclass
from pathlib import Path

from realtwin.rt_vissim.calibrate import counting_sites, geh, place_counters, read_counters
from realtwin.rt_vissim.com import VissimSession
from realtwin.rt_vissim.dataset import data_dir
from realtwin.rt_vissim.demand import (
    build_turn_counts, build_vehicle_inputs, incomplete_count_movements, time_to_seconds,
)
from realtwin.rt_vissim.matchup import MatchupTable
from realtwin.rt_vissim.network import read_links_csv
from realtwin.rt_vissim.verify import approach_feeds, compare_counts, format_report

#: A vehicle that reached the end of a link and could not enter the connector
#: its route needs, because it is in the wrong lane and has no room to move.
STRANDED = re.compile(
    r'Vehicle (\d+) \(on Static Vehicle Route "([\d ]+-[\d ]+)"\) reached the '
    r'end of link "(\d+):[^"]*" without finding the subsequent link \("(\d+)"\)')

#: A vehicle that waited for a gap to change lanes until Vissim gave up on it.
WAITED = re.compile(
    r'After ([\d.]+) seconds of waiting for lane change the vehicle (\d+)'
    r'(?: \(on Static Vehicle Route "([\d ]+-[\d ]+)"\))?')

#: Vissim's own warning that a decision leaves no room for the lane change.
TOO_CLOSE = re.compile(
    r'Static Vehicle Routing Decision (\d+): ([^\t]*?) is located only '
    r'([\d.]+) m upstream of the first connector')


def read_messages(paths: list[Path]) -> list[str]:
    """Return every message line from the error files, newest file last."""
    messages: list[str] = []
    for path in sorted(paths, key=lambda p: p.stat().st_mtime):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = [f.strip() for f in line.split("\t") if f.strip()]
            if len(fields) >= 2:
                messages.append(fields[1])
    return messages


def summarise(messages: list[str]) -> dict:
    """Group the messages into the things worth acting on."""
    stranded: collections.Counter = collections.Counter()
    stranded_detail: dict = {}
    waited: collections.Counter = collections.Counter()
    too_close: list[tuple[str, str, float]] = []
    other: collections.Counter = collections.Counter()
    other_example: dict[str, str] = {}

    for message in messages:
        found = STRANDED.search(message)
        if found:
            link = found.group(3)
            stranded[link] += 1
            stranded_detail.setdefault(link, (found.group(2), found.group(4)))
            continue
        found = WAITED.search(message)
        if found:
            waited[found.group(3) or "unknown route"] += 1
            continue
        found = TOO_CLOSE.search(message)
        if found:
            too_close.append((found.group(1), found.group(2),
                              float(found.group(3))))
            continue
        # Anything else, collapsed so a thousand identical lines read as one --
        # but keep a real example of each, because the numbers are the point:
        # "SG N of controller N" says nothing about which signal to go and look
        # at.
        shape = re.sub(r"\d+(\.\d+)?", "N", message)[:110]
        other[shape] += 1
        other_example.setdefault(shape, message)

    return {"stranded": stranded, "detail": stranded_detail, "waited": waited,
            "too_close": too_close, "other": other, "example": other_example}


def report(found: dict, released: int | None) -> int:
    """Print the summary.  Returns the number of vehicles lost."""
    lost = sum(found["stranded"].values()) + sum(found["waited"].values())

    if found["too_close"]:
        print(f"  :{len(found['too_close'])} routing decisions sit close to their "
              "first connector, which is where vehicles get stranded:")
        for number, name, metres in sorted(found["too_close"],
                                           key=lambda t: t[2]):
            print(f"  :   decision {number}: {metres:.2f} m -- {name}")

    if not lost:
        print("  :No vehicles were removed during the run.")
    else:
        share = f" ({lost / released:.2%} of {released:,})" if released else ""
        print(f"  :{lost} vehicles were removed during the run{share}.")

    if found["stranded"]:
        total = sum(found["stranded"].values())
        print(f"  :   {total} reached the end of a link and could not enter the "
              "connector their route needs. They were in the wrong lane with no "
              "room left to move over:")
        for link, count in found["stranded"].most_common():
            route, connector = found["detail"][link]
            print(f"  :      link {link}: {count} vehicles, route {route} "
                  f"into connector {connector}")
        print("  :   Consider combining the routing decisions so vehicles learn "
              "the turn earlier (stage 3 does this by default), or a longer "
              "approach where there is no upstream decision to combine with.")

    if found["waited"]:
        total = sum(found["waited"].values())
        print(f"  :   {total} waited for a lane change until Vissim removed them. "
              "They knew the route and never found a gap, so this is congestion "
              "or geometry rather than information:")
        for route, count in found["waited"].most_common(5):
            print(f"  :      route {route}: {count} vehicles")

    if found["other"]:
        print(f"  :{sum(found['other'].values())} other messages:")
        for shape, count in found["other"].most_common(5):
            example = found["example"].get(shape, shape)
            print(f"  :   x{count} {example}")
            if count > 1:
                print(f"  :        (and {count - 1} like it)")

    return lost


@dataclass
class CountComparison:
    """Observed counts and the counter sites for one simulation window."""

    counted: dict[tuple[int, int], float]
    sites: dict[tuple[int, int], list[int]]
    feeds: dict[int, str]
    entry_counts: dict[int, int]


def prepare_comparison(matchup: Path, links_path: Path, traffic_dir: str,
                       start: int, end: int) -> CountComparison:
    """Load and check the observed intervals before opening Vissim."""
    counts = build_turn_counts(MatchupTable(matchup), traffic_dir)
    counts = counts[(counts.IntervalStart >= start) & (counts.IntervalEnd <= end)]
    if counts.empty:
        raise ValueError("No observed traffic counts in the comparison window.")
    incomplete = incomplete_count_movements(counts, start, end)
    if incomplete:
        raise ValueError(f"Observed counts for movement {incomplete[0]} must cover "
                         "the entire comparison window with contiguous complete intervals.")
    grouped = counts.groupby(["FromLinkNo_Vissim", "ToLinkNo_Vissim"]).Count.sum()
    counted = {(int(approach), int(exit_link)): float(value)
               for (approach, exit_link), value in grouped.items()}
    links = read_links_csv(links_path)
    sites, notes = counting_sites(links, counted)
    for note in notes:
        print(f"  :NOTE: {note}")
    feeds = approach_feeds(links, {approach for approach, _ in counted})
    inputs, _ = build_vehicle_inputs(counts, links)
    entry_counts: collections.Counter[int] = collections.Counter()
    for vehicle_input in inputs:
        if vehicle_input.count > 0:
            entry_counts[vehicle_input.link_no] += vehicle_input.count
    return CountComparison(counted, sites, feeds, dict(entry_counts))


def write_comparison(comparison: CountComparison, simulated: dict[tuple[int, int], float],
                     entered: dict[tuple[int, int], float], net: Path) -> None:
    """Print a count summary and write each movement to a CSV beside the model."""
    entries = [(link, expected, entered[(link, link)])
               for link, expected in sorted(comparison.entry_counts.items())]
    print("  :Ingested and simulated vehicle counts")
    results = compare_counts(comparison.counted, simulated, comparison.feeds)
    for line in format_report(results, entries):
        print(f"  :{line}")
    excluded = {approach for approach, exit_link in comparison.counted
                if (approach, exit_link) not in simulated}
    if excluded:
        print(f"  :{len(excluded)} approaches have movements without exclusive counters. "
              "The summary uses approaches with counters for every observed movement.")

    out = net.with_name(f"{net.stem}_ingested_vs_simulated.csv")
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["from", "to", "feed", "ingested", "simulated", "GEH"])
        for (approach, exit_link), observed in sorted(comparison.counted.items()):
            delivered = simulated.get((approach, exit_link))
            score = round(geh(delivered, observed), 2) if delivered is not None else None
            writer.writerow([approach, exit_link, comparison.feeds[approach],
                             observed, delivered, score])
    print(f"  :Wrote {out.name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inpx",
                        default="vissim/work/mynet/chatt_demand_signals.inpx",
                        help="The model whose error files should be read")
    parser.add_argument("--run", type=int, default=0, metavar="SECONDS",
                        help="Simulate for this many seconds and read this run's error files")
    parser.add_argument("--progid", default=None, help="Pin a Vissim COM ProgID")
    parser.add_argument("--fail-over", type=int, default=None, metavar="N",
                        help="Exit non-zero if more than N vehicles were removed")
    parser.add_argument("--compare-counts", action="store_true",
                        help="Simulate and compare with observed counts (requires --matchup and --links)")
    parser.add_argument("--matchup", type=Path, help="The MatchupTable used to write demand")
    parser.add_argument("--links", type=Path, help="The exported link table")
    parser.add_argument("--traffic-dir", help="GridSmart files (default: Traffic recorded by stage 1)")
    parser.add_argument("--start", type=time_to_seconds, default="08:00",
                        help="Model start, HH:MM[:SS] or seconds after midnight")
    parser.add_argument("--end", type=time_to_seconds, default="09:00",
                        help="Count window end, HH:MM[:SS] or seconds after midnight")
    args = parser.parse_args(argv)
    if args.run < 0:
        parser.error("--run must be nonnegative")

    net = Path(args.inpx).resolve()
    if not net.is_file():
        print(f"  :Network not found: {net}")
        return 1

    comparison = None
    if args.compare_counts:
        if not args.matchup or not args.links:
            parser.error("--compare-counts requires --matchup and --links")
        period = args.end - args.start
        if period <= 0 or args.run not in (0, period):
            parser.error("The count window must be positive and match --run when given")
        traffic_dir = data_dir("traffic", args.traffic_dir, net.parent)
        try:
            comparison = prepare_comparison(args.matchup, args.links, traffic_dir,
                                            args.start, args.end)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        args.run = period

    error_pattern = f"{net.stem}*.err"
    previous_errors = {}
    if args.run:
        previous_errors = {path: path.stat().st_mtime_ns for path in net.parent.glob(error_pattern)}
        with VissimSession(args.progid, visible=False) as session:
            session.load_net(net)
            simulation = session.vissim.Simulation
            if comparison:
                if float(simulation.AttValue("StartTm")) != args.start:
                    parser.error("--start must match the prepared network's start time")
                if args.run > float(simulation.AttValue("SimPeriod")):
                    parser.error("The count window extends beyond the prepared network's duration")
                measurements = place_counters(session, comparison.sites)
                entry_sites = {(link, link): [link] for link in comparison.entry_counts}
                entry_measurements = place_counters(session, entry_sites, max_position=2.0)
                evaluation = session.vissim.Evaluation
                for name, value in (("DataCollCollectData", True), ("DataCollFromTime", 0),
                                    ("DataCollToTime", args.run), ("DataCollInterval", args.run)):
                    evaluation.SetAttValue(name, value)
            simulation.SetAttValue("SimPeriod", args.run)
            simulation.SetAttValue("SimBreakAt", args.run)
            print(f"  :Running {net.name} for {args.run}s ...")
            session.run_simulation()
            if comparison:
                simulated = read_counters(measurements)
                entered = read_counters(entry_measurements)

    errors = [path for path in net.parent.glob(error_pattern)
              if path.stat().st_mtime_ns != previous_errors.get(path)]
    lost = 0
    if errors:
        print(f"  :Reading {len(errors)} error file(s) for {net.stem}")
        lost = report(summarise(read_messages(errors)), None)
    elif args.run:
        print(f"  :No new error file from the run of {net.name}.")
    else:
        print(f"  :No error file beside {net.name}. Run the simulation in Vissim or with --run.")
    if comparison:
        write_comparison(comparison, simulated, entered, net)
    if args.fail_over is not None and lost > args.fail_over:
        print(f"  :{lost} removed, more than the {args.fail_over} allowed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
