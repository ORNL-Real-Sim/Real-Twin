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
"""Record the source dataset so subsequent Vissim stages read the same site."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

RECORD = "dataset.json"


def find_dataset_dir(net_path: str | Path, levels: int = 3) -> Path | None:
    """Find the nearest ancestor of the source network that contains Traffic."""
    here = Path(net_path).resolve().parent
    for _ in range(levels + 1):
        if (here / "Traffic").is_dir():
            return here
        if here.parent == here:
            break
        here = here.parent
    return None


def write_record(
    work_dir: str | Path, net_path: str | Path, *, dataset_dir: str | Path | None = None
) -> dict[str, str | None]:
    """Record the selected dataset alongside the exported network.

    An unresolved import also writes a record, so the new build cannot
    inherit the previous build's data directories.
    """
    found = Path(dataset_dir).resolve() if dataset_dir else find_dataset_dir(net_path)
    record = {
        "net": str(Path(net_path).resolve()),
        "dataset": str(found) if found else None,
        "traffic_dir": str(found / "Traffic") if found else None,
        "control_dir": str(found / "Control") if found else None,
    }
    work_dir = Path(work_dir)
    pending = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=work_dir,
            prefix=".dataset-",
            suffix=".json",
            delete=False,
        ) as output:
            pending = Path(output.name)
            json.dump(record, output, indent=2)
        pending.replace(work_dir / RECORD)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return record


def data_dir(
    kind: Literal["traffic", "control"], given: str | None, work_dir: str | Path
) -> str:
    """Use an explicit directory or the one recorded by stage 1."""
    if given:
        return given
    record_path = Path(work_dir) / RECORD
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        record = {}
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"Could not read {record_path}. Pass --{kind}-dir "
            f"or rebuild the dataset record: {error}"
        ) from error
    value = record.get(f"{kind}_dir") if isinstance(record, dict) else None
    if isinstance(value, str) and value:
        return value
    raise SystemExit(
        f"No {kind} directory recorded in {record_path}. "
        f"Pass --{kind}-dir or run stage 1 with --dataset-dir."
    )
