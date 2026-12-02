"""Prepare SARL's public route arrays with the directions shown in Figure 4."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

import numpy as np


UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "SARL"
REVERSED_ROWS = {1: (), 2: (2, 3), 3: (3, 4, 5)}


def initial_bearing(start, finish):
    start_lat, start_lon = map(radians, start)
    end_lat, end_lon = map(radians, finish)
    delta_lon = end_lon - start_lon
    east = sin(delta_lon) * cos(end_lat)
    north = cos(start_lat) * sin(end_lat) - sin(start_lat) * cos(end_lat) * cos(delta_lon)
    return round(degrees(atan2(east, north)) % 360, 4)


def corrected_route_bytes(original, case):
    reversed_rows = REVERSED_ROWS[case]
    routes = np.load(original, allow_pickle=False)
    if routes.ndim != 2 or routes.shape[1] != 5 or len(routes) <= max(reversed_rows, default=0):
        raise ValueError(f"Unexpected public route format in {original}")
    corrected = routes.copy()
    for index in reversed_rows:
        start = routes[index, 2:4]
        finish = routes[index, :2]
        corrected[index] = (*start, *finish, initial_bearing(start, finish))
    buffer = BytesIO()
    np.save(buffer, corrected, allow_pickle=False)
    return buffer.getvalue()


def prepare_routes(upstream, output):
    output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for case, reversed_rows in REVERSED_ROWS.items():
        original = upstream / "routes" / f"case_study_init_{case}.npy"
        target = output / f"figure4_case{case}.npy"
        target.write_bytes(corrected_route_bytes(original, case))
        cases[str(case)] = {
            "reversed_rows": reversed_rows,
            "public": str(original),
            "public_sha256": sha256(original.read_bytes()).hexdigest(),
            "corrected": str(target),
            "corrected_sha256": sha256(target.read_bytes()).hexdigest(),
        }
    manifest = {
        "paper": "https://proceedings.mlr.press/v306/gu26a.html",
        "direction_reference": "Figure 4 arrowheads",
        "row_numbering": "zero-based",
        "cases": cases,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare_routes(args.upstream.resolve(strict=True), args.output.resolve())
