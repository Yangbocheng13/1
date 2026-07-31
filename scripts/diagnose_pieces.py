#!/usr/bin/env python3
"""Print quick geometry diagnostics for pieces.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "captures/pieces.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    pieces = data.get("pieces", [])
    total_area = sum(float(p.get("area_cm2", 0.0)) for p in pieces)
    print(f"Geometry diagnostics: piece_count={len(pieces)} total_area={total_area:.2f}cm^2")
    print("Target rectangle area range: 45.00cm^2 to 108.00cm^2")
    for p in pieces:
        lengths = [float(x) for x in p.get("side_lengths_cm", [])]
        min_len = min(lengths) if lengths else 0.0
        print(
            f"  piece {p.get('index')}: sides={p.get('side_count')} "
            f"area={float(p.get('area_cm2', 0.0)):.2f}cm^2 "
            f"min_edge={min_len:.2f}cm "
            f"side_ok={p.get('side_count_ok')} min_edge_ok={p.get('min_side_ok')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
