#!/usr/bin/env python3
"""Render checkerboard origin and plotter X/Y axes on the calibration image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw plotter calibration origin and axes.")
    p.add_argument("--image", required=True)
    p.add_argument("--points", required=True)
    p.add_argument("--out", default="captures/plotter_axis_overlay.jpg")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    data = json.loads(Path(args.points).read_text(encoding="utf-8"))
    offset_x, offset_y = [float(v) for v in data.get("world_offset", [0.0, 0.0])]
    square = float(data.get("square_size", 10.0))
    pts = data.get("points", [])

    def find_local(local_x: float, local_y: float) -> tuple[int, int, float, float]:
        best = None
        best_d = float("inf")
        for item in pts:
            wx, wy = [float(v) for v in item["world"]]
            lx = wx - offset_x
            ly = wy - offset_y
            d = abs(lx - local_x) + abs(ly - local_y)
            if d < best_d:
                u, v = item["pixel"]
                best = (int(round(float(u))), int(round(float(v))), wx, wy)
                best_d = d
        if best is None or best_d > square * 0.25:
            raise SystemExit(f"Cannot find local point ({local_x}, {local_y}) in {args.points}")
        return best

    ox, oy, owx, owy = find_local(0.0, 0.0)
    x1, y1, xwx, xwy = find_local(square * 4.0, 0.0)
    y1p, y1q, ywx, ywy = find_local(0.0, square * 4.0)

    vis = image.copy()
    cv2.circle(vis, (ox, oy), 10, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(vis, (ox, oy), (x1, y1), (0, 0, 255), 5, cv2.LINE_AA, tipLength=0.18)
    cv2.arrowedLine(vis, (ox, oy), (y1p, y1q), (255, 0, 0), 5, cv2.LINE_AA, tipLength=0.18)

    cv2.putText(vis, f"origin local(0,0) world({owx:.1f},{owy:.1f})", (ox + 16, oy - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, f"X+ local({square * 4:.0f},0) world({xwx:.1f},{xwy:.1f})", (x1 + 14, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, f"Y+ local(0,{square * 4:.0f}) world({ywx:.1f},{ywy:.1f})", (y1p + 14, y1q + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2, cv2.LINE_AA)

    for item in pts:
        u, v = [int(round(float(z))) for z in item["pixel"]]
        wx, wy = [float(z) for z in item["world"]]
        lx, ly = wx - offset_x, wy - offset_y
        if abs(lx % (square * 2.0)) < 1e-6 and abs(ly % (square * 2.0)) < 1e-6:
            cv2.circle(vis, (u, v), 4, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(vis, f"{lx:.0f},{ly:.0f}", (u + 5, v + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, vis)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
