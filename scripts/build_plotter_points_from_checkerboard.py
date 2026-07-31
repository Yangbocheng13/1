#!/usr/bin/env python3
"""Detect checkerboard corners and build plotter plane calibration points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build pixel/world correspondence points from a checkerboard image.")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="captures/plotter_plane_points.json")
    p.add_argument("--annotated", default="")
    p.add_argument("--cols", type=int, default=6, help="Inner-corner columns along the short side.")
    p.add_argument("--rows", type=int, default=11, help="Inner-corner rows along the long side.")
    p.add_argument("--square-size", type=float, default=9.0)
    p.add_argument("--origin", choices=["top-left", "top-right", "bottom-right", "bottom-left"], default="bottom-right")
    p.add_argument("--x-axis", choices=["up", "down", "left", "right"], default="up")
    p.add_argument("--y-axis", choices=["up", "down", "left", "right"], default="left")
    p.add_argument("--world-offset-x", type=float, default=0.0, help="Offset added to generated world X coordinates.")
    p.add_argument("--world-offset-y", type=float, default=0.0, help="Offset added to generated world Y coordinates.")
    return p.parse_args()


def find_corners(image: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags)
        if ok:
            return corners.reshape(-1, 2).astype(np.float64)
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        raise SystemExit(f"Cannot detect checkerboard inner corners {pattern_size} in image.")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return refined.reshape(-1, 2).astype(np.float64)


def orient_grid(corners: np.ndarray, cols: int, rows: int, origin: str, x_axis: str, y_axis: str) -> np.ndarray:
    grid = corners.reshape(rows, cols, 2)
    if origin == "top-left":
        oi, oj = 0, 0
    elif origin == "top-right":
        oi, oj = 0, cols - 1
    elif origin == "bottom-right":
        oi, oj = rows - 1, cols - 1
    else:
        oi, oj = rows - 1, 0

    up = (-1, 0)
    down = (1, 0)
    left = (0, -1)
    right = (0, 1)
    dirs = {"up": up, "down": down, "left": left, "right": right}
    xi, xj = dirs[x_axis]
    yi, yj = dirs[y_axis]

    # Build world coordinates only for reachable inner corners from the chosen origin.
    points = []
    for i in range(rows):
        for j in range(cols):
            # Solve [i-oi, j-oj] = x_step * x_dir + y_step * y_dir.
            A = np.asarray([[xi, yi], [xj, yj]], dtype=np.float64)
            b = np.asarray([i - oi, j - oj], dtype=np.float64)
            try:
                x_step, y_step = np.linalg.solve(A, b)
            except np.linalg.LinAlgError as exc:
                raise SystemExit("x-axis and y-axis must be perpendicular checkerboard directions.") from exc
            if abs(x_step - round(x_step)) > 1e-6 or abs(y_step - round(y_step)) > 1e-6:
                raise SystemExit("Internal axis mapping error.")
            if x_step < -1e-6 or y_step < -1e-6:
                continue
            points.append((grid[i, j], float(x_step), float(y_step)))
    return np.asarray(points, dtype=object)


def draw_annotated(image: np.ndarray, points: list[dict], path: str) -> None:
    vis = image.copy()
    for idx, item in enumerate(points, 1):
        u, v = item["pixel"]
        x, y = item["world"]
        cv2.circle(vis, (int(round(u)), int(round(v))), 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(vis, f"{idx}:{x:.0f},{y:.0f}", (int(round(u)) + 5, int(round(v)) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, vis)


def main() -> int:
    args = parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    corners = find_corners(image, (args.cols, args.rows))
    oriented = orient_grid(corners, args.cols, args.rows, args.origin, args.x_axis, args.y_axis)
    points = []
    for pixel, x_step, y_step in oriented:
        u, v = [float(z) for z in pixel]
        points.append({
            "pixel": [u, v],
            "local_world": [x_step * args.square_size, y_step * args.square_size],
            "world": [x_step * args.square_size + args.world_offset_x, y_step * args.square_size + args.world_offset_y],
        })
    if len(points) < 4:
        raise SystemExit(f"Only generated {len(points)} usable points; need at least 4.")
    payload = {
        "checkerboard_inner_corners": [args.cols, args.rows],
        "square_size": args.square_size,
        "origin": args.origin,
        "x_axis": args.x_axis,
        "y_axis": args.y_axis,
        "world_offset": [args.world_offset_x, args.world_offset_y],
        "world_offset_note": "world = local_checkerboard_world + world_offset",
        "points": points,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    annotated = args.annotated or str(out_path.with_name(out_path.stem + "_check.jpg"))
    draw_annotated(image, points, annotated)
    print(f"Detected corners: {len(corners)}")
    print(f"Generated points: {len(points)}")
    print(f"Saved: {out_path}")
    print(f"Check image: {annotated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
