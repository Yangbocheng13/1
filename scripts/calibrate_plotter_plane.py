#!/usr/bin/env python3
"""Calibrate a 2D pixel-to-plotter plane mapping.

Input is a JSON file with point correspondences:

{
  "points": [
    {"pixel": [u, v], "world": [x, y]},
    ...
  ]
}

Use at least 4 points for homography, or at least 3 points for affine.
World units are whatever the plotter uses, usually millimeters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate pixel -> plotter XY mapping from point correspondences.")
    p.add_argument("--points", required=True, help="JSON with points: [{pixel:[u,v], world:[x,y]}, ...].")
    p.add_argument("--out", default="captures/plotter_plane_calibration.json")
    p.add_argument("--model", choices=["homography", "affine"], default="homography")
    p.add_argument("--image", default="", help="Optional image for annotated check output.")
    p.add_argument("--annotated", default="", help="Optional annotated image output path.")
    return p.parse_args()


def load_points(path: str) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("points", data if isinstance(data, list) else [])
    pixels = []
    worlds = []
    for item in raw:
        px = item.get("pixel") or item.get("image") or item.get("uv")
        ww = item.get("world") or item.get("xy") or item.get("plotter")
        if px is None or ww is None or len(px) < 2 or len(ww) < 2:
            raise SystemExit(f"Bad point item: {item}")
        pixels.append([float(px[0]), float(px[1])])
        worlds.append([float(ww[0]), float(ww[1])])
    if len(pixels) < 3:
        raise SystemExit("At least 3 point correspondences are required.")
    return np.asarray(pixels, dtype=np.float64), np.asarray(worlds, dtype=np.float64)


def fit_affine(pixels: np.ndarray, worlds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.column_stack([pixels, np.ones(len(pixels), dtype=np.float64)])
    affine, *_ = np.linalg.lstsq(rows, worlds, rcond=None)
    pred = rows @ affine
    return affine, pred


def fit_homography(pixels: np.ndarray, worlds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(pixels) < 4:
        raise SystemExit("Homography requires at least 4 point correspondences. Use --model affine for 3 points.")
    H, mask = cv2.findHomography(pixels.astype(np.float64), worlds.astype(np.float64), method=0)
    if H is None:
        raise SystemExit("cv2.findHomography failed.")
    pts = pixels.reshape(-1, 1, 2).astype(np.float64)
    pred = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return H, pred


def draw_check(image_path: str, annotated_path: str, pixels: np.ndarray, worlds: np.ndarray, pred: np.ndarray) -> None:
    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f"Cannot read image: {image_path}")
    vis = image.copy()
    for idx, ((u, v), (x, y), (px, py)) in enumerate(zip(pixels, worlds, pred), 1):
        err = float(np.linalg.norm([px - x, py - y]))
        cv2.circle(vis, (int(round(u)), int(round(v))), 8, (0, 255, 255), 2, cv2.LINE_AA)
        label = f"{idx}: {x:.1f},{y:.1f} e={err:.2f}"
        cv2.putText(vis, label, (int(round(u)) + 10, int(round(v)) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    Path(annotated_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(annotated_path, vis)


def main() -> int:
    args = parse_args()
    pixels, worlds = load_points(args.points)
    if args.model == "affine":
        matrix, pred = fit_affine(pixels, worlds)
        transform = {"type": "affine", "matrix_pixel_to_world": matrix.tolist()}
        convention = "[X, Y] = [u, v, 1] @ matrix_pixel_to_world"
    else:
        matrix, pred = fit_homography(pixels, worlds)
        transform = {"type": "homography", "matrix_pixel_to_world": matrix.tolist()}
        convention = "[X, Y, W]^T = H_pixel_to_world @ [u, v, 1]^T; divide by W"

    errors = np.linalg.norm(pred - worlds, axis=1)
    result = {
        "kind": "plotter_plane_calibration",
        "model": args.model,
        "convention": convention,
        **transform,
        "points": [
            {
                "pixel": [float(u), float(v)],
                "world": [float(x), float(y)],
                "predicted_world": [float(px), float(py)],
                "error": float(err),
            }
            for (u, v), (x, y), (px, py), err in zip(pixels, worlds, pred, errors)
        ],
        "fit_error_world_units": {
            "mean": float(np.mean(errors)),
            "max": float(np.max(errors)),
            "rms": float(np.sqrt(np.mean(errors * errors))),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.image:
        annotated = args.annotated or str(out_path.with_name(out_path.stem + "_check.jpg"))
        draw_check(args.image, annotated, pixels, worlds, pred)
        print(f"Annotated check: {annotated}")
    print(f"Saved: {out_path}")
    print(f"Mean error: {result['fit_error_world_units']['mean']:.4f}")
    print(f"Max error: {result['fit_error_world_units']['max']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
