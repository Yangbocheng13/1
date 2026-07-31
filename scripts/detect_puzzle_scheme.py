#!/usr/bin/env python3
"""Detect white-paper puzzle pieces with the fully local puzzle.zip vision scheme."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


DEFAULT_SCHEME_DIR = str(Path(__file__).resolve().parent / "puzzle_scheme")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect white-paper puzzle pieces with puzzle.zip vision.")
    p.add_argument("--scheme-dir", default=DEFAULT_SCHEME_DIR)
    p.add_argument("--image", required=True)
    p.add_argument("--background", default="")
    p.add_argument("--out", default="captures/pieces.json")
    p.add_argument("--debug", default="captures/debug.png")
    p.add_argument("--mask", default="captures/mask_ladder.png")
    p.add_argument("--seg-mode", default="green", choices=["green", "adaptive", "bright", "bg", "canny"])
    p.add_argument("--adapt-block", type=int, default=101)
    p.add_argument("--adapt-c", type=int, default=-12)
    p.add_argument("--diff-thresh", type=int, default=24)
    p.add_argument("--open-r", type=int, default=1)
    p.add_argument("--close-r", type=int, default=2)
    p.add_argument("--min-area", type=int, default=800)
    p.add_argument("--max-pieces", type=int, default=4)
    p.add_argument("--approx-ratio", type=float, default=0.012)
    p.add_argument("--max-verts", type=int, default=8)
    p.add_argument("--px-per-cm", type=float, default=70.0)
    p.add_argument("--auto-green-board", action="store_true")
    p.add_argument("--board-width-mm", type=float, default=210.0)
    p.add_argument("--board-height-mm", type=float, default=150.0)
    return p.parse_args()


def side_data(poly: np.ndarray) -> tuple[list[float], list[float]]:
    lengths: list[float] = []
    angles: list[float] = []
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        dx, dy = b - a
        lengths.append(float(math.hypot(dx, dy)))
        angles.append(float(math.degrees(math.atan2(dy, dx))))
    return lengths, angles


def polygon_area(poly: np.ndarray) -> float:
    return abs(float(cv2.contourArea(poly.astype(np.float32))))


def write_pieces(path: str, dets, px_per_cm: float, board_units: bool) -> None:
    pieces = []
    for idx, det in enumerate(dets):
        poly = np.asarray(det.poly_board, dtype=float)
        poly_cm = poly / 10.0 if board_units else poly / px_per_cm
        lengths, angles = side_data(poly_cm)
        centroid = poly_cm.mean(axis=0)
        pieces.append({
            "index": idx,
            "side_count": int(len(poly_cm)),
            "side_count_ok": bool(len(poly_cm) <= 8),
            "min_side_ok": bool(not lengths or min(lengths) >= 0.3),
            "area_cm2": round(polygon_area(poly_cm), 4),
            "centroid_cm": [round(float(centroid[0]), 4), round(float(centroid[1]), 4)],
            "vertices_img": np.round(np.asarray(det.poly_img, dtype=float), 2).tolist(),
            "vertices_cm": np.round(poly_cm, 4).tolist(),
            "side_lengths_cm": [round(v, 4) for v in lengths],
            "side_angles_deg": [round(v, 4) for v in angles],
        })
    out = {
        "piece_count": len(pieces),
        "piece_count_ok": bool(len(pieces) <= 4),
        "detector": "puzzle_zip_scheme",
        "metric_board_units": bool(board_units),
        "px_per_cm": float(px_per_cm),
        "pieces": pieces,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    sys.path.insert(0, args.scheme_dir)
    import render  # type: ignore
    import vision as V  # type: ignore

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"failed to read image: {args.image}")
    bg = cv2.imread(args.background, cv2.IMREAD_COLOR) if args.background else None

    quad, board_frac = V.find_green_board(image)

    mode = args.seg_mode
    if mode == "bg" and bg is None:
        mode = "bright"
    cfg_kwargs = {
        "mode": mode,
        "diff_thresh": args.diff_thresh,
        "open_r": args.open_r,
        "close_r": args.close_r,
        "min_area": args.min_area,
        "max_pieces": args.max_pieces,
        "approx_ratio": args.approx_ratio,
        "max_verts": args.max_verts,
    }
    fields = getattr(V.SegConfig, "__dataclass_fields__", {})
    if "adapt_block" in fields:
        cfg_kwargs["adapt_block"] = args.adapt_block
    if "adapt_c" in fields:
        cfg_kwargs["adapt_c"] = args.adapt_c
    cfg = V.SegConfig(**cfg_kwargs)
    result = V.recognise(image, bg, cfg, quad, args.board_width_mm, args.board_height_mm)
    write_pieces(args.out, result.dets, args.px_per_cm, bool(getattr(result, "metric", False)))

    if args.debug:
        Path(args.debug).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.debug, render.draw_detections(image, result.dets, quad))
    if args.mask:
        Path(args.mask).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.mask, result.mask * 255)
    print(json.dumps({
        "detected": len(result.dets),
        "out": args.out,
        "debug": args.debug,
        "mask": args.mask,
        "otsu": result.otsu,
        "funnel": result.funnel,
        "green_board_found": quad is not None,
        "green_board_frac": round(float(board_frac), 4),
        "metric_board_units": bool(getattr(result, "metric", False)),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
