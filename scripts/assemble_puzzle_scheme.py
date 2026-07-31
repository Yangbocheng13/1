#!/usr/bin/env python3
"""Assemble white-paper fragments with the provided puzzle.zip solver scheme."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_SCHEME_DIR = str(Path(__file__).resolve().parent / "puzzle_scheme")
DEFAULT_FALLBACK_SCHEME_DIR = str(Path(__file__).resolve().parent / "puzzle_scheme_legacy")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the puzzle.zip solver on detected white-paper pieces.")
    p.add_argument("--scheme-dir", default=DEFAULT_SCHEME_DIR, help="Directory containing puzzle.zip solver.py/render.py")
    p.add_argument("--fallback-scheme-dir", default=DEFAULT_FALLBACK_SCHEME_DIR, help="Optional fallback solver/render directory")
    p.add_argument("--no-fallback", action="store_true")
    p.add_argument("--pieces", default="captures/pieces.json")
    p.add_argument("--out", default="captures/assembly_ladder.json")
    p.add_argument("--image", default="captures/assembly_ladder.png")
    p.add_argument("--geometry-source", choices=["vertices_cm", "vertices_img"], default="vertices_cm")
    p.add_argument("--solver-units-per-cm", type=float, default=10.0, help="Solver coordinate units per cm: 10 for mm, px-per-cm for pixels")
    p.add_argument("--base-tol", type=float, default=4.0, help="Edge-length tolerance in millimeters")
    p.add_argument("--max-solutions", type=int, default=3)
    p.add_argument("--time-budget-ms", type=float, default=120000.0)
    p.add_argument("--min-fill", type=float, default=0.92)
    p.add_argument("--min-width", type=float, default=0.0, help="Optional long side lower bound, cm; 0 disables")
    p.add_argument("--min-height", type=float, default=0.0, help="Optional short side lower bound, cm; 0 disables")
    p.add_argument("--max-width", type=float, default=0.0, help="Optional long side upper bound, cm; 0 disables")
    p.add_argument("--max-height", type=float, default=0.0, help="Optional short side upper bound, cm; 0 disables")
    p.add_argument("--overlap-tol", type=float, default=0.3, help="Accepted overlap area upper bound, cm^2")
    return p.parse_args()


def load_scheme(path: str, module_suffix: str = ""):
    scheme_dir = Path(path)
    if not (scheme_dir / "solver.py").exists():
        raise SystemExit(f"puzzle scheme solver.py not found: {scheme_dir}")
    if not (scheme_dir / "render.py").exists():
        raise SystemExit(f"puzzle scheme render.py not found: {scheme_dir}")
    import importlib.util

    solver_name = f"solver{module_suffix}"
    render_name = f"render{module_suffix}"
    solver_spec = importlib.util.spec_from_file_location(solver_name, scheme_dir / "solver.py")
    if solver_spec is None or solver_spec.loader is None:
        raise SystemExit(f"cannot load solver from {scheme_dir}")
    solver_mod = importlib.util.module_from_spec(solver_spec)
    sys.modules[solver_name] = solver_mod
    sys.modules["solver"] = solver_mod
    solver_spec.loader.exec_module(solver_mod)

    render_spec = importlib.util.spec_from_file_location(render_name, scheme_dir / "render.py")
    if render_spec is None or render_spec.loader is None:
        raise SystemExit(f"cannot load render from {scheme_dir}")
    render_mod = importlib.util.module_from_spec(render_spec)
    sys.modules[render_name] = render_mod
    render_spec.loader.exec_module(render_mod)
    return solver_mod.solve_ladder, render_mod


def load_polys(path: str, geometry_source: str, units_per_cm: float) -> list[np.ndarray]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    polys: list[np.ndarray] = []
    for piece in data.get("pieces", []):
        pts = np.asarray(piece.get(geometry_source, []), dtype=float)
        if len(pts) >= 3:
            polys.append(pts * units_per_cm if geometry_source == "vertices_cm" else pts)
    if not 1 <= len(polys) <= 4:
        raise RuntimeError(f"expected 1..4 pieces, got {len(polys)}")
    return polys


def within_limits(sol: Any, args: argparse.Namespace) -> tuple[bool, list[str]]:
    units_per_cm = float(args.solver_units_per_cm)
    w_cm = float(sol.rect_w) / units_per_cm
    h_cm = float(sol.rect_h) / units_per_cm
    long_side = max(w_cm, h_cm)
    short_side = min(w_cm, h_cm)
    overlap_cm2 = float(sol.overlap) / (units_per_cm * units_per_cm)
    reasons: list[str] = []
    if args.min_width > 0 and long_side < args.min_width:
        reasons.append(f"long side {long_side:.3f}cm below {args.min_width:.3f}cm")
    if args.max_width > 0 and long_side > args.max_width:
        reasons.append(f"long side {long_side:.3f}cm outside {args.min_width:.3f}-{args.max_width:.3f}cm")
    if args.min_height > 0 and short_side < args.min_height:
        reasons.append(f"short side {short_side:.3f}cm below {args.min_height:.3f}cm")
    if args.max_height > 0 and short_side > args.max_height:
        reasons.append(f"short side {short_side:.3f}cm outside {args.min_height:.3f}-{args.max_height:.3f}cm")
    if float(sol.fill) < args.min_fill:
        reasons.append(f"fill {float(sol.fill):.6f} below {args.min_fill:.6f}")
    if overlap_cm2 > args.overlap_tol:
        reasons.append(f"overlap {overlap_cm2:.6f}cm^2 above {args.overlap_tol:.6f}cm^2")
    return not reasons, reasons


def solution_to_json(sol: Any, step: int, nodes: int, elapsed_ms: float, image: str, solver_name: str, geometry_source: str, units_per_cm: float) -> dict[str, Any]:
    return {
        "found": True,
        "solver": solver_name,
        "geometry_source": geometry_source,
        "solver_units_per_cm": round(float(units_per_cm), 6),
        "step": int(step),
        "nodes": int(nodes),
        "elapsed_ms": round(elapsed_ms, 1),
        "image": image,
        "target_rectangle_cm": {
            "width": round(float(sol.rect_w) / units_per_cm, 4),
            "height": round(float(sol.rect_h) / units_per_cm, 4),
            "fill": round(float(sol.fill), 6),
            "overlap_area_cm2": round(float(sol.overlap) / (units_per_cm * units_per_cm), 6),
            "corners": (np.asarray(sol.rect, dtype=float) / units_per_cm).round(4).tolist(),
        },
        "pieces": [
            {
                "id": int(piece["id"]),
                "target_theta_deg": round(float(piece["pose"].deg), 4),
                "target_translation_cm": [
                    round(float(piece["pose"].tx) / units_per_cm, 4),
                    round(float(piece["pose"].ty) / units_per_cm, 4),
                ],
                "vertices_cm": (np.asarray(piece["poly"], dtype=float) / units_per_cm).round(4).tolist(),
            }
            for piece in sorted(sol.pieces, key=lambda p: p["id"])
        ],
    }


def run_solver(args: argparse.Namespace, scheme_dir: str, module_suffix: str, solver_name: str) -> tuple[Any | None, Any | None, Any | None, int, int, float, list[dict[str, Any]], str]:
    solve_ladder, render = load_scheme(scheme_dir, module_suffix)
    polys = load_polys(args.pieces, args.geometry_source, float(args.solver_units_per_cm))

    start = time.perf_counter()
    sols, step, nodes = solve_ladder(
        polys,
        base_tol=args.base_tol,
        max_solutions=args.max_solutions,
        time_budget_ms=args.time_budget_ms,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    best = sols[0] if sols else None
    accepted = None
    rejected: list[dict[str, Any]] = []
    for sol in sols:
        ok, reasons = within_limits(sol, args)
        if ok:
            accepted = sol
            break
        rejected.append(
            {
                "width_cm": round(float(sol.rect_w) / float(args.solver_units_per_cm), 4),
                "height_cm": round(float(sol.rect_h) / float(args.solver_units_per_cm), 4),
                "fill": round(float(sol.fill), 6),
                "overlap_area_cm2": round(float(sol.overlap) / (float(args.solver_units_per_cm) ** 2), 6),
                "reasons": reasons,
            }
        )
    reason = "no strict rectangle assembly accepted" if sols else ("assembly search timed out" if step == -2 else "no rectangle assembly found")
    return accepted, best, render, step, nodes, elapsed_ms, rejected, reason


def main() -> int:
    args = parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.image).parent.mkdir(parents=True, exist_ok=True)

    accepted, best, render, step, nodes, elapsed_ms, rejected, reason = run_solver(args, args.scheme_dir, "_primary", "puzzle_zip_scheme")
    used_solver = "puzzle_zip_scheme"

    if accepted is None and not args.no_fallback and Path(args.fallback_scheme_dir).exists():
        fb_accepted, fb_best, fb_render, fb_step, fb_nodes, fb_elapsed_ms, fb_rejected, fb_reason = run_solver(args, args.fallback_scheme_dir, "_fallback", "puzzle_zip_scheme_legacy")
        if fb_accepted is not None:
            accepted, best, render, step, nodes, elapsed_ms = fb_accepted, fb_best, fb_render, fb_step, fb_nodes, fb_elapsed_ms
            used_solver = "puzzle_zip_scheme_legacy"
            rejected = fb_rejected
            reason = fb_reason

    if accepted is None:
        cv2.imwrite(args.image, render.draw_assembly(best, unit="mm"))
        out = {
            "found": False,
            "solver": "puzzle_zip_scheme",
            "fallback_tried": not args.no_fallback and Path(args.fallback_scheme_dir).exists(),
            "reason": reason,
            "step": int(step),
            "nodes": int(nodes),
            "elapsed_ms": round(elapsed_ms, 1),
            "image": args.image,
            "strict_limits": {
                "min_fill": args.min_fill,
                "min_width_cm": args.min_width,
                "min_height_cm": args.min_height,
                "max_width_cm": args.max_width,
                "max_height_cm": args.max_height,
                "overlap_tol_cm2": args.overlap_tol,
            },
            "rejected_candidates": rejected,
        }
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 1

    cv2.imwrite(args.image, render.draw_assembly(accepted, unit="mm"))
    out = solution_to_json(accepted, step, nodes, elapsed_ms, args.image, used_solver, args.geometry_source, float(args.solver_units_per_cm))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"found": True, "out": args.out, "image": args.image, "elapsed_ms": out["elapsed_ms"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
