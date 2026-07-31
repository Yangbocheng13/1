#!/usr/bin/env python3
"""Build, log, and optionally send plotter pick-and-place protocol frames."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


FRAME_HEADER = b"\xAA\x55"
FRAME_TAIL = b"\x0D\x0A"
DEFAULT_LIFT_Z_MM = 8.0
DEFAULT_DOWN_Z_MM = 0.0
DEFAULT_FIRST_TARGET_MM = (210.0, 400.0)
DEFAULT_CALIBRATION = "captures/plotter_plane_calibration_image_bottom_right.json"
DEFAULT_WORLD_OFFSET_MM = (0.0, 0.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate plotter protocol frames for four-piece assembly.")
    p.add_argument("--pieces", default="captures/pieces.json", help="Detection JSON with piece centroids.")
    p.add_argument("--assembly", default="captures/assembly_ladder.json", help="Assembly JSON with target centers/angles.")
    p.add_argument("--calibration", default=DEFAULT_CALIBRATION, help="Pixel-to-plotter-world calibration JSON.")
    p.add_argument("--out", default="captures/plotter_sequence.json", help="Human-readable sequence JSON.")
    p.add_argument("--bin-out", default="captures/plotter_sequence.bin", help="Raw concatenated binary frames.")
    p.add_argument("--log", default="captures/plotter_command_log.jsonl", help="Append-only command log path.")
    p.add_argument("--first-target-mm", nargs=2, type=float, default=DEFAULT_FIRST_TARGET_MM, metavar=("X", "Y"), help="Fixed drop center for the first piece, in world mm.")
    p.add_argument("--world-offset-mm", nargs=2, type=float, default=DEFAULT_WORLD_OFFSET_MM, metavar=("DX", "DY"), help="Offset added to calibrated world XY before sending to the plotter, in mm.")
    p.add_argument("--lift-z-mm", type=float, default=DEFAULT_LIFT_Z_MM, help="Safe lifted Z height, in world mm.")
    p.add_argument("--down-z-mm", type=float, default=DEFAULT_DOWN_Z_MM, help="Pickup/drop Z height, in world mm.")
    p.add_argument("--serial-port", default="", help="Optional serial device. If set, write frames to the plotter.")
    p.add_argument("--baud", type=int, default=115200, help="Serial baud rate when --serial-port is set.")
    p.add_argument("--frame-delay-ms", type=float, default=2.0, help="Delay between serial frame writes.")
    p.add_argument("--move-delay-ms", type=float, default=0.0, help="Deprecated; all frames are sent with --frame-delay-ms spacing only.")
    p.add_argument("--action-delay-ms", type=float, default=0.0, help="Deprecated; all frames are sent with --frame-delay-ms spacing only.")
    return p.parse_args()


def load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pair(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, list | tuple) or len(value) < 2:
        raise SystemExit(f"Bad {label}: {value!r}")
    return float(value[0]), float(value[1])


def polygon_center(points: Any, label: str) -> tuple[float, float]:
    if not isinstance(points, list) or not points:
        raise SystemExit(f"Bad {label}: {points!r}")
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def polygon_centroid(points: Any, label: str) -> tuple[float, float]:
    if not isinstance(points, list) or len(points) < 3:
        raise SystemExit(f"Bad {label}: {points!r}")
    pts = [(float(p[0]), float(p[1])) for p in points]
    twice_area = 0.0
    cx = 0.0
    cy = 0.0
    for i, (x0, y0) in enumerate(pts):
        x1, y1 = pts[(i + 1) % len(pts)]
        cross = x0 * y1 - x1 * y0
        twice_area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(twice_area) < 1e-9:
        return polygon_center(points, label)
    return cx / (3.0 * twice_area), cy / (3.0 * twice_area)


def pixel_to_world(calib: dict[str, Any], point: tuple[float, float]) -> tuple[float, float]:
    u, v = point
    model = calib.get("model")
    matrix = calib.get("matrix_pixel_to_world")
    if model == "affine":
        if not isinstance(matrix, list) or len(matrix) < 3:
            raise SystemExit("Bad affine calibration matrix")
        x = u * float(matrix[0][0]) + v * float(matrix[1][0]) + float(matrix[2][0])
        y = u * float(matrix[0][1]) + v * float(matrix[1][1]) + float(matrix[2][1])
        return x, y
    if model != "homography" or not isinstance(matrix, list) or len(matrix) < 3:
        raise SystemExit(f"Unsupported calibration model: {model}")
    w = float(matrix[2][0]) * u + float(matrix[2][1]) * v + float(matrix[2][2])
    if abs(w) < 1e-12:
        raise SystemExit(f"Calibration maps pixel {point} to invalid W")
    x = (float(matrix[0][0]) * u + float(matrix[0][1]) * v + float(matrix[0][2])) / w
    y = (float(matrix[1][0]) * u + float(matrix[1][1]) * v + float(matrix[1][2])) / w
    return x, y


def load_source_centers(pieces_data: dict[str, Any], calib: dict[str, Any]) -> dict[int, tuple[float, float]]:
    out: dict[int, tuple[float, float]] = {}
    for fallback_id, piece in enumerate(pieces_data.get("pieces", [])):
        piece_id = int(piece.get("id", piece.get("index", fallback_id)))
        if "vertices_img" in piece:
            out[piece_id] = pixel_to_world(calib, polygon_centroid(piece["vertices_img"], f"vertices_img for piece {piece_id}"))
        elif "center_px" in piece:
            out[piece_id] = pixel_to_world(calib, pair(piece["center_px"], f"center_px for piece {piece_id}"))
        elif "centroid_cm" in piece:
            x_cm, y_cm = pair(piece["centroid_cm"], f"centroid_cm for piece {piece_id}")
            out[piece_id] = x_cm * 10.0, y_cm * 10.0
        elif "vertices_cm" in piece:
            x_cm, y_cm = polygon_center(piece["vertices_cm"], f"vertices_cm for piece {piece_id}")
            out[piece_id] = x_cm * 10.0, y_cm * 10.0
    if len(out) != 4:
        raise SystemExit(f"Expected 4 source pieces, got {len(out)}")
    return out


def target_center_cm(piece: dict[str, Any]) -> tuple[float, float]:
    if "target_center_cm" in piece:
        return pair(piece["target_center_cm"], f"target_center_cm for piece {piece.get('id')}")
    if "vertices_cm" in piece:
        return polygon_center(piece["vertices_cm"], f"target vertices_cm for piece {piece.get('id')}")
    if "target_translation_cm" in piece:
        return pair(piece["target_translation_cm"], f"target_translation_cm for piece {piece.get('id')}")
    raise SystemExit(f"Assembly piece {piece.get('id')} has no target center information")


def build_frame(x: float, y: float, z: float, phi_degree: float | None = None, action: int = 0, phi_raw: int | None = None) -> bytes:
    if phi_raw is None:
        if phi_degree is None:
            raise ValueError("either phi_degree or phi_raw is required")
        phi_raw = round(phi_degree * 10.0)
    if not -32768 <= phi_raw <= 32767:
        raise ValueError(f"phi_raw is outside int16 range: {phi_raw}")
    if not 0 <= action <= 255:
        raise ValueError(f"action is outside uint8 range: {action}")
    payload = struct.pack("<fffhB", float(x), float(y), float(z), int(phi_raw), int(action))
    checksum = sum(payload) & 0xFF
    return FRAME_HEADER + payload + bytes([checksum]) + FRAME_TAIL


def add_frame(frames: list[dict[str, Any]], label: str, x: float, y: float, z: float, phi: float, action: int, phi_raw: int | None = None) -> None:
    encoded_phi_raw = round(phi * 10.0) if phi_raw is None else int(phi_raw)
    raw = build_frame(x, y, z, phi, action, phi_raw=encoded_phi_raw)
    frames.append(
        {
            "index": len(frames),
            "label": label,
            "pose": [round(x, 4), round(y, 4), round(z, 4), round(phi, 4), int(action)],
            "phi_raw": encoded_phi_raw,
            "hex": raw.hex(" ").upper(),
        }
    )


def add_motion_frame(frames: list[dict[str, Any]], label: str, x: float, y: float, z: float, phi: float, action: int, offset: tuple[float, float]) -> None:
    add_frame(frames, label, x + offset[0], y + offset[1], z, phi, action)


def build_sequence(args: argparse.Namespace) -> dict[str, Any]:
    pieces_data = load_json(args.pieces)
    assembly_data = load_json(args.assembly)
    calib = load_json(args.calibration)
    if not assembly_data.get("found"):
        raise SystemExit(f"Assembly not found in {args.assembly}")

    source_centers_mm = load_source_centers(pieces_data, calib)
    source_centers_cm = {piece_id: (xy[0] / 10.0, xy[1] / 10.0) for piece_id, xy in source_centers_mm.items()}
    assembly_pieces = sorted(assembly_data.get("pieces", []), key=lambda p: int(p.get("id", 0)))
    if len(assembly_pieces) != 4:
        raise SystemExit(f"Expected 4 assembly pieces, got {len(assembly_pieces)}")

    first_id = int(assembly_pieces[0].get("id", 0))
    target_centers_cm = {
        int(piece.get("id", 0)): target_center_cm(piece)
        for piece in assembly_pieces
    }
    target_origin_cm = target_centers_cm[first_id]
    first_target_x_mm, first_target_y_mm = float(args.first_target_mm[0]), float(args.first_target_mm[1])
    world_offset_mm = (float(args.world_offset_mm[0]), float(args.world_offset_mm[1]))

    frames: list[dict[str, Any]] = []
    add_frame(frames, "start sentinel", 5.0, 5.0, 5.0, 5.0, 5, phi_raw=5)
    add_motion_frame(frames, "default origin with world offset", 0.0, 0.0, 0.0, 0.0, 0, world_offset_mm)
    add_motion_frame(frames, "lift at origin with world offset", 0.0, 0.0, args.lift_z_mm, 0.0, 0, world_offset_mm)

    pieces_out: list[dict[str, Any]] = []
    for order, piece in enumerate(assembly_pieces, start=1):
        piece_id = int(piece.get("id", order - 1))
        src_mm = source_centers_mm[piece_id]
        dst_cm = target_centers_cm[piece_id]
        src_x_mm, src_y_mm = src_mm
        dst_x_mm = first_target_x_mm + (dst_cm[0] - target_origin_cm[0]) * 10.0
        dst_y_mm = first_target_y_mm + (dst_cm[1] - target_origin_cm[1]) * 10.0
        phi = float(piece.get("target_theta_deg", piece.get("theta_deg", 0.0)))

        add_motion_frame(frames, f"piece {piece_id} move above source center", src_x_mm, src_y_mm, args.lift_z_mm, 0.0, 0, world_offset_mm)
        add_motion_frame(frames, f"piece {piece_id} descend to source center", src_x_mm, src_y_mm, args.down_z_mm, 0.0, 0, world_offset_mm)
        add_motion_frame(frames, f"piece {piece_id} suction on", src_x_mm, src_y_mm, args.down_z_mm, 0.0, 1, world_offset_mm)
        add_motion_frame(frames, f"piece {piece_id} lift with suction", src_x_mm, src_y_mm, args.lift_z_mm, 0.0, 1, world_offset_mm)
        add_frame(frames, f"piece {piece_id} move to target and rotate", dst_x_mm, dst_y_mm, args.lift_z_mm, phi, 1)
        add_frame(frames, f"piece {piece_id} descend at target angle", dst_x_mm, dst_y_mm, args.down_z_mm, phi, 1)
        add_frame(frames, f"piece {piece_id} release at target angle", dst_x_mm, dst_y_mm, args.down_z_mm, phi, 0)
        add_frame(frames, f"piece {piece_id} lift after release at target angle", dst_x_mm, dst_y_mm, args.lift_z_mm, phi, 0)

        pieces_out.append(
            {
                "id": piece_id,
                "source_center_mm": [round(src_x_mm, 4), round(src_y_mm, 4)],
                "source_send_mm": [round(src_x_mm + world_offset_mm[0], 4), round(src_y_mm + world_offset_mm[1], 4)],
                "target_center_mm": [round(dst_x_mm, 4), round(dst_y_mm, 4)],
                "target_send_mm": [round(dst_x_mm, 4), round(dst_y_mm, 4)],
                "target_rotation_deg": round(phi, 4),
            }
        )

    add_frame(frames, "end sentinel", 8.0, 8.0, 8.0, 8.0, 8, phi_raw=8)

    return {
        "protocol": "AA55 + float32 x/y/z mm + int16 phi_raw + uint8 action + checksum + 0D0A; normal phi_raw=round(phi_deg*10), sentinels use raw 5/8",
        "calibration": str(Path(args.calibration).resolve()),
        "plotter_action_semantics": {"0": "release/off", "1": "suction/on", "5": "start sentinel", "8": "end sentinel"},
        "units": {"x": "mm", "y": "mm", "z": "mm", "phi": "degree"},
        "first_piece_target_center_mm": [round(first_target_x_mm, 4), round(first_target_y_mm, 4)],
        "world_offset_mm": [round(world_offset_mm[0], 4), round(world_offset_mm[1], 4)],
        "first_piece_target_send_mm": [round(first_target_x_mm, 4), round(first_target_y_mm, 4)],
        "lift_z_mm": round(float(args.lift_z_mm), 4),
        "down_z_mm": round(float(args.down_z_mm), 4),
        "pieces": pieces_out,
        "frames": frames,
    }


def write_log(path: str, event: dict[str, Any]) -> None:
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def frame_extra_delay_ms(frame: dict[str, Any], move_delay_ms: float, action_delay_ms: float) -> float:
    label = str(frame.get("label", ""))
    if "move" in label or "descend" in label or "lift" in label or "origin" in label:
        return move_delay_ms
    if "suction" in label or "release" in label:
        return action_delay_ms
    return 0.0


def send_serial_native(port: str, baud: int, delay_ms: float, move_delay_ms: float, action_delay_ms: float, frames: list[dict[str, Any]]) -> None:
    subprocess.run(
        [
            "stty",
            "-F",
            port,
            str(baud),
            "raw",
            "-echo",
            "-echoe",
            "-echok",
            "-echoctl",
            "-echoke",
        ],
        check=True,
    )

    with open(port, "wb", buffering=0) as ser:
        for frame in frames:
            ser.write(bytes.fromhex(frame["hex"]))
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)


def main() -> int:
    args = parse_args()
    sequence = build_sequence(args)
    out_path = Path(args.out)
    bin_path = Path(args.bin_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sequence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    bin_path.write_bytes(b"".join(bytes.fromhex(frame["hex"]) for frame in sequence["frames"]))
    log_event = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "pieces_path": str(Path(args.pieces).resolve()),
        "assembly_path": str(Path(args.assembly).resolve()),
        "calibration_path": str(Path(args.calibration).resolve()),
        "out": str(out_path.resolve()),
        "bin_out": str(bin_path.resolve()),
        "serial_port": args.serial_port or None,
        "baud": args.baud,
        "frame_delay_ms": args.frame_delay_ms,
        "move_delay_ms": args.move_delay_ms,
        "action_delay_ms": args.action_delay_ms,
        "sent": False,
        "frame_count": len(sequence["frames"]),
        "binary_bytes": bin_path.stat().st_size,
        "pieces": sequence["pieces"],
        "frames": sequence["frames"],
    }
    if args.serial_port:
        send_serial_native(args.serial_port, args.baud, args.frame_delay_ms, args.move_delay_ms, args.action_delay_ms, sequence["frames"])
        log_event["sent"] = True
    write_log(args.log, log_event)
    print(json.dumps({"frames": len(sequence["frames"]), "out": str(out_path), "bin_out": str(bin_path), "log": args.log, "sent": log_event["sent"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
