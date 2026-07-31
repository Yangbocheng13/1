#!/usr/bin/env python3
"""Thin wrapper around the existing stable Hikrobot MVS capture script."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2


def first_existing(candidates: list[Path]) -> Path:
    return next((path for path in candidates if path.exists()), candidates[0])


HOME = Path.home()
CAPTURE_SCRIPT = first_existing([
    Path(os.environ["CAPTURE_SCRIPT"]) if "CAPTURE_SCRIPT" in os.environ else HOME / "capture_hikrobot_checkerboard_images.py",
    HOME / "capture_hikrobot_checkerboard_images.py",
    HOME / "脚本/capture_hikrobot_checkerboard_images.py",
    Path("/home/y/脚本/capture_hikrobot_checkerboard_images.py"),
])
DEFAULT_OUTPUT = Path("captures/frame.jpg")
DEFAULT_CALIBRATION = first_existing([
    Path(os.environ["CALIBRATION"]) if "CALIBRATION" in os.environ else HOME / "camera_calibration.json",
    HOME / "camera_calibration.json",
    HOME / "标定/camera_calibration.json",
    Path("/home/y/标定/camera_calibration.json"),
])


def mvs_env() -> dict[str, str]:
    env = os.environ.copy()
    mvs_root = first_existing([
        Path(env["MVS_ROOT"]) if "MVS_ROOT" in env else Path("/opt/MVS"),
        Path("/opt/MVS"),
        HOME / "MVS",
        Path("/usr/local/MVS"),
    ])
    lib_dir = mvs_root / "lib"
    env.update({
        "MVCAM_SDK_PATH": str(mvs_root),
        "MVCAM_COMMON_RUNENV": str(lib_dir),
        "MVCAM_SOFTWARE_LIBENV": str(lib_dir),
        "MVCAM_GENICAM_CLPROTOCOL": str(mvs_root / "lib/CLProtocol"),
        "ALLUSERSPROFILE": str(mvs_root / "MVFG"),
    })
    return env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capture one Hikrobot frame.")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--pixel-format", default="BayerRG8")
    p.add_argument("--warmup", type=float, default=1.0)
    p.add_argument("--calibration", default=str(DEFAULT_CALIBRATION))
    p.add_argument("--auto-exposure", action="store_true")
    p.add_argument("--auto-gain", action="store_true")
    return p.parse_args()


def calibration_summary(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "exists": True,
        "image_size": data.get("image_size") or [data.get("image_width"), data.get("image_height")],
        "mean_reprojection_error_px": data.get("mean_reprojection_error_px"),
    }


def main() -> int:
    args = parse_args()
    out = Path(args.output)
    tmp_dir = out.parent / ".capture_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3",
        str(CAPTURE_SCRIPT),
        "--save-one",
        "--out-dir",
        str(tmp_dir),
        "--prefix",
        "hik",
        "--device-index",
        str(args.device_index),
        "--pixel-format",
        args.pixel_format,
        "--warmup-seconds",
        str(args.warmup),
        "--auto-exposure",
        "Continuous" if args.auto_exposure else "Off",
        "--auto-gain",
        "Continuous" if args.auto_gain else "Off",
    ]
    last_error = None
    for _ in range(2):
        try:
            subprocess.run(cmd, check=True, env=mvs_env())
            break
        except subprocess.CalledProcessError as exc:
            last_error = exc
            time.sleep(0.5)
    else:
        raise RuntimeError("MVS did not enumerate the Hikrobot camera; replug camera or restart MVS USB state") from last_error

    src = tmp_dir / "hik_snapshot.jpg"
    if not src.exists():
        raise RuntimeError(f"capture script did not create {src}")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(out))

    frame = cv2.imread(str(out), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"cannot read captured frame: {out}")
    h, w = frame.shape[:2]
    print(json.dumps({
        "saved": str(out),
        "width": w,
        "height": h,
        "channels": int(frame.shape[2]) if frame.ndim == 3 else 1,
        "calibration": calibration_summary(Path(args.calibration)),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
