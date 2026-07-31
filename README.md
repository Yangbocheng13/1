# White-Paper Puzzle Flow

This folder contains a focused `run.sh` flow for the fully local `puzzle .zip` white-paper fragment scheme.
The runtime scripts it needs are copied under `scripts/`, preserving the project script structure.

Outputs are written under `captures/` by default.

## Run Once

```bash
bash run.sh once
```

This performs:

1. Capture camera frame to `captures/frame.jpg`.
2. Detect white-paper fragments with `scripts/puzzle_scheme/vision.py`.
3. Diagnose `captures/pieces.json`.
4. Assemble with `scripts/puzzle_scheme/solver.py`.
5. Build plotter protocol frames with `scripts/build_plotter_sequence.py`.
6. Send frames only when `PLOTTER_SERIAL_PORT` is set.

## Send To Plotter

```bash
PLOTTER_SERIAL_PORT=/dev/ttyACM0 bash run.sh once
```

If `PLOTTER_SERIAL_PORT` is unset, the flow only writes:

- `captures/plotter_sequence.json`
- `captures/plotter_sequence.bin`
- `captures/plotter_command_log.jsonl`

The first piece fixed placement center defaults to:

```bash
PLOTTER_FIRST_TARGET_X_MM=210
PLOTTER_FIRST_TARGET_Y_MM=400
```

## Modes

```bash
bash run.sh bg
bash run.sh detect
bash run.sh assemble
bash run.sh plotter
bash run.sh calibrate
```

The default detector uses the files(2) green-board logic:

```bash
LADDER_SEG_MODE=green
```

If lighting gradients become the dominant issue, test:

```bash
LADDER_SEG_MODE=adaptive bash run.sh detect
```

## Calibration

After moving the camera, place the checkerboard in the plotter plane and run:

```bash
bash run.sh calibrate
```

The default calibration board is 6 x 11 inner corners with 10 mm square spacing:

```bash
CALIB_COLS=6
CALIB_ROWS=11
CALIB_SQUARE_SIZE_MM=10
```

The machine coordinate convention is: visual right-bottom inner corner is `(0,0)`, long side upward is `X+`, and short side leftward is `Y+`. The checkerboard detector parameters that implement this for the current camera view are:

```bash
CALIB_ORIGIN=bottom-right
CALIB_X_AXIS=up
CALIB_Y_AXIS=left
```

The actual plotter origin is offset from the checkerboard-local origin by `X-126.5mm` and `Y-256.2mm`, so generated calibration points add this offset when converting local checkerboard coordinates into plotter coordinates:

```bash
CALIB_WORLD_OFFSET_X_MM=126.5
CALIB_WORLD_OFFSET_Y_MM=256.2
```

Because the calibration file already maps image pixels into actual plotter coordinates, the send-time world offset defaults to zero:

```bash
PLOTTER_WORLD_OFFSET_X_MM=0
PLOTTER_WORLD_OFFSET_Y_MM=0
```

The calibration output used by the plotter flow is:

```text
captures/plotter_plane_calibration_image_bottom_right.json
```

## Defaults

Side-length filtering is disabled by default:

```bash
PUZZLE_MIN_WIDTH=0
PUZZLE_MAX_WIDTH=0
PUZZLE_MIN_HEIGHT=0
PUZZLE_MAX_HEIGHT=0
```

The flow still requires acceptable fill and overlap before building/sending plotter commands:

```bash
LADDER_ACCEPT_FILL_RATIO=0.92
LADDER_OVERLAP_TOL=1.0
PUZZLE_BASE_TOL_MM=0.57
PUZZLE_LEGACY_BASE_TOL_PX=4.0
```

If the primary files(2) detector/solver cannot assemble a frame, `run.sh once` automatically retries with the legacy green detector and solver before deciding not to send plotter commands.

Default serial frame spacing is 2 ms:

```bash
PLOTTER_FRAME_DELAY_MS=2
PLOTTER_MOVE_DELAY_MS=0
PLOTTER_ACTION_DELAY_MS=0
```
