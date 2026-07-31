#!/usr/bin/env bash
set -euo pipefail

FLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$FLOW_DIR/scripts"
CAPTURE_DIR="${CAPTURE_DIR:-$FLOW_DIR/captures}"
mkdir -p "$CAPTURE_DIR"

MODE="${1:-once}"

DEFAULT_PX_PER_CM="${PX_PER_CM:-70.0}"
PUZZLE_SCHEME_DIR="${PUZZLE_SCHEME_DIR:-$SCRIPT_DIR/puzzle_scheme}"
CALIBRATION_DEFAULT="$CAPTURE_DIR/plotter_plane_calibration_image_bottom_right.json"

step_time() {
  local label="$1"
  shift
  local start end status
  start="$(date +%s)"
  echo "==> $label"
  set +e
  "$@"
  status=$?
  set -e
  end="$(date +%s)"
  echo "<== $label finished in $((end - start))s"
  return "$status"
}

usage() {
  cat <<'EOF'
Usage:
  bash 1/run.sh once        Capture, detect white-paper pieces, assemble, build/send plotter sequence
  bash 1/run.sh bg          Capture empty-board background into 1/captures/background.jpg
  bash 1/run.sh detect      Detect from existing 1/captures/frame.jpg
  bash 1/run.sh assemble    Assemble from existing 1/captures/pieces.json
  bash 1/run.sh plotter     Build/send plotter sequence from existing assembly
  bash 1/run.sh calibrate   Capture checkerboard and rebuild pixel-to-plotter calibration

Serial sending:
  PLOTTER_SERIAL_PORT=/dev/ttyACM0 bash 1/run.sh once

Key environment overrides:
  CAPTURE_DIR=1/captures
  PX_PER_CM=70.0
  LADDER_SEG_MODE=green|adaptive|bright|bg|canny
  LADDER_ACCEPT_FILL_RATIO=0.92
  LADDER_OVERLAP_TOL=1.0
  PUZZLE_BASE_TOL_MM=0.57
  PUZZLE_MAX_SOLUTIONS=3
  PUZZLE_MIN_WIDTH=0 / PUZZLE_MAX_WIDTH=0 keeps side-length filtering disabled
  PLOTTER_SERIAL_PORT=/dev/ttyACM0 sends frames; unset only writes sequence files
  PLOTTER_CALIBRATION=path/to/calibration.json
  PLOTTER_FIRST_TARGET_X_MM=210
  PLOTTER_FIRST_TARGET_Y_MM=400
  PLOTTER_WORLD_OFFSET_X_MM=0
  PLOTTER_WORLD_OFFSET_Y_MM=0
  PLOTTER_FRAME_DELAY_MS=2
  PLOTTER_MOVE_DELAY_MS=0
  PLOTTER_ACTION_DELAY_MS=0
  CALIB_COLS=6
  CALIB_ROWS=11
  CALIB_SQUARE_SIZE_MM=10
  CALIB_WORLD_OFFSET_X_MM=126.5
  CALIB_WORLD_OFFSET_Y_MM=256.2
EOF
}

capture_frame() {
  if [[ "${STOP_LIVE_BEFORE_CAPTURE:-1}" != "0" ]]; then
    pkill -f 'live_detect_stream.py|scripts/live_detect_stream.sh|run.sh live' >/dev/null 2>&1 || true
  fi
  step_time "capture" python3 "$SCRIPT_DIR/capture_hik_frame.py" \
    --output "$CAPTURE_DIR/frame.jpg" \
    --auto-exposure \
    --auto-gain
}

capture_background() {
  step_time "capture background" python3 "$SCRIPT_DIR/capture_hik_frame.py" \
    --output "$CAPTURE_DIR/background.jpg" \
    --auto-exposure \
    --auto-gain
  echo "Background saved: $CAPTURE_DIR/background.jpg"
}

detect_pieces() {
  local scheme_dir="${1:-$PUZZLE_SCHEME_DIR}"
  local label="${2:-detect}"
  local background_args=()
  if [[ "${LADDER_SEG_MODE:-bright}" == "bg" && -f "$CAPTURE_DIR/background.jpg" ]]; then
    background_args=(--background "$CAPTURE_DIR/background.jpg")
  fi
  step_time "$label" python3 "$SCRIPT_DIR/detect_puzzle_scheme.py" \
    --scheme-dir "$scheme_dir" \
    --image "$CAPTURE_DIR/frame.jpg" \
    "${background_args[@]}" \
    --px-per-cm "$DEFAULT_PX_PER_CM" \
    --out "$CAPTURE_DIR/pieces.json" \
    --debug "$CAPTURE_DIR/debug.png" \
    --mask "$CAPTURE_DIR/mask_ladder.png" \
    --seg-mode "${LADDER_SEG_MODE:-green}" \
    --adapt-block "${LADDER_ADAPT_BLOCK:-101}" \
    --adapt-c "${LADDER_ADAPT_C:--12}" \
    --diff-thresh "${LADDER_DIFF_THRESH:-24}" \
    --open-r "${LADDER_OPEN_R:-1}" \
    --close-r "${LADDER_CLOSE_R:-2}" \
    --min-area "${LADDER_MIN_AREA:-800}" \
    --approx-ratio "${LADDER_APPROX_RATIO:-0.012}" \
    --max-verts "${LADDER_MAX_VERTS:-8}"
  step_time "diagnose" python3 "$SCRIPT_DIR/diagnose_pieces.py" "$CAPTURE_DIR/pieces.json"
}

assemble_pieces() {
  local scheme_dir="${1:-$PUZZLE_SCHEME_DIR}"
  local label="${2:-assemble}"
  local base_tol="${3:-${PUZZLE_BASE_TOL_MM:-0.57}}"
  local geometry_source="${4:-vertices_cm}"
  local units_per_cm="${5:-10}"
  step_time "$label" python3 "$SCRIPT_DIR/assemble_puzzle_scheme.py" \
    --scheme-dir "$scheme_dir" \
    --no-fallback \
    --pieces "$CAPTURE_DIR/pieces.json" \
    --out "$CAPTURE_DIR/assembly_ladder.json" \
    --image "$CAPTURE_DIR/assembly_ladder.png" \
    --geometry-source "$geometry_source" \
    --solver-units-per-cm "$units_per_cm" \
    --base-tol "$base_tol" \
    --max-solutions "${PUZZLE_MAX_SOLUTIONS:-3}" \
    --time-budget-ms "${LADDER_TIME_BUDGET_MS:-120000}" \
    --min-fill "${LADDER_ACCEPT_FILL_RATIO:-0.92}" \
    --min-width "${PUZZLE_MIN_WIDTH:-0}" \
    --min-height "${PUZZLE_MIN_HEIGHT:-0}" \
    --max-width "${PUZZLE_MAX_WIDTH:-0}" \
    --max-height "${PUZZLE_MAX_HEIGHT:-0}" \
    --overlap-tol "${LADDER_OVERLAP_TOL:-1.0}"
}

detect_and_assemble_fallback() {
  local fallback_dir="$SCRIPT_DIR/puzzle_scheme_legacy"
  if [[ ! -d "$fallback_dir" ]]; then
    return 1
  fi
  echo "Primary assembly failed; retrying with legacy green vision + solver."
  detect_pieces "$fallback_dir" "detect legacy"
  assemble_pieces "$fallback_dir" "assemble legacy" "${PUZZLE_LEGACY_BASE_TOL_PX:-4.0}" "vertices_img" "$DEFAULT_PX_PER_CM"
}

build_or_send_plotter() {
  local plotter_serial_args=()
  if [[ -n "${PLOTTER_SERIAL_PORT:-}" ]]; then
    plotter_serial_args+=(--serial-port "$PLOTTER_SERIAL_PORT")
    plotter_serial_args+=(--baud "${PLOTTER_BAUD:-115200}")
    plotter_serial_args+=(--frame-delay-ms "${PLOTTER_FRAME_DELAY_MS:-2}")
    plotter_serial_args+=(--move-delay-ms "${PLOTTER_MOVE_DELAY_MS:-0}")
    plotter_serial_args+=(--action-delay-ms "${PLOTTER_ACTION_DELAY_MS:-0}")
  fi
  step_time "build plotter sequence" python3 "$SCRIPT_DIR/build_plotter_sequence.py" \
    --pieces "$CAPTURE_DIR/pieces.json" \
    --assembly "$CAPTURE_DIR/assembly_ladder.json" \
    --calibration "${PLOTTER_CALIBRATION:-$CALIBRATION_DEFAULT}" \
    --out "$CAPTURE_DIR/plotter_sequence.json" \
    --bin-out "$CAPTURE_DIR/plotter_sequence.bin" \
    --log "${PLOTTER_COMMAND_LOG:-$CAPTURE_DIR/plotter_command_log.jsonl}" \
    --first-target-mm "${PLOTTER_FIRST_TARGET_X_MM:-210}" "${PLOTTER_FIRST_TARGET_Y_MM:-400}" \
    --world-offset-mm "${PLOTTER_WORLD_OFFSET_X_MM:-0}" "${PLOTTER_WORLD_OFFSET_Y_MM:-0}" \
    --lift-z-mm "${PLOTTER_LIFT_Z_MM:-8}" \
    --down-z-mm "${PLOTTER_DOWN_Z_MM:-0}" \
    "${plotter_serial_args[@]}"
  echo "Assembly: $CAPTURE_DIR/assembly_ladder.json $CAPTURE_DIR/assembly_ladder.png"
  echo "Plotter sequence: $CAPTURE_DIR/plotter_sequence.json $CAPTURE_DIR/plotter_sequence.bin"
}

calibrate_plotter_plane() {
  step_time "capture calibration image" python3 "$SCRIPT_DIR/capture_hik_frame.py" \
    --output "$CAPTURE_DIR/plotter_calibration_frame.jpg" \
    --auto-exposure \
    --auto-gain
  step_time "detect checkerboard points" python3 "$SCRIPT_DIR/build_plotter_points_from_checkerboard.py" \
    --image "$CAPTURE_DIR/plotter_calibration_frame.jpg" \
    --out "$CAPTURE_DIR/plotter_plane_points.json" \
    --annotated "$CAPTURE_DIR/plotter_plane_points_check.jpg" \
    --cols "${CALIB_COLS:-6}" \
    --rows "${CALIB_ROWS:-11}" \
    --square-size "${CALIB_SQUARE_SIZE_MM:-10}" \
    --origin "${CALIB_ORIGIN:-bottom-right}" \
    --x-axis "${CALIB_X_AXIS:-up}" \
    --y-axis "${CALIB_Y_AXIS:-left}" \
    --world-offset-x "${CALIB_WORLD_OFFSET_X_MM:-126.5}" \
    --world-offset-y "${CALIB_WORLD_OFFSET_Y_MM:-256.2}"
  step_time "fit plotter calibration" python3 "$SCRIPT_DIR/calibrate_plotter_plane.py" \
    --points "$CAPTURE_DIR/plotter_plane_points.json" \
    --out "$CAPTURE_DIR/plotter_plane_calibration_image_bottom_right.json" \
    --model "${CALIB_MODEL:-homography}" \
    --image "$CAPTURE_DIR/plotter_calibration_frame.jpg" \
    --annotated "$CAPTURE_DIR/plotter_plane_calibration_check.jpg"
  echo "Calibration: $CAPTURE_DIR/plotter_plane_calibration_image_bottom_right.json"
  echo "Point check: $CAPTURE_DIR/plotter_plane_points_check.jpg"
  echo "Fit check: $CAPTURE_DIR/plotter_plane_calibration_check.jpg"
}

case "$MODE" in
  bg)
    capture_background
    ;;
  detect)
    detect_pieces
    ;;
  assemble)
    assemble_pieces
    ;;
  plotter)
    build_or_send_plotter
    ;;
  calibrate)
    calibrate_plotter_plane
    ;;
  once|once-ladder)
    capture_frame
    detect_pieces
    if assemble_pieces; then
      build_or_send_plotter
    elif detect_and_assemble_fallback; then
      build_or_send_plotter
    else
      echo "Assembly not found or rejected. Plotter command was not sent."
      exit 1
    fi
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    usage
    exit 2
    ;;
esac
