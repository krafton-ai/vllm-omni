#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
DEFAULT_MODEL_PATH="$REPO_ROOT/../A.X-K2-Raon-Speech-21B-A3B"
if [[ ! -d "$DEFAULT_MODEL_PATH" ]]; then
    GIT_COMMON_DIR="$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    if [[ -n "$GIT_COMMON_DIR" ]]; then
        DEFAULT_MODEL_PATH="$(dirname -- "$GIT_COMMON_DIR")/../A.X-K2-Raon-Speech-21B-A3B"
    fi
fi
MODEL_PATH="${1:-${RAON_MODEL_PATH:-$DEFAULT_MODEL_PATH}}"
STAGE_CONFIG="$SCRIPT_DIR/raon_axk1_local.yaml"
OUTPUT_ROOT="$REPO_ROOT/output_audio"
OUTPUT_DIR="$OUTPUT_ROOT/raon_axk1_local_sanity"

export VLLM_MLA_DISABLE=1

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "ERROR: Raon checkpoint directory not found: $MODEL_PATH" >&2
    echo "Pass its path as the first argument or set RAON_MODEL_PATH." >&2
    exit 1
fi
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "ERROR: Checkpoint is missing config.json: $MODEL_PATH" >&2
    exit 1
fi
if [[ ! -f "$STAGE_CONFIG" ]]; then
    echo "ERROR: Stage config not found: $STAGE_CONFIG" >&2
    exit 1
fi
case "$OUTPUT_DIR" in
    "$OUTPUT_ROOT"/*) ;;
    *)
        echo "ERROR: Refusing to clean output outside $OUTPUT_ROOT: $OUTPUT_DIR" >&2
        exit 1
        ;;
esac

rm -rf -- "$OUTPUT_DIR"
mkdir -p -- "$OUTPUT_DIR"

echo "Running local A.X-K2 Raon TTS sanity check"
echo "  model:  $MODEL_PATH"
echo "  config: $STAGE_CONFIG"
echo "  output: $OUTPUT_DIR"
echo "  VLLM_MLA_DISABLE: $VLLM_MLA_DISABLE"

cd -- "$REPO_ROOT"
python "$SCRIPT_DIR/end2end.py" \
    --model "$MODEL_PATH" \
    --query-type tts \
    --batch-size 1 \
    --stage-configs-path "$STAGE_CONFIG" \
    --output-dir "$OUTPUT_DIR"

mapfile -t wav_files < <(find "$OUTPUT_DIR" -maxdepth 1 -type f -name '*.wav' -print)
if (( ${#wav_files[@]} == 0 )); then
    echo "ERROR: Inference completed without producing a WAV in $OUTPUT_DIR" >&2
    exit 1
fi
if (( ${#wav_files[@]} > 1 )); then
    printf 'ERROR: Expected one WAV, found %d in %s:\n' "${#wav_files[@]}" "$OUTPUT_DIR" >&2
    printf '  %s\n' "${wav_files[@]}" >&2
    exit 1
fi

python - "${wav_files[0]}" <<'PY'
import sys
import wave
from pathlib import Path

wav_path = Path(sys.argv[1])
try:
    with wave.open(str(wav_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        compression = wav_file.getcomptype()
except (EOFError, wave.Error) as error:
    raise SystemExit(f"ERROR: Invalid WAV {wav_path}: {error}") from error

expected = {
    "channels": (channels, 1),
    "sample width bytes": (sample_width, 2),
    "sample rate": (sample_rate, 24000),
    "compression": (compression, "NONE"),
}
for label, (actual, wanted) in expected.items():
    if actual != wanted:
        raise SystemExit(f"ERROR: {wav_path}: expected {label}={wanted}, got {actual}")

minimum_frames = sample_rate // 10
if frame_count < minimum_frames:
    raise SystemExit(
        f"ERROR: {wav_path}: audio is too short ({frame_count} frames; "
        f"minimum {minimum_frames}, or 0.1 seconds)"
    )

duration = frame_count / sample_rate
print(
    f"PASS: {wav_path} is mono 16-bit PCM at {sample_rate} Hz "
    f"with {frame_count} frames ({duration:.2f} seconds)"
)
PY
