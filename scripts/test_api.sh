#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
IMAGE_PATH="${1:-sample.jpg}"

if [ ! -f "$IMAGE_PATH" ]; then
  echo "Usage: $0 path/to/image.jpg"
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

DETECT_PAYLOAD="$TMP_DIR/detect_payload.json"
ASSESS_PAYLOAD="$TMP_DIR/assess_payload.json"

python - "$IMAGE_PATH" "$DETECT_PAYLOAD" "$ASSESS_PAYLOAD" <<'PY'
import base64
import json
import sys
from pathlib import Path

image_path = Path(sys.argv[1])
detect_payload = Path(sys.argv[2])
assess_payload = Path(sys.argv[3])

image_base64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

detect_payload.write_text(
    json.dumps({"image_base64": image_base64, "confidence": 0.25}),
    encoding="utf-8",
)
assess_payload.write_text(
    json.dumps({
        "image_base64": image_base64,
        "research_context": "autonomous driving perception validation",
        "confidence": 0.25,
    }),
    encoding="utf-8",
)
PY

echo "== Health =="
curl -sS "$BASE_URL/health" | python -m json.tool

echo "== Local YOLO detection =="
curl -sS -X POST "$BASE_URL/detect" \
  -H "Content-Type: application/json" \
  --data-binary "@$DETECT_PAYLOAD" | python -m json.tool

echo "== Cloud + local scene assessment =="
curl -sS -X POST "$BASE_URL/scene/assess" \
  -H "Content-Type: application/json" \
  --data-binary "@$ASSESS_PAYLOAD" | python -m json.tool
