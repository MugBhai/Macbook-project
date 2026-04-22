#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="/tmp/cloudcompare_app/usr"
LIB_DIR="$APP_ROOT/lib/x86_64-linux-gnu/cloudcompare"
BIN="$APP_ROOT/bin/CloudCompare"

if [[ ! -x "$BIN" ]]; then
  echo "CloudCompare binary not found at $BIN"
  echo "Download/extract step may not have been completed yet."
  exit 1
fi

export LD_LIBRARY_PATH="$LIB_DIR:${LD_LIBRARY_PATH:-}"

exec "$BIN" "$@"
