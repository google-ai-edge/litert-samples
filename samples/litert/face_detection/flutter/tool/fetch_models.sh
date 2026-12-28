#!/bin/sh
# Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Fetches the official MediaPipe face_landmarker.task bundle into
# assets/models/ and checks its size and SHA-256 against tool/models.lock.
# The app reads face_detector.tflite (BlazeFace short range) out of the
# bundle at startup.
# Run once per checkout before flutter run/build.
#
#   sh tool/fetch_models.sh          download if missing, then verify
#   sh tool/fetch_models.sh --check  verify only (no network)
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOCK="$ROOT/tool/models.lock"
OUT_DIR="$ROOT/assets/models"
MODE="fetch"

case "${1:-}" in
  "") ;;
  --check) MODE="check" ;;
  -h|--help)
    sed -n '16,23p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  *)
    echo "error: unknown argument: $1" >&2
    exit 2
    ;;
esac

if command -v sha256sum >/dev/null 2>&1; then
  sha256_of() { sha256sum "$1" | awk '{print $1}'; }
elif command -v shasum >/dev/null 2>&1; then
  sha256_of() { shasum -a 256 "$1" | awk '{print $1}'; }
else
  echo "error: neither sha256sum nor shasum found" >&2
  exit 1
fi

size_of() { wc -c <"$1" | tr -d ' '; }

verify_file() {
  file="$1"
  want_size="$2"
  want_sha="$3"
  [ -f "$file" ] || return 1
  [ "$(size_of "$file")" = "$want_size" ] || return 1
  [ "$(sha256_of "$file")" = "$want_sha" ] || return 1
}

mkdir -p "$OUT_DIR"

# Carriage returns are stripped from the lock, so a CRLF checkout (Git for
# Windows with core.autocrlf=true) still compares clean values.
while read -r name url size sha; do
  case "$name" in
    ""|\#*) continue ;;
  esac
  dest="$OUT_DIR/$name"
  if ! verify_file "$dest" "$size" "$sha"; then
    if [ "$MODE" = "check" ]; then
      echo "error: $dest is missing or failed verification" >&2
      exit 1
    fi
    tmp="$dest.part"
    echo "downloading: $url"
    if ! curl -fsSL -o "$tmp" "$url"; then
      rm -f "$tmp"
      echo "error: download failed: $url" >&2
      exit 1
    fi
    if ! verify_file "$tmp" "$size" "$sha"; then
      rm -f "$tmp"
      echo "error: $name failed size/SHA-256 verification" >&2
      exit 1
    fi
    mv "$tmp" "$dest"
  fi
  echo "ok: $name ($size bytes)"
done <<EOF
$(tr -d '\r' <"$LOCK")
EOF
