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

# Fetches selfie_multiclass.tflite into assets/models/ and checks size and
# SHA-256 against tool/models.lock. Run once per checkout before flutter run/build.
#
#   sh tool/fetch_models.sh          download if missing/changed, then verify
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
    sed -n '16,20p' "$0" | sed 's/^# \{0,1\}//'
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

# Remove a partial download if curl or the checks below fail.
tmp=""
cleanup() {
  if [ -n "$tmp" ]; then
    rm -f "$tmp"
  fi
}
trap cleanup EXIT

# Strip carriage returns so a CRLF checkout of models.lock (Git for Windows
# with core.autocrlf) still matches the expected size and SHA-256.
LOCK_CONTENTS=$(tr -d '\r' <"$LOCK")

while read -r name repo rev remote_path size sha; do
  case "$name" in
    ""|\#*) continue ;;
  esac
  dest="$OUT_DIR/$name"
  if verify_file "$dest" "$size" "$sha"; then
    echo "ok: $name ($size bytes)"
    continue
  fi
  if [ "$MODE" = "check" ]; then
    echo "error: $dest is missing or failed verification" >&2
    exit 1
  fi
  url="https://huggingface.co/$repo/resolve/$rev/$remote_path"
  tmp="$dest.part"
  echo "downloading: $url"
  curl -fsSL -o "$tmp" "$url"
  if ! verify_file "$tmp" "$size" "$sha"; then
    echo "error: $name failed size/SHA-256 verification" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
  tmp=""
  echo "ok: $name ($size bytes)"
done <<EOF
$LOCK_CONTENTS
EOF
