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

# Fetches efficientnet_lite0.tflite into assets/models/, checks size and SHA-256
# against tool/models.lock, and extracts the embedded ImageNet label list to
# assets/models/labels.txt. Run once per checkout before flutter run/build.
#
#   sh tool/fetch_models.sh          download/extract if missing, then verify
#   sh tool/fetch_models.sh --check  verify only (no network)
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOCK="$ROOT/tool/models.lock"
OUT_DIR="$ROOT/assets/models"
LABELS_OUT="$OUT_DIR/labels.txt"
MODE="fetch"

case "${1:-}" in
  "") ;;
  --check) MODE="check" ;;
  -h|--help)
    sed -n '16,21p' "$0" | sed 's/^# \{0,1\}//'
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

# labels_ok SHA: labels.txt exists, is not empty and, when the lock lists a
# checksum, matches it.
labels_ok() {
  [ -s "$LABELS_OUT" ] || return 1
  [ -z "$1" ] || [ "$(sha256_of "$LABELS_OUT")" = "$1" ] || return 1
}

extract_labels() {
  model="$1"
  entry="$2"
  out="$3"
  if command -v unzip >/dev/null 2>&1; then
    unzip -p "$model" "$entry" >"$out"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c "import sys, zipfile; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[3],'wb').write(z.read(sys.argv[2]))" "$model" "$entry" "$out"
  elif command -v python >/dev/null 2>&1; then
    python -c "import sys, zipfile; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[3],'wb').write(z.read(sys.argv[2]))" "$model" "$entry" "$out"
  else
    echo "error: need unzip or python3 to extract $entry from $model" >&2
    return 1
  fi
}

mkdir -p "$OUT_DIR"

# Carriage returns are stripped from the lock, so a CRLF checkout (Git for
# Windows with core.autocrlf=true) still compares clean values.
while read -r name url size sha labels_entry labels_sha; do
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

  if [ -n "${labels_entry:-}" ]; then
    if ! labels_ok "$labels_sha"; then
      if [ "$MODE" = "check" ]; then
        echo "error: $LABELS_OUT is missing or failed verification" >&2
        exit 1
      fi
      tmp="$LABELS_OUT.part"
      if ! extract_labels "$dest" "$labels_entry" "$tmp"; then
        rm -f "$tmp"
        echo "error: could not extract $labels_entry from $name" >&2
        exit 1
      fi
      mv "$tmp" "$LABELS_OUT"
      if ! labels_ok "$labels_sha"; then
        echo "error: extracted labels.txt failed SHA-256 verification" >&2
        exit 1
      fi
    fi
    count=$(wc -l <"$LABELS_OUT" | tr -d ' ')
    echo "ok: labels.txt ($count labels)"
  fi
done <<EOF
$(tr -d '\r' <"$LOCK")
EOF
