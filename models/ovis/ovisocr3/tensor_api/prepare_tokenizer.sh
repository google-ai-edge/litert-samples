#!/usr/bin/env bash
# Copyright 2026 Google LLC.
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

# The standalone LiteRT WORKSPACE does not declare @tokenizers_cpp.
# Build the Hugging Face target from the same release as litert-samples.
set -eu
dest=${1:?Supply an output directory outside both source trees}
mkdir -p "$dest"
cd "$dest"
if [[ -n ${TOKENIZERS_ARCHIVE:-} ]]; then
    cp "$TOKENIZERS_ARCHIVE" source.tar.gz
else
    curl -fLsS https://github.com/mlc-ai/tokenizers-cpp/archive/refs/tags/v0.1.1.tar.gz -o source.tar.gz
fi
python3 - <<'PY'
import hashlib
from pathlib import Path
import tarfile

archive = Path("source.tar.gz")
if hashlib.sha256(archive.read_bytes()).hexdigest() != (
        "3e0b9ec325a326b0a2cef5cf164ee94a74ac372c5881ae5af634036db0441823"):
    raise SystemExit("Incorrect tokenizers-cpp archive digest")
with tarfile.open(archive) as source:
    source.extractall(filter="data")
manifest = Path("tokenizers-cpp-0.1.1/rust/Cargo.toml")
manifest.write_text(manifest.read_text().replace('version = "0.21.0"',
                                                 'version = "=0.21.0"'))
# Return a null handle for invalid UTF-8, JSON or tokenizer data. Keep
# Rust errors inside the C boundary even when deserialization panics.
lib = manifest.parent / "src/lib.rs"
code = lib.read_text()
start = code.index("    unsafe {", code.index('fn tokenizers_new_from_str('))
end = code.index("\n}", start)
code = code[:start] + """
    let bytes = unsafe { std::slice::from_raw_parts(input_cstr, len) };
    std::panic::catch_unwind(|| {
        let json = std::str::from_utf8(bytes).ok()?;
        let tokenizer = Tokenizer::from_str(json).ok()?;
        Some(Box::into_raw(Box::new(TokenizerWrapper {
            tokenizer,
            decode_str: String::new(),
            id_to_token_result: String::new(),
        })))
    }).ok().flatten().unwrap_or(std::ptr::null_mut())""" + code[end:]
start = code.index("        let input_data =", code.index('fn tokenizers_encode('))
end = code.index("        let len = encoded.len();", start)
lib.write_text(code[:start] + """
        let data = std::slice::from_raw_parts(input_cstr, len);
        let tokens = std::panic::catch_unwind(|| {
            let text = std::str::from_utf8(data).ok()?;
            let value = (*handle).tokenizer.encode(text, add_special_tokens != 0).ok()?;
            Some(value.get_ids().to_vec())
        });
        let Ok(Some(encoded)) = tokens else {
            *out_result = TokenizerEncodeResult { token_ids: std::ptr::null_mut(), len: 0 };
            return;
        };
""" + code[end:])

PY
cp -R tokenizers-cpp-0.1.1/{src,include} .
echo 'workspace(name="tokenizers_cpp")' >WORKSPACE
cat >BUILD <<'END'
cc_library(
    name = "huggingface_tokenizer",
    srcs = ["src/huggingface_tokenizer.cc", "libtokenizers_c.a"],
    hdrs = glob(["include/*.h"]),
    includes = ["include"],
    defines = ["OVIS_CHECKED_TOKENIZER"],
    visibility = ["//visibility:public"],
)
END
manifest=tokenizers-cpp-0.1.1/rust/Cargo.toml
export CARGO_TARGET_DIR="$PWD/target"
# Newer Rust releases turn lints in the pinned crate into errors; keep them warnings.
export RUSTFLAGS="${RUSTFLAGS:-} --cap-lints=warn"
if [[ ${2:-host} == android ]]; then
    case "$(uname -s)" in
        Darwin) host=darwin-x86_64 ;;
        Linux) host=linux-x86_64 ;;
        *) echo "Use a macOS or Linux NDK host" >&2; exit 1 ;;
    esac
    bin="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin"
    export CC_aarch64_linux_android="$bin/aarch64-linux-android26-clang"
    export AR_aarch64_linux_android="$bin/llvm-ar"
    cargo build --manifest-path "$manifest" --release --target aarch64-linux-android
    cp target/aarch64-linux-android/release/libtokenizers_c.a .
else
    cargo build --manifest-path "$manifest" --release
    cp target/release/libtokenizers_c.a .
fi
