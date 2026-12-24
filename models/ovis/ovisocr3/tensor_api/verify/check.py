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

"""Check the C++ dump and exact stdout against one reference directory."""

import argparse
from pathlib import Path

import numpy as np


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) *
                              np.linalg.norm(b, axis=-1))


def check(ref, dump, fp32=None, resized=False):
    passed = True
    for name in ("pixel_values", "position_add", "block0", "vision", "logits"):
        expected = np.load(ref / (name + ".npy"))
        actual = np.fromfile(dump / (name + ".f32"), "<f4").reshape(expected.shape)
        error = np.max(np.abs(expected - actual))
        print(f"{name} {expected.shape} max_abs={error:.10g}", end="")
        if name == "pixel_values":
            passed &= error <= 1e-5
        else:
            sim = cosine(expected, actual)
            print(f" min_cos={sim.min():.15f}", end="")
            if name in ("vision", "logits"):
                passed &= np.all(sim >= 0.999)
            if name == "vision":
                print(f" rows_below_0.999={np.count_nonzero(~(sim >= 0.999))}", end="")
                rows = [np.arange(len(sim)), sim]
                header = "row\tcosine_vs_reference"
                formats = ["%d", "%.17g"]
                if fp32:
                    baseline = np.fromfile(fp32 / "vision.f32", "<u4").reshape(actual.shape)
                    identical = (baseline == actual.view("<u4")).all(axis=1)
                    print(f" identical_to_fp32={identical.sum()}/{len(sim)}", end="")
                    rows.append(identical)
                    header += "\tbitwise_equal_to_fp32"
                    formats.append("%d")
                np.savetxt(dump / "vision_rows.tsv", np.column_stack(rows),
                           fmt=formats, delimiter="\t", header=header, comments="")
            if name == "logits":
                print(f" argmax_ref={expected.argmax()} argmax_cpp={actual.argmax()}", end="")
                passed &= actual.argmax() == expected.argmax()
        print()
    ids = np.fromfile(dump / "input_ids.i32", "<i4")
    same_ids = np.array_equal(ids, np.load(ref / "input_ids.npy").ravel())
    text = (dump / "text.txt").read_bytes()
    same_text = text == (ref / "text.txt").read_bytes()
    print(f"input_ids_equal={same_ids} exact_text={same_text} bytes={len(text)}")
    generated = np.fromfile(dump / "generated_ids.i32", "<i4")
    ref_ids = np.load(ref / "generated.npy").ravel()
    print(f"generated_ids_equal={np.array_equal(generated, ref_ids)}")
    print("generated", generated.tolist())
    print("reference", repr((ref / "text.txt").read_text()))
    print("sample", repr(text.decode()))
    if resized:
        print("Resized image diagnostics only")
        return
    if fp32:
        baseline = (fp32 / "text.txt").read_bytes()
        print("fp32", repr(baseline.decode()))
        print(f"exact_text_vs_fp32={baseline == text}")
        if not same_text:
            raise SystemExit("FAIL INT8 text")
        print("PASS INT8 text")
        return
    if not (passed and same_ids and same_text):
        raise SystemExit("FAIL")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dump", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--int8", type=Path, metavar="FP32_DUMP",
                      help="Check INT8 text and compare vision to this FP32 dump")
    mode.add_argument("--resized", action="store_true", help="Report resize diagnostics")
    args = parser.parse_args()
    check(args.reference, args.dump, args.int8, args.resized)
