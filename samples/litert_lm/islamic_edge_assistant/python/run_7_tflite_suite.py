#!/usr/bin/env python3
# Copyright 2026 Ridlo Abelian. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Quickstart smoke runner for all 7 Islamic LiteRT (.tflite) models on litert-community."""

from __future__ import annotations

import time
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from huggingface_hub import hf_hub_download

MODELS = [
    ("litert-community/ghadhul-bashar-vision-litert", "gb_head_modesty_v1_dyn_int8.tflite"),
    ("litert-community/quran-recitation-align-litert", "quran_recitation_align_v1_10s_dyn_int8.tflite"),
    ("litert-community/turath-fiqh-embed-litert", "turath_fiqh_embed_v1_seq256_dyn_int8.tflite"),
    ("litert-community/dalil-span-ner-litert", "dalil_span_ner_v1_seq256_dyn_int8.tflite"),
    ("litert-community/turath-dalil-reranker-nli-litert", "turath_dalil_reranker_v1_seq256_dyn_int8.tflite"),
    ("litert-community/ziswaf-classifier-v2-litert", "ziswaf_classifier_v2_seq160_dyn_int8.tflite"),
    ("litert-community/saif-sharia-guard-litert", "saif_sharia_guard_v1_seq192_dyn_int8.tflite"),
]


def main() -> None:
    for repo_id, filename in MODELS:
        path = hf_hub_download(repo_id, filename)
        interp = Interpreter(model_path=path)
        interp.allocate_tensors()
        for d in interp.get_input_details():
            shape = [max(1, int(s)) for s in d["shape"]]
            interp.set_tensor(d["index"], np.zeros(shape, dtype=d["dtype"]))
        t0 = time.perf_counter()
        interp.invoke()
        ms = (time.perf_counter() - t0) * 1000.0
        outs = [interp.get_tensor(d["index"]).shape for d in interp.get_output_details()]
        print(f"[OK] {repo_id} ({filename}) -> {ms:.2f} ms | outputs={outs}")


if __name__ == "__main__":
    main()
