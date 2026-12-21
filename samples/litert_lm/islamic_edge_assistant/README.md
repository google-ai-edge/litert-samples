# Islamic Mobile Edge AI Samples for Google LiteRT & LiteRT-LM

100% offline, privacy-preserving Islamic Mobile Edge AI reference implementations combining **7 verified `.tflite` models** hosted on [`litert-community`](https://huggingface.co/litert-community) with an **on-device Neuro-Symbolic LiteRT-LM assistant** (`Qwen3-0.6B.litertlm` / `gemma-4-E2B-it.litertlm` + deterministic Faraid, Zakat Mal, and 114-surah Hafs Qur'an verification tools).

- **Unified Hugging Face Collection:** [Islamic Mobile Edge AI on Google LiteRT](https://huggingface.co/collections/ridloabelian/islamic-mobile-edge-ai-on-google-litert-6b286f9eac074a08e11fdbfb)
- **License:** Apache License 2.0 (code); Apache-2.0 / MIT (all 7 `.tflite` models)
- **Runtimes:** Google LiteRT (`ai-edge-litert>=2.5.0`, `com.google.ai.edge.litert:litert:2.4.1`) + Google LiteRT-LM (`litert-lm-api==0.21.0`, `com.google.ai.edge.litertlm:litertlm-android:0.21.0`)

## What This Sample Demonstrates

- **Zero-cloud privacy:** Camera frames (`ghadhul-bashar-vision-litert`), Qur'an tahfizh audio (`quran-recitation-align-litert`), and Sharia/ZISWAF text never leave the device.
- **Neuro-Symbolic tool calling on LiteRT-LM:** Offloads exact rational Faraid arithmetic, 85g gold nisab Zakat Mal checks, and 114-surah / 6,236-ayah Hafs citation bounds (`TakhrijGuard`) to deterministic Python and Kotlin tools, preventing LLM arithmetic and citation hallucinations.
- **Hardened against small-model tool-call quirks:** Includes defensive coercion for stringified JSON arguments (`"1"`, `"true"`) observed live on `Qwen3-0.6B.litertlm` with `litert-lm-api==0.21.0`, plus Gemma 4 `<|"|>` quote-token stripping (LiteRT-LM Issue #2172).

## The Models

All 7 `.tflite` models are live under `litert-community` (converted via `litert-torch` + `ai-edge-quantizer`, verified with `litert_parity.json` and `checksums.sha256`; no weights are committed to Git):

| Role | Hugging Face Repo | Dynamic INT8 File | Size | CPU Latency | Cosine vs PyTorch FP32 | License |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Vision gaze-protection & modesty | [`litert-community/ghadhul-bashar-vision-litert`](https://huggingface.co/litert-community/ghadhul-bashar-vision-litert) | `gb_head_modesty_v1_dyn_int8.tflite` | `2.95 MB` | `17.51 ms` | `0.9998` | Apache-2.0 |
| Qur'an CTC forced aligner (10s) | [`litert-community/quran-recitation-align-litert`](https://huggingface.co/litert-community/quran-recitation-align-litert) | `quran_recitation_align_v1_10s_dyn_int8.tflite` | `20.45 MB` | `299.37 ms` | `0.9998` | Apache-2.0 |
| Trilingual Fiqh/Qur'an embedder | [`litert-community/turath-fiqh-embed-litert`](https://huggingface.co/litert-community/turath-fiqh-embed-litert) | `turath_fiqh_embed_v1_seq256_dyn_int8.tflite` | `116.65 MB` | `154.61 ms` | `0.9985` | MIT |
| 11-label Dalil span NER | [`litert-community/dalil-span-ner-litert`](https://huggingface.co/litert-community/dalil-span-ner-litert) | `dalil_span_ner_v1_seq256_dyn_int8.tflite` | `116.65 MB` | `147.34 ms` | `0.9999` | MIT |
| Stage-2 Turath reranker & NLI | [`litert-community/turath-dalil-reranker-nli-litert`](https://huggingface.co/litert-community/turath-dalil-reranker-nli-litert) | `turath_dalil_reranker_v1_seq256_dyn_int8.tflite` | `116.23 MB` | `168.39 ms` | `0.9999` | Apache-2.0 |
| ZISWAF PSAK 412/409 classifier | [`litert-community/ziswaf-classifier-v2-litert`](https://huggingface.co/litert-community/ziswaf-classifier-v2-litert) | `ziswaf_classifier_v2_seq160_dyn_int8.tflite` | `116.38 MB` | `96.24 ms` | `0.9998` | MIT |
| SAIF Sharia compliance guard | [`litert-community/saif-sharia-guard-litert`](https://huggingface.co/litert-community/saif-sharia-guard-litert) | `saif_sharia_guard_v1_seq192_dyn_int8.tflite` | `116.46 MB` | `220.46 ms` | `0.9998` | MIT |
| On-device LLM (Tool Calling) | [`litert-community/Qwen3-0.6B`](https://huggingface.co/litert-community/Qwen3-0.6B) | `Qwen3-0.6B.litertlm` | `614 MB` | CPU / GPU | Official | Apache-2.0 |

## Architecture

```text
User Input (Camera / 10s Audio / Text)
   ├── Vision / Audio / Encoders ──> LiteRT CompiledModel (.tflite, 2.95–116 MB INT8)
   └── Natural Language Query    ──> LiteRT-LM Engine (Qwen3-0.6B / Gemma 4 .litertlm)
                                        └── Automatic Tool Calling (@Tool / tool_from_function)
                                               ├── solve_faraid_inheritance (exact Fractions)
                                               ├── compute_zakat_mal (85g gold nisab)
                                               └── verify_quran_citation (114-surah Hafs)
```

## Quickstart (Python)

```bash
pip install -U "ai-edge-litert>=2.5.0" "litert-lm-api==0.21.0" huggingface_hub numpy

# 1. Verify deterministic Islamic solvers (6/6 unit tests)
python3 -m unittest python/test_solvers.py -v

# 2. Smoke-test all 7 .tflite models on CPU
python3 python/run_7_tflite_suite.py

# 3. Run offline Neuro-Symbolic tool calling with Qwen3-0.6B.litertlm
python3 -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("litert-community/Qwen3-0.6B", "Qwen3-0.6B.litertlm"))'
python3 python/islamic_neurosymbolic_litert_lm.py \
  --model /path/to/Qwen3-0.6B.litertlm \
  --prompt "Hitung zakat mal untuk harta Rp 200.000.000 yang sudah haul 1 tahun."
```

## Quickstart (Android Kotlin)

See `android/app/build.gradle.kts`, `android/app/src/main/assets/models.json`, `IslamicLiteRtRunner.kt` (`com.google.ai.edge.litert:litert:2.4.1`), and `IslamicToolSet.kt` (`com.google.ai.edge.litertlm:litertlm-android:0.21.0`, `minSdk = 24`, `arm64-v8a`). Structured to match `google-ai-edge/litert-samples` conventions under `samples/litert_lm/`.
