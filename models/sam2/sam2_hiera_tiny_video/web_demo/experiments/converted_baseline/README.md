# Converted-model baseline (EI 2027 comparison)

Same model, same size, same browser, same runtime: SAM 2.1 Hiera-Tiny at 384 px,
converted with litert-torch and run on LiteRT.js WebGPU, versus the authored
Tensor API pipeline.

## Convert (any Linux or macOS machine)

```bash
python3.12 -m venv ~/sam2conv_venv
~/sam2conv_venv/bin/pip install torch litert-torch ai-edge-litert ai-edge-quantizer "transformers>=5.13"
~/sam2conv_venv/bin/pip install "jax==0.10.2" "jaxlib==0.10.2"   # see "Conversion findings"
SAM2C_SIZE=384 SAM2C_MODE=clean SAM2C_OUT=../../app/public/models/converted/clean_384 ~/sam2conv_venv/bin/python export_converted.py
SAM2C_SIZE=384 SAM2C_MODE=raw   SAM2C_OUT=../../app/public/models/converted/raw_384   ~/sam2conv_venv/bin/python export_converted.py
SAM2C_SIZE=384 SAM2C_MODE=clean SAM2C_IO=structured SAM2C_OUT=../../app/public/models/converted/clean_structured_384 ~/sam2conv_venv/bin/python export_converted.py
```

- `SAM2C_IO=flat` (default) keeps the recipe's flat 1-D I/O; `SAM2C_IO=structured`
  gives every graph rank-4 inputs/outputs so encoder features stay on the GPU and no
  tensor trips the WebGPU dispatch limit (see findings).

- `clean`: the published recipe (litert-samples `converted/export_video.py`), with its
  PyTorch rewrites that make the graphs GPU-clean (baked position embedding, <=4-D
  windows, rank-4 memory attention, zero-stuffed ConvTranspose).
- `raw`: the stock `transformers` modules, converted as-is.

## Benchmark (Mac, Chrome WebGPU)

```bash
cd ../../app
npm run e2e:converted                                       # clean recipe, 7 objects
npm run e2e:converted -- --dir=models/converted/raw_384     # stock modules
npm run e2e:converted -- --dir=models/converted/clean_structured_384   # recipe + rank-4 I/O
```

`gpu_resident` = model compute only (inputs pre-staged on the GPU, one sync per frame;
a lower bound). `host_loop` = the pipeline the recipe deploys: canvas pre-processing +
getImageData, per-object readback, host mask selection and upsampling, flat-buffer
assembly and upload.

## Conversion findings (litert-torch 0.10.0, transformers 5.26.0, torch 2.12.1)

- With the default (latest) JAX 0.12.1, 3 of 4 graphs fail to convert:
  `failed to legalize 'vhlo.fma_v1'` (exact GELU) when serializing to StableHLO
  plugin 1.19.0. Pinning `jax==0.10.2` fixes it.
- `clean` (384 px): every graph converts, `GPU_BAD=NONE`, no >4-D tensors, CPU fp32
  parity corr 1.0 (encode 793 ops / 58.5 MB fp16, memcond2 468 / 13.9 MB,
  decode 405 / 10.3 MB, memorize 136 / 2.9 MB).
- `raw` (384 px): converts and matches PyTorch on CPU (corr 1.0), but is not
  GPU-clean: encode `GATHER_ND` x16 + `BROADCAST_TO` x9 and 95 tensors >4-D;
  memcond2 `BROADCAST_TO` x4 and 84 tensors >4-D; decode `TRANSPOSE_CONV` x2.
- `clean` + `structured` (384 px): every graph converts, `GPU_BAD=NONE`, no >4-D
  tensors, CPU parity corr 1.0 (encode 788 ops, memcond2 458, decode 390, memorize 130).

## Runtime findings (LiteRT.js 2.x WebGPU, Chrome, Apple M4 Pro)

- `raw`: encode and memcond2 compile with `isFullyAccelerated=false`; the CPU
  fallback path fails at run time (`ReferenceError: Asyncify is not defined`), so the
  stock conversion does not run in the browser at all.
- `clean` (flat I/O): all four graphs `isFullyAccelerated=true`, but running produces
  WebGPU validation errors on every frame - `Dispatch workgroup count X (73728)
  exceeds max compute workgroups per dimension (65535)` - because 1-D tensors of
  ~590k elements are dispatched along one axis. Passing the converter's GPU op-check
  does not mean the graph is valid on a given GPU API; its timings are invalid.
- `clean` + `structured`: all four graphs `isFullyAccelerated=true`, 0 WebGPU errors.

## Results (Chrome WebGPU, Apple M4 Pro, 384 px, fp16, nmm=2, same session)

| Pipeline | Objects | Median | p95 | fps |
|---|---|---|---|---|
| Converted (recipe + rank-4 I/O), host loop | 7 | 85.2 ms | 86.7 ms | 11.7 |
| Converted, model compute only (lower bound) | 7 | 69.1 ms | 69.7 ms | 14.5 |
| Converted, host loop | 1 | 25.2 ms | 25.7 ms | 39.7 |
| Converted, model compute only | 1 | 22.2 ms | 22.5 ms | 45.0 |
| Authored Tensor API, LiteRT.js (`bench_7obj --model=sam2_chain_384_b7.tflite --fast_comp=1`) | 7 | 43.1 ms | 43.9 ms | 23.2 |
| Authored Tensor API, direct ML Drift WebGPU (`bench_7obj --backend=mldrift --wgsl_comp=1 --tgemm=1`) | 7 | 28.8 ms | 29.6 ms | 34.7 |

- The converted pipeline is per object (one memcond/decode/memorize call each) because
  the memory bank, object pointers, mask selection and upsampling live in host code;
  cost grows ~7.8 ms per extra object (22.2 -> 69.1 ms GPU-only). The authored chain
  batches all objects in one `trackb7` signature and keeps the bank in GPU buffers.
- `host_loop` stage medians are wall-clock between sync points: LiteRT.js `run()`
  queues GPU work, so encode + memcond GPU time is charged to the first readback
  (the "decode" stage). Use the totals, not the per-stage split.

## Re-run with real objects (Dec 14, same session, corrected `bench_7obj.mjs` points)

The earlier 7-object points hit only 3 real objects (main player, ball, far blue player); the rest were
background. Points 0-4 now are the clip's 5 real objects (4 players + ball); 5-7 are labeled background regions.

| Pipeline | 5 objects (4 players + ball) | 7 prompts (5 objects + 2 regions) |
|---|---|---|
| Converted, host loop | 64.6 ms · 15.5 fps | 85.0 ms · 11.8 fps |
| Converted, model compute only | 54.0 ms · 18.5 fps | 69.8 ms · 14.3 fps |
| Authored → LiteRT.js (`sam2_chain_384_b7.tflite`, 7-wide batch only) | 42.4 ms · 23.6 fps | 42.4 ms · 23.6 fps |
| Authored → direct ML Drift (`--batches=2,3,4,5,6,7 --tgemm=1`) | 23.7 ms · 42.2 fps | 28.5 ms · 35.1 fps |

All runs: 0 WebGPU errors; obj0 IoU 0.95 at frame 191.

### Every object (Dec 14): 5 players + ball

A 6th object (orange player) enters at ~frame 8; `bench_7obj.mjs` now prompts it on frame 12 (`--objects=6`).

| Pipeline | 6 objects (5 players + ball) |
|---|---|
| Converted, host loop | 72.9 ms · 13.7 fps |
| Converted, model compute only | 61.3 ms · 16.3 fps |
| Authored → LiteRT.js (7-wide batch only) | 42.0 ms · 23.8 fps |
| Authored → direct ML Drift | 26.1 ms · 38.3 fps |

## Batched conversions (Dec 30)

`export_converted_{sam2,edgetam}_batched.py` rewrite the tracking step in PyTorch so that one call
handles all six objects, with mask selection, upsampling, the memory encoder and the pointer bank
inside the graph (`batched_common.py`). Memory and pointers stay on the GPU between frames.

```bash
SAM2C_SIZE=384 SAM2C_BATCH=6 SAM2C_CLIP=../../app/public/assets/football_ai_studio.mp4 \
SAM2C_ENCODER=../../app/public/models/converted/clean_structured_384/sam2c_encode.tflite \
SAM2C_OUT=../../app/public/models/converted/sam2_batched_384 ~/sam2conv_venv/bin/python export_converted_sam2_batched.py
cd ../../app
npm run e2e:sam2      # needs sam2_chain_384_b6.tflite (sam2_chain_main --track_batches=6 --track_nmms=2)
npm run e2e:edgetam   # downloads the public MediaPipe EdgeTAM bundle
```

Median of three rounds in one session per model, Chrome WebGPU on an M4 Pro, 6 objects, nmm=2, fp16:

| Pipeline | SAM 2.1 Tiny, 384 px | EdgeTAM, 512 px |
|---|---|---|
| Converted, one object per call | 74.6 ms · 13.4 fps | 94.5 ms · 10.6 fps |
| MediaPipe public bundle, one object per call | - | 67.6 ms · 14.8 fps |
| **Converted, all six per call** | **50.6 ms · 19.8 fps** | **45.6 ms · 21.9 fps** |
| Converted, all six, model compute only | 48.9 ms · 20.4 fps | 43.2 ms · 23.1 fps |
| Authored -> LiteRT.js (six-slot SAM 2 model) | 38.6 ms · 25.9 fps | 33.0 ms · 30.3 fps |
| Authored -> direct ML Drift | 26.2 ms · 38.2 fps | 21.5 ms · 46.5 fps |

- Masks, batched vs. one object at a time in PyTorch (6 objects, 39 frames): mean IoU 0.9996 (SAM 2)
  and 0.999 (EdgeTAM).
- litert-torch cannot lower `nn.Linear` on `[1,B,1,C]` (`tfl.batch_matmul` rank error); the
  single-token heads run on `[1,1,B,C]` instead.
- The delegate stores matmul keys in a texture of `B*heads*tokens/4` rows, so attention over more
  than 8192 rows is split. The SAM 2 image encoder still needs 13824 rows: it runs on Apple GPUs
  (limit 16384) but not where the limit is 8192.
- The bundle runs on LiteRT.js here, not in MediaPipe's own runtime, and updates memory every frame.
