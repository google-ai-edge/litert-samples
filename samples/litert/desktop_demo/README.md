# Gemma 4 12B and 26B on the CPU, GPU and NPU of a desktop

A Flutter desktop app in four acts about desktop-grade on-device language models, Gemma 4 12B and 26B A4B, on a
computer's CPU, GPU and NPU. It runs on macOS on Apple silicon (the CPU and the GPU, through Metal, and on macOS 27
the Neural Engine, through Apple Core AI), on Windows x64 (the CPU and the GPU, through DirectX 12, and the NPU of an
Intel Core Ultra Series 3 laptop, Panther Lake, where each act shows one side of the NPU) and on Linux x64 and arm64
(the CPU and the GPU, through Vulkan). On Windows x64 and Linux x64 an NVIDIA RTX GPU can take the NPU's lane too,
through NVIDIA TensorRT for RTX (off by default, [below](#nvidia-rtx)). Everything runs on the machine; once the
model files are there, the app needs no network.

- **Act 1 — Inference.** The same prompt to Gemma 4 12B on the CPU, the GPU and the NPU, one lane each: decode
  speed in numbers the back of the room can read, time to first token, the answer streaming in, and what the CPU,
  GPU and NPU were doing meanwhile (load or watts). The runs are measured one at a time, then **replayed as a
  race**, side by side at their real speed. On Panther Lake the NPU decodes the 12B about as fast as the GPU,
  answers first, and leaves the GPU free. All three engines stay loaded
  in one process, so switching is instant.
- **Act 2 — Long context.** A 45-minute meeting transcript (about 7,000 tokens) goes into the 12B's context on the
  NPU once, before anyone asks anything; every question then reuses the warm context and answers with the
  timestamp and the quoted line, which the transcript viewer jumps to. Gemma 4 E2B, the mobile model, gets the
  same transcript in its 4K window and fails with the runtime's own "too long" error.
- **Act 3 — Parallel work, the NPU's own argument.** Dash runs an endless generated landscape on the GPU — terrain,
  forests, rivers, a day that turns to night — while the 12B commentates the run live, as subtitles. The scene
  calibrates itself to the edge of the frame budget, and two meters show the cost: FRAME BUDGET (how much of a frame
  the scene uses) and MODEL SPEED (how much of its own solo speed the model still gets). Put the commentator on the
  GPU and both drop; put it on the NPU and neither does. On a Mac laptop running on its battery, a third
  meter, BATTERY, shows the watts drawn from it and the hours left at that rate. With `ACT3_EYES_MODEL` set, Dash also
  [drives himself](#dash-drives-himself): EmbeddingGemma 2 looks at the screen on the NPU and presses the keys.
- **Act 4 — Meeting agent.** Gemma 4 26B A4B, on the NPU or the GPU, reads the transcript of any meeting (a plain
  text file) and does the follow-up with six tools (tasks, email, drafts for approval, meetings, documents,
  questions), through the plugin's native tool calling. The tools only record the call. Nothing about the meeting
  is in the app: the model first lists the follow-ups it finds, and that list is the checklist; then each action
  names the item it is for, and the item is ticked. The rules (no mail straight to an outside address, meetings
  only where everyone is free, every action on the list, nothing done twice) are checked against a workspace file:
  the people, the company's mail domain, the calendars and the shared documents.

| The race replay in Act 1 | The runner and its commentator in Act 3 |
|---|---|
| ![Act 1 on Panther Lake: Gemma 4 12B on the CPU, the GPU and the NPU, replayed as a race](docs/screenshots/act1-race.jpg) | ![Act 3 on Panther Lake with the 12B commentating on the GPU: the frame over its budget, the model at half its speed](docs/screenshots/act3-runner.jpg) |

Both screenshots are from the Panther Lake laptop. In the second the commentator runs on the GPU, next to the
scene, and both lose; on the NPU neither does (see [what it measured on Windows](windows/README.md)).

Most of the app was developed on a Mac. It is built on
[`flutter_edge_ai`](https://pub.dev/packages/flutter_edge_ai) and its LiteRT-LM engine
[`flutter_edge_ai_litertlm`](https://pub.dev/packages/flutter_edge_ai_litertlm), and on
[`flutter_scene`](https://pub.dev/packages/flutter_scene) for the 3D scene; all three are community packages, not
Google SDKs. Intel, Core Ultra and Gemma are trademarks of their owners.

## Models and processors

The app ships no model: you download the `.litertlm` files and point the app at them.

| Act | Model and source | Size | macOS (Apple silicon) | Windows x64 (the NPU: Intel Core Ultra Series 3, Panther Lake) | Linux x64, arm64 |
|---|---|---|---|---|---|
| 1, 2 and 3 | Gemma 4 12B, `gemma-4-12B-it.litertlm` from [litert-community/gemma-4-12B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-12B-it-litert-lm) (Gemma 4: Apache-2.0) | 6.9 GB | CPU, GPU (Metal) | CPU, GPU (DirectX 12) | CPU, GPU (Vulkan) |
| 1, 2 and 3, on the NPU | Gemma 4 12B compiled for the Panther Lake NPU, `gemma4-12B-it-Intel_PTL_NPU.litertlm` from the same repository (`NPU_MODEL_PATH`; 32K context) | 7.7 GB | — | NPU | — |
| 4, on the NPU | Gemma 4 26B A4B compiled for the Panther Lake NPU, `gemma4-26B-A4B-it-Intel_PTL_NPU.litertlm` from [litert-community/gemma-4-26B-A4B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm) (32K context, NPU only), listed in `ACT4_MODELS`. Any Gemma 4 model with native tool calling works there | 13.3 GB | — | NPU | — |
| 4, on the GPU | Gemma 4 26B A4B for the GPU, `gemma-4-26B-A4B-it-gpu.litertlm` from the same repository, on LiteRT-LM's GPU artisan engine (below) | 16.4 GB | GPU (Metal) | GPU (DirectX 12) | GPU (Vulkan) |
| 2, the short-window model | Gemma 4 E2B, the mobile model, with a 4K window (`ACT2_CONTRAST_MODEL_PATH`): `gemma-4-E2B-it_intel_PTL.litertlm` on the NPU, `gemma-4-E2B-it.litertlm` on a CPU or a GPU, from [litert-community/gemma-4-E2B-it-litert-lm](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) | 2.5–3.0 GB | GPU | NPU | CPU, GPU |
| 1, 2 and 3, on the Neural Engine | Gemma 4 E2B compiled for Apple Core AI, from the same repository: `gemma-4-E2B-it_coreai_4k.litertlm` (4K context; Acts 1 and 3, and Act 2's short-window model) and `gemma-4-E2B-it_coreai_4k_32k.litertlm` (up to 32K; Act 2) | 3.2 GB each | NPU (macOS 27) | — | — |

- **NPU** is Intel's NPU on Windows, through LiteRT-LM's Intel dispatch library and the OpenVINO runtime that
  `flutter_edge_ai_litertlm` bundles there, and the Apple Neural Engine on macOS 27, through LiteRT's Apple Core AI
  dispatch, which every Apple silicon build bundles. Core AI is experimental in `litertlm_dart`, and Gemma 4 E2B is
  the one model on Hugging Face compiled for it, so on a Mac the NPU lane runs E2B, and so do the other lanes for a
  race of one model. The app turns on multi-token prediction for a Core AI file that carries its drafter. Before
  macOS 27 the app offers no NPU lane. On Linux the NPU lane is an NVIDIA RTX GPU or nothing.
- **Windows on Arm and Intel Macs** are not supported: LiteRT-LM has no build for them.
- **The standard files are not NPU models.** The NPU refuses them, so the NPU row needs an NPU build
  (`NPU_MODEL_PATH`). An NPU build has a fixed context (32K for Intel's 12B and 26B) and runs only on the NPU.
  Without one there is no NPU lane.
- **The first load of a Core AI file specializes it for the Mac's chip**, which Core AI then caches: the first load
  takes up to minutes, later ones seconds ([macOS](macos/README.md)).
- **The 26B's GPU file runs on LiteRT-LM's GPU artisan engine**, which is not in LiteRT-LM's open source.
  `gpu_artisan: true` in `pubspec.yaml` makes `litertlm_dart`, the runtime under `flutter_edge_ai_litertlm`, bundle
  Google's prebuilt LiteRT-LM library from the LiteRT-LM release and load such files through it, on the GPU only.
- The app never moves a model to another processor on its own. A backend that fails to load is a failed row, not a
  silent fall back to the CPU.

### NVIDIA RTX

On Windows x64 and Linux x64, LiteRT-LM drives an NVIDIA RTX GPU as an NPU, through NVIDIA TensorRT for RTX. It
takes the standard file: point `NPU_MODEL_PATH` (and, for Acts 2 and 4, `ACT2_MODEL_PATH` with `ACT2_BACKEND` at
`npu`, or an `ACT4_MODELS` entry with `"backend": "npu"`) at `gemma-4-12B-it.litertlm`, and the lane labels say
RTX. It is off by default: it adds about 390 MB of libraries, LiteRT's NVIDIA dispatch from the LiteRT-LM release
and NVIDIA's TensorRT for RTX and CUDA runtimes, which the build downloads from NVIDIA's PyPI packages under NVIDIA's
licences, the [TensorRT for RTX SLA](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/reference/sla.html)
and the [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html). Turning it on accepts them. In `pubspec.yaml`, add
one line next to `gpu_artisan`:

```yaml
hooks:
  user_defines:
    litertlm_dart:
      gpu_artisan: true
      nvidia_npu: true   # NVIDIA RTX
```

- The GPU must be an RTX 30, 40 or 50, an L4 or an L40 (compute capability 8.6 to 8.9, or 12.x; not a T4, A100 or
  H100), with an NVIDIA driver for CUDA 12.9 or newer (575.57.08 on Linux, 576.57 on Windows).
- The first load compiles the model for the GPU, which takes minutes for the 12B. The compiled engines are kept in
  the app's support folder, and later loads reuse them.

## Requirements

| | |
|---|---|
| Flutter | 3.47.1 or newer, stable channel ([fvm](https://fvm.app) works). `flutter_scene` needs 3.47.0; Flutter GPU on Windows and Linux needs 3.47.1 |
| macOS | macOS 14 or newer on Apple silicon, Xcode, CocoaPods, and Rust ([rustup](https://rustup.rs)): `flutter_scene_rapier` has no prebuilt library for the x86_64 half of the universal app and builds it with `cargo`. On macOS 27 with Xcode 27.3, use Rust 1.100 or newer: older releases build proc-macro libraries that macOS refuses to load (`mis-aligned LINKEDIT string pool`). The build hook ignores `RUSTUP_TOOLCHAIN`; put that toolchain's `bin` first in `PATH` |
| Linux | x64 or arm64, Ubuntu 22.04 or newer, the packages below; for the GPU a Vulkan driver (NVIDIA's own for an NVIDIA GPU, `mesa-vulkan-drivers` for a Mesa GPU) |
| Windows | Windows 11, Visual Studio 2022 with "Desktop development with C++", Developer Mode on (Flutter plugins need symlinks), the Visual C++ Redistributable on machines that run the build |
| NPU | Intel Core Ultra Series 3 (Panther Lake) with the Intel NPU driver; or macOS 27 on Apple silicon (the Neural Engine); or an NVIDIA RTX GPU ([above](#nvidia-rtx)) |
| Memory | measured on a 64 GB Panther Lake laptop, with the 12B loaded on all three processors at once; Act 2's 12B also ran on a 24 GB Mac. Act 4's 26B on the GPU peaked at an 11.3 GB memory footprint on a 64 GB Mac mini (32K window) and at a 20.2 GB working set on Panther Lake (16K window). Loading an NPU build writes its weights to `%TEMP%` first (about 13 GB for the 26B) |
| Disk | the models (above), and the GPU caches LiteRT-LM writes on a model's first GPU load, up to the model's own size again (the 12B's are 6 GB). Core AI keeps about 1 GB or more per model in `~/Library/Caches/coreai-cache`, and each load writes about 900 MB to `$(getconf DARWIN_USER_TEMP_DIR)com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-*`, which the app removes when it closes the engine on quit (a crash or a kill leaves it: delete those folders with the app closed); RTX keeps its compiled engines in the app's support folder |
| Network | the first build downloads the LiteRT-LM native libraries and Google's prebuilt LiteRT-LM (GitHub releases, SHA-256 checked); with `nvidia_npu`, NVIDIA's runtimes from PyPI (`files.pythonhosted.org`) |
| Optional | `ffmpeg` on the PATH (or `FFMPEG=…`) for recording Act 3 to video; [LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) for watts on Windows |

## Set up

```sh
flutter pub get
cp config.json.example config.json     # then point the paths at your models
```

On Linux, install the build packages first:

```sh
sudo apt install clang cmake ninja-build pkg-config libgtk-3-dev liblzma-dev libstdc++-12-dev libvulkan1
```

The example is for a Panther Lake laptop. On a Mac or Linux, leave `NPU_MODEL_PATH` empty, set `ACT2_BACKEND` to
`gpu` with `ACT2_MODEL_PATH` at `gemma-4-12B-it.litertlm`, `ACT2_MAX_TOKENS` at 16384 and `ACT2_CONTRAST_MODEL_PATH`
at `gemma-4-E2B-it.litertlm`, and list the 26B's GPU file in `ACT4_MODELS` with `"backend": "gpu"`. On macOS 27, for
the Neural Engine, set `MODEL_PATH` to `gemma-4-E2B-it.litertlm` and `NPU_MODEL_PATH` to
`gemma-4-E2B-it_coreai_4k.litertlm`, and for Act 2 set `ACT2_BACKEND` to `npu` with `ACT2_MODEL_PATH` at
`gemma-4-E2B-it_coreai_4k_32k.litertlm`, `ACT2_MAX_TOKENS` at 32768 and `ACT2_CONTRAST_MODEL_PATH` at
`gemma-4-E2B-it_coreai_4k.litertlm`.

Download the models from the links above (no login needed), for example with the Hugging Face CLI:

```sh
hf download litert-community/gemma-4-12B-it-litert-lm gemma-4-12B-it.litertlm --local-dir ~/models
hf download litert-community/gemma-4-12B-it-litert-lm gemma4-12B-it-Intel_PTL_NPU.litertlm --local-dir ~/models
hf download litert-community/gemma-4-26B-A4B-it-litert-lm gemma4-26B-A4B-it-Intel_PTL_NPU.litertlm --local-dir ~/models   # Act 4
hf download litert-community/gemma-4-26B-A4B-it-litert-lm gemma-4-26B-A4B-it-gpu.litertlm --local-dir ~/models   # Act 4 on a GPU
hf download litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it_intel_PTL.litertlm --local-dir ~/models   # Act 2's mobile model
hf download litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm --local-dir ~/models   # the same, on a CPU or a GPU
hf download litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it_coreai_4k.litertlm gemma-4-E2B-it_coreai_4k_32k.litertlm --local-dir ~/models   # the Neural Engine
```

`config.json` is gitignored. Every setting has a default except `MODEL_PATH` (and, with Act 2 on the NPU,
`ACT2_MODEL_PATH`): without it the scene still runs, and every model row says what is missing. Act 2's
short-window model has to be set too, or the act refuses to compare the 12B with itself.

## Run

Use a profile build for anything you want to measure; debug frame and token numbers mean little.

```sh
flutter run -d macos   --profile --dart-define-from-file=config.json
flutter run -d windows --profile --dart-define-from-file=config.json
flutter run -d linux   --profile --dart-define-from-file=config.json
```

The home screen lists the four acts. `ACT=1` to `4` opens one directly.

The first GPU load of a model is slow: LiteRT-LM compiles its GPU programs and caches them, with the weights in GPU
layout, in the app's support folder (`%APPDATA%\com.google.ai.edge.examples\desktop_demo` on Windows). Later loads
take a second or two. The 26B's GPU file loads through Google's engine instead, in under a minute.

## Using the demos

- **Act 1:** **Run comparison** measures `BACKENDS` one after another, each on its own lane: decode speed, time to
  first token, how long the whole answer took, and bars for the CPU, GPU and NPU load during that answer (Windows,
  with the power sidecar; `auto / W / %` switches to watts). **Replay as a race** then plays the recorded answers
  together at their real speed and ranks them by finish. Measuring them at the same time would spoil both numbers:
  the iGPU and the NPU share memory bandwidth. **Details** has every number, runtime-reported and wall-clock.
- **Act 2:** wait for "Context is warm", then ask, e.g. "What cost centre code did finance assign, who said it,
  and at what timestamp?". Timestamps in the answer become chips that jump to the line; a timestamp that is not in
  the transcript stays grey. **Same source into 4096** feeds the same transcript to the mobile model's 4K window.
- **Act 4:** open a transcript with the folder button (or `ACT4_MEETING`; the bundled example is a product
  meeting at a made-up company, `assets/agent/example/`), pick a model, thinking on or off, and press **Run**. The
  left pane shows the thinking as it streams, then the actions as they arrive (the plugin hands a turn's calls over
  when the turn ends, so they land together; they are let in one after another). The right pane is the checklist:
  the follow-ups the model listed, ticked as actions name them, then the rules. *Follow-ups done* counts against
  the model's own list, so it measures follow-through, not whether the list is right: a list that misses
  something costs nothing. *Rules kept* stays open until the first action, because a model that does nothing
  keeps every rule. Thinking is capped at 2048 tokens a turn (`LiteRtLmEngine(thinkingTokenBudget:)`):
  uncapped, the 26B on the NPU thinks until the output limit and never calls a tool. Listing and acting are
  one request, not two: the model takes the two steps as separate turns anyway.

  The workspace is `ACT4_WORKSPACE`, else `<transcript name>.workspace.json` or `workspace.json` beside the
  transcript, else none: the agent then knows only the meeting, and the rules that need a domain or a calendar are
  left out. Its format is the example's, `nimbus.workspace.json`: `company`, `today`, `internal_domain`,
  `work_hours`, `people` (`name`, `email`, `role`, `internal`), `calendars` (`date`, `busy`: address → `[["HH:MM",
  "HH:MM"]]` or `"out"`), `documents`, and `notes` (Markdown handed to the model as is).
- **Act 3:** the presenter's keys:

  | Key | |
  |---|---|
  | `1` `2` `3` / `0` | commentator on the CPU / GPU / NPU / off |
  | `A` `D`, arrows | steer Dash (the autopilot, or the eyes, take over again when you let go) |
  | `Space`, `W` | jump |
  | `P` | pause |
  | `N` | fast-forward to the next part of the day |
  | `H` | detail panels (frame timing, event log, load dials) and the back button |
  | `B` | measure each backend's solo speed again, e.g. after changing the load by hand |

  On start the act walks a load ladder (draw distance, then vegetation, then pixels) until the scene sits at the
  edge of the frame budget, then measures each backend's solo tokens/sec with the scene at its lightest. Both are
  needed for the act to show anything: a scene with headroom loses no frames when the model takes the GPU, and a
  model compared with its own best reading under load always looks 100 % fast. The budget is `ACT3_TARGET_FPS`
  (60), or the display's refresh rate when the display cannot show more than that.

## Dash drives himself

With `ACT3_EYES_MODEL` set, the autopilot hands Dash to EmbeddingGemma 2, the 440m text and vision embedding
model, and it drives from the screen alone. Several times a second it reads fixed parts of the frame in front of
Dash, turns each into a vector, and a decider per question names what the part shows:

| Question | Part of the frame | Answers |
|---|---|---|
| zones | the middle of the band ahead | trail, grass, rock, jump (a log or a stream) |
| near | the strip just over Dash | jump, run |
| steer | the whole band ahead, read while a rock is in front | left, right, straight |

A reflex turns the answers into the keys: two `jump` looks in a row jump, a rock in front sends Dash to the
side `steer` names. Nothing reads the obstacles: no positions, no distances. Besides the pixels the eyes know
only Dash's own place across the trail, the trail's width and whether he is in the air. The overlay (`ACT3_EYES_OVERLAY`, on by default) draws the parts being read and each
answer, so the boxes are what is turned into vectors at that moment, and counts Dash's stumbles.

- **The model.** Any EmbeddingGemma 2 440m `.litertlm` that runs on `ACT3_EYES_BACKEND` (`npu` by default): an NPU
  build on the NPU. The one to use is fine-tuned on this game's frames,
  [sasha-denisov/dash-infinite-run](https://huggingface.co/sasha-denisov/dash-infinite-run):
  `eg2-440m-steer-ft3ep_Intel_PTL.litertlm` for the Panther Lake NPU, `eg2-440m-dash-eyes.litertlm` for a CPU or a
  GPU. Google's own is in
  [litert-community/embeddinggemma-2-text-vision-440m-litert-lm](https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm),
  `…_Intel_PTL.litertlm` for the NPU. The app gives images 70 vision tokens, the budget all of them were tuned and
  measured at. An NPU build runs only on its own NPU: on Linux, or on a Mac before macOS 27, set `ACT3_EYES_BACKEND` to `gpu` or
  `cpu` with `eg2-440m-dash-eyes.litertlm`. On macOS 27 an EmbeddingGemma 2 `_coreai` file runs on `npu`; there are no
  bundled deciders for it, so the app fits them from the examples.
- **The deciders.** For the two Panther Lake files on the NPU, the fine-tune and Google's, the app loads the ones
  in `assets/eyes/deciders/`, fitted on thousands of frames (a decider is bound to its model file's name and size, so
  keep the files as downloaded). With any other model, file or backend it fits them from the ten examples per answer in `assets/eyes/`
  (about 5 s on the NPU, 30 s on a CPU) and keeps them in the temp folder, so later starts load them.
- **Start.** The eyes' model loads while the act starts (about a second for either NPU file); until then the
  autopilot drives. A badge over the scene says who drives Dash: the eyes, the autopilot, or the presenter.
  While the presenter drives the eyes rest, and they start afresh once the presenter lets go. If the eyes do
  not load, or five looks in a row fail, the badge says so and the autopilot drives; the log says why.
- **Speed.** A look (the near strip and the middle, two embeddings) takes about 130 ms on the Panther Lake NPU,
  and Dash keeps up. On a CPU a look takes about 0.7 s, in which Dash runs 7 to 10 m: the act runs, but he jumps
  late or not at all.

Stumbles in five minutes on the Panther Lake laptop's NPU, in daylight, on two stretches of trail no frame was
trained on (`ACT3_START_Z=7000` and `25000`):

| Who drives | 7 km | 25 km |
|---|---|---|
| The autopilot (`ACT3_PILOT_MISS_RATE=0`) | 14 | 20 |
| Google's EmbeddingGemma 2, deciders fitted from the examples | 91 | 92 |
| Google's EmbeddingGemma 2, the bundled deciders | 64 | 67 |
| The fine-tune, deciders fitted from the examples | 51 | |
| The fine-tune, the bundled deciders | 39–47 (five runs) | 46 |

The fine-tune was trained on frames of this game, recorded with the scene's geometry: each part of a frame
labelled with what lies in it, whether the autopilot would jump then, and which way it would go round a rock,
including frames from runs the eyes drove themselves. It was made with [litetune](https://github.com/DenisovAV/litetune),
which fine-tuned EmbeddingGemma 2 on these frames, converted it to `.litertlm` and checked it against the float model.
The model card on Hugging Face has the recipe.

## What it measured

Each platform's numbers are next to its runner: [Windows](windows/README.md) (the Panther Lake laptop, all four
acts), [macOS](macos/README.md) (the Neural Engine, Act 2 and Act 4) and [Linux](linux/README.md) (Act 4 on the GPU).

## Configuration

Settings come from `--dart-define` (or `--dart-define-from-file=config.json`), and a JSON file named in the
`DEMO_CONFIG` environment variable overrides them at run time with the same keys, so one build serves many runs.
A value the app does not understand is reported, never silently replaced: on screen, or as `CONFIG_ERROR` lines and
exit code 2 in a headless run.

| Key | Default | |
|---|---|---|
| `MODEL_PATH` | — | the `.litertlm` for Acts 1 and 3 (the 12B) |
| `MAX_TOKENS` | 4096 | context window. On an NPU build, at most the length it was compiled for (32K for Intel's 12B and 26B) |
| `BACKENDS` | `cpu,gpu`, and `npu` with `NPU_MODEL_PATH` | Act 1's rows, in order |
| `POLICY` | `resident` | `resident` keeps every backend loaded (one `FlutterEdgeAi.openModel` model each); `sequential` loads one at a time |
| `PROMPT`, `PROMPT_FILE` | a 150-word explainer | Act 1's measured prompt |
| `WARMUP` | true | an unmeasured short turn after each load |
| `MAX_OUTPUT_TOKENS`, `TOP_K` | model's, 1 | Act 1 sampling |
| `ACT` | 0 | open an act directly (0 = home) |
| `ACT2_MODEL_PATH` | `MODEL_PATH`; required when `ACT2_BACKEND` is npu | the long-context model (the 12B) |
| `ACT2_BACKEND`, `ACT2_MAX_TOKENS` | gpu, 16384 | |
| `ACT2_CONTRAST_MODEL_PATH`, `ACT2_CONTRAST_MAX_TOKENS` | —, 4096 | the engine that must not fit the transcript: the mobile model, E2B. Unset or the same file as the Act 2 model, the act says so instead of comparing |
| `ACT2_TRANSCRIPT` | the bundled meeting | a `[mm:ss] Speaker: text` file |
| `ACT2_QUESTION`, `ACT2_MAX_OUTPUT_TOKENS` | —, 300 | ask unattended |
| `NPU_MODEL_PATH` | — | the NPU build for Acts 1 and 3 (Act 2 and Act 4 name their own), or for [NVIDIA RTX](#nvidia-rtx) the standard file; without it there is no NPU lane. `ACT3_NPU_MODEL_PATH` still works |
| `ACT3_TARGET_FPS` | 60 | frame budget; 0 = the display's refresh rate |
| `ACT3_CALIBRATE`, `ACT3_BASELINE` | true, true | the load ladder and the solo-speed pass |
| `ACT3_VIEW_CHUNKS`, `ACT3_PROP_DENSITY`, `ACT3_RENDER_SCALE`, `ACT3_SHADOWS`, `ACT3_POST` | 7, 1.0, 1.0, true, true | load dials (the calibrator sets the first three) |
| `ACT3_NARRATOR_INTERVAL_MS`, `ACT3_NARRATOR_MAX_TOKENS` | 4000, 4096 | how often the commentator speaks, its context |
| `ACT3_DAY_SECONDS`, `ACT3_TIME_OF_DAY` | 240, `day` | length of a day (0 freezes it), where it starts: `morning`, `day`, `sunset`, `night`, `dawn` |
| `ACT3_PILOT_MISS_RATE` | 0.08 | how often the autopilot fumbles on purpose |
| `ACT3_DETAILS` | true | false starts on the stage view: meters and subtitles only |
| `ACT3_START_Z` | 4 | where on the trail Dash starts, in metres |
| `ACT3_SCENE` | `runner` | `arena` is the earlier physics scene |
| `ACT3_EYES_MODEL`, `ACT3_EYES_BACKEND` | —, `npu` | [Dash drives himself](#dash-drives-himself): the EmbeddingGemma 2 440m bundle and where it runs |
| `ACT3_EYES_OVERLAY` | true | draw the parts the eyes read and their answers |
| `POWER_FILE`, `POWER_MODE` | see below, `auto` | Windows power and load; `auto`, `watts` or `utilization` |
| `ACT4_MODELS` | — | Act 4's menu, a JSON array: `[{"name", "path", "backend", "maxTokens", "think"}]` |
| `ACT4_MODEL`, `ACT4_THINK` | 0, the entry's `think` | the preselected entry, and thinking for it |
| `ACT4_SAMPLER`, `ACT4_TEMP`, `ACT4_SEED` | `greedy`, 0.3, 1 | `seeded` samples with top-k 64, top-p 0.95. The NPU decodes greedily either way. Config only: the screen has no sampler control |
| `ACT4_MAX_OUTPUT_TOKENS`, `ACT4_MAX_CALLS` | 6144 with thinking, 4096 without; 40 | per turn, thinking included; calls past the limit are refused |
| `ACT4_AUTORUN` | false | run the preselected entry once when the act opens (with `AUTORUN_EXIT`, then exit) |
| `ACT4_MEETING`, `ACT4_WORKSPACE` | the bundled example | the transcript (.txt, UTF-8) and its workspace (JSON); a configured transcript takes the workspace beside it, else none |

Headless runs: `AUTORUN=true` starts Act 1 by itself, `AUTORUN_REPEAT=2` runs it twice (the second sweep is warm),
`AUTORUN_EXIT=true` exits when done, `RESULTS_PATH=…` appends the results as JSON lines, with every chunk's arrival
time. Next to it Act 1 saves the race replay's middle and finish as PNGs, Act 3 a frame per phase. Act 4 runs
unattended with `ACT4_AUTORUN=true`: one result line (`ACT4_JSON` on stdout, appended to `RESULTS_PATH`), no PNGs;
it exits 1 if the run failed or the line could not be written. Act 3 runs unattended with `ACT3_NARRATOR_PLAN=off:12,gpu:25,cpu:25` (phase:seconds; one set
of frame, commentator and power numbers per phase) or `ACT3_AUTORUN_SECONDS=25` (scene only). In debug builds the
plugin redirects stdout to `$TMPDIR/litertlm_native.log`, so read `RESULTS_PATH`, not the console.

```sh
flutter run -d macos --profile --dart-define=ACT=3 --dart-define-from-file=config.json \
  --dart-define=ACT3_NARRATOR_PLAN=off:12,gpu:25,cpu:25 \
  --dart-define=AUTORUN_EXIT=true --dart-define=RESULTS_PATH=/tmp/act3.ndjson
```

**macOS window.** macOS stops drawing a window that is covered, and a run then reports a frame rate it never drew.
These environment variables (macOS only) keep it honest: `DEMO_WINDOW=1600x1000` sets and pins the content size,
`DEMO_ON_TOP=1` keeps the window above others, `DEMO_NO_FOCUS=1` does that without taking the keyboard (otherwise
what you type elsewhere lands in Act 3 as presenter keys).

**Recording Act 3.** `ACT3_RECORD=/path/run.mp4` films the stage from inside the app through ffmpeg (H.264:
VideoToolbox on macOS, libx264 on Linux; Media Foundation on Windows), at `ACT3_RECORD_FPS`
(30). If ffmpeg is missing or fails, the act carries on and the log says `ACT3_RECORD_FAILED`. `ACT3_RECORD_SCALE=2`
keeps a Retina frame as drawn: `DEMO_WINDOW=1280x720` gives 2560×1440. The read-back costs GPU time, so a recorded run is for
showing, not measuring; with the GPU commentator add `ACT3_RENDER_SCALE=0.75`, or the densest forest repeats frames.

**Power and load on Windows.** [`tools/power_sidecar/power_sidecar.ps1`](tools/power_sidecar/power_sidecar.ps1)
writes `%ProgramData%\desktop_demo\power.json` (the app's default `POWER_FILE`) about every 1.5 s: CPU, GPU 3D,
GPU compute and NPU load from the Windows `GPU Engine` counters (the NPU is the compute-only adapter), and watts from
LibreHardwareMonitor. Run it from an elevated PowerShell, with the LibreHardwareMonitor DLL in a folder only
administrators can write to. It writes into a folder of its own and makes that folder admin-only (users may read); it
refuses a folder an ordinary user created, or one that holds other files:

```powershell
powershell -ExecutionPolicy Bypass -File tools\power_sidecar\power_sidecar.ps1 `
  -Lib 'C:\Program Files\LibreHardwareMonitor\LibreHardwareMonitorLib.dll' -LibSha256 <hash>
```

Watts read zero while Memory Integrity (VBS) is on; the loads are always there, and the app shows them instead.

## Licences

The code is Apache-2.0, like the rest of this repository ([LICENSE](../../../LICENSE)). `assets/models/dash.glb` is the Dash model from
[bdero/flutter_scene](https://github.com/bdero/flutter_scene), MIT ([assets/models/NOTICE.md](assets/models/NOTICE.md)).
The meeting transcripts in `assets/prompts/` and the Act 4 example in `assets/agent/example/` (its people, company
and mail domain included) are synthetic, written for this demo; the images in `assets/eyes/` are crops of frames
this app rendered. The models are not part of this
repository. Gemma 4 12B, 26B A4B and E2B, EmbeddingGemma 2, and the LiteRT-LM conversions used here, are Apache-2.0
([Gemma 4 licence](https://ai.google.dev/gemma/docs/gemma_4_license)); the fine-tuned eyes carry the licence on their
model card. The Hugging Face repositories are not gated. The LiteRT-LM runtime and Google's prebuilt
LiteRT-LM for the 26B's GPU file (both Apache-2.0) and, on Windows, Intel's OpenVINO NPU runtime are downloaded by
`litertlm_dart` at build time. With `nvidia_npu`, so are NVIDIA's TensorRT for RTX and CUDA runtimes, under NVIDIA's
licences ([NVIDIA RTX](#nvidia-rtx)).

## Tests

```sh
flutter analyze
flutter test
```

On macOS, until a Flutter release has [flutter/flutter#194802](https://github.com/flutter/flutter/pull/194802), run
`flutter test` from a project path of 36 characters or less: Google's prebuilt LiteRT-LM has no room in its header
for a longer one.

The tests cover the world generator (chunk seams, winding, rivers, the trail's geometry, determinism), the day
cycle, the commentator's situation block and per-phase statistics, the load calibrator and frame budget, transcript
citations and the configuration parser. Act 4: reading a transcript, the workspace and its errors, the checklist
and the rules built from a run, the tool-call checks, the result line and the one-request contract of the agent
loop. Anything that needs a model or a GPU is checked in headless runs (above).

## Known limitations

- **The NPU lane needs an NPU build of the model** (`NPU_MODEL_PATH`), except on an NVIDIA RTX GPU. Intel's builds
  of the 12B and the 26B are for Panther Lake; for Apple Core AI, Gemma 4 E2B. On a Mac, Act 4 runs on the GPU or the CPU: no 12B or 26B is compiled for
  Core AI.
- **Act 3 needs a desktop session.** Over ssh nothing renders on Windows (session 0); on Linux the scene needs a
  display, and on a virtual one (Xvfb) it is drawn by the CPU at a frame or two a second.
- `DEMO_WINDOW`, `DEMO_ON_TOP` and `DEMO_NO_FOCUS` are macOS only; on Windows and Linux the window opens at 1280×720.
- The app sandbox is off on macOS: it reads models and writes results wherever the configuration says, and starts
  ffmpeg for recordings, none of which a sandboxed app may do.
