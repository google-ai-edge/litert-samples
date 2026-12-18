# Linux desktop (x86_64 and arm64): your own Flutter app

Distilled from `samples/litert/flutter/README.md` (Linux sections).

## Prerequisites

| Item | Value |
|---|---|
| OS | x64 or arm64, Ubuntu 22.04+ or Debian 12+ (64-bit; the 32-bit system does not work) |
| GPU | a Vulkan GPU for GPU inference, with its driver: `mesa-vulkan-drivers` for a Mesa GPU, NVIDIA's own driver for an NVIDIA GPU |
| Disk | chat model (2.6 GB) plus build output and caches |

Packages (build and runtime):

```sh
sudo apt install git curl unzip xz-utils python3-venv clang cmake ninja-build pkg-config lld \
  libgtk-3-dev liblzma-dev libstdc++-12-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  libasound2-dev libturbojpeg pulseaudio-utils gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  libvulkan1 vulkan-tools
```

On Debian and Raspberry Pi OS the JPEG library is `libturbojpeg0`; on Ubuntu 22.04 add `libunwind-dev`.
`pulseaudio-utils` gives the app `pactl` and `parecord` for the sound check and the microphone.
Install Flutter from the Git repository for arm64 and keep `--branch <version>` (a shallow clone without the tag
cannot tell its version).

## Project settings

- Build: `flutter build linux --release`; with `flutter_soloud` (the reference app's audio player) prefix
  `NO_XIPH_LIBS=1`, which leaves out the audio player's codec
  libraries, whose bundled copies are x86-64 only; the app plays raw PCM.
- The first build downloads the LiteRT-LM runtime (x86_64 and arm64 bundles) from GitHub.
- Use a release or profile build; debug builds are much slower.
- The sample's `tool/linux/package.sh` writes a bundle with a pre-flight launcher `run.sh` that checks sound server,
  microphone, speaker, Vulkan GPU and camera and says what to install; copy that idea for your app.
- Camera: a USB webcam, or a phone as a network camera (MJPEG over Wi-Fi). CSI ports are not supported by the sample.

## Model file

`gemma-4-E2B-it.litertlm` (2.6 GB) from https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm, no login.
The sample's models folder is `~/litert-demos/models` (download with `wget -c -P <folder> <url>`; verify the size or
checksum). Import file..., Path... and Download from URL... are the in-app alternatives.

## Backend expectations

- Chat model: GPU through LiteRT's WebGPU accelerator on Vulkan; CPU as an explicit choice; vision and audio towers on
  the CPU. One load attempt on the backend asked for, with `LiteRtLmEngine(backendFallback: false)` (the default tries
  the GPU, then the CPU); show the plugin's reason on failure.
- Detector: GPU (same accelerator). A software rasterizer (`llvmpipe` and the like) counts as no GPU: refuse it and
  offer the CPU explicitly. `vulkaninfo --summary | grep deviceName` should show a real GPU; an extra `llvmpipe` line
  is only Mesa's CPU driver.
- The reference app runs embeddings, speech to text and text to speech on the CPU.
- NPU: on Qualcomm boards; on Linux x64 an NVIDIA RTX GPU can take the NPU lane through TensorRT for RTX
  (pre-release package, `nvidia_npu: true`; desktop reference listed in SKILL.md). For a board, see the Raspberry Pi 5, Jetson Orin or
  Qualcomm board reference listed in SKILL.md.
- The `flutter_litert` build prints `no native runtime is available for linux-arm64` on arm64: nothing to fix, the
  detector runs on the LiteRT runtime of the LiteRT-LM bundle.

## Checks and troubleshooting

| Symptom | Cause / fix |
|---|---|
| `version 'GLIBC_2.34' not found` or `'GLIBCXX_3.4.30' not found` | OS too old: use a newer release |
| `flutter build linux` fails linking `libFLAC` / `libvorbis` | the app uses `flutter_soloud`: build with `NO_XIPH_LIBS=1` |
| `Package 'libunwind', required by 'gstreamer-1.0', not found` | `sudo apt install libunwind-dev`, `rm -r build/linux`, rebuild |
| `file INSTALL cannot copy file ... Permission denied` | stale CMake prefix: `rm -r build/linux`, rebuild |
| Build stops with `Killed` | out of memory: close apps or add swap |
| "No sound server" / "Microphone unavailable" | start PipeWire or PulseAudio; install `pulseaudio-utils` |
| No sound from replies | choose the right output (the default is often HDMI) |
| GPU reported as `llvmpipe` or software | the Vulkan driver is missing: install it, or use the CPU explicitly |
| App closes while loading Gemma | out of memory (the GPU shares RAM on boards): close apps, or use the CPU |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/flutter#run
