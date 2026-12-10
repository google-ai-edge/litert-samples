# Raspberry Pi 5: your own Flutter app

Distilled from `samples/platforms/raspberry/README.md`.

## Prerequisites

| Item | Value |
|---|---|
| Board | Raspberry Pi 5 with 8 GB or 16 GB; 4 GB is not enough for Gemma 4 E2B |
| System | Raspberry Pi OS 64-bit with desktop, Bookworm or newer (Trixie for the detector on the GPU); 32-bit does not work (`dpkg --print-architecture` must print `arm64`) |
| Storage | NVMe SSD, or a fast (A2) microSD; about 15 GB free for Flutter, the build and the models |
| Hardware | Active Cooler (the models keep all four cores busy) and the official 27 W supply |
| Camera | USB webcam, or a phone as a Wi-Fi network camera; the CSI Camera Module is not supported by the sample |
| Audio | USB speakerphone, or USB microphone and speaker (the Pi 5 has no audio jack) |

```sh
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y git curl unzip xz-utils clang cmake ninja-build pkg-config lld \
  libgtk-3-dev liblzma-dev libstdc++-12-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  libasound2-dev libturbojpeg0 python3-venv libvulkan1 mesa-vulkan-drivers vulkan-tools \
  pulseaudio-utils gstreamer1.0-plugins-base gstreamer1.0-plugins-good
sudo reboot
```

Install Flutter from Git with `--branch <version>` (a shallow clone without the tag cannot tell its version).
`pulseaudio-utils` works with the Pi's PipeWire sound server.

## Project settings

- Build on the Pi: `NO_XIPH_LIBS=1 flutter build linux --release` (leaves out codec libraries that exist only for
  x64; the app plays raw PCM). The first build downloads the LiteRT-LM runtime for Linux arm64 from GitHub.
- A packaged bundle runs on other arm64 boards with the same OS release or a newer one.
- To use the Pi's GPU for a detector through the WebGPU accelerator, the `v3dv` driver of Raspberry Pi OS Trixie
  (Mesa 26.2 or newer) needs the environment variable `V3D_WEBGPU_OVERRIDE=1`, which the sample's `run.sh` sets on a
  Raspberry Pi 5.
- No NPU on the Pi.

## Model file

`gemma-4-E2B-it.litertlm` (2.6 GB) from https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm, no login:

```sh
mkdir -p ~/litert-demos/models
wget -c -P ~/litert-demos/models https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm
```

Verify the size or checksum after the download.

## Backend expectations

- Chat model on the **CPU**: the Pi 5's GPU (VideoCore VII) is far slower for it. Select CPU explicitly; a load on the
  GPU is very slow. Vision and audio towers on the CPU.
- Detector on the **GPU** on Trixie (LiteRT's WebGPU accelerator, Dawn, on Vulkan, `v3dv`); it leaves the four cores
  to Gemma. On Bookworm (Mesa 24.2) Dawn picks `llvmpipe` (Mesa's CPU driver): refuse it as a software GPU and run the
  detector on the CPU explicitly, with no silent switch.
- `run.sh` lists `llvmpipe` with a WARN: expected; the Pi's GPU is the `V3D` line.
- The reference app runs embeddings, speech to text and text to speech on the CPU.

## Checks and troubleshooting

| Symptom | Fix |
|---|---|
| Build fails on a 32-bit system (`armhf`) | install Raspberry Pi OS 64-bit |
| `version 'GLIBC_2.34' not found` or `'GLIBCXX_3.4.30' not found` | OS older than Bookworm: install Bookworm or newer |
| `flutter build linux` fails linking `libFLAC` / `libvorbis` | the app uses `flutter_soloud`: build with `NO_XIPH_LIBS=1` |
| `CMake Warning ... flutter_litert: no native runtime is available for linux-arm64` | nothing to fix: the detector runs on the LiteRT runtime of the LiteRT-LM bundle |
| `file INSTALL cannot copy file ... Permission denied` | `rm -r build/linux`, rebuild |
| Build stops with `Killed` | out of memory: close apps, or add swap (`fallocate -l 4G /swapfile`, `mkswap`, `swapon`) |
| "No sound server" / "Microphone unavailable" | `systemctl --user start pipewire pipewire-pulse`; `sudo apt install pulseaudio-utils` |
| No sound from replies | choose the USB speaker in the volume menu (the default is often HDMI) |
| Detector GPU load refused (`llvmpipe`) | Bookworm `v3dv`: run the detector on the CPU. On Trixie: `sudo apt full-upgrade` and set `V3D_WEBGPU_OVERRIDE=1` |
| Chat model very slow | it is on the GPU: choose CPU |
| Very slow, the Pi gets hot | fit the Active Cooler; close other apps |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/platforms/raspberry
