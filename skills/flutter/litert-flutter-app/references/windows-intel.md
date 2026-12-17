# Windows on Intel Core Ultra: your own Flutter app

Distilled from `samples/platforms/intel/README.md`.

## Contents

- Which PCs and which NPU file
- Prerequisites and project settings
- Model file, backends, troubleshooting

## Which PCs

NPU builds of Gemma 4 E2B are compiled for one processor family each; a file for one family does not load on the other
(`Failed to create engine on npu`).

| Processor | NPU file |
|---|---|
| Intel Core Ultra 200V series, "Lunar Lake" (for example Core Ultra 7 258V) | `gemma-4-E2B-it_intel_LNL.litertlm` |
| Intel Core Ultra series 3, "Panther Lake" (for example Core Ultra X7 358H) | `gemma-4-E2B-it_intel_PTL.litertlm` |

The processor is under Settings > System > About; Task Manager > Performance shows the NPU. No NPU build is published
for other processors: on any other Windows x64 PC use the generic `gemma-4-E2B-it.litertlm` on the GPU or CPU. With an
NVIDIA RTX GPU the same file also runs on the NPU lane through TensorRT for RTX (pre-release package;
desktop reference listed in SKILL.md); one process uses one NPU vendor, the Intel NPU or the RTX.
Windows on Arm (Snapdragon X) is not supported.

## Prerequisites

| Item | Value |
|---|---|
| PC | Windows 11 x64, an Intel Core Ultra from the table, 16 GB of RAM or more |
| Drivers | current Intel graphics and NPU drivers (Windows Update, or Intel Driver & Support Assistant) |
| Storage | about 30 GB free: Visual Studio, Flutter, the build and the models |
| Developer Mode | Settings > System > For developers: Flutter needs symlinks for plugins |
| Toolchain | Git for Windows (its Git Bash runs shell scripts), Python (not the Store shortcut), NuGet, Visual Studio 2026 (or Build Tools) with the **Desktop development with C++** workload and **C++ ATL for x64/x86** |

```powershell
winget install --id Git.Git -e --source winget
winget install --id Python.Python.3.12 -e --source winget
winget install --id Microsoft.NuGet -e --source winget
winget install --id Microsoft.VisualStudio.BuildTools -e --source winget --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.ATL --includeRecommended"
```

Open a new terminal after installing Git. Install Flutter into a path without spaces
(`git clone --depth 1 --branch <version> https://github.com/flutter/flutter.git C:\flutter`), add `C:\flutter\bin` to
PATH, open a new terminal, run `flutter doctor` (only **Visual Studio - develop Windows apps** matters here).

## Project settings

- Keep the project near the drive's root (for example `C:\myapp`): deeper, the build's paths pass Windows' 260-character
  limit and every build after the first fails (`error MSB3501`).
- `flutter build windows --release`. The first build downloads the LiteRT-LM runtime, which carries the Intel NPU
  dispatch and OpenVINO beside the app (a `LiteRtDispatch.dll` next to the exe); no `qualcomm_npu` flag is involved.
  Expect several minutes.
- A packaged copy for another PC needs the latest Microsoft Visual C++ Redistributable (x64). Right-click a downloaded
  `.zip` > Properties > Unblock before extracting.
- Desktop apps are not asked for the camera and microphone: Settings > Privacy & security > Microphone / Camera must
  allow desktop apps.

## Model file

From https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm (no login): the NPU file for the processor
(about 3 GB) or `gemma-4-E2B-it.litertlm` (2.6 GB). Resumable download, then verify size or checksum:

```powershell
mkdir $env:USERPROFILE\litert-demos\models
curl.exe -L -C - -o $env:USERPROFILE\litert-demos\models\gemma-4-E2B-it_intel_LNL.litertlm https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_intel_LNL.litertlm
```

## Backend expectations

- NPU file: NPU only (vision and audio towers on the CPU); offer nothing else for it. The plugin has no Windows NPU
  device probe (a file compiled for the Intel NPU is not refused on a PC without one), so checking the device is the
  app's job: offer the NPU unless Windows lists no Intel NPU (if the listing itself fails, offer it and let the load
  decide).
- Generic file: GPU (Intel Arc through DirectX 12) or CPU. Detector: GPU (WebGPU on DirectX 12).
- The reference app runs embeddings, speech to text and text to speech on the CPU.
- The NPU runtime can copy a model's weights into `%TEMP%` (`litert_ov_bank_*.bin`, up to several GB) while it is
  loaded; closing the model deletes the copy. From `flutter_edge_ai_litertlm` 1.17.0 the package itself deletes the
  ones a finished process left behind at the next Intel NPU load; with the app closed they can be deleted by hand.

## Checks and troubleshooting

| Symptom | Fix |
|---|---|
| `Building with plugins requires symlink support` | turn on Developer Mode |
| second build fails `error MSB3501` ... `Could not find a part of the path` | path too long: move the project to the drive's root |
| `Unable to find suitable Visual Studio toolchain` | install the C++ desktop workload; `flutter doctor` names what is missing |
| `Cannot open include file: 'atlbase.h'` (`flutter_local_notifications_windows`) | add **C++ ATL for x64/x86 (Latest MSVC)** in the Visual Studio Installer |
| `NUGET-NOTFOUND` (`flutter_inappwebview_windows`) | install NuGet and open a new terminal |
| Script finds no Python | install Python; the Store shortcut does not count |
| `Failed to create engine on npu` | the file is for the other processor family: use the file from the table |
| NPU unavailable: no Intel NPU found | update the NPU driver; Device Manager > Neural processors must list it without a warning |
| `%TEMP%` grows by several GB | see the `litert_ov_bank_*.bin` note above |
| No microphone or camera although connected | allow desktop apps in Privacy & security |
| No sound from replies | choose the speakers in the taskbar volume menu |
| Windows blocks the exe from a `.zip` | Unblock the zip before extracting |
| Visual C++ runtime missing, or exit 0xC0000005 at once | install the latest Visual C++ Redistributable (x64) |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/platforms/intel
