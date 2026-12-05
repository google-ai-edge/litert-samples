# iOS: your own Flutter app with on-device Gemma

Distilled from `samples/platforms/ios/README.md`.

## Prerequisites

| Item | Value |
|---|---|
| Mac | Apple silicon, Xcode 26 with the iOS platform, `flutter doctor` clean for Xcode. Swift Package Manager is Flutter's default (3.44 and later); CocoaPods (`brew install cocoapods`) is needed only for a plugin without Swift Package Manager support, such as the webview `flutter_edge_ai_agent` brings in |
| iPhone | iOS 26 or newer when the app uses `flutter_edge_ai_agent`: built with Xcode 26, the agent package's webview dependency (`flutter_inappwebview_ios`) links `libswiftWebKit` strongly, so the app stops at launch below iOS 26 (seen on the iOS 18.5 simulator): Xcode still installs it with a lower deployment target (see Project settings); 8 GB of RAM or more (iPhone 15 Pro or newer), about 4 GB free |
| Apple account | signed in under Xcode > Settings > Accounts. A paid team keeps the memory capabilities; a free Personal Team may not be able to use them, and its builds stop launching after 7 days |
| Phone setup | cable, unlock, Trust; open Xcode with the phone connected so it pairs; then Settings > Privacy & Security > Developer Mode on, restart, Enable |

`flutter devices` must list the phone (`flutter devices --device-timeout 20` if not).

## Project settings

- `flutter build ios --config-only --no-codesign` prepares the workspace (runs `pod install`); open
  `ios/Runner.xcworkspace`.
- Runner target > Signing & Capabilities, with **All** selected (Debug, Profile, Release): your Team, automatic
  signing, and a bundle identifier of your own (an identifier belongs to one team).
- Memory capabilities so iOS gives the app the memory a 2.6 GB model needs: in Signing & Capabilities add
  **Extended Virtual Addressing** and **Increased Memory Limit**. Xcode writes the keys to
  `ios/Runner/Runner.entitlements` and links the file to the target (`CODE_SIGN_ENTITLEMENTS` in `project.pbxproj`,
  every configuration); a file edited by hand but not linked does nothing:

  ```xml
  <key>com.apple.developer.kernel.extended-virtual-addressing</key><true/>
  <key>com.apple.developer.kernel.increased-memory-limit</key><true/>
  ```

  Leave out **Increased Debugging Memory Limit**, as the reference app does: Apple allows it only in development, ad
  hoc and internal TestFlight builds
  (https://developer.apple.com/help/glossary/increased-debugging-memory-limit/), so in the entitlements every
  configuration uses it would block an App Store release.

  Paid team: keep them. Free Personal Team: if Xcode says it does not support Extended Virtual Addressing, remove it
  (and the memory limit if flagged too); without them iOS may stop a model run under memory pressure.
- iOS Deployment Target on the Runner target (Xcode), and the same in `platform :ios, '...'` in `ios/Podfile` if the
  app has one: 26.0 when the app uses `flutter_edge_ai_agent` (see Prerequisites), 15.0 without it (the reference app still
  declares 15.0, so on iOS below 26 it stops at launch). `flutter create`
  sets a lower one, and the build fails with `requires minimum platform version 15.0`.
- Usage strings in `Info.plist` for the camera, microphone and photo library, as the app uses them.
- With `flutter_edge_ai_agent`: its mail, SMS and calendar intents need `LSApplicationQueriesSchemes` (`mailto`,
  `sms`), `NSCalendarsUsageDescription` and `NSContactsUsageDescription` in `Info.plist` (the agent README's Setup
  section); without them those intents report that no app is available.
- Build a release build: `flutter run --release -d "<your iPhone>"` (full speed, keeps working unplugged). The first
  build downloads native libraries and is slower.
- Free account: first launch shows *Untrusted Developer*: Settings > General > VPN & Device Management > Trust.

## Model file and getting it onto the phone

One file: `gemma-4-E2B-it.litertlm` (2.6 GB) from https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm
(no login). The app has no NPU path on iOS; a Qualcomm NPU build (`..._Qualcomm_...`) runs only on an NPU and cannot
run here.

Ways in (the app's models folder shows in Files > On My iPhone > your app > models once the app has opened):

- Files or AirDrop: move the `.litertlm` into that folder.
- In-app import: iOS gives the app a copy, so keep another 2.6 GB free until the original is deleted.
- In-app download from a URL (Wi-Fi; entering the same link again resumes an interrupted download); verify checksum.
- Over the cable from the Mac (fastest):

  ```sh
  xcrun devicectl list devices
  xcrun devicectl device copy to --device "<name>" \
    --domain-type appDataContainer --domain-identifier <your bundle identifier> \
    --source gemma-4-E2B-it.litertlm --destination Documents/models/gemma-4-E2B-it.litertlm
  ```

## Backend expectations

- Gemma 4 E2B on the GPU (Metal); vision and audio towers on the CPU (leave `preferredVisionBackend` /
  `preferredAudioBackend` unset: the engine places them; read `activeVisionBackend` / `activeAudioBackend` after load).
  The detector runs on the GPU (Metal), CPU by choice.
- The reference app runs embeddings, speech to text and text to speech on the CPU.
- The first GPU load compiles GPU programs once and is slower than later ones.
- No GPU in the Simulator for the LLM (it is CPU-only): test on a real phone.
- `flutter_litert` and the LiteRT-LM bundle both carry LiteRT; keep both dynamic frameworks, never static-link both.
- iOS suspends background apps: stop a running reply when the app is hidden and keep the text so far.

## Checks and troubleshooting

| Symptom | Fix |
|---|---|
| `CocoaPods not installed or not in valid state` | `brew install cocoapods`, then `flutter build ios --config-only --no-codesign` |
| `No Accounts` / `No profiles for '...' were found` | sign in to Xcode, choose your team, change the bundle identifier |
| `... cannot be registered to your development team because it is not available` | use a bundle identifier of your own |
| Personal team does not support a memory capability | remove the memory capabilities |
| Phone not listed or install drops | cable, unlock, Developer Mode on, `flutter devices --device-timeout 20` |
| *Untrusted Developer* | Settings > General > VPN & Device Management > Trust, run again |
| App stops opening after a week | free account profile expired: run again |
| App stops at launch | below iOS 26 with `flutter_edge_ai_agent`: its webview dependency (`flutter_inappwebview_ios`) links `libswiftWebKit` strongly; needs iOS 26 |
| Model not listed | rescan; check the folder and the `.litertlm` suffix |
| GPU and CPU greyed out | the file is an NPU build: use the generic Gemma file |
| Reply stops with `LiteRtRunCompiledModel ... (status=3)` after a memory warning | memory pressure without the memory capabilities: close other apps; with a paid team keep both capabilities |
| Need the log | `flutter run --release` prints it while attached |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/platforms/ios
