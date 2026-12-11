<!--
 Copyright 2026 The Google AI Edge Authors. All Rights Reserved.

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->

# Offline Translator on Android with LiteRT-LM

An Android sample that translates text on the phone with Hy-MT3-1.8B and [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s Kotlin API. Type, paste or share a passage, choose English and one of Chinese, Japanese, German, French, Korean, Hindi, Thai or Arabic, in either direction, and tap **Translate**. The translation streams in below the original, ready for **Copy** or **Share**. After a one-time model download, the app translates with Wi-Fi and mobile data off.

Tested on a Snapdragon Galaxy S26 (SM-S942Q, Android 16): on the GPU and in airplane mode with Wi-Fi off, a debug build of this folder translated French and Japanese into English and English into Chinese.

## Build and run

Requirements: an arm64-v8a phone with Android 12 or newer; JDK 17 and Android SDK platform 36 to build.

```sh
cd samples/litert_lm/offline_translator/android
./gradlew :app:installDebug
```

Open the app while the phone is online and tap **Download model**. The app downloads `Hy-MT3-1.8B_int8.litertlm`, 1.83 GB, from revision `e5979123` of [litert-community/Hy-MT3-1.8B](https://huggingface.co/litert-community/Hy-MT3-1.8B) into its own storage.

A debug build can also take a model file that you copy to the phone with adb:

1. Open the app while it has no model, and wait until **Download model** and **Verify local file** show.
2. Download [`Hy-MT3-1.8B_int8.litertlm`](https://huggingface.co/litert-community/Hy-MT3-1.8B/resolve/e5979123dc5c341fe7a1247585aa62109ee3b92b/Hy-MT3-1.8B_int8.litertlm) and run this from its folder:

   ```sh
   adb push Hy-MT3-1.8B_int8.litertlm /storage/emulated/0/Android/data/com.google.ai.edge.examples.offline_translator/files/models/Hy-MT3-1.8B_int8.litertlm.incoming
   ```

3. Tap **Verify local file**.

## If it does not work

- The download needs 1.83 GB of free space, plus room for the app and its runtime cache. If it stops, tap **Download model** again; it can continue where it stopped.
- "The local model could not be verified": tap **Download model** to fetch the file again.
- "The GPU could not start": open **Settings**, choose **CPU** and try again.
- "This text is too long. Select a shorter passage.": split the passage.

## How it works

The app opens one LiteRT-LM `Engine`, on the GPU or, after **Settings** → **CPU**, on 4 CPU threads. It uses that engine for every passage until the backend changes or the screen closes.

| File | Role |
|---|---|
| `MainActivity.kt` | the screen: languages, **Original**, **Translate**, the streamed translation, **Copy**, **Share**, **Settings** and the model setup |
| `SharedText.kt` | the cleanup of text shared from another app: a trailing link line, such as the one Chrome adds, and only with it the quotes around the passage |
| `TranslationEngine.kt` | the LiteRT-LM `Engine` and one conversation per passage |
| `TranslationPrompt.kt` | the language pairs and Tencent's instruction |
| `ContextBudget.kt` | the check that a prompt leaves 512 tokens for the translation in the LiteRT-LM file's 4,096-token context |
| `ModelStore.kt` | the download, its resume, and the size and SHA-256 check |
| `ModelSetupUi.kt` | which setup buttons show, and the verification message |
| `ConnectionStatus.kt` | the **Online** / **Offline** label under the title: whether the phone has a validated internet connection |
| `AutoRun.kt`, `SelfTest.kt` | debug builds: a self-test that translates three English sentences into Chinese and back, and checks both translations |

`./gradlew :app:testDebugUnitTest` runs the JVM tests of the language pairs, the context check, the self-test's checks, the model store, the setup buttons, the label and the cleanup of shared text.

## Model

[Hy-MT3-1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B) is Tencent's translation model for 102 languages. The [model card of the LiteRT-LM file](https://huggingface.co/litert-community/Hy-MT3-1.8B) scores translations made with the file on a Mac's CPU, for English into each of the eight languages, and for Chinese and Japanese into English. The app also offers the other six languages into English, which that card does not score.

## License

The sample code is Apache-2.0. The model has a separate [Tencent Hy-MT3 Apache-2.0 license](https://huggingface.co/litert-community/Hy-MT3-1.8B/blob/main/LICENSE.txt).
