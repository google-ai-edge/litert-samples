# Text-to-Speech with LiteRT — tiny-voca

An Android sample that speaks typed English text on the phone's CPU with the LiteRT `CompiledModel` API. It can also save the speech as an alarm sound for the Clock app. The installed app needs no network.

## Build & run

```bash
cd kotlin_cpu/android
./gradlew :app:installDebug
```

Requirements: JDK 17 and Android SDK platform 36 to build, and an arm64-v8a phone with Android 8.0 or newer. Saving alarm sounds needs Android 10 or newer.

The build downloads the model and its license, the pronunciation data and its license files, and dizione's text tables from the pinned URLs in `kotlin_cpu/android/app/speech_assets.json` when they are missing, so the first build needs a network connection. Gradle checks each of these files against its SHA-256 before it builds the app, and the APK carries them as app assets.

Open **Tiny Voca**, type English text, choose **F2 · Female** or **M2 · Male**, and tap **Speak**. When playback ends, tap **Save as alarm sound**. In the phone's Clock app, open an alarm and tap **Sound**. Pick the sound you just saved, go back to the alarm, and tap **Save**.

## Model

tiny-voca is an English text-to-speech model with 4.5 million parameters, two voices and 24 kHz audio. The sample runs `tiny-voca_fp32.tflite` from [litert-community/tiny-voca](https://huggingface.co/litert-community/tiny-voca) on one CPU thread.

## Pipeline

```
text --Kotlin front end: sentences, then normalize + dictionary + grapheme model--> phoneme ids + stress
     --tiny-voca_fp32.tflite, one sentence or part per call--> 24 kHz audio --> AudioTrack playback
Save as alarm sound --> mono 16-bit WAV, one copy each in Alarms and Music, through MediaStore
```

A sentence too long for one call is split into shorter parts, and a part that is still too long is split again. The front end is a Kotlin port of two sources: dizione, the English front end that tiny-voca uses, and the front-end code in the tiny-voca repository.

## License

The sample code is Apache-2.0. The tiny-voca model, the sources of the Kotlin front end and dizione's text tables are Apache-2.0. The pronunciation data is derived from the CMU Pronouncing Dictionary, whose terms are in the downloaded `phonemizer/LICENSE.cmudict`, and from Google Wikipedia Homograph Data, which is under Apache-2.0. The app packages `kotlin_cpu/android/app/src/main/assets/NOTICE`, which carries the notices for the model, the sources of the front end, dizione's text tables and the pronunciation data.
