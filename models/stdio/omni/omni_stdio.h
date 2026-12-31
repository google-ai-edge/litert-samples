/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef MODELS_STDIO_OMNI_OMNI_STDIO_H_
#define MODELS_STDIO_OMNI_OMNI_STDIO_H_

#include <istream>
#include <ostream>
#include <string>

#include "absl/status/status.h"
#include "omni/omni_engine.h"

namespace litert::omni {

// Loads a model of LiteRT Omni once and answers requests from
// `in` until it ends. The model has to be linked in; it registers itself. An
// empty `model_name` is found by the name of the file.
//
// Requests and answers are JSON objects, one per line. Answers start with
// "@@ ", because libraries can write to the same stream. Bytes are base64.
//
//   @@ {"ready": true, "version": 1, "voices": [...]}   once the model is
//                                                       loaded; `voices` only
//                                                       for TTS
//
//   {"id": 1, "audio_file": ..., "language": "en"}            ASR: WAV, FLAC
//                                                             or MP3
//   {"id": 2, "text": ..., "voice": ..., "language": ...}     TTS
//   {"id": 3, "text": ..., "width": 512, "height": 512,       Text-to-Image
//    "steps": 4, "seed": 7}                                 (width and height
//                                                           must be those of
//                                                           the model)
//   {"id": 4, "messages": [...], "system": ...,               Any-to-Any, see
//    "generate_audio": true, "voice": ..., "language": ...,   below
//    "max_tokens": 256, "temperature": 0.7, "top_p": 0.9,
//    "top_k": 40, "seed": 7}
//
// `messages` are those of the OpenAI API, but without system messages. The last
// one can have `image_url` parts with data: URLs and an `input_audio` part. Of
// earlier ones, the model only gets the text.
//
//   @@ {"id": 1, "text": ...}                          any number of these
//   @@ {"id": 2, "audio": ..., "sample_rate": 24000}   mono, 16-bit
//   little-endian
//   @@ {"id": 3, "image": ...}                         PNG
//   @@ {"id": 1, "finish": "stop"}                     the end, or:
//   @@ {"id": 1, "error": "..."}                       the server goes on
//
// The line `cancel`, or {"cancel": 1}, ends the last request before it: after its next piece at
// the latest, it gets the answer {"id": 1, "finish": "cancelled"}. If it has
// ended already, nothing happens.
//
// Requests are answered in order, one at a time. Returns an error only if the
// model cannot be loaded.
absl::Status ServeOmni(std::string model_name, OmniEngine::Settings settings,
                       std::istream& in, std::ostream& out);

}  // namespace litert::omni

#endif  // MODELS_STDIO_OMNI_OMNI_STDIO_H_
