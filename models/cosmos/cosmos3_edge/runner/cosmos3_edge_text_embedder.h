// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_TEXT_EMBEDDER_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_TEXT_EMBEDDER_H_

#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace cosmos3_edge {

// Resolves `token_str` in `tokenizer`, falling back to `fallback_id` if absent.
int ResolveSpecialTokenId(support::Tokenizer& tokenizer,
                          absl::string_view token_str, int fallback_id);

// Tokenizes trusted ChatML control snippets, mapping special token literals
// explicitly via `TokenToId`.
absl::StatusOr<std::vector<int>> TokenizeControlText(
    support::Tokenizer& tokenizer, absl::string_view text);

// Tokenizes untrusted user text while splitting control-token prefixes so user
// input cannot inject special tokens.
absl::StatusOr<std::vector<int>> TokenizeUntrustedText(
    support::Tokenizer& tokenizer, absl::string_view text);

// Formats Mode A ChatML header matching `nvidia/Cosmos3-Edge`
// `chat_template.jinja` (which always emits `<|im_start|>system\n...<|im_end|>`
// even when `system_prompt` is empty).
std::string FormatModeATurnHeader(absl::string_view system_prompt,
                                  bool is_first_turn);

// Formats Mode A ChatML assistant generation suffix (`<think>\n` when
// `enable_thinking` is true, `<think></think>` when false).
std::string FormatModeATurnSuffix(bool enable_thinking);

// Builds Mode B (T2I) prompt token IDs with upstream resolution sentence
// augmentation, ChatML template (`enable_thinking = true`), and trailing
// `[<|im_end|>, <|vision_start|>]`.
absl::StatusOr<std::vector<int>> BuildModeBPromptTokenIds(
    support::Tokenizer& tokenizer, absl::string_view prompt, bool is_negative,
    int height, int width, bool add_resolution_template,
    absl::string_view system_prompt = "");

}  // namespace cosmos3_edge

// Thread-safe shared text embedder owning the `tf_lite_text_embedder` runner,
// validated I/O tensor buffers, and synchronization mutex across stages.
using Cosmos3EdgeTextEmbedder = LiteRtTokenEmbedder;

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_TEXT_EMBEDDER_H_
