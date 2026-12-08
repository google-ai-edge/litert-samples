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

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"

#include <array>
#include <string>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

constexpr std::array<SpecialTokenEntry, 10> kSpecialTokens = {{
    {cosmos3_edge::kPadToken, cosmos3_edge::kPadTokenId},
    {cosmos3_edge::kBosToken, cosmos3_edge::kBosTokenId},
    {cosmos3_edge::kImStartToken, cosmos3_edge::kImStartTokenId},
    {cosmos3_edge::kImEndToken, cosmos3_edge::kImEndTokenId},
    {cosmos3_edge::kThinkStartToken, cosmos3_edge::kThinkStartTokenId},
    {cosmos3_edge::kThinkEndToken, cosmos3_edge::kThinkEndTokenId},
    {cosmos3_edge::kVideoPadToken, cosmos3_edge::kVideoPadTokenId},
    {cosmos3_edge::kImagePadToken, cosmos3_edge::kImagePadTokenId},
    {cosmos3_edge::kVisionStartToken, cosmos3_edge::kVisionStartTokenId},
    {cosmos3_edge::kVisionEndToken, cosmos3_edge::kVisionEndTokenId},
}};

constexpr std::array<absl::string_view, 6> kUntrustedControlPrefixes = {{
    "<|",
    cosmos3_edge::kThinkStartToken,
    cosmos3_edge::kThinkEndToken,
    cosmos3_edge::kBosToken,
    cosmos3_edge::kPadToken,
    "<SPECIAL_",
}};

// Matches `Cosmos3OmniPipeline.tokenize_prompt._append`: strips only trailing
// `.` characters before appending the resolution sentence.
std::string AugmentGenPromptText(absl::string_view prompt, bool is_negative,
                                 int height, int width,
                                 bool add_resolution_template) {
  if (!add_resolution_template) {
    return std::string(prompt);
  }
  const std::string addition =
      is_negative ? absl::StrCat("This image is not of ", height, "x", width,
                                 " resolution.")
                  : absl::StrCat("This image is of ", height, "x", width,
                                 " resolution.");
  absl::string_view base = prompt;
  while (!base.empty() && base.back() == '.') {
    base.remove_suffix(1);
  }
  if (base.empty()) {
    return addition;
  }
  return absl::StrCat(base, ". ", addition);
}

}  // namespace

namespace cosmos3_edge {

int ResolveSpecialTokenId(support::Tokenizer& tokenizer,
                          absl::string_view token_str, int fallback_id) {
  return litert::omni::ResolveSpecialTokenId(tokenizer, token_str, fallback_id);
}

absl::StatusOr<std::vector<int>> TokenizeControlText(
    support::Tokenizer& tokenizer, absl::string_view text) {
  return litert::omni::TokenizeControlText(tokenizer, text, kSpecialTokens);
}

absl::StatusOr<std::vector<int>> TokenizeUntrustedText(
    support::Tokenizer& tokenizer, absl::string_view text) {
  return litert::omni::TokenizeUntrustedText(tokenizer, text,
                                             kUntrustedControlPrefixes);
}

std::string FormatModeATurnHeader(absl::string_view system_prompt,
                                  bool is_first_turn) {
  if (is_first_turn) {
    return absl::StrCat(kImStartToken, "system\n", system_prompt, kImEndToken,
                        "\n", kImStartToken, "user\n");
  }
  return absl::StrCat(kImEndToken, "\n", kImStartToken, "user\n");
}

std::string FormatModeATurnSuffix(bool enable_thinking) {
  if (enable_thinking) {
    return absl::StrCat(kImEndToken, "\n", kImStartToken, "assistant\n",
                        kThinkStartToken, "\n");
  }
  return absl::StrCat(kImEndToken, "\n", kImStartToken, "assistant\n",
                      kThinkStartToken, kThinkEndToken);
}

absl::StatusOr<std::vector<int>> BuildModeBPromptTokenIds(
    support::Tokenizer& tokenizer, absl::string_view prompt, bool is_negative,
    int height, int width, bool add_resolution_template,
    absl::string_view system_prompt) {
  const std::string header =
      FormatModeATurnHeader(system_prompt, /*is_first_turn=*/true);
  const std::string augmented = AugmentGenPromptText(
      prompt, is_negative, height, width, add_resolution_template);
  const std::string suffix = FormatModeATurnSuffix(/*enable_thinking=*/true);

  ABSL_ASSIGN_OR_RETURN(std::vector<int> tokens,
                        TokenizeControlText(tokenizer, header));
  if (!augmented.empty()) {
    ABSL_ASSIGN_OR_RETURN(std::vector<int> body_tokens,
                          TokenizeUntrustedText(tokenizer, augmented));
    tokens.insert(tokens.end(), body_tokens.begin(), body_tokens.end());
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<int> suffix_tokens,
                        TokenizeControlText(tokenizer, suffix));
  tokens.insert(tokens.end(), suffix_tokens.begin(), suffix_tokens.end());
  tokens.push_back(
      ResolveSpecialTokenId(tokenizer, kImEndToken, kImEndTokenId));
  tokens.push_back(
      ResolveSpecialTokenId(tokenizer, kVisionStartToken, kVisionStartTokenId));
  return tokens;
}

}  // namespace cosmos3_edge
}  // namespace litert::omni::any2any
