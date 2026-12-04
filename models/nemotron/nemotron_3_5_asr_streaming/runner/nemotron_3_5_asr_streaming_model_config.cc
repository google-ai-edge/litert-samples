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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"

#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::asr {
namespace {

// Default 121-entry language-prompt dictionary from
// `Nemotron3_5AsrProcessor` (`DEFAULT_PROMPT_DICTIONARY`).
constexpr std::pair<absl::string_view, int32_t>
    kDefaultPromptDictionaryEntries[] = {
        {"en-US", 0},   {"en", 0},      {"en-GB", 1},   {"enGB", 1},
        {"es-ES", 2},   {"esES", 2},    {"es-US", 3},   {"es", 3},
        {"zh-CN", 4},   {"zh-ZH", 4},   {"zh-TW", 5},   {"hi-IN", 6},
        {"hi", 6},      {"hi-HI", 6},   {"ar-AR", 7},   {"ar", 7},
        {"fr-FR", 8},   {"fr", 8},      {"de-DE", 9},   {"de", 9},
        {"ja-JP", 10},  {"ja-JA", 10},  {"ru-RU", 11},  {"ru", 11},
        {"pt-BR", 12},  {"pt-PT", 13},  {"pt", 13},     {"ko-KR", 14},
        {"ko", 14},     {"ko-KO", 14},  {"it-IT", 15},  {"it", 15},
        {"nl-NL", 16},  {"nl", 16},     {"pl-PL", 17},  {"pl", 17},
        {"tr-TR", 18},  {"tr", 18},     {"uk-UA", 19},  {"uk", 19},
        {"ro-RO", 20},  {"ro", 20},     {"el-GR", 21},  {"el", 21},
        {"cs-CZ", 22},  {"cs", 22},     {"hu-HU", 23},  {"hu", 23},
        {"sv-SE", 24},  {"sv", 24},     {"da-DK", 25},  {"da", 25},
        {"fi-FI", 26},  {"fi", 26},     {"no-NO", 27},  {"no", 27},
        {"nb-NO", 103}, {"nb", 103},    {"nn-NO", 104}, {"nn", 104},
        {"sk-SK", 28},  {"sk", 28},     {"hr-HR", 29},  {"hr", 29},
        {"bg-BG", 30},  {"bg", 30},     {"lt-LT", 31},  {"lt", 31},
        {"et-EE", 60},  {"et", 60},     {"lv-LV", 61},  {"lv", 61},
        {"sl-SI", 62},  {"sl", 62},     {"th-TH", 32},  {"vi-VN", 33},
        {"id-ID", 34},  {"ms-MY", 35},  {"bn-IN", 36},  {"ur-PK", 37},
        {"fa-IR", 38},  {"ta-IN", 39},  {"te-IN", 40},  {"mr-IN", 41},
        {"gu-IN", 42},  {"kn-IN", 43},  {"ml-IN", 44},  {"si-LK", 45},
        {"ne-NP", 46},  {"km-KH", 47},  {"sw-KE", 48},  {"am-ET", 49},
        {"ha-NG", 50},  {"zu-ZA", 51},  {"yo-NG", 52},  {"ig-NG", 53},
        {"af-ZA", 54},  {"rw-RW", 55},  {"so-SO", 56},  {"ny-MW", 57},
        {"ln-CD", 58},  {"or-KE", 59},  {"he-IL", 64},  {"ku-TR", 65},
        {"az-AZ", 66},  {"ka-GE", 67},  {"hy-AM", 68},  {"uz-UZ", 69},
        {"tg-TJ", 70},  {"ky-KG", 71},  {"qu-PE", 80},  {"ay-BO", 81},
        {"gn-PY", 82},  {"nah-MX", 83}, {"mi-NZ", 96},  {"haw-US", 97},
        {"sm-WS", 98},  {"to-TO", 99},  {"fr-CA", 100}, {"mt-MT", 102},
        {"auto", 101},
    };
static_assert(std::size(kDefaultPromptDictionaryEntries) == 121,
              "Expected 121 entries in kDefaultPromptDictionaryEntries.");

absl::StatusOr<int32_t> LookupPromptId(
    const absl::flat_hash_map<std::string, int32_t>& prompt_dictionary,
    absl::string_view trimmed) {
  if (const auto it = prompt_dictionary.find(trimmed);
      it != prompt_dictionary.end()) {
    return it->second;
  }
  const std::string normalized = absl::StrReplaceAll(trimmed, {{"_", "-"}});
  if (const auto it = prompt_dictionary.find(normalized);
      it != prompt_dictionary.end()) {
    return it->second;
  }
  std::string matched_key;
  int32_t matched_id = -1;
  for (const auto& [key, id] : prompt_dictionary) {
    if (absl::EqualsIgnoreCase(key, normalized) &&
        (matched_key.empty() || key < matched_key)) {
      matched_key = key;
      matched_id = id;
    }
  }
  if (!matched_key.empty()) {
    return matched_id;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Unsupported Nemotron ASR language '", trimmed,
      "'. Expected 'auto' or a language code present in prompt_dictionary."));
}

}  // namespace

Nemotron35AsrStreamingModelConfig::Nemotron35AsrStreamingModelConfig() {
  prompt_dictionary.reserve(std::size(kDefaultPromptDictionaryEntries));
  for (const auto& [lang, id] : kDefaultPromptDictionaryEntries) {
    prompt_dictionary.emplace(std::string(lang), id);
  }
}

absl::Status Nemotron35AsrStreamingModelConfig::Validate() const {
  if (sample_rate_hz <= 0 || num_mel_bins <= 0) {
    return absl::InvalidArgumentError(
        "sample_rate_hz and num_mel_bins must be positive.");
  }
  if (win_length < 2 || hop_length <= 0 || n_fft <= 0 || win_length > n_fft) {
    return absl::InvalidArgumentError(
        "win_length must be in [2, n_fft], and hop_length/n_fft must be "
        "positive.");
  }
  if ((n_fft & (n_fft - 1)) != 0 || n_fft < 2) {
    return absl::InvalidArgumentError("n_fft must be a power of two >= 2.");
  }
  if (!std::isfinite(preemphasis) || preemphasis < 0.0f ||
      preemphasis >= 1.0f) {
    return absl::InvalidArgumentError(
        "preemphasis must be finite and in [0.0, 1.0).");
  }
  if (!std::isfinite(log_zero_guard) || log_zero_guard <= 0.0f) {
    return absl::InvalidArgumentError(
        "log_zero_guard must be finite and positive.");
  }
  if (subsampling_factor < 1 || left_context_frames <= 0 ||
      num_lookahead_tokens < 0) {
    return absl::InvalidArgumentError(
        "subsampling_factor >= 1, left_context_frames > 0, and "
        "num_lookahead_tokens >= 0 are required.");
  }
  if (num_prompts <= 0 || default_prompt_id < 0 ||
      default_prompt_id >= num_prompts) {
    return absl::InvalidArgumentError(
        "num_prompts must be positive and default_prompt_id in "
        "[0, num_prompts).");
  }
  for (const auto& [lang, id] : prompt_dictionary) {
    if (id < 0 || id >= num_prompts) {
      return absl::InvalidArgumentError(
          absl::StrCat("Prompt ID ", id, " for language '", lang,
                       "' is out of range [0, ", num_prompts, ")."));
    }
  }
  if (decoder_hidden_size <= 0 || vocab_size <= 1 || blank_token_id < 0 ||
      blank_token_id >= vocab_size || max_symbols_per_step <= 0) {
    return absl::InvalidArgumentError(
        "decoder_hidden_size > 0, vocab_size > 1, blank_token_id in "
        "[0, vocab_size), and max_symbols_per_step > 0 are required.");
  }

  // Bound all derived signed-int sums/products and float buffer element counts
  // against int32/byte-size overflow before downstream stages compute them.
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  ABSL_ASSIGN_OR_RETURN(const int64_t enc_chunk_frames,
                        CheckedNonNegSum(num_lookahead_tokens, 1, kMaxInt,
                                         "num_lookahead_tokens + 1"));
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({subsampling_factor, num_lookahead_tokens},
                           kMaxInt - 1, "mel_frames_first_chunk")
          .status());
  ABSL_ASSIGN_OR_RETURN(
      const int64_t chunk_mel_frames,
      CheckedProductAtMost({subsampling_factor, enc_chunk_frames}, kMaxInt,
                           "mel_frames_per_chunk"));
  ABSL_RETURN_IF_ERROR(
      CheckedNonNegSum(chunk_mel_frames, subsampling_factor, kMaxInt,
                       "mel_frames_per_chunk + subsampling_factor")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedNonNegSum(left_context_frames, enc_chunk_frames, kMaxInt,
                       "left_context_frames + encoder_chunk_frames")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({chunk_mel_frames, num_mel_bins},
                           kMaxFloatBufferElements,
                           "mel_frames_per_chunk * num_mel_bins")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({enc_chunk_frames, decoder_hidden_size},
                           kMaxFloatBufferElements,
                           "encoder_chunk_frames * decoder_hidden_size")
          .status());
  if (static_cast<int64_t>(num_prompts) > kMaxFloatBufferElements ||
      static_cast<int64_t>(vocab_size) > kMaxFloatBufferElements) {
    return absl::InvalidArgumentError(
        "num_prompts or vocab_size exceeds max float buffer size.");
  }
  return absl::OkStatus();
}

absl::StatusOr<int32_t> Nemotron35AsrStreamingModelConfig::ResolvePromptId(
    absl::string_view language) const {
  const absl::string_view trimmed = absl::StripAsciiWhitespace(language);
  int32_t prompt_id = default_prompt_id;
  if (!trimmed.empty()) {
    auto found = LookupPromptId(prompt_dictionary, trimmed);
    if (!found.ok()) {
      return found.status();
    }
    prompt_id = *found;
  }
  if (prompt_id < 0 || prompt_id >= num_prompts) {
    return absl::InvalidArgumentError(
        absl::StrCat("Prompt ID ", prompt_id, " for language '",
                     trimmed.empty() ? "default" : trimmed,
                     "' is out of range [0, ", num_prompts, ")."));
  }
  return prompt_id;
}

}  // namespace litert::omni::asr
