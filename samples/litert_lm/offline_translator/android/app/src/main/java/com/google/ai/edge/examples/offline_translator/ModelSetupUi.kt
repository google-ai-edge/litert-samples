/*
 * Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.examples.offline_translator

internal data class ModelSetupVisibility(val downloadAndSize: Boolean, val importLocal: Boolean)

internal fun modelSetupVisibility(
  needsModel: Boolean,
  checking: Boolean,
  debug: Boolean,
): ModelSetupVisibility {
  val showDownload = needsModel && !checking
  return ModelSetupVisibility(downloadAndSize = showDownload, importLocal = showDownload && debug)
}

internal fun modelVerificationMessage(debug: Boolean): String =
  if (debug) {
    "The local model could not be verified. Download it again or retry the import."
  } else {
    "The local model could not be verified. Download it again."
  }
