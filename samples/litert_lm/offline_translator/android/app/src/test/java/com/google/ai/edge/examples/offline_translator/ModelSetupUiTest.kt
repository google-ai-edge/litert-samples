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

import org.junit.Assert.assertEquals
import org.junit.Test

class ModelSetupUiTest {
  @Test
  fun checkingHidesModelSizeDownloadAndImport() {
    for (debug in listOf(false, true)) {
      assertEquals(
        ModelSetupVisibility(downloadAndSize = false, importLocal = false),
        modelSetupVisibility(needsModel = true, checking = true, debug = debug),
      )
    }
  }

  @Test
  fun idleWithoutAModelShowsSizeAndDownloadAndAllowsImportOnlyInDebug() {
    assertEquals(
      ModelSetupVisibility(downloadAndSize = true, importLocal = false),
      modelSetupVisibility(needsModel = true, checking = false, debug = false),
    )
    assertEquals(
      ModelSetupVisibility(downloadAndSize = true, importLocal = true),
      modelSetupVisibility(needsModel = true, checking = false, debug = true),
    )
  }

  @Test
  fun verifiedModelHidesModelSizeDownloadAndImport() {
    for (debug in listOf(false, true)) {
      assertEquals(
        ModelSetupVisibility(downloadAndSize = false, importLocal = false),
        modelSetupVisibility(needsModel = false, checking = false, debug = debug),
      )
    }
  }

  @Test
  fun verificationMessageNamesOnlyAvailableActions() {
    assertEquals(
      "The local model could not be verified. Download it again.",
      modelVerificationMessage(debug = false),
    )
    assertEquals(
      "The local model could not be verified. Download it again or retry the import.",
      modelVerificationMessage(debug = true),
    )
  }
}
