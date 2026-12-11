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

import android.util.AtomicFile
import android.util.Log
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/** Runs only in a debug build, on the inference worker. Reports contain the fixture texts. */
internal object AutoRun {
  const val EXTRA = "self_test"
  const val REPORT = "offline_translator_self_test.json"

  fun run(engine: TranslationEngine, gpu: Boolean, root: File): Boolean {
    val backend = if (gpu) "GPU" else "CPU"
    val records = JSONArray()
    val report = JSONObject().put("backend", backend).put("cases", records)
    Log.i(TranslationEngine.TAG, "SELF_TEST_START backend=$backend")
    var allPassed = true
    for (case in SelfTestCase.entries) {
      val row = JSONObject().put("case", case.name).put("source", case.english)
      records.put(row)
      val passed = try {
        val zh = engine.translate(case.english, Language.ENGLISH, Language.CHINESE)
        row.put("chinese", zh.text).put("chinese_output_tokens", zh.outputTokens)
        val en = if (zh.text.isNotBlank()) {
          engine.translate(zh.text, Language.CHINESE, Language.ENGLISH)
        } else {
          Translation("", 0)
        }
        row.put("english", en.text).put("english_output_tokens", en.outputTokens)
        val checks = SelfTest.checks(case, zh, en)
        row.put("checks", JSONObject(checks))
        checks.values.all { it }
      } catch (e: Exception) {
        row.put("error", e.javaClass.simpleName)
        false
      }
      row.put("pass", passed)
      allPassed = allPassed && passed
      Log.i(TranslationEngine.TAG, "SELF_TEST_CASE $row")
    }
    report.put("pass", allPassed)
    val file = AtomicFile(File(root, REPORT))
    val stream = file.startWrite()
    try {
      stream.write(report.toString(2).toByteArray(Charsets.UTF_8))
      file.finishWrite(stream)
    } catch (e: Exception) {
      file.failWrite(stream)
      throw e
    }
    Log.i(TranslationEngine.TAG, "SELF_TEST_DONE pass=$allPassed file=$REPORT")
    return allPassed
  }
}
