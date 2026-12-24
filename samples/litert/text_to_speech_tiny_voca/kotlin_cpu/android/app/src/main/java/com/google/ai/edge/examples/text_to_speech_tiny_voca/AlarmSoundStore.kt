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

package com.google.ai.edge.examples.text_to_speech_tiny_voca

import android.content.ContentResolver
import android.content.ContentValues
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import java.io.IOException

/** Publishes copies of the same audio in Alarms and Music. */
internal class AlarmSoundStore(private val resolver: ContentResolver) {
  fun save(text: String, pcm: FloatArray): String {
    check(Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) { "Saving alarm sounds requires Android 10." }
    val trimmed = text.trim()
    require(trimmed.isNotEmpty())
    val titleEnd = trimmed.offsetByCodePoints(0, minOf(60, trimmed.codePointCount(0, trimmed.length)))
    val title = trimmed.substring(0, titleEnd).trimEnd()
    // Keep the visible title and make the filename safe for the Alarms directory.
    val fileStem = title.map { char ->
      if (char.isISOControl() || char in "/\\:*?\"<>|") '_' else char
    }.joinToString("").trim('.').ifBlank { "Tiny Voca" }

    val collection = MediaStore.Audio.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
    val created = mutableListOf<Uri>()
    try {
      val destinations = listOf(
        Environment.DIRECTORY_ALARMS to MediaStore.Audio.Media.IS_ALARM,
        Environment.DIRECTORY_MUSIC to MediaStore.Audio.Media.IS_MUSIC,
      )
      for ((directory, flag) in destinations) {
        val values = ContentValues().apply {
          put(MediaStore.Audio.Media.TITLE, title)
          put(MediaStore.Audio.Media.DISPLAY_NAME, "$fileStem.wav")
          put(MediaStore.Audio.Media.MIME_TYPE, "audio/wav")
          put(MediaStore.Audio.Media.RELATIVE_PATH, "$directory/")
          put(flag, 1)
          put(MediaStore.Audio.Media.IS_PENDING, 1)
        }
        // Each insert creates a new item and the provider resolves filename collisions.
        val uri = resolver.insert(collection, values) ?: throw IOException("Could not create an alarm sound.")
        created += uri
        val stream = resolver.openOutputStream(uri, "w") ?: throw IOException("Could not open the alarm sound.")
        stream.use { PcmWavWriter.write(it, pcm) }
      }
      val completed = ContentValues().apply { put(MediaStore.Audio.Media.IS_PENDING, 0) }
      for (uri in created) {
        if (resolver.update(uri, completed, null, null) != 1) {
          throw IOException("Could not publish the alarm sound.")
        }
      }
    } catch (error: Exception) {
      // Roll back only the items created by this save.
      for (uri in created.asReversed()) {
        runCatching { resolver.delete(uri, null, null) }.onFailure(error::addSuppressed)
      }
      throw error
    }
    Log.i("TinyVoca", "Saved alarm sound Alarms/=${created[0]} Music/=${created[1]}")
    return title
  }
}
