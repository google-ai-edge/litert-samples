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

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/** Holds one verified model and an interrupted transfer in the same app storage directory. */
internal class ModelStore(
  private val directory: File,
  private val artifact: Artifact = MODEL,
  private val openConnection: (URL) -> HttpURLConnection = {
    it.openConnection() as HttpURLConnection
  },
) {
  data class Artifact(val name: String, val url: URL, val bytes: Long, val sha256: String)
  enum class Phase { DOWNLOADING, VERIFYING }

  private val model = File(directory, artifact.name)
  private val partial = File(directory, "${artifact.name}.part")
  private val incoming = File(directory, "${artifact.name}.incoming")

  /** Called on startup or after a developer stages a file. */
  fun openLocal(): File? {
    check(directory.isDirectory || directory.mkdirs()) { "Cannot create the model directory." }
    if (incoming.isFile) return commit(incoming)
    if (!model.exists()) return null
    check(isVerified(model)) { "The local model failed size or SHA-256 verification." }
    return model
  }

  /**
   * Resume a partial file only if the server confirms its offset and the exact total size.
   * A full-size partial from a previous attempt goes straight to verification.
   */
  fun download(stopped: () -> Boolean, progress: (Phase, Long) -> Unit): File {
    check(directory.isDirectory || directory.mkdirs()) { "Cannot create the model directory." }
    if (partial.length() > artifact.bytes) {
      check(partial.delete()) { "Cannot remove the oversized partial download." }
    }
    checkActive(stopped)
    val offset = partial.length()
    if (offset < artifact.bytes) {
      checkSpace(artifact.bytes - offset)
      transfer(offset, stopped, progress)
    }
    checkActive(stopped)
    check(partial.length() == artifact.bytes) { "Download ended early. Resume to continue." }
    progress(Phase.VERIFYING, artifact.bytes)
    return commit(partial, stopped)
  }

  private fun transfer(offset: Long, stopped: () -> Boolean, progress: (Phase, Long) -> Unit) {
    check(artifact.url.protocol == "https") { "The download requires HTTPS." }
    val connection = openConnection(artifact.url)
    try {
      connection.connectTimeout = 15_000
      connection.readTimeout = 15_000
      connection.instanceFollowRedirects = true
      connection.setRequestProperty("Accept-Encoding", "identity")
      if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
      checkActive(stopped)
      val status = connection.responseCode
      checkActive(stopped)
      check(connection.url.protocol == "https") { "The download requires HTTPS." }
      val encoding = connection.getHeaderField("Content-Encoding")
      check(encoding == null || encoding.equals("identity", ignoreCase = true)) {
        "The server did not return the model file as stored."
      }
      var written = when (status) {
        HttpURLConnection.HTTP_PARTIAL -> {
          val expectedRange = "bytes $offset-${artifact.bytes - 1}/${artifact.bytes}"
          check(connection.getHeaderField("Content-Range") == expectedRange) {
            "The server returned an unexpected download range."
          }
          offset
        }
        HttpURLConnection.HTTP_OK -> 0L
        else -> throw IOException("Download returned HTTP $status.")
      }
      val expected = artifact.bytes - written
      val length = connection.getHeaderField("Content-Length")
      check(
        if (status == HttpURLConnection.HTTP_OK) length?.toLongOrNull() == expected
        else length == null || length.toLongOrNull() == expected
      ) { "The server reported an unexpected model size." }

      // A server that ignores Range can start over. The partial's old bytes are then reclaimed.
      checkSpace(expected, reclaimable = if (written == 0L) offset else 0L)
      progress(Phase.DOWNLOADING, written)
      connection.inputStream.use { input ->
        FileOutputStream(partial, written > 0L).use { output ->
          val buffer = ByteArray(64 * 1024)
          var lastReport = System.nanoTime()
          while (true) {
            checkActive(stopped)
            val size = input.read(buffer)
            if (size < 0) break
            checkActive(stopped)
            check(written + size <= artifact.bytes) { "Download exceeds the expected model size." }
            output.write(buffer, 0, size)
            written += size
            val now = System.nanoTime()
            if (now - lastReport >= 200_000_000) {
              progress(Phase.DOWNLOADING, written)
              lastReport = now
            }
          }
          output.fd.sync()
        }
      }
    } finally {
      connection.disconnect()
    }
  }

  private fun checkSpace(required: Long, reclaimable: Long = 0) {
    check(directory.usableSpace >= required - reclaimable) {
      "There is not enough free space for the model download."
    }
  }

  private fun commit(candidate: File, stopped: () -> Boolean = { false }): File {
    if (!isVerified(candidate, stopped)) {
      // A candidate that failed verification is useless. Remove a staged file too, or every launch would fail on it again.
      if (candidate == partial || candidate == incoming) candidate.delete()
      error("The model failed size or SHA-256 verification.")
    }
    checkActive(stopped)
    // Source and destination are in the same directory and filesystem.
    check(candidate.renameTo(model)) { "Cannot move the verified model into place." }
    return model
  }

  private fun isVerified(file: File, stopped: () -> Boolean = { false }): Boolean {
    if (!file.isFile || file.length() != artifact.bytes) return false
    val digest = MessageDigest.getInstance("SHA-256")
    var bytes = 0L
    file.inputStream().buffered().use { input ->
      val buffer = ByteArray(64 * 1024)
      while (true) {
        checkActive(stopped)
        val size = input.read(buffer)
        if (size < 0) break
        digest.update(buffer, 0, size)
        bytes += size
      }
    }
    return bytes == artifact.bytes &&
      digest.digest().joinToString("") { "%02x".format(it) } == artifact.sha256
  }

  private fun checkActive(stopped: () -> Boolean) {
    if (stopped()) throw DownloadPaused()
  }

  class DownloadPaused : IOException()

  companion object {
    private const val NAME = "Hy-MT3-1.8B_int8.litertlm"
    // The model's byte size and SHA-256 are pinned to this Hub revision.
    private const val REVISION = "e5979123dc5c341fe7a1247585aa62109ee3b92b"
    val MODEL = Artifact(
      NAME,
      URL("https://huggingface.co/litert-community/Hy-MT3-1.8B/resolve/$REVISION/$NAME"),
      1_827_115_008L,
      "3f85ee21ad6b1b86991a5510ec4669098cea54763a9c46b6aad4d8936d265963",
    )
  }
}
