/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.examples.asr

import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import kotlin.coroutines.cancellation.CancellationException

/**
 * Downloads files of one revision of a Hugging Face model repo and checks each file's size.
 *
 * A file is written to `<name>.part` and renamed once it has its expected size, so a cut download
 * never passes for a whole file. The next call resumes a `.part` file with an HTTP range request; a
 * file of the wrong size is deleted and downloaded again.
 */
class HubFileDownloader(
  private val repo: String,
  private val revision: String,
  private val connectTimeoutMs: Int = 15_000,
  private val readTimeoutMs: Int = 30_000,
  private val baseUrl: String = "https://huggingface.co",
  private val openConnection: (URL) -> HttpURLConnection = {
    it.openConnection() as HttpURLConnection
  },
) {
  /** Progress over the files of one [fetchAll] call, in bytes. */
  fun interface Progress {
    fun onProgress(
      fileName: String,
      fileBytes: Long,
      fileTotal: Long,
      allBytes: Long,
      allTotal: Long,
    )
  }

  fun urlOf(fileName: String) = "$baseUrl/$repo/resolve/$revision/$fileName"

  /**
   * Makes sure every file of [expectedBytes] (file name to size) is in [folder] with its size,
   * downloading what is missing. [isCancelled] is polled between reads.
   */
  fun fetchAll(
    folder: File,
    expectedBytes: Map<String, Long>,
    progress: Progress = Progress { _, _, _, _, _ -> },
    isCancelled: () -> Boolean = { false },
  ): Map<String, File> {
    folder.mkdirs()
    val allTotal = expectedBytes.values.sum()
    val missing = expectedBytes.filter { (name, size) -> File(folder, name).length() != size }
    val needed = missing.entries.sumOf { (name, size) -> size - partLength(folder, name, size) }
    if (needed > 0 && folder.usableSpace < needed + FREE_SPACE_MARGIN) {
      throw IOException(
        "Not enough free space: the model needs ${mb(needed + FREE_SPACE_MARGIN)} MB, " +
          "the phone has ${mb(folder.usableSpace)} MB free."
      )
    }
    var doneBefore = expectedBytes.entries.sumOf { (name, size) ->
      if (name in missing) 0L else size
    }
    val files = LinkedHashMap<String, File>()
    for ((name, size) in expectedBytes) {
      val file = File(folder, name)
      if (name in missing) {
        val base = doneBefore
        fetch(name, file, size, isCancelled) { got ->
          progress.onProgress(name, got, size, base + got, allTotal)
        }
      }
      doneBefore += if (name in missing) size else 0L
      files[name] = file
    }
    return files
  }

  /** Downloads one file to [dest] unless it is there with [expectedBytes] bytes. */
  fun fetch(
    fileName: String,
    dest: File,
    expectedBytes: Long,
    isCancelled: () -> Boolean = { false },
    onBytes: (Long) -> Unit = {},
  ) {
    if (dest.length() == expectedBytes) return
    if (dest.exists()) {
      dest.delete()
    }
    val part = File(dest.path + ".part")
    if (part.length() > expectedBytes) {
      part.delete()
    }
    dest.parentFile?.mkdirs()

    var start = part.length()
    if (start == expectedBytes) {
      if (!part.renameTo(dest)) throw IOException("Could not rename $part to $dest")
      return
    }
    val connection = openConnection(URL(urlOf(fileName)))
    try {
      connection.connectTimeout = connectTimeoutMs
      connection.readTimeout = readTimeoutMs
      connection.instanceFollowRedirects = true
      if (start > 0) {
        connection.setRequestProperty("Range", "bytes=$start-")
      }
      val code = connection.responseCode
      when {
        code == HttpURLConnection.HTTP_PARTIAL && start > 0 -> {
          val range = connection.getHeaderField("Content-Range") ?: ""
          if (!range.startsWith("bytes $start-")) {
            part.delete()
            throw IOException("$fileName: the server resumed at the wrong place ($range).")
          }
        }
        code == HttpURLConnection.HTTP_OK -> start = 0 // The server sent the whole file.
        else ->
          throw IOException("$fileName: HTTP $code from ${connection.url.host}.")
      }
      run {
        RandomAccessFile(part, "rw").use { out ->
          out.setLength(start)
          out.seek(start)
          connection.inputStream.use { input ->
            val buffer = ByteArray(1 shl 20)
            var got = start
            onBytes(got)
            while (true) {
              if (isCancelled()) throw CancellationException("Download of $fileName cancelled")
              val n =
                try {
                  input.read(buffer)
                } catch (e: IOException) {
                  // The network went away mid-file: the part file keeps what came.
                  throw IOException(
                    "$fileName stopped at ${mb(got)} of ${mb(expectedBytes)} MB " +
                      "(${e.message ?: e.javaClass.simpleName}).",
                    e,
                  )
                }
              if (n < 0) break
              if (got + n > expectedBytes) {
                part.delete()
                throw IOException("$fileName is larger than its expected $expectedBytes bytes.")
              }
              out.write(buffer, 0, n)
              got += n
              onBytes(got)
            }
          }
        }
      }
    } finally {
      connection.disconnect()
    }
    val got = part.length()
    if (got != expectedBytes) {
      // Keep a short part file: the next call resumes it.
      throw IOException("$fileName stopped at ${mb(got)} of ${mb(expectedBytes)} MB.")
    }
    if (!part.renameTo(dest)) throw IOException("Could not rename $part to $dest")
  }

  private fun partLength(folder: File, name: String, size: Long): Long {
    val length = File(folder, "$name.part").length()
    return if (length <= size) length else 0L
  }

  companion object {
    /** Space left free after the download, for the app and the system. */
    const val FREE_SPACE_MARGIN = 200L * 1024 * 1024

    fun mb(bytes: Long) = bytes / (1024 * 1024)
  }
}
