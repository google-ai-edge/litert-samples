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
import java.net.InetAddress
import java.net.ServerSocket
import kotlin.concurrent.thread
import kotlin.random.Random
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class HubFileDownloaderTest {
  @Rule @JvmField val tempFolder = TemporaryFolder()

  private val content = Random(3).nextBytes(300_000)
  private lateinit var server: ServerSocket
  /** How the fake server answers: honor ranges, send only this many bytes, and what it saw. */
  @Volatile private var honorRange = true
  @Volatile private var truncateAt = -1
  private val ranges = mutableListOf<String?>()

  /** A one-file HTTP/1.1 server: one request per connection, `Connection: close`. */
  @Before
  fun startServer() {
    server = ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))
    thread(isDaemon = true) {
      while (!server.isClosed) {
        val socket =
          try {
            server.accept()
          } catch (e: IOException) {
            break
          }
        socket.use { s ->
          val reader = s.getInputStream().bufferedReader(Charsets.ISO_8859_1)
          val requestLine = reader.readLine() ?: return@use
          var range: String? = null
          while (true) {
            val line = reader.readLine() ?: break
            if (line.isEmpty()) break
            if (line.startsWith("Range:", ignoreCase = true)) {
              range = line.substringAfter(":").trim()
            }
          }
          synchronized(ranges) { ranges.add(range) }
          val out = s.getOutputStream()
          if (!requestLine.startsWith("GET /org/model/resolve/abc123/model.tflite ")) {
            val notFound = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n"
            out.write("${notFound}Connection: close\r\n\r\n".toByteArray())
            return@use
          }
          var start = 0
          val headers = StringBuilder()
          if (range != null && honorRange) {
            start = range.removePrefix("bytes=").removeSuffix("-").toInt()
            headers.append("HTTP/1.1 206 Partial Content\r\n")
            headers.append("Content-Range: bytes $start-${content.size - 1}/${content.size}\r\n")
          } else {
            headers.append("HTTP/1.1 200 OK\r\n")
          }
          headers.append("Content-Length: ${content.size - start}\r\nConnection: close\r\n\r\n")
          out.write(headers.toString().toByteArray(Charsets.ISO_8859_1))
          val end = if (truncateAt >= 0) minOf(truncateAt, content.size) else content.size
          try {
            out.write(content, start, maxOf(0, end - start))
            out.flush()
          } catch (e: IOException) {
            // The client may have given up: nothing to do.
          }
        }
      }
    }
  }

  @After
  fun stopServer() {
    server.close()
  }

  private fun downloader() =
    HubFileDownloader(
      repo = "org/model",
      revision = "abc123",
      connectTimeoutMs = 2000,
      readTimeoutMs = 2000,
      baseUrl = "http://127.0.0.1:${server.localPort}",
    )

  @Test
  fun fetch_writesTheWholeFileAndChecksItsSize() {
    val dest = File(tempFolder.root, "m/model.tflite")
    downloader().fetch("model.tflite", dest, content.size.toLong())
    assertArrayEquals(content, dest.readBytes())
    assertFalse(File(dest.path + ".part").exists())
    // A file of the right size is not downloaded again.
    downloader().fetch("model.tflite", dest, content.size.toLong())
    assertEquals(1, ranges.size)
  }

  @Test
  fun fetch_resumesAPartFileWithARangeRequest() {
    val dest = File(tempFolder.root, "model.tflite")
    File(dest.path + ".part").writeBytes(content.copyOf(123_456))
    downloader().fetch("model.tflite", dest, content.size.toLong())
    assertEquals(listOf<String?>("bytes=123456-"), ranges)
    assertArrayEquals(content, dest.readBytes())
  }

  @Test
  fun fetch_startsOverWhenTheServerIgnoresTheRange() {
    honorRange = false
    val dest = File(tempFolder.root, "model.tflite")
    File(dest.path + ".part").writeBytes(ByteArray(1000) { 7 })
    downloader().fetch("model.tflite", dest, content.size.toLong())
    assertArrayEquals(content, dest.readBytes())
  }

  @Test
  fun fetch_keepsACutDownloadAsAPartFileAndResumesIt() {
    truncateAt = 100_000
    val dest = File(tempFolder.root, "model.tflite")
    try {
      downloader().fetch("model.tflite", dest, content.size.toLong())
      fail("a cut download must fail")
    } catch (e: IOException) {
      assertTrue(e.message, e.message!!.isNotEmpty())
    }
    assertFalse("a cut download never passes for the file", dest.exists())
    val part = File(dest.path + ".part")
    assertTrue(part.length() in 1..100_000L)
    truncateAt = -1
    downloader().fetch("model.tflite", dest, content.size.toLong())
    assertArrayEquals(content, dest.readBytes())
  }

  @Test
  fun fetch_replacesAFileOfTheWrongSize() {
    val dest = File(tempFolder.root, "model.tflite")
    dest.writeBytes(ByteArray(10))
    downloader().fetch("model.tflite", dest, content.size.toLong())
    assertArrayEquals(content, dest.readBytes())
  }

  @Test
  fun fetch_refusesAServerFileOfAnotherSize() {
    val dest = File(tempFolder.root, "model.tflite")
    try {
      downloader().fetch("model.tflite", dest, content.size.toLong() - 1)
      fail("a larger file must fail")
    } catch (e: IOException) {
      assertFalse(dest.exists())
    }
  }

  @Test
  fun fetchAll_reportsProgressOverAllFiles() {
    val folder = tempFolder.newFolder("all")
    File(folder, "tokenizer.json").writeBytes(ByteArray(5))
    var last = 0L
    val files =
      downloader().fetchAll(
        folder,
        mapOf("tokenizer.json" to 5L, "model.tflite" to content.size.toLong()),
        progress = { _, _, _, all, total ->
          assertEquals(content.size + 5L, total)
          last = all
        },
      )
    assertEquals(content.size + 5L, last)
    assertEquals(setOf("tokenizer.json", "model.tflite"), files.keys)
  }
}
