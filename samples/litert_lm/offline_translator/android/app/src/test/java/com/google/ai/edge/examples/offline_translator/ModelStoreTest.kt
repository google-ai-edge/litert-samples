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

import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelStoreTest {
  @get:Rule val folder = TemporaryFolder()

  private val bytes = "verified model bytes".toByteArray()
  private val artifact = ModelStore.Artifact(
    "test.model",
    URL("https://example.invalid/test.model"),
    bytes.size.toLong(),
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) },
  )
  private val partial get() = File(folder.root, "${artifact.name}.part")
  private val incoming get() = File(folder.root, "${artifact.name}.incoming")
  private val model get() = File(folder.root, artifact.name)

  @Test
  fun pinsTheModelUrlToAHubCommit() {
    val url = ModelStore.MODEL.url
    assertEquals("https", url.protocol)
    assertEquals("huggingface.co", url.host)
    val path = Regex("""/litert-community/Hy-MT3-1\.8B/resolve/[0-9a-f]{40}/Hy-MT3-1\.8B_int8\.litertlm""")
    assertTrue("Expected a commit-pinned model path: ${url.path}", path.matches(url.path))
  }

  @Test
  fun openingAnEmptyStoreCreatesTheModelDirectory() {
    val modelDirectory = File(folder.root, "models")
    val store = ModelStore(modelDirectory, artifact) { error("Unexpected network request") }
    assertFalse(modelDirectory.exists())
    assertNull(store.openLocal())
    assertTrue(modelDirectory.isDirectory)
  }

  @Test
  fun openingTheStoreReportsDirectoryCreationFailure() {
    val modelDirectory = folder.newFile("models")
    val store = ModelStore(modelDirectory, artifact) { error("Unexpected network request") }
    val failure = assertThrows(IllegalStateException::class.java) { store.openLocal() }
    assertEquals("Cannot create the model directory.", failure.message)
  }

  @Test
  fun verifiesAFullDownloadAndTheLocalFile() {
    val server = response(200)
    val store = store(server)
    val phases = mutableListOf<ModelStore.Phase>()
    assertNull(store.openLocal())
    assertEquals(model, store.download({ false }) { phase, _ -> phases.add(phase) })
    assertEquals(listOf(ModelStore.Phase.DOWNLOADING, ModelStore.Phase.VERIFYING), phases)
    assertArrayEquals(bytes, model.readBytes())
    assertFalse(partial.exists())
    assertTrue(server.disconnected)
    assertEquals("identity", server.getRequestProperty("Accept-Encoding"))
    assertEquals(model, store.openLocal())
    model.writeBytes(ByteArray(bytes.size))
    assertThrows(IllegalStateException::class.java) { store.openLocal() }
  }

  @Test
  fun resumesAnInterruptedTransferAfterCheckingItsRange() {
    partial.writeBytes(bytes.copyOfRange(0, 5))
    val server = response(206, bytes.copyOfRange(5, bytes.size), "bytes 5-${bytes.lastIndex}/${bytes.size}")
    assertEquals(model, store(server).download({ false }) { _, _ -> })
    assertEquals("bytes=5-", server.getRequestProperty("Range"))
    assertArrayEquals(bytes, model.readBytes())
  }

  @Test
  fun handlesAServerThatIgnoresRange() {
    partial.writeBytes(ByteArray(5))
    val server = response(200)
    assertEquals(model, store(server).download({ false }) { _, _ -> })
    assertEquals("bytes=5-", server.getRequestProperty("Range"))
    assertArrayEquals(bytes, model.readBytes())
  }

  @Test
  fun refusesAnUnexpectedRangeOrSizeBeforeReadingTheBody() {
    val initial = bytes.copyOfRange(0, 5)
    partial.writeBytes(initial)
    val misaligned = response(206, bytes.copyOfRange(5, bytes.size), "bytes 4-${bytes.lastIndex}/${bytes.size}")
    val wrongSize = response(200, bytes.copyOfRange(0, 6), advertisedSize = 7)
    for (server in listOf(misaligned, wrongSize)) {
      assertThrows(IllegalStateException::class.java) {
        store(server).download({ false }) { _, _ -> }
      }
      assertFalse(server.bodyRead)
      assertArrayEquals(initial, partial.readBytes())
      assertFalse(model.exists())
    }
  }

  @Test
  fun savesAShortTransferButDiscardsACorruptCompletedDownload() {
    val short = response(200, bytes.copyOfRange(0, 5), advertisedSize = bytes.size)
    assertThrows(IllegalStateException::class.java) { store(short).download({ false }) { _, _ -> } }
    assertEquals(5L, partial.length())
    val corrupt = response(206, ByteArray(bytes.size - 5), "bytes 5-${bytes.lastIndex}/${bytes.size}")
    assertThrows(IllegalStateException::class.java) { store(corrupt).download({ false }) { _, _ -> } }
    assertFalse(partial.exists())
    assertFalse(model.exists())
  }

  @Test
  fun verifiesStagedAndAlreadyCompletePartialFilesWithoutANetworkRequest() {
    val store = ModelStore(folder.root, artifact) { error("Unexpected network request") }
    incoming.writeBytes(ByteArray(bytes.size))
    assertThrows(IllegalStateException::class.java) { store.openLocal() }
    assertFalse(model.exists())
    incoming.writeBytes(bytes)
    assertEquals(model, store.openLocal())
    assertFalse(incoming.exists())
    assertTrue(model.delete())

    partial.writeBytes(bytes)
    assertEquals(model, store.download({ false }) { _, _ -> })
    assertArrayEquals(bytes, model.readBytes())
  }

  @Test
  fun aStagedFileThatFailsVerificationIsRemovedSoLaterLaunchesAreClean() {
    val store = ModelStore(folder.root, artifact) { error("Unexpected network request") }
    incoming.writeBytes(ByteArray(bytes.size))
    assertThrows(IllegalStateException::class.java) { store.openLocal() }
    assertFalse(incoming.exists())
    assertFalse(model.exists())
    assertNull(store.openLocal())
    partial.writeBytes(bytes)
    assertEquals(model, store.download({ false }) { _, _ -> })
    assertEquals(model, store.openLocal())
  }

  @Test
  fun pausingLeavesThePartialInPlace() {
    partial.writeBytes(bytes.copyOfRange(0, 5))
    val store = ModelStore(folder.root, artifact) { throw IOException("Unexpected network request") }
    assertThrows(ModelStore.DownloadPaused::class.java) { store.download({ true }) { _, _ -> } }
    assertEquals(5L, partial.length())
    assertFalse(model.exists())
  }

  private fun store(server: FakeConnection) = ModelStore(folder.root, artifact) { server }

  private fun response(
    status: Int,
    body: ByteArray = bytes,
    range: String? = null,
    advertisedSize: Int = body.size,
  ) = FakeConnection(status, body, range, advertisedSize)

  private class FakeConnection(
    private val status: Int,
    private val body: ByteArray,
    private val range: String?,
    private val advertisedSize: Int,
  ) : HttpURLConnection(URL("https://example.invalid/test.model")) {
    var bodyRead = false
    var disconnected = false
    override fun connect() = Unit
    override fun usingProxy() = false
    override fun disconnect() { disconnected = true }
    override fun getResponseCode() = status
    override fun getHeaderField(name: String) = when (name) {
      "Content-Range" -> range
      "Content-Length" -> advertisedSize.toString()
      else -> null
    }
    override fun getInputStream(): ByteArrayInputStream {
      bodyRead = true
      return ByteArrayInputStream(body)
    }
  }
}
