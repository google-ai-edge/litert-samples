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

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlinx.coroutines.channels.ReceiveChannel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive

/** Streams mono PCM in bounded writes so cancellation can flush it promptly. */
internal object PcmPlayer {
  private const val WRITE_SAMPLES = SAMPLE_RATE / 20

  data class Chunk(val pcm: FloatArray, val displayAt: (Long) -> PlaybackDisplay)

  private data class SubmittedChunk(val chunk: Chunk, val start: Long) {
    val end: Long get() = start + chunk.pcm.size
  }

  suspend fun play(
    chunks: ReceiveChannel<Chunk>,
    onFirstPlayback: () -> Unit = {},
    reportDisplay: (PlaybackDisplay) -> Unit,
  ) {
    // Wait for the first sentence before opening the track. Keep it for the whole request.
    val first = chunks.receiveCatching().getOrNull() ?: return
    val channel = AudioFormat.CHANNEL_OUT_MONO
    val encoding = AudioFormat.ENCODING_PCM_FLOAT
    val minBytes = AudioTrack.getMinBufferSize(SAMPLE_RATE, channel, encoding)
    check(minBytes > 0) { "The phone could not open the audio output." }
    val track = AudioTrack.Builder()
      .setAudioAttributes(
        AudioAttributes.Builder()
          .setUsage(AudioAttributes.USAGE_MEDIA)
          .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
          .build()
      )
      .setAudioFormat(
        AudioFormat.Builder().setSampleRate(SAMPLE_RATE).setChannelMask(channel).setEncoding(encoding).build()
      )
      .setTransferMode(AudioTrack.MODE_STREAM)
      .setBufferSizeInBytes(maxOf(minBytes, WRITE_SAMPLES * Float.SIZE_BYTES))
      .build()

    try {
      check(track.state == AudioTrack.STATE_INITIALIZED) { "The phone could not open the audio output." }
      val job = currentCoroutineContext()
      val submitted = ArrayDeque<SubmittedChunk>()
      var writing: Chunk? = first
      var offset = 0
      var written = 0L
      var started = false
      var reportedStart = false
      while (true) {
        job.ensureActive()
        // Refill across sentence boundaries before waiting for more space.
        while (true) {
          job.ensureActive()
          val chunk = writing ?: chunks.tryReceive().getOrNull() ?: break
          writing = chunk
          val count = minOf(WRITE_SAMPLES, chunk.pcm.size - offset)
          val sent = track.write(chunk.pcm, offset, count, AudioTrack.WRITE_NON_BLOCKING)
          check(sent >= 0) { "The phone could not play the audio." }
          if (sent == 0) break
          if (offset == 0) submitted.addLast(SubmittedChunk(chunk, written))
          written += sent
          offset += sent
          if (offset == chunk.pcm.size) {
            writing = null
            offset = 0
          }
        }
        if (!started && written > 0) {
          track.play()
          started = true
        }

        val played = track.playbackHeadPosition.toLong() and 0xffff_ffffL
        if (!reportedStart && played > 0) {
          onFirstPlayback()
          reportedStart = true
        }
        while (submitted.size > 1 && played >= submitted.first().end) {
          submitted.removeFirst()
        }
        submitted.firstOrNull()?.let { reportDisplay(it.chunk.displayAt(played - it.start)) }

        if (played >= written && writing == null) {
          // The model is behind or finished. Wait without inserting silence into the track.
          writing = chunks.receiveCatching().getOrNull() ?: break
        } else {
          delay(5)
        }
      }
    } finally {
      try {
        if (track.playState == AudioTrack.PLAYSTATE_PLAYING) track.pause()
        track.flush()
      } finally {
        track.release()
      }
    }
  }
}
