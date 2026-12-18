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
// Kotlin port of dizione src/dizione/g2p.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipInputStream
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.math.tanh

internal class GraphemeModel(settings: Map<String, Any?>, archive: InputStream) {
    private val letters = settings.getValue("letters").string()
    private val symbols = settings.getValue("symbols").array().map { it.string() }
    private val slots = settings.getValue("slots").int()
    private val convs = settings.getValue("convs").int()
    private val layers = settings.getValue("layers").int()
    private val tensors = readNpz(archive)

    fun spellable(word: String): String = word.lowercase().nfkd().filter { it in letters }.trim('\'')

    fun predict(word: String): MutableList<String> {
        val spelling = spellable(word)
        if (spelling.isEmpty()) return mutableListOf()
        val embedding = tensors.getValue("embed__weight")
        val slot = tensors.getValue("slot")
        val width = embedding.shape[1]
        val rows = spelling.length * slots
        var x = Array(rows) { frame ->
            val letter = letters.indexOf(spelling[frame / slots]) + 1
            FloatArray(width) { column ->
                embedding.data[letter * width + column] + slot.data[(frame % slots) * width + column]
            }
        }
        for (block in 0 until convs) {
            val normed = normalize(x, tensor("norms__${block}__weight"), tensor("norms__${block}__bias"))
            val layer = convolution(normed, tensors.getValue("convs__${block}__weight"), tensor("convs__${block}__bias"))
            for (frame in x.indices) {
                for (channel in x[frame].indices) x[frame][channel] += maxOf(layer[frame][channel], 0f)
            }
        }
        for (layer in 0 until layers) {
            val forward = gru(x, layer, false)
            val backward = gru(x, layer, true)
            x = Array(rows) { frame -> forward[frame] + backward[frame] }
        }
        val output = tensors.getValue("out__weight")
        val outputBias = tensor("out__bias")
        val logits = FloatArray(output.shape[0])
        val phones = ArrayList<String>()
        var previous = 0
        for (frame in x) {
            affine(frame, output, outputBias, logits)
            var label = 0
            for (index in 1 until logits.size) {
                if (logits[index] > logits[label]) label = index
            }
            if (label != previous && label != 0) phones.add(symbols[label - 1])
            previous = label
        }
        return phones
    }

    private fun tensor(name: String): FloatArray = tensors.getValue(name).data

    private fun affine(input: FloatArray, weights: Tensor, bias: FloatArray, output: FloatArray) {
        val values = weights.data
        val width = weights.shape[1]
        for (row in output.indices) {
            val offset = row * width
            var sum = 0f
            for (column in 0 until width) sum += input[column] * values[offset + column]
            output[row] = sum + bias[row]
        }
    }

    private fun gru(x: Array<FloatArray>, layer: Int, reverse: Boolean): Array<FloatArray> {
        val suffix = if (reverse) "_reverse" else ""
        val inputWeight = tensors.getValue("gru__weight_ih_l$layer$suffix")
        val stateWeight = tensors.getValue("gru__weight_hh_l$layer$suffix")
        val inputBias = tensor("gru__bias_ih_l$layer$suffix")
        val stateBias = tensor("gru__bias_hh_l$layer$suffix")
        val size = stateWeight.shape[1]
        val out = Array(x.size) { FloatArray(size) }
        val input = FloatArray(3 * size)
        val recurrent = FloatArray(3 * size)
        var state = FloatArray(size)
        for (position in x.indices) {
            val time = if (reverse) x.lastIndex - position else position
            affine(x[time], inputWeight, inputBias, input)
            affine(state, stateWeight, stateBias, recurrent)
            val row = out[time]
            for (i in 0 until size) {
                val reset = sigmoid(input[i] + recurrent[i])
                val update = sigmoid(input[size + i] + recurrent[size + i])
                val candidate = tanh((input[2 * size + i] + reset * recurrent[2 * size + i]).toDouble()).toFloat()
                row[i] = (1f - update) * candidate + update * state[i]
            }
            state = row
        }
        return out
    }

    private fun sigmoid(value: Float): Float = 1f / (1f + exp((-value).toDouble()).toFloat())

    private fun normalize(x: Array<FloatArray>, weights: FloatArray, bias: FloatArray): Array<FloatArray> =
        Array(x.size) { frame ->
            val row = x[frame]
            var sum = 0f
            for (value in row) sum += value
            val mean = sum / row.size
            var squares = 0f
            for (value in row) {
                val delta = value - mean
                squares += delta * delta
            }
            val scale = sqrt(squares / row.size + 1e-5f)
            FloatArray(row.size) { column -> (row[column] - mean) / scale * weights[column] + bias[column] }
        }

    private fun convolution(x: Array<FloatArray>, weights: Tensor, bias: FloatArray): Array<FloatArray> {
        val (outputs, inputs, kernel) = weights.shape
        val pad = kernel / 2
        return Array(x.size) { frame ->
            FloatArray(outputs) { output ->
                var value = bias[output]
                for (k in 0 until kernel) {
                    val row = x.getOrNull(frame + k - pad) ?: continue
                    var sum = 0f
                    for (input in 0 until inputs) {
                        sum += row[input] * weights.data[(output * inputs + input) * kernel + k]
                    }
                    value += sum
                }
                value
            }
        }
    }
}

private data class Tensor(val shape: IntArray, val data: FloatArray)

private fun readNpz(stream: InputStream): Map<String, Tensor> = ZipInputStream(stream.buffered()).use { zip ->
    buildMap {
        while (true) {
            val entry = zip.nextEntry ?: break
            require(!entry.isDirectory && entry.name.endsWith(".npy")) { "Unexpected NPZ entry ${entry.name}" }
            val key = entry.name.removeSuffix(".npy")
            require(key !in this) { "Repeated NPZ tensor $key" }
            put(key, readNpy(zip.readBytes()))
            zip.closeEntry()
        }
    }
}

private val npyMagic = byteArrayOf(0x93.toByte(), 0x4e, 0x55, 0x4d, 0x50, 0x59)
private val npyShape = Regex("""['"]shape['"]:\s*\(([^)]*)\)""")
private val npyFloat = Regex("""['"]descr['"]:\s*['"]<f4['"]""")
private val npyRowMajor = Regex("""['"]fortran_order['"]:\s*False""")

private fun readNpy(bytes: ByteArray): Tensor {
    require(bytes.size >= 10 && npyMagic.indices.all { bytes[it] == npyMagic[it] }) { "Invalid NPY magic" }
    val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    buffer.position(8)
    val headerLength = when (val version = bytes[6].toInt()) {
        1 -> buffer.short.toInt() and 0xffff
        2, 3 -> buffer.int
        else -> error("Unsupported NPY version $version")
    }
    require(headerLength in 1..buffer.remaining()) { "Invalid NPY header size" }
    val header = ByteArray(headerLength).also { buffer.get(it) }.toString(Charsets.UTF_8)
    require(npyFloat.containsMatchIn(header) && npyRowMajor.containsMatchIn(header)) {
        "Expected row-major little-endian float32 tensor"
    }
    val shape = requireNotNull(npyShape.find(header)) { "Missing NPY shape" }.g(1)
        .split(',').mapNotNull { it.trim().takeIf(String::isNotEmpty)?.toInt() }.toIntArray()
    require(shape.isNotEmpty() && shape.all { it > 0 }) { "Invalid NPY shape" }
    var count = 1
    for (dimension in shape) {
        require(dimension <= Int.MAX_VALUE / count) { "NPY shape overflows" }
        count *= dimension
    }
    require(buffer.remaining() % 4 == 0 && count == buffer.remaining() / 4) { "NPY payload size does not match its shape" }
    val data = FloatArray(count)
    buffer.asFloatBuffer().get(data)
    return Tensor(shape, data)
}
