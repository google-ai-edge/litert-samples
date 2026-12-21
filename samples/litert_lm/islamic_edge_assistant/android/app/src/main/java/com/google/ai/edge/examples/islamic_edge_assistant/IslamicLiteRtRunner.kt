/*
 * Copyright 2026 Ridlo Abelian. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 */
package com.google.ai.edge.examples.islamic_edge_assistant

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment

class IslamicLiteRtRunner(
    context: Context,
    assetModelPath: String,
    useGpuFallbackToCpu: Boolean = true,
) : AutoCloseable {

    private val env = Environment.create(context)
    private val options = if (useGpuFallbackToCpu) {
        CompiledModel.Options(Accelerator.GPU, Accelerator.CPU)
    } else {
        CompiledModel.Options(Accelerator.CPU)
    }

    private val model = CompiledModel.create(context.assets, assetModelPath, options, env)
    private val inputBuffers = model.createInputBuffers()
    private val outputBuffers = model.createOutputBuffers()

    fun runFloat(input: FloatArray): FloatArray {
        inputBuffers[0].writeFloat(input)
        model.run(inputBuffers, outputBuffers)
        return outputBuffers[0].readFloat()
    }

    override fun close() {
        inputBuffers.forEach { it.close() }
        outputBuffers.forEach { it.close() }
        model.close()
        env.close()
    }
}
