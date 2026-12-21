/*
 * Copyright 2026 Ridlo Abelian. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0
 */
package com.google.ai.edge.examples.islamic_edge_assistant

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.LogSeverity
import com.google.ai.edge.litertlm.Tool
import com.google.ai.edge.litertlm.ToolParam
import com.google.ai.edge.litertlm.ToolSet
import com.google.ai.edge.litertlm.tool

class IslamicToolSet : ToolSet {
    @Tool(description = "Compute Zakat Mal obligation based on 85-gram gold nisab and 2.5 percent rate.")
    fun computeZakatMal(
        @ToolParam(description = "Net zakatable wealth in IDR") netWealthIdr: Double,
        @ToolParam(description = "Gold price per gram in IDR, default 1500000") goldPricePerGramIdr: Double = 1500000.0,
        @ToolParam(description = "Whether 1 lunar year haul is met") haulMet: Boolean = true,
    ): Map<String, Any> = IslamicSolvers.computeZakatMal(netWealthIdr, goldPricePerGramIdr, haulMet)

    @Tool(description = "Verify whether a Qur'an surah (1..114) and ayah number exist within canonical Hafs bounds.")
    fun verifyQuranCitation(
        @ToolParam(description = "Surah number between 1 and 114") surahNumber: Int,
        @ToolParam(description = "Ayah number within the surah") ayahNumber: Int,
    ): Map<String, Any> = IslamicSolvers.verifyQuranCitation(surahNumber, ayahNumber)
}

suspend fun runIslamicAssistant(modelPath: String, cacheDir: String, userPrompt: String): String {
    Engine.setNativeMinLogSeverity(LogSeverity.ERROR)
    val engineConfig = EngineConfig(modelPath = modelPath, backend = Backend.CPU(), cacheDir = cacheDir)
    val sb = StringBuilder()
    Engine(engineConfig).use { engine ->
        engine.initialize()
        val convConfig = ConversationConfig(
            systemInstruction = Contents.of("You are an offline Islamic Neuro-Symbolic assistant. Always call tools for Zakat and Qur'an verification."),
            tools = listOf(tool(IslamicToolSet())),
            automaticToolCalling = true,
        )
        engine.createConversation(convConfig).use { conv ->
            conv.sendMessageStream(userPrompt).collect { msg ->
                if (msg.finishReason == null) sb.append(msg.toString())
            }
        }
    }
    return sb.toString()
}
