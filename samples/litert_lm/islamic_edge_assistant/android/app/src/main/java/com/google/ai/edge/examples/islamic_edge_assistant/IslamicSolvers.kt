/*
 * Copyright 2026 Ridlo Abelian. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0
 */
package com.google.ai.edge.examples.islamic_edge_assistant

import kotlin.math.roundToLong

object IslamicSolvers {
    val hafsSurahAyahs = intArrayOf(
        7, 286, 200, 176, 120, 165, 206, 75, 129, 109, 123, 111, 43, 52, 99, 128,
        111, 110, 98, 135, 112, 78, 118, 64, 77, 227, 93, 88, 69, 60, 34, 30, 73,
        54, 45, 83, 182, 88, 75, 85, 54, 53, 89, 59, 37, 35, 38, 29, 18, 45, 60,
        49, 62, 55, 78, 96, 29, 22, 24, 13, 14, 11, 11, 18, 12, 12, 30, 52, 52,
        44, 28, 28, 20, 56, 40, 31, 50, 40, 46, 42, 29, 19, 36, 25, 22, 17, 19,
        26, 30, 20, 15, 21, 11, 8, 8, 19, 5, 8, 8, 11, 11, 8, 3, 9, 5, 4, 7, 3,
        6, 3, 5, 4, 5, 6,
    )

    fun computeZakatMal(netWealthIdr: Double, goldPricePerGramIdr: Double = 1500000.0, haulMet: Boolean = true): Map<String, Any> {
        val nisab = 85.0 * goldPricePerGramIdr
        val obligatory = haulMet && netWealthIdr >= nisab
        val zakatDue = if (obligatory) (netWealthIdr * 0.025).roundToLong() else 0L
        return mapOf(
            "nisab_idr" to nisab.roundToLong(),
            "zakat_obligatory" to obligatory,
            "zakat_due_idr" to zakatDue,
        )
    }

    fun verifyQuranCitation(surahNumber: Int, ayahNumber: Int): Map<String, Any> {
        if (surahNumber !in 1..114) {
            return mapOf("valid" to false, "verdict" to "INVALID_SURAH_BOUNDS")
        }
        val maxAyah = hafsSurahAyahs[surahNumber - 1]
        val valid = ayahNumber in 1..maxAyah
        return mapOf(
            "valid" to valid,
            "surah_number" to surahNumber,
            "ayah_number" to ayahNumber,
            "max_ayah" to maxAyah,
            "verdict" to if (valid) "VALID_BOUNDS" else "OUT_OF_BOUNDS",
        )
    }
}
