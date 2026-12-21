/*
 * Copyright 2026 Ridlo Abelian. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0
 */
package com.google.ai.edge.examples.islamic_edge_assistant

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class IslamicToolSetTest {
    @Test
    fun hafsTotalIs6236() {
        assertEquals(114, IslamicSolvers.hafsSurahAyahs.size)
        assertEquals(6236, IslamicSolvers.hafsSurahAyahs.sum())
    }

    @Test
    fun zakatMalAboveAndBelowNisab() {
        val above = IslamicSolvers.computeZakatMal(200_000_000.0, 1_500_000.0, true)
        assertEquals(true, above["zakat_obligatory"])
        assertEquals(5_000_000L, above["zakat_due_idr"])
        val below = IslamicSolvers.computeZakatMal(50_000_000.0, 1_500_000.0, true)
        assertEquals(false, below["zakat_obligatory"])
        assertEquals(0L, below["zakat_due_idr"])
    }

    @Test
    fun quranCitationBoundsValidAndInvalid() {
        assertTrue(IslamicSolvers.verifyQuranCitation(2, 255)["valid"] as Boolean)
        val bad = IslamicSolvers.verifyQuranCitation(2, 300)
        assertFalse(bad["valid"] as Boolean)
        assertEquals("OUT_OF_BOUNDS", bad["verdict"])
    }
}
