package com.nitinjugal.kycstack

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ExampleUnitTest {

    @Test
    fun orderModes_matchDesktopApiValues() {
        assertEquals("auto_graph", OrderMode.AUTO_GRAPH.apiValue)
        assertEquals("left_to_right", OrderMode.LEFT_TO_RIGHT.apiValue)
        assertEquals("largest_is_selfie", OrderMode.LARGEST_IS_MASTER.apiValue)
    }

    @Test
    fun resolutionOptions_includeAllModes() {
        val values = ResolutionOption.entries.map { it.value }
        assertTrue(values.containsAll(listOf("auto", "skip", "240", "360", "460", "640")))
    }

    @Test
    fun relearnState_defaultsToNeutralOffsets() {
        val state = RelearnState()
        assertEquals(0, state.confirmedSameCount)
        assertEquals(0, state.confirmedDiffCount)
        assertEquals(0f, state.adaBiasOffset, 0.0001f)
        assertEquals(0f, state.zoneBiasOffset, 0.0001f)
    }
}
