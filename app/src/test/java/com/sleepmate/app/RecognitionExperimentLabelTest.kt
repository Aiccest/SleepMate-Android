package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Test

class RecognitionExperimentLabelTest {
    @Test
    fun storedEyeLabelsRoundTrip() {
        SampleEyeLabel.entries.forEach { label ->
            assertEquals(label, SampleEyeLabel.fromStored(label.storedValue))
        }
    }

    @Test
    fun lightingConditionsRoundTrip() {
        SampleLightingCondition.entries.forEach { condition ->
            assertEquals(
                condition,
                SampleLightingCondition.fromStored(condition.storedValue)
            )
        }
    }

    @Test
    fun missingOrUnknownStoredLabelRemainsUncertain() {
        assertEquals(SampleEyeLabel.UNCERTAIN, SampleEyeLabel.fromStored(null))
        assertEquals(SampleEyeLabel.UNCERTAIN, SampleEyeLabel.fromStored("UNRECOGNIZED"))
        assertEquals(SampleLightingCondition.OTHER, SampleLightingCondition.fromStored(null))
    }
}
