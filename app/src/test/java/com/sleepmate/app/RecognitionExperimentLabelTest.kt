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
    fun missingOrUnknownStoredLabelRemainsUncertain() {
        assertEquals(SampleEyeLabel.UNCERTAIN, SampleEyeLabel.fromStored(null))
        assertEquals(SampleEyeLabel.UNCERTAIN, SampleEyeLabel.fromStored("UNRECOGNIZED"))
    }
}
