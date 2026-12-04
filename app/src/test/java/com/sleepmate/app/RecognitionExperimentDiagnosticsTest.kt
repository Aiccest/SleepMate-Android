package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RecognitionExperimentDiagnosticsTest {
    private val report = EnhancementConsistencyReport(
        result = EnhancementConsistency.ENHANCED_INVALID,
        faceIou = null,
        faceDetectionAgreement = null,
        leftEye = null,
        rightEye = null,
        recognitionComparable = false,
        diagnostic = "enhanced detector failed"
    )

    @Test
    fun enhancedDetectionFailureIsPreservedSeparatelyFromRecognitionComparison() {
        val result = RecognitionVariantResult(
            variantName = "Gamma + CLAHE",
            report = report,
            originalLeftCorrect = true,
            enhancedLeftCorrect = null,
            originalRightCorrect = true,
            enhancedRightCorrect = null,
            processingNanos = 42_000_000L,
            enhancedFaceCount = null,
            enhancedEligibleFaceCount = null,
            enhancedDetectionError = "MlKitException: detector unavailable",
            enhancedDetectionNanos = 12_000_000L
        )

        assertEquals("MlKitException: detector unavailable", result.enhancedDetectionError)
        assertNull(result.enhancedFaceCount)
        assertNull(result.enhancedEligibleFaceCount)
        assertEquals(12_000_000L, result.enhancedDetectionNanos)
        assertEquals(EnhancementConsistency.ENHANCED_INVALID, result.report.result)
    }

    @Test
    fun successfulEnhancedDetectionRetainsIndependentFaceCounts() {
        val result = RecognitionVariantResult(
            variantName = "Gamma + CLAHE",
            report = report,
            originalLeftCorrect = true,
            enhancedLeftCorrect = true,
            originalRightCorrect = true,
            enhancedRightCorrect = true,
            processingNanos = 42_000_000L,
            enhancedFaceCount = 2,
            enhancedEligibleFaceCount = 1,
            enhancedDetectionError = null,
            enhancedDetectionNanos = 8_000_000L
        )

        assertEquals(2, result.enhancedFaceCount)
        assertEquals(1, result.enhancedEligibleFaceCount)
        assertNull(result.enhancedDetectionError)
    }
}
