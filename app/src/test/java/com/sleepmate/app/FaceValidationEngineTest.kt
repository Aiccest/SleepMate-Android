package com.sleepmate.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceValidationEngineTest {

    private fun face(
        left: Float,
        top: Float,
        right: Float,
        bottom: Float
    ) = MlKitFaceBox(
        left = left,
        top = top,
        right = right,
        bottom = bottom,
        keypoints = emptyList()
    )

    @Test
    fun mlKitValidationAcceptsAValidFaceAtTheMinimumWidthRatio() {
        val result = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(face(0f, 0f, 32f, 80f)),
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(0), result.acceptedIndexes)
        assertTrue(result.candidates.single().accepted)
        assertEquals(null, result.candidates.single().rejectionReason)
        assertEquals(0.05f, result.candidates.single().faceWidthRatio!!, 0.0001f)
    }

    @Test
    fun mlKitValidationRejectsNonFiniteAndDegenerateBounds() {
        val result = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(
                face(Float.NaN, 0f, 100f, 100f),
                face(10f, 10f, Float.POSITIVE_INFINITY, 100f),
                face(20f, 20f, 20f, 100f)
            ),
            frameWidth = 640,
            frameHeight = 480
        )
        assertTrue(result.acceptedIndexes.isEmpty())
        assertEquals(
            listOf("invalid_face_bounds", "invalid_face_bounds", "invalid_face_bounds"),
            result.candidates.map { it.rejectionReason }
        )
    }

    @Test
    fun strictVisibleAreaModeKeepsFrameBoundaryWithOnePixelAllowance() {
        val result = FaceValidationEngine(minimumVisibleAreaRatio = 1f).validateMlKitFrameDetailed(
            candidates = listOf(
                face(-1f, 0f, 80f, 100f),
                face(-2f, 0f, 80f, 100f),
                face(560f, 0f, 641f, 100f),
                face(560f, 0f, 642f, 100f)
            ),
            frameWidth = 640,
            frameHeight = 480
        )
        assertEquals(setOf(0, 2), result.acceptedIndexes)
        assertEquals("face_bounds_exceed_image", result.candidates[1].rejectionReason)
        assertEquals("face_bounds_exceed_image", result.candidates[3].rejectionReason)
    }

    @Test
    fun productionVisibleAreaThresholdCanAcceptPartialFaceCrop() {
        val strict = FaceValidationEngine(minimumVisibleAreaRatio = 1f).validateMlKitFrameDetailed(
            candidates = listOf(face(-20f, 0f, 80f, 100f)),
            frameWidth = 640,
            frameHeight = 480
        )
        val production = FaceValidationEngine()
            .validateMlKitFrameDetailed(
                candidates = listOf(face(-20f, 0f, 80f, 100f)),
                frameWidth = 640,
                frameHeight = 480
            )
        assertFalse(strict.candidates.single().accepted)
        assertEquals("face_bounds_exceed_image", strict.candidates.single().rejectionReason)
        assertTrue(production.candidates.single().accepted)
    }

    @Test
    fun invalidFrameDimensionsRejectEveryCandidate() {
        val result = FaceValidationEngine().validateMlKitFrameDetailed(
            candidates = listOf(face(0f, 0f, 100f, 100f)),
            frameWidth = 0,
            frameHeight = 480
        )
        assertTrue(result.acceptedIndexes.isEmpty())
        assertEquals("invalid_frame_dimensions", result.candidates.single().rejectionReason)
    }

    @Test
    fun uniqueAcceptedFaceIsUsableImmediatelyWithoutThreeFrameIouLock() {
        val engine = FaceValidationEngine()
        val candidate = face(100f, 100f, 220f, 220f)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        assertTrue(engine.evidenceGeneration() > 0L)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
    }

    @Test
    fun multipleAcceptedFacesSelectTheLargestFaceAsTheSingleTarget() {
        val engine = FaceValidationEngine()
        val smaller = face(100f, 100f, 220f, 220f)
        val larger = face(320f, 80f, 500f, 260f)
        assertEquals(1, engine.targetMlKitIndexForFrame(listOf(smaller, larger), setOf(0, 1)))
    }

    @Test
    fun primaryFaceRemainsSelectedWhenAnotherPersonBecomesLarger() {
        val engine = FaceValidationEngine()
        val smaller = face(100f, 100f, 220f, 220f)
        val primary = face(320f, 80f, 500f, 260f)
        assertEquals(1, engine.targetMlKitIndexForFrame(listOf(smaller, primary), setOf(0, 1)))

        // Candidate order changes and the other person is now the larger face.
        val otherPerson = face(70f, 70f, 270f, 270f)
        val trackedPrimary = face(310f, 90f, 490f, 270f)
        assertEquals(
            0,
            engine.targetMlKitIndexForFrame(listOf(trackedPrimary, otherPerson), setOf(0, 1))
        )
    }

    @Test
    fun distantRemainingPersonDoesNotImmediatelyStealTheCurrentTarget() {
        val engine = FaceValidationEngine()
        val primary = face(320f, 80f, 500f, 260f)
        val otherPerson = face(70f, 70f, 270f, 270f)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(primary), setOf(0)))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(otherPerson), setOf(0)))
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(otherPerson), setOf(0)))
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(otherPerson), setOf(0)))
    }

    @Test
    fun aSecondSmallerAcceptedFaceDoesNotHideThePrimaryTarget() {
        val engine = FaceValidationEngine()
        val primary = face(100f, 100f, 260f, 260f)
        val secondary = face(400f, 100f, 470f, 170f)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(primary, secondary), setOf(0, 1)))
    }

    @Test
    fun oneUnusableFrameDoesNotBreakEvidenceButTwoConsecutiveFramesDo() {
        val engine = FaceValidationEngine()
        val candidate = face(100f, 100f, 220f, 220f)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        val firstGeneration = engine.evidenceGeneration()

        assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet()))
        assertEquals(firstGeneration, engine.evidenceGeneration())
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        assertEquals(firstGeneration, engine.evidenceGeneration())

        assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet()))
        assertEquals(firstGeneration, engine.evidenceGeneration())
        assertEquals(null, engine.targetMlKitIndexForFrame(emptyList(), emptySet()))
        assertTrue(engine.evidenceGeneration() > firstGeneration)
        val missingGeneration = engine.evidenceGeneration()

        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        assertTrue(engine.evidenceGeneration() > missingGeneration)
    }

    @Test
    fun technicalFailureEndsEvidenceEpochWithoutPretendingItWasNoFaceEvidence() {
        val engine = FaceValidationEngine()
        val candidate = face(100f, 100f, 220f, 220f)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        val firstGeneration = engine.evidenceGeneration()

        engine.onTechnicalFailure()
        assertTrue(engine.evidenceGeneration() > firstGeneration)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        assertTrue(engine.evidenceGeneration() > firstGeneration + 1L)
    }

    @Test
    fun invalidAcceptedIndexCannotBecomeTarget() {
        val engine = FaceValidationEngine()
        val candidate = face(100f, 100f, 220f, 220f)
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(2)))
    }

    @Test
    fun nonFiniteOrDegenerateAcceptedBoxCannotBecomeTarget() {
        val engine = FaceValidationEngine()
        val invalid = face(Float.NaN, 100f, 220f, 220f)
        assertEquals(null, engine.targetMlKitIndexForFrame(listOf(invalid), setOf(0)))
    }

    @Test
    fun rejectedDistantFaceDoesNotMakeTheOnlyAcceptedFaceAmbiguous() {
        val engine = FaceValidationEngine()
        val valid = face(100f, 100f, 220f, 220f)
        val tooSmall = face(500f, 100f, 520f, 130f)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(valid, tooSmall), setOf(0)))
    }

    @Test
    fun resetEvidenceStateEndsCurrentEvidenceEpoch() {
        val engine = FaceValidationEngine()
        val candidate = face(100f, 100f, 220f, 220f)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        val generation = engine.evidenceGeneration()
        engine.resetEvidenceState()
        assertTrue(engine.evidenceGeneration() > generation)
        assertEquals(0, engine.targetMlKitIndexForFrame(listOf(candidate), setOf(0)))
        assertTrue(engine.evidenceGeneration() > generation)
    }
}
